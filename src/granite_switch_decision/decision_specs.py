# SPDX-License-Identifier: Apache-2.0
"""Decision prompts built from a checkpoint's own `decision_specs` (config.json).

A Granite Switch checkpoint can publish how its decision adapter is asked a question: the
turns, the option lines, the labels, the question types it answers and, for a
header-triggered adapter, no invocation marker at all. This module renders from that spec with
`granite_switch.decision_spec`, the code granite-switch's own `/v1/systemone` strategy
(`granite_switch.vllm.structured_decisions`) uses, and mirrors what that strategy and vLLM 0.32's
question parsing do around it (option shapes and limits, adapter selection, request-level
instructions, thinking off, the per-request activation and tail checks), so for a request the
official route accepts, both build the same prompt tokens and read the same labels.

A checkpoint without `decision_specs` (the published granite-switch-4.1-8b) does not come
here: `renderer.py` and its environment settings apply, unchanged.

`granite_switch.decision_spec` is imported on first use, so a granite-switch release that
predates it still serves the legacy path.
"""

from __future__ import annotations

import importlib
import string
from collections.abc import Sequence
from types import ModuleType
from typing import Any, NamedTuple

# vLLM 0.32's per-type label sets (question_types.py): a noul has two, a score 0..9. Its choice set is A..Z,
# which the spec's own labels replace (see _CHOICE_CAP).
_LETTERS = len(string.ascii_uppercase)
# A choice is bounded by the spec's label list: `letters` is A..Z (26, vLLM 0.32's label set), an explicit list
# can be longer. 255 is jev's and the legacy path's maximum.
_CHOICE_CAP = 255
_NOUL_CAP = 2
_SCORE_CAP = len(string.digits)
# The caller kwargs a read accepts (granite-switch's `_CALLER_KWARGS`).
_CALLER_KWARGS = frozenset({"adapter_name", "enable_thinking"})


class QuestionError(ValueError):
    """The request or the checkpoint's spec cannot serve this question. /v1/systemone answers jev's 422
    (`loc` names the request field), /v1/decisions answers 400."""

    def __init__(self, message: str, loc: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.loc = loc


def _decision_spec_module() -> ModuleType:
    try:
        return importlib.import_module("granite_switch.decision_spec")
    except ImportError as e:
        raise RuntimeError(
            "this checkpoint publishes decision_specs, but the installed granite-switch has no "
            "granite_switch.decision_spec: install a granite-switch release or commit that includes it "
            f"({e})"
        ) from e


def load_decision_specs(hf_config: Any) -> tuple[str | None, dict[str, dict[str, Any]]]:
    """`(default adapter, {adapter name: normalized spec})` from a checkpoint config, validated
    as granite-switch's own strategy does. `(None, {})` when the checkpoint has no `decision_specs`."""
    if not getattr(hf_config, "decision_specs", None):
        return None, {}
    ds = _decision_spec_module()
    try:
        return ds.validate_decision_fields(
            getattr(hf_config, "adapter_names", None),
            getattr(hf_config, "decision_adapter", None),
            hf_config.decision_specs,
            getattr(hf_config, "adapter_kinds", None),
        )
    except ds.DecisionSpecError as e:
        raise RuntimeError(f"this checkpoint's decision_specs are invalid: {e}") from e


def _prompt_tail(tok: Any, prompt_ids: Sequence[int]) -> list[int]:
    """The prompt's ids after its last added token (vLLM's `prompt_tail`)."""
    added = set(tok.get_added_vocab().values())
    start = max((i + 1 for i, t in enumerate(prompt_ids) if t in added), default=0)
    return list(prompt_ids[start:])


class ParsedQuestion(NamedTuple):
    """A question as vLLM 0.32's `build_question` hands it to a strategy: option names in vLLM's order
    (noul is yes, then no) with descriptions as `str()` text or None, and the instructions as text."""

    qid: str
    qtype: str
    instructions: str
    options: list[tuple[str, str | None]]


class _Adapter(NamedTuple):
    spec: dict[str, Any]
    pool: list[tuple[str, int]]
    tail: list[int]
    control_id: int


class SpecRenderer:
    """Renders questions for a checkpoint's decision adapters from their specs. Not interchangeable
    with the legacy renderer callable: a spec needs the question's type and option names."""

    def __init__(
        self,
        tok: Any,
        default_adapter: str,
        specs: dict[str, dict[str, Any]],
        *,
        chat_template: str | None = None,
        template_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Check every spec against the served tokenizer, chat template and default template kwargs, as
        granite-switch's strategy does at startup. Raises RuntimeError if a probe question would not
        activate its adapter exactly once, or a label is not one token."""
        ds = _decision_spec_module()
        self._ds = ds
        self._tok = tok
        self._chat_template = chat_template
        self._template_kwargs = dict(template_kwargs or {})
        self.default_adapter = default_adapter
        self.specs = specs
        self.specials = ds.special_strings(tok, specs)
        self._adapters: dict[str, _Adapter] = {}
        for name, spec in specs.items():
            try:
                probe_ids = ds.check_activation(
                    tok, name, spec, chat_template=chat_template, template_kwargs=self._template_kwargs
                )
                self._adapters[name] = _Adapter(
                    spec,
                    ds.build_label_pool(tok, spec["labels"]),
                    _prompt_tail(tok, probe_ids),
                    ds.control_token_id(tok, name),
                )
            except ds.DecisionSpecError as e:
                raise RuntimeError(f"decision adapter {name!r}: {e}") from e
        widest = max((len(a.pool) for a in self._adapters.values()), default=0)
        self.max_options = min(widest or _LETTERS, _CHOICE_CAP)

    def select_adapter(self, chat_template_kwargs: dict[str, Any] | None) -> str:
        """The decision adapter a request reads with, by the official strategy's rules."""
        kwargs = chat_template_kwargs or {}
        unknown = sorted(set(kwargs) - _CALLER_KWARGS)
        if unknown:
            raise QuestionError(
                f"chat_template_kwargs {unknown} are not supported; a decision read takes only "
                f"{sorted(_CALLER_KWARGS)}"
            )
        if kwargs.get("enable_thinking"):
            raise QuestionError("a read is the reply's first token, so thinking must be off")
        name = kwargs.get("adapter_name") or self.default_adapter
        if name not in self.specs:
            raise QuestionError(
                f"adapter_name {name!r} is not a decision adapter of this checkpoint; "
                f"decision adapters: {sorted(self.specs)}"
            )
        return name

    def check_request_instructions(self, adapter: str, request_instructions: str | None) -> None:
        """Refuse request-level instructions before any read when the adapter's spec rejects them (the
        render would refuse them too, but only once the read has started)."""
        text = self._ds.text_of(request_instructions) if request_instructions else ""
        if text and self._adapters[adapter].spec["request_instructions"] == "reject":
            raise QuestionError(
                "request-level instructions are not supported by this decision adapter; put the context in the state"
            )

    def parse_question(self, qid: str, qtype: str, instructions: Any, criteria: Any) -> ParsedQuestion:
        """vLLM 0.32's `build_question`: options, limits and instructions text, with its errors.
        Descriptions and instructions that are objects or arrays become Python `str()` text, as vLLM
        does (see the README's differences from /v1/systemone)."""
        if not qid:
            raise QuestionError("question ids must be non-empty")
        options: list[tuple[str, str | None]]
        if qtype == "choice":
            if not isinstance(criteria, dict) or not criteria:
                raise QuestionError(
                    f"question {qid!r}: choice criteria must map option names to a description or null"
                )
            options = [(str(name), None if desc is None else str(desc)) for name, desc in criteria.items()]
            cap = _CHOICE_CAP
        elif qtype == "noul":
            if criteria is not None and (not isinstance(criteria, dict) or not criteria.keys() <= {"true", "false"}):
                raise QuestionError(f"question {qid!r}: noul criteria must be an object with true and false")
            crit = criteria or {}
            true, false = crit.get("true"), crit.get("false")
            options = [("yes", None if true is None else str(true)), ("no", None if false is None else str(false))]
            cap = _NOUL_CAP
        else:
            if not isinstance(criteria, list) or len(criteria) < 2:
                raise QuestionError(f"question {qid!r}: score criteria must be an ordered list of levels")
            options = [(str(level), None) for level in criteria]
            cap = _SCORE_CAP
        names = [name for name, _ in options]
        if len(set(names)) != len(names):
            raise QuestionError(f"question {qid!r}: duplicate option names")
        limit = min(self.max_options, cap)
        if len(options) > limit:
            raise QuestionError(f"question {qid!r}: at most {limit} options for this model")
        if not isinstance(instructions, str):
            instructions = "" if instructions is None else str(instructions)
        return ParsedQuestion(qid, qtype, instructions, options)

    def render_state(self, state: Any) -> str:
        return "" if state in ("", None, {}, []) else self._ds.text_of(state)

    def render(
        self, adapter: str, question: ParsedQuestion, state: Any, request_instructions: str | None = None
    ) -> tuple[list[dict[str, str]], list[int]]:
        """Messages for one question, and the label token id of each option in `question.options` order.
        Re-checks, as the official strategy does for every read, that the rendered prompt carries the
        adapter's control token exactly once and ends as the startup probe did."""
        ds, a = self._ds, self._adapters[adapter]
        try:
            messages, order = ds.render_question(
                a.spec,
                qtype=question.qtype,
                state=self.render_state(state),
                instructions=ds.text_of(question.instructions),
                options=question.options,
                labels=[label for label, _ in a.pool],
                specials=self.specials,
                request_instructions=ds.text_of(request_instructions) or None,
            )
        except ds.DecisionSpecError as e:
            raise QuestionError(f"question {question.qid!r}: {e}") from e
        text = self._tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            **{**self._template_kwargs, "adapter_name": adapter, "enable_thinking": False},
            **({} if self._chat_template is None else {"chat_template": self._chat_template}),
        )
        ids = self._tok(text, add_special_tokens=False)["input_ids"]
        if ids.count(a.control_id) != 1:
            raise QuestionError(
                f"question {question.qid!r} rendered with {ids.count(a.control_id)} <|{adapter}|> "
                "control tokens, not one; the read would not be the adapter's"
            )
        if ids[len(ids) - len(a.tail) :] != a.tail:
            raise QuestionError("these chat options end the prompt differently, so the labels' tokens are unknown")
        label_ids = [0] * len(question.options)
        for slot, option in enumerate(order):
            label_ids[option] = a.pool[slot][1]
        return messages, label_ids
