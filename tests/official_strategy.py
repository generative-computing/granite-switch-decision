# SPDX-License-Identifier: Apache-2.0
"""granite-switch's own `GraniteSwitchDecisionStrategy`, run for real in the tests.

The class (`granite_switch/vllm/structured_decisions.py`, built by `_build_strategy_class`) only
needs vLLM's strategy base classes at build time. They exist in vLLM 0.32 and later, which cannot be
installed in CI, so `official_strategy` stands in for just those: the base-class helpers the strategy
calls (`_tokenizer`, `_read_request`, `_render`, `_read_input`, `_sampling_params`), `prompt_tail` and
`next_token_label_reads`. Everything the strategy itself does (spec loading, adapter selection, option
rendering through `granite_switch.decision_spec`, the control-token and tail checks) is the installed
granite-switch code, so it cannot drift from the commit the image pins.

`vllm_question` is a transcription of vLLM 0.32.0's `question_types.build_question` (Apache-2.0,
Copyright contributors to the vLLM project), the one piece that is vLLM's rather than granite-switch's:
how a request's criteria become options. `test_vllm_question_copy_matches_vllm` compares it with the real
one whenever vLLM >= 0.32 is importable.
"""

from __future__ import annotations

import asyncio
import importlib.util
import pathlib
import string
import sys
import types
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from unittest import mock

LABELS = tuple(string.ascii_uppercase)


class StructuredDecisionError(ValueError):
    """vLLM's error for an invalid request (a 400)."""


@dataclass(frozen=True)
class Option:
    name: str
    description: str | None = None


@dataclass(frozen=True)
class QType:
    name: str


@dataclass(frozen=True)
class Question:
    id: str
    type: QType
    instructions: str
    options: tuple[Option, ...]


_LABEL_SETS = {"choice": LABELS, "noul": ("yes", "no"), "score": tuple(string.digits)}


def vllm_question(qid: str, qtype: str, instructions: Any, criteria: Any, max_options: int) -> Question:
    """vLLM 0.32.0 `build_question` with its three question types' `parse_options`."""
    if not qid:
        raise StructuredDecisionError("question ids must be non-empty")
    if qtype == "choice":
        if not isinstance(criteria, dict) or not criteria:
            raise StructuredDecisionError(
                f"question {qid!r}: choice criteria must map option names to a description or null"
            )
        options = [Option(str(n), None if d is None else str(d)) for n, d in criteria.items()]
    elif qtype == "noul":
        if criteria is not None and (not isinstance(criteria, dict) or not criteria.keys() <= {"true", "false"}):
            raise StructuredDecisionError(f"question {qid!r}: noul criteria must be an object with true and false")
        criteria = criteria or {}
        true, false = criteria.get("true"), criteria.get("false")
        options = [
            Option("yes", None if true is None else str(true)),
            Option("no", None if false is None else str(false)),
        ]
    else:
        if not isinstance(criteria, list) or len(criteria) < 2:
            raise StructuredDecisionError(f"question {qid!r}: score criteria must be an ordered list of levels")
        options = [Option(str(level)) for level in criteria]
    names = [o.name for o in options]
    if len(set(names)) != len(names):
        raise StructuredDecisionError(f"question {qid!r}: duplicate option names")
    limit = min(max_options, len(_LABEL_SETS[qtype]))
    if len(options) > limit:
        raise StructuredDecisionError(f"question {qid!r}: at most {limit} options for this model")
    if not isinstance(instructions, str):
        instructions = "" if instructions is None else str(instructions)
    return Question(qid, QType(qtype), instructions, tuple(options))


def _stub_vllm(tok, rendered: list[dict[str, Any]]) -> dict[str, types.ModuleType]:
    def module(name: str, **attrs: Any) -> types.ModuleType:
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        return m

    def prompt_tail(tokenizer, prompt_ids):
        added = set(tokenizer.get_added_vocab().values())
        start = max((i + 1 for i, t in enumerate(prompt_ids) if t in added), default=0)
        return list(prompt_ids[start:])

    @dataclass
    class DecisionLimits:
        max_questions: int
        max_options: int

    class ReadStrategy:
        def __init__(self, context):
            self.context = context

    class NextTokenStrategy(ReadStrategy):
        def _tokenizer(self):
            return tok

        def _read_request(self, chat_template_kwargs, cache_salt=None):
            if (chat_template_kwargs or {}).get("enable_thinking"):
                raise StructuredDecisionError("a read is the reply's first token, so thinking must be off")
            return SimpleNamespace(kwargs=dict(chat_template_kwargs or {}))

        async def _render(self, read_request, messages):
            ctx = self.context
            text = tok.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                **{**ctx.default_chat_template_kwargs, "enable_thinking": False, **read_request.kwargs},
                **({} if ctx.chat_template is None else {"chat_template": ctx.chat_template}),
            )
            return None, tok(text, add_special_tokens=False)["input_ids"]

        def _read_input(self, engine_input, prompt_ids):
            return list(prompt_ids)

        def _sampling_params(self, label_ids, prompt_ids):
            return list(label_ids)

    async def next_token_label_reads(engine_client, engine_inputs, params, request_id, **kwargs):
        rendered.extend({"prompt_ids": ids, "label_ids": list(p)} for ids, p in zip(engine_inputs, params))
        return [
            SimpleNamespace(
                result=SimpleNamespace(outputs=[SimpleNamespace(token_ids=[p[0]])], prompt_token_ids=ids),
                logprobs=[-float(i) for i in range(len(p))],
            )
            for ids, p in zip(engine_inputs, params)
        ]

    base = "vllm.entrypoints.generate"
    sd = f"{base}.structured_decisions"
    return {
        "vllm": module("vllm"),
        "vllm.entrypoints": module("vllm.entrypoints"),
        base: module(base),
        f"{base}.label_reads": module(f"{base}.label_reads", next_token_label_reads=next_token_label_reads),
        sd: module(sd),
        f"{sd}.question_types": module(
            f"{sd}.question_types",
            LABELS=LABELS,
            StructuredDecisionError=StructuredDecisionError,
            label_softmax=lambda lps: lps,
        ),
        f"{sd}.strategies": module(
            f"{sd}.strategies",
            DecisionLimits=DecisionLimits,
            NextTokenStrategy=NextTokenStrategy,
            QuestionRead=lambda **kw: SimpleNamespace(**kw),
            ReadContext=SimpleNamespace,
            ReadStrategy=ReadStrategy,
            prompt_tail=prompt_tail,
        ),
    }


def _load_official_module() -> types.ModuleType:
    """`granite_switch/vllm/structured_decisions.py` loaded by path: importing it as
    `granite_switch.vllm.structured_decisions` runs the package's torch-only `__init__`."""
    package = importlib.util.find_spec("granite_switch")
    assert package is not None and package.submodule_search_locations
    path = pathlib.Path(next(iter(package.submodule_search_locations))) / "vllm" / "structured_decisions.py"
    spec = importlib.util.spec_from_file_location("official_structured_decisions", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Official:
    """The official strategy over a synthetic checkpoint. `run` answers a `/v1/systemone`-shaped request."""

    def __init__(self, tok, hf_config, *, chat_template=None, default_chat_template_kwargs=None):
        official = _load_official_module()

        self.rendered: list[dict[str, Any]] = []
        with mock.patch.dict(sys.modules, _stub_vllm(tok, self.rendered)):
            cls = official._build_strategy_class()
            context = SimpleNamespace(
                engine_client=SimpleNamespace(model_config=SimpleNamespace(hf_config=hf_config)),
                chat_template=chat_template,
                default_chat_template_kwargs=dict(default_chat_template_kwargs or {}),
            )
            self.strategy = cls(context)

    def run(self, request: dict[str, Any]) -> list[dict[str, Any]]:
        """Per question, in order: the prompt ids and label ids (per option, in vLLM's option order) the
        official strategy reads. Raises `StructuredDecisionError` for a request it refuses."""
        strategy = self.strategy
        limits = strategy.limits()
        questions = request["questions"]
        if len(questions) > limits.max_questions:
            raise StructuredDecisionError(f"questions: at most {limits.max_questions} for this model")
        built = [
            vllm_question(qid, spec["type"], spec.get("instructions", ""), spec.get("criteria"), limits.max_options)
            for qid, spec in questions.items()
        ]
        self.rendered.clear()
        asyncio.run(
            strategy.read(
                built,
                request.get("instructions"),
                strategy.render_state(request["state"]),
                request_id="r",
                chat_template_kwargs=request.get("chat_template_kwargs"),
                lora_request=None,
                priority=0,
            )
        )
        return [dict(r) for r in self.rendered]
