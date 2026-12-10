# SPDX-License-Identifier: Apache-2.0
"""Decision prompts built from a checkpoint's own `decision_specs` (config.json).

A Granite Switch checkpoint can publish how its decision adapter is asked a question: the
turns, the option lines, the labels, the question types it answers and, for a
header-triggered adapter, no invocation marker at all. This module renders from that spec with
`granite_switch.decision_spec`, the code granite-switch's own `/v1/systemone` strategy
(`granite_switch.vllm.structured_decisions`) uses, so both routes build the same prompt tokens.

A checkpoint without `decision_specs` (the published granite-switch-4.1-8b) does not come
here: `renderer.py` and its environment settings apply, unchanged.

`granite_switch.decision_spec` is imported on first use, so a granite-switch release that
predates it still serves the legacy path.
"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any


class QuestionError(ValueError):
    """The checkpoint's spec cannot render this question (too many options, or a question type
    the adapter does not answer). The routes answer HTTP 400."""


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


class SpecRenderer:
    """Renders questions for one decision adapter from its spec. Not interchangeable with the
    legacy renderer callable: a spec needs the question's type and option names."""

    def __init__(
        self,
        ds: ModuleType,
        adapter_name: str,
        spec: dict[str, Any],
        pool: list[tuple[str, int]],
        specials: list[str],
    ) -> None:
        self._ds = ds
        self.adapter_name = adapter_name
        self._spec = spec
        self._pool = pool
        self._specials = specials

    @classmethod
    def build(
        cls,
        tok: Any,
        adapter_name: str,
        specs: dict[str, dict[str, Any]],
        *,
        chat_template: str | None = None,
    ) -> SpecRenderer:
        """Check the spec against the served tokenizer and chat template and prepare it for reads.
        Raises RuntimeError when a probe question would not activate the adapter exactly once."""
        ds = _decision_spec_module()
        spec = specs[adapter_name]
        try:
            ds.check_activation(tok, adapter_name, spec, chat_template=chat_template)
            pool = ds.build_label_pool(tok, spec["labels"])
        except ds.DecisionSpecError as e:
            raise RuntimeError(f"decision adapter {adapter_name!r}: {e}") from e
        return cls(ds, adapter_name, spec, pool, ds.special_strings(tok, specs))

    def _description(self, value: Any) -> str | None:
        """An option's description as text; None when it has none, so the spec's fallback text applies."""
        return None if value in (None, "") else self._ds.text_of(value)

    def render(
        self, qtype: str, state: Any, instructions: Any, criteria: Any
    ) -> tuple[list[dict[str, str]], list[int]]:
        """Messages for one question and its label token ids in the caller's option order:
        choice keys, noul (false, true), score levels. `label_ids[i]` answers option `i`."""
        options: list[tuple[str, str | None]]
        if qtype == "choice":
            options = [(str(name), self._description(description)) for name, description in criteria.items()]
        elif qtype == "noul":
            crit = criteria if isinstance(criteria, dict) else {}
            # vLLM names a noul question's options yes and no; the spec's order and fallback text key on those.
            options = [("no", self._description(crit.get("false"))), ("yes", self._description(crit.get("true")))]
        else:
            # vLLM's score options are the level texts themselves, with no description.
            options = [(self._ds.text_of(level), None) for level in criteria]
        try:
            messages, order = self._ds.render_question(
                self._spec,
                qtype=qtype,
                state="" if state in ("", None, {}, []) else self._ds.text_of(state),
                instructions=self._ds.text_of(instructions),
                options=options,
                labels=[label for label, _ in self._pool],
                specials=self._specials,
                request_instructions=None,
            )
        except self._ds.DecisionSpecError as e:
            raise QuestionError(str(e)) from e
        label_ids = [0] * len(options)
        for slot, option in enumerate(order):
            label_ids[option] = self._pool[slot][1]
        return messages, label_ids
