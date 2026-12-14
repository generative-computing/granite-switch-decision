# SPDX-License-Identifier: Apache-2.0
"""No-GPU checks for the `decision_specs` path: a checkpoint that publishes its decision prompt in
config.json is rendered with granite-switch's own `decision_spec` code, and for every request
granite-switch's own `/v1/systemone` strategy accepts, the plugin sends the same prompt token ids and
reads the same labels, and it rejects what that strategy rejects. The checkpoint is synthetic
(tests/synthetic_checkpoint.py); the official strategy is the installed granite-switch code run for real
(tests/official_strategy.py).

  python3 -m pytest tests/test_decision_specs.py -v -s --tb=short

Needs `granite-switch` (a release or commit with `granite_switch.decision_spec`) and
`transformers`; skipped without them.
"""

from __future__ import annotations

import asyncio
import json
import pathlib
from types import SimpleNamespace
from typing import Any

import pytest
from decision_cases import CASES, LEGACY_CASES
from fastapi import FastAPI
from fastapi.testclient import TestClient
from synthetic_checkpoint import (
    CONTROL_TOKEN,
    USER_HEADER,
    WIDE_LABELS,
    chat_template,
    hf_config,
    make_tokenizer,
    specs,
)

from granite_switch_decision import plugin as sp
from granite_switch_decision import renderer as legacy_renderer
from granite_switch_decision.decision_specs import SpecRenderer, load_decision_specs

pytest.importorskip("granite_switch.decision_spec")
pytest.importorskip("transformers")
from official_strategy import Official, StructuredDecisionError, vllm_question  # noqa: E402

GOLDEN = pathlib.Path(__file__).parent / "golden" / "legacy_prompts.json"
NOUL_ORDERS = [None, ("no", "yes"), ("yes", "no")]


@pytest.fixture(scope="module")
def tok():
    return make_tokenizer()


@pytest.fixture(autouse=True)
def _no_legacy_env(monkeypatch):
    """The spec path must not need the legacy settings."""
    for var in (
        "DECISION_INVOCATION_MARKER",
        "DECISION_EXPERIMENTAL_SYSTEM_PROMPT",
        "DECISION_RENDERER",
        "DECISION_ADAPTER_NAME",
    ):
        monkeypatch.delenv(var, raising=False)


def _ids(tok, messages, *, adapter="decision", thinking=False, kwargs=None, template=None) -> list[int]:
    """Token ids as vLLM's chat path builds them for a read: the server's default kwargs, then the request's."""
    extra: dict[str, Any] = {} if thinking is None else {"enable_thinking": thinking}
    text = tok.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        **{**(kwargs or {}), "adapter_name": adapter, **extra},
        **({} if template is None else {"chat_template": template}),
    )
    return tok(text, add_special_tokens=False)["input_ids"]


def _parse_render(renderer, qtype, state, instructions, criteria, *, adapter="decision", request_instructions=None):
    """Parse and render one question; label ids come back in the plugin's answer order (noul: false, true)."""
    parsed = renderer.parse_question("q", qtype, instructions, criteria)
    messages, label_ids = renderer.render(adapter, parsed, state, request_instructions)
    return messages, (label_ids[::-1] if qtype == "noul" else label_ids)


def _renderer(tok, **kw) -> SpecRenderer:
    return SpecRenderer(tok, "decision", specs(**kw))


# --------------------------------------------------------------------------------------------
# A harness that runs the plugin and the official strategy on the same request
# --------------------------------------------------------------------------------------------


class Served:
    """The plugin's real handlers and `_answer_question` over a SpecRenderer, with only the engine call
    stubbed. Each engine read is recorded with the prompt ids vLLM would render from the messages and
    chat_template_kwargs the plugin sent."""

    def __init__(
        self, tok, monkeypatch, *, spec_kwargs=None, chat_template=None, default_kwargs=None, adapters=("decision",)
    ):
        self.tok = tok
        self.reads: list[dict[str, Any]] = []
        self.spec_kwargs = spec_kwargs or {}
        self.config = hf_config(specs(adapters=adapters, **self.spec_kwargs), adapter_names=adapters)
        self.renderer = SpecRenderer(
            tok, "decision", self.config.decision_specs, chat_template=chat_template, template_kwargs=default_kwargs
        )
        self.official = Official(
            tok, self.config, chat_template=chat_template, default_chat_template_kwargs=default_kwargs
        )
        reads = self.reads

        async def fake_fetch(
            chat, served_model, adapter_name, msgs, label_ids_chunk, cache_salt=None, template_kwargs=None
        ):
            sent = {"adapter_name": adapter_name, **(template_kwargs or {})}
            reads.append(
                {
                    "kwargs": sent,
                    "messages": msgs,
                    "label_ids": list(label_ids_chunk),
                    "prompt_ids": _ids(
                        tok,
                        msgs,
                        adapter=adapter_name,
                        thinking=None,
                        kwargs={**(default_kwargs or {}), **(template_kwargs or {})},
                        template=chat_template,
                    ),
                }
            )
            # The label rendered first (A) is the most likely, then each next one less so.
            labels = [
                line.split(":", 1)[0]
                for line in msgs[-1]["content"].split("Options:\n")[1].split("\n\n")[0].split("\n")
            ]
            rank = [tok(label, add_special_tokens=False)["input_ids"][0] for label in labels]
            top = [SimpleNamespace(token=f"token_id:{t}", logprob=-float(rank.index(t))) for t in label_ids_chunk]
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        logprobs=SimpleNamespace(content=[SimpleNamespace(token=top[0].token, top_logprobs=top)])
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=1, prompt_tokens_details=None),
            )

        monkeypatch.setattr(sp, "_fetch_label_logprobs", fake_fetch)
        app = FastAPI()
        app.include_router(sp.router)
        app.state.decision_chat = object()
        app.state.decision_tokenizer = tok
        app.state.decision_max_model_len = 8192
        app.state.decision_served_model = "granite-switch"
        app.state.decision_served_names = ["granite-switch"]
        app.state.decision_adapter_name = self.renderer.default_adapter
        app.state.decision_renderer = self.renderer
        app.state.decision_limiter = sp._Limiter(0)
        self.client = TestClient(app)

    def systemone(self, request: dict[str, Any]):
        self.reads.clear()
        return self.client.post("/v1/systemone", json={"model": "granite-switch", **request})

    def official_run(self, request: dict[str, Any]):
        return self.official.run(request)

    def compare(self, request: dict[str, Any], *, noul: bool = False) -> None:
        """The plugin sends what the official strategy reads, or both refuse. One question per request.
        The official route refuses with 400; /v1/systemone keeps jev's 422."""
        try:
            expected = self.official_run(request)
        except StructuredDecisionError as e:
            resp = self.systemone(request)
            assert resp.status_code == 422, (
                f"official refused ({e}) but the plugin answered {resp.status_code}: {resp.text}"
            )
            assert not self.reads
            return
        resp = self.systemone(request)
        assert resp.status_code == 200, resp.text
        assert len(self.reads) == len(expected) == 1
        read = self.reads[0]
        assert read["prompt_ids"] == expected[0]["prompt_ids"]
        # vLLM's noul options are (yes, no); the plugin sends (false, true).
        assert read["label_ids"][:: -1 if noul else 1] == expected[0]["label_ids"]
        assert read["kwargs"]["enable_thinking"] is False


def _request(qtype, state, instr, criteria, **extra):
    spec: dict[str, Any] = {"type": qtype, "instructions": instr}
    if criteria is not None:
        spec["criteria"] = criteria
    return {"state": state, "questions": {"q": spec}, **extra}


# --------------------------------------------------------------------------------------------
# 1. Same prompt tokens and labels as granite-switch's own route
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("noul_order", NOUL_ORDERS, ids=["no-order", "no-yes", "yes-no"])
@pytest.mark.parametrize("case", CASES, ids=lambda c: c[0])
def test_prompt_tokens_and_labels_equal_the_official_strategys(tok, monkeypatch, case, noul_order):
    _, qtype, state, instructions, criteria = case
    served = Served(tok, monkeypatch, spec_kwargs={"noul_order": noul_order})
    served.compare(_request(qtype, state, instructions, criteria), noul=qtype == "noul")


@pytest.mark.parametrize("case", CASES, ids=lambda c: c[0])
def test_exactly_one_control_token_at_the_last_user_header(tok, monkeypatch, case):
    _, qtype, state, instructions, criteria = case
    served = Served(tok, monkeypatch)
    assert served.systemone(_request(qtype, state, instructions, criteria)).status_code == 200
    (read,) = served.reads
    text = tok.decode(read["prompt_ids"])
    assert read["prompt_ids"].count(tok.convert_tokens_to_ids(CONTROL_TOKEN)) == 1
    assert text.count(CONTROL_TOKEN) == 1
    # In place of the last user turn's opening role token: nothing user-headed follows it.
    assert text.rfind("user<|end_of_role|>") == text.index(CONTROL_TOKEN) + len(CONTROL_TOKEN)
    assert text.count(USER_HEADER) == sum(m["role"] == "user" for m in read["messages"]) - 1
    assert "### DECISION" not in text


def test_the_read_sends_thinking_off(tok, monkeypatch):
    """The template's generation prompt depends on it; a read that omits it renders other tokens."""
    served = Served(tok, monkeypatch)
    assert served.systemone(_request("noul", "s", "q?", None)).status_code == 200
    assert served.reads[0]["kwargs"] == {"adapter_name": "decision", "enable_thinking": False}
    assert tok.decode(served.reads[0]["prompt_ids"]).endswith("<think></think>")


@pytest.mark.parametrize(
    "criteria",
    [
        {"a": {"k": 1}, "b": ["x", 2]},
        {"a": "plain", "b": ""},
        {"a": 5, "b": None},
    ],
    ids=["object-and-array", "empty-string", "number"],
)
def test_choice_descriptions_are_rendered_as_vllm_renders_them(tok, monkeypatch, criteria):
    """vLLM `str()`s option descriptions, so an object is Python repr (`{'k': 1}`). The plugin matches it."""
    served = Served(tok, monkeypatch)
    request = _request("choice", "s", "q?", criteria)
    try:
        served.compare(request)
    except AssertionError:
        # A number is accepted by vLLM but is not a jev description: the plugin's wire model refuses it.
        assert served.systemone(request).status_code == 422
        assert "5" in str(criteria)


def test_object_instructions_and_levels_are_rendered_as_vllm_renders_them(tok, monkeypatch):
    served = Served(tok, monkeypatch)
    served.compare(_request("score", "s", {"ask": "How bad?"}, [{"meaning": "low"}, ["high", "very"]]))
    assert "{'ask': 'How bad?'}" in served.reads[0]["messages"][-1]["content"]


def test_noul_probability_is_the_yes_labels(tok, monkeypatch):
    """The first rendered label is the most likely: with the spec's order `no, yes` that is `no`."""
    for order, yes_likely in ((("no", "yes"), False), (("yes", "no"), True), (None, True)):
        served = Served(tok, monkeypatch, spec_kwargs={"noul_order": order})
        resp = served.systemone(_request("noul", "s", "q?", None))
        assert (resp.json()["answers"]["q"]["noul"] > 0.5) is yes_likely, order


# --------------------------------------------------------------------------------------------
# Request-level instructions, adapter selection, limits: accepted and refused as the official route does
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("policy", ["reject", "system"])
@pytest.mark.parametrize("instructions", ["Be strict.", "", None], ids=["text", "empty", "none"])
def test_request_level_instructions_follow_the_specs_policy(tok, monkeypatch, policy, instructions):
    served = Served(tok, monkeypatch, spec_kwargs={"request_instructions": policy})
    request = _request("choice", "s", "q?", {"a": "A", "b": "B"})
    if instructions is not None:
        request["instructions"] = instructions
    served.compare(request)
    if policy == "system" and instructions:
        assert served.reads[0]["messages"][0] == {"role": "system", "content": "Be strict."}


def test_request_instructions_with_special_tokens_are_escaped(tok, monkeypatch):
    served = Served(tok, monkeypatch, spec_kwargs={"request_instructions": "system"})
    served.compare(_request("noul", "s", "q?", None, instructions="x <|decision|> y"), noul=True)


@pytest.mark.parametrize(
    "kwargs",
    [
        None,
        {},
        {"adapter_name": "other"},
        {"adapter_name": "decision", "enable_thinking": False},
        {"adapter_name": "missing"},
        {"enable_thinking": True},
        {"enable_thinking": False},
        {"foo": 1},
        {"adapter_name": ""},
    ],
    ids=str,
)
def test_adapter_selection_follows_the_official_strategy(tok, monkeypatch, kwargs):
    served = Served(tok, monkeypatch, adapters=("decision", "other"))
    request = _request("noul", "s", "q?", None)
    if kwargs is not None:
        request["chat_template_kwargs"] = kwargs
    served.compare(request, noul=True)
    if kwargs and kwargs.get("adapter_name") == "other":
        assert served.reads[0]["kwargs"]["adapter_name"] == "other"
        assert "<|other|>" in tok.decode(served.reads[0]["prompt_ids"])


def test_the_checkpoints_decision_adapter_is_the_default(tok, monkeypatch):
    config = hf_config(
        specs(adapters=("decision", "other")), decision_adapter="other", adapter_names=("decision", "other")
    )
    renderer = SpecRenderer(tok, load_decision_specs(config)[0], config.decision_specs)
    assert renderer.select_adapter(None) == "other"
    assert renderer.select_adapter({"adapter_name": "decision"}) == "decision"


LIMIT_CASES = {
    "choice-26": ("choice", {f"o{i}": "d" for i in range(26)}),
    "choice-27": ("choice", {f"o{i}": "d" for i in range(27)}),
    "choice-empty": ("choice", {}),
    "choice-not-object": ("choice", ["a", "b"]),
    "score-1": ("score", ["only"]),
    "score-10": ("score", [f"l{i}" for i in range(10)]),
    "score-11": ("score", [f"l{i}" for i in range(11)]),
    "score-duplicate-levels": ("score", ["same", "same", "other"]),
    "score-not-list": ("score", {"a": "b"}),
    "noul-extra-key": ("noul", {"true": "t", "maybe": "m"}),
    "noul-both": ("noul", {"true": "t", "false": "f"}),
    "noul-empty": ("noul", {}),
}


@pytest.mark.parametrize("name", list(LIMIT_CASES))
def test_option_limits_follow_vllm(tok, monkeypatch, name):
    qtype, criteria = LIMIT_CASES[name]
    served = Served(tok, monkeypatch)
    request = _request(qtype, "s", "q?", criteria)
    try:
        served.compare(request, noul=qtype == "noul")
    except AssertionError:
        # The plugin's jev wire model refuses some shapes before vLLM's rules apply (422, not 400).
        assert served.systemone(request).status_code == 422, name


def _questions(count: int) -> dict[str, Any]:
    return {"state": "s", "questions": {f"q{i}": {"type": "noul", "instructions": "q?"} for i in range(count)}}


def test_a_spec_checkpoint_takes_400_questions_where_the_official_route_takes_64(tok, monkeypatch):
    served = Served(tok, monkeypatch)
    served.official_run(_questions(64))
    with pytest.raises(StructuredDecisionError, match="at most 64"):
        served.official_run(_questions(65))
    for count in (65, 400):
        assert served.systemone(_questions(count)).status_code == 200, count
        assert len(served.reads) == count
    resp = served.systemone(_questions(401))
    # The request model refuses it, as on a checkpoint without specs.
    assert resp.status_code == 422 and "1-400" in resp.text
    assert not served.reads


def test_a_spec_checkpoint_takes_400_questions_on_the_decisions_route(tok, monkeypatch):
    served = Served(tok, monkeypatch)

    def body(count):
        return {
            "model": "granite-switch",
            "input": "s",
            "questions": [{"type": "predicate", "name": f"q{i}", "instructions": "q?"} for i in range(count)],
        }

    assert served.client.post("/v1/decisions", json=body(400)).status_code == 200
    assert served.client.post("/v1/decisions", json=body(401)).status_code == 400


SPEC_REJECTIONS = {
    # name: (request extras, spec kwargs, the detail's loc after "body")
    "unknown-adapter": ({"chat_template_kwargs": {"adapter_name": "guardian-core"}}, {}, ["chat_template_kwargs"]),
    "unsupported-kwarg": ({"chat_template_kwargs": {"documents": [{"text": "x"}]}}, {}, ["chat_template_kwargs"]),
    "thinking-on": ({"chat_template_kwargs": {"enable_thinking": True}}, {}, ["chat_template_kwargs"]),
    "instructions-rejected": (
        {"instructions": "Answer strictly."},
        {"request_instructions": "reject"},
        ["instructions"],
    ),
}


@pytest.mark.parametrize("name", list(SPEC_REJECTIONS))
def test_spec_rejections_get_jevs_422_on_systemone(tok, monkeypatch, name):
    extras, spec_kwargs, loc = SPEC_REJECTIONS[name]
    served = Served(tok, monkeypatch, spec_kwargs=spec_kwargs)
    request = _request("noul", "s", "q?", None, **extras)
    with pytest.raises(StructuredDecisionError):
        served.official_run(request)
    resp = served.systemone(request)
    assert resp.status_code == 422, resp.text
    (detail,) = resp.json()["detail"]
    assert detail["loc"] == ["body", *loc] and detail["type"] == "value_error" and detail["msg"]
    assert not served.reads


def test_a_refused_option_list_names_its_question_in_the_422(tok, monkeypatch):
    served = Served(tok, monkeypatch)
    resp = served.systemone(_request("choice", "s", "q?", {f"o{i}": "d" for i in range(27)}))
    assert resp.status_code == 422
    assert resp.json()["detail"][0]["loc"] == ["body", "questions", "q"]


def test_a_narrow_label_pool_caps_every_question_type(tok, monkeypatch):
    served = Served(tok, monkeypatch, spec_kwargs={"labels": ["P", "Q", "R"]})
    assert served.renderer.max_options == 3
    for qtype, criteria in (
        ("choice", {"a": "A", "b": "B", "c": "C"}),
        ("choice", {"a": "A", "b": "B", "c": "C", "d": "D"}),
        ("score", ["a", "b", "c", "d"]),
        ("noul", None),
    ):
        served.compare(_request(qtype, "s", "q?", criteria), noul=qtype == "noul")


@pytest.mark.parametrize("count", [27, 77, 151, 255])
def test_an_explicit_label_list_serves_every_option_it_allows(tok, monkeypatch, count):
    """vLLM 0.30 caps nothing here; the official route's 26 is vLLM 0.32's own label set. More than 128
    labels are read in chunks, as on the legacy path."""
    served = Served(tok, monkeypatch, spec_kwargs={"labels": WIDE_LABELS})
    criteria = {f"o{i}": f"option {i}" for i in range(count)}
    resp = served.systemone(_request("choice", "s", "q?", criteria))
    assert resp.status_code == 200, resp.text
    chunks = [r["label_ids"] for r in served.reads]
    assert len(chunks) == -(-count // 128) and all(len(c) <= 128 for c in chunks)
    expected = [tok(label, add_special_tokens=False)["input_ids"] for label in WIDE_LABELS[:count]]
    assert all(len(ids) == 1 for ids in expected)
    assert sorted(i for c in chunks for i in c) == sorted(ids[0] for ids in expected)
    # The prompt lists option i under label i, and the answer maps the label ids back to the options.
    lines = served.reads[0]["messages"][-1]["content"].split("Options:\n")[1].split("\n\nReply")[0].split("\n")
    assert lines == [f"{label}: option {i}" for i, label in enumerate(WIDE_LABELS[:count])]
    answer = resp.json()["answers"]["q"]
    assert answer["choice"] == "o0"
    probabilities = [answer["probabilities"][f"o{i}"] for i in range(count)]
    assert probabilities == sorted(probabilities, reverse=True)


def test_probabilities_across_a_chunk_boundary_are_the_exact_softmax(tok, monkeypatch):
    """151 labels are read as 128 + 23. Label i has logprob -0.05 * i in whichever chunk it lands, so the
    answer must be the plain softmax over all 151, with no offset between chunks."""
    import math

    served = Served(tok, monkeypatch, spec_kwargs={"labels": WIDE_LABELS})
    count = 151
    rank = {tok(label, add_special_tokens=False)["input_ids"][0]: i for i, label in enumerate(WIDE_LABELS[:count])}
    chunks: list[list[int]] = []

    async def fake_fetch(
        chat, served_model, adapter_name, msgs, label_ids_chunk, cache_salt=None, template_kwargs=None
    ):
        chunks.append(list(label_ids_chunk))
        top = [SimpleNamespace(token=f"token_id:{t}", logprob=-0.05 * rank[t]) for t in label_ids_chunk]
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    logprobs=SimpleNamespace(content=[SimpleNamespace(token=top[0].token, top_logprobs=top)])
                )
            ],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=1, prompt_tokens_details=None),
        )

    monkeypatch.setattr(sp, "_fetch_label_logprobs", fake_fetch)
    resp = served.client.post(
        "/v1/systemone",
        json={"model": "granite-switch", **_request("choice", "s", "q?", {f"o{i}": "d" for i in range(count)})},
    )
    assert resp.status_code == 200, resp.text
    assert sorted(len(c) for c in chunks) == [23, 128]
    weights = [math.exp(-0.05 * i) for i in range(count)]
    total = sum(weights)
    probabilities = resp.json()["answers"]["q"]["probabilities"]
    for i in (0, 1, 127, 128, 129, 150):  # both sides of the boundary
        assert probabilities[f"o{i}"] == pytest.approx(weights[i] / total, rel=1e-12)
    assert sum(probabilities.values()) == pytest.approx(1.0)


def test_an_explicit_label_list_over_255_options_is_refused_by_the_wire_model(tok, monkeypatch):
    served = Served(tok, monkeypatch, spec_kwargs={"labels": WIDE_LABELS})
    criteria = {f"o{i}": "d" for i in range(256)}
    assert served.systemone(_request("choice", "s", "q?", criteria)).status_code == 422


def test_the_letters_pool_still_refuses_27_options(tok, monkeypatch):
    served = Served(tok, monkeypatch)
    resp = served.systemone(_request("choice", "s", "q?", {f"o{i}": "d" for i in range(27)}))
    assert resp.status_code == 422 and "at most 26 options" in resp.text
    assert not served.reads


def test_a_wide_list_is_limited_to_the_spec_it_has(tok, monkeypatch):
    served = Served(tok, monkeypatch, spec_kwargs={"labels": WIDE_LABELS[:40]})
    assert served.systemone(_request("choice", "s", "q?", {f"o{i}": "d" for i in range(40)})).status_code == 200
    resp = served.systemone(_request("choice", "s", "q?", {f"o{i}": "d" for i in range(41)}))
    assert resp.status_code == 422 and "at most 40 options" in resp.text


@pytest.mark.parametrize("case", [c for c in CASES if c[0] != "choice-wide"], ids=lambda c: c[0])
def test_a_wide_spec_matches_the_official_strategy_up_to_26_options(tok, monkeypatch, case):
    _, qtype, state, instructions, criteria = case
    served = Served(tok, monkeypatch, spec_kwargs={"labels": WIDE_LABELS})
    served.compare(_request(qtype, state, instructions, criteria), noul=qtype == "noul")


def test_the_decisions_route_builds_the_same_prompt_as_systemone(tok, monkeypatch):
    served = Served(tok, monkeypatch)
    assert (
        served.systemone(
            {
                "state": "a ticket",
                "questions": {
                    "q": {
                        "type": "choice",
                        "instructions": "Which team?",
                        "criteria": {"payments": "Payouts", "account": "Logins"},
                    },
                    "p": {"type": "noul", "instructions": "Urgent?"},
                    "s": {"type": "score", "instructions": "How bad?", "criteria": ["low", "high"]},
                },
            }
        ).status_code
        == 200
    )
    systemone = sorted((tuple(r["prompt_ids"]), tuple(r["label_ids"])) for r in served.reads)
    served.reads.clear()
    resp = served.client.post(
        "/v1/decisions",
        json={
            "model": "granite-switch",
            "input": "a ticket",
            "questions": [
                {
                    "type": "choice",
                    "name": "q",
                    "instructions": "Which team?",
                    "choices": [
                        {"value": "payments", "description": "Payouts"},
                        {"value": "account", "description": "Logins"},
                    ],
                },
                {"type": "predicate", "name": "p", "instructions": "Urgent?"},
                {
                    "type": "score",
                    "name": "s",
                    "instructions": "How bad?",
                    "levels": [{"label": "low"}, {"label": "high"}],
                },
            ],
        },
    )
    assert resp.status_code == 200, resp.text
    assert sorted((tuple(r["prompt_ids"]), tuple(r["label_ids"])) for r in served.reads) == systemone
    assert all(r["kwargs"]["enable_thinking"] is False for r in served.reads)


def test_the_decisions_route_refuses_what_the_spec_cannot_render(tok, monkeypatch):
    served = Served(tok, monkeypatch)
    resp = served.client.post(
        "/v1/decisions",
        json={
            "model": "granite-switch",
            "input": "s",
            "questions": [
                {
                    "type": "choice",
                    "name": "q",
                    "instructions": "?",
                    "choices": [{"value": f"o{i}", "description": "d"} for i in range(27)],
                }
            ],
        },
    )
    assert resp.status_code == 400 and "at most 26 options" in resp.text
    assert not served.reads


# --------------------------------------------------------------------------------------------
# Startup and per-request checks
# --------------------------------------------------------------------------------------------


def test_the_probe_uses_the_served_chat_template_and_default_kwargs(tok):
    config = hf_config(specs())
    conditional = chat_template(activation_condition="activate is defined and activate")
    # The tokenizer's own template activates; the served one does not, unless the default kwargs say so.
    with pytest.raises(RuntimeError, match="<|decision|>"):
        SpecRenderer(tok, "decision", config.decision_specs, chat_template=conditional)
    renderer = SpecRenderer(
        tok, "decision", config.decision_specs, chat_template=conditional, template_kwargs={"activate": True}
    )
    messages, _ = _parse_render(renderer, "noul", "s", "q?", None)
    assert (
        _ids(tok, messages, kwargs={"activate": True}, template=conditional).count(
            tok.convert_tokens_to_ids(CONTROL_TOKEN)
        )
        == 1
    )


def test_served_template_and_default_kwargs_reach_the_reads(tok, monkeypatch):
    conditional = chat_template(activation_condition="activate is defined and activate")
    served = Served(tok, monkeypatch, chat_template=conditional, default_kwargs={"activate": True})
    served.compare(_request("choice", "s", "q?", {"a": "A", "b": "B"}))


class _Tampered:
    """The synthetic tokenizer whose rendering a test can alter after startup."""

    def __init__(self, tok):
        self._tok = tok
        self.alter = None

    def apply_chat_template(self, messages, **kwargs):
        text = self._tok.apply_chat_template(messages, **kwargs)
        return self.alter(text) if self.alter else text

    def __getattr__(self, name):
        return getattr(self._tok, name)

    def __call__(self, *args, **kwargs):
        return self._tok(*args, **kwargs)


@pytest.mark.parametrize(
    ("alter", "message"),
    [
        (lambda text: text.replace(CONTROL_TOKEN, "<|start_of_role|>"), "rendered with 0 <|decision|> control tokens"),
        (lambda text: text + CONTROL_TOKEN, "rendered with 2 <|decision|> control tokens"),
        (lambda text: text + " extra", "end the prompt differently"),
    ],
    ids=["no-control", "two-controls", "different-tail"],
)
def test_each_read_checks_the_control_token_and_the_prompt_tail(tok, alter, message):
    tampered = _Tampered(tok)
    renderer = SpecRenderer(tampered, "decision", specs())
    parsed = renderer.parse_question("q", "noul", "q?", None)
    renderer.render("decision", parsed, "s")  # fine before the change
    tampered.alter = alter
    with pytest.raises(ValueError, match=message):
        renderer.render("decision", parsed, "s")


def test_no_decision_specs_means_the_legacy_path():
    assert load_decision_specs(hf_config(None)) == (None, {})
    assert load_decision_specs(SimpleNamespace()) == (None, {})


def test_specs_are_validated_and_normalized_like_the_official_strategy():
    default, loaded = load_decision_specs(hf_config(specs()))
    assert default == "decision"
    assert loaded["decision"]["question_types"]["noul"]["order"] == ["no", "yes"]


def test_a_broken_spec_stops_startup():
    broken = specs()
    broken["decision"]["messages"] = []
    with pytest.raises(RuntimeError, match="messages must be a non-empty list"):
        load_decision_specs(hf_config(broken))


def test_labels_and_options_come_from_the_spec(tok):
    custom = specs(labels=["P", "Q", "R"])
    custom["decision"]["option_line"] = "({label}) {text}"
    renderer = SpecRenderer(tok, "decision", custom)
    messages, label_ids = _parse_render(renderer, "choice", "s", "q?", {"x": "ex", "y": None})
    assert "(P) ex\n(Q) y" in messages[-1]["content"]
    assert label_ids == [tok(c, add_special_tokens=False)["input_ids"][0] for c in "PQ"]


def test_noul_labels_follow_the_specs_order_and_fallback_text(tok):
    a, b = (tok(c, add_special_tokens=False)["input_ids"][0] for c in "AB")
    messages, ids = _parse_render(_renderer(tok), "noul", "s", "q?", None)
    assert ids == [a, b]  # (false, true): `no` is label A under order [no, yes]
    assert "A: No / false\nB: Yes / true" in messages[-1]["content"]
    messages, ids = _parse_render(_renderer(tok, noul_order=("yes", "no")), "noul", "s", "q?", None)
    assert ids == [b, a]
    assert "A: Yes / true\nB: No / false" in messages[-1]["content"]
    messages, ids = _parse_render(_renderer(tok, noul_order=None), "noul", "s", "q?", None)
    assert ids == [b, a]  # vLLM's order: yes first
    messages, _ = _parse_render(_renderer(tok), "noul", "s", "q?", {"true": "page now", "false": "later"})
    assert "A: later\nB: page now" in messages[-1]["content"]


def test_spec_system_prompt(tok):
    messages, _ = _parse_render(_renderer(tok, system_prompt="Be terse."), "noul", "s", "q?", None)
    assert messages[0] == {"role": "system", "content": "Be terse."}


# --------------------------------------------------------------------------------------------
# init_state
# --------------------------------------------------------------------------------------------


def _init_state(tok, config, monkeypatch, *, chat_attrs=None, args_attrs=None, **env):
    chat = SimpleNamespace(
        renderer=SimpleNamespace(tokenizer=tok),
        model_config=SimpleNamespace(max_model_len=8192, hf_config=config),
        **(chat_attrs or {}),
    )
    state = SimpleNamespace(openai_serving_chat=chat)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    args = SimpleNamespace(served_model_name=["m"], model="m", speculative_config=None, **(args_attrs or {}))
    asyncio.run(sp.DecisionPlugin().init_state(None, state, args))
    return state


def test_init_state_with_specs_needs_no_marker_and_builds_a_spec_renderer(tok, monkeypatch):
    state = _init_state(tok, hf_config(specs()), monkeypatch)
    assert isinstance(state.decision_renderer, SpecRenderer)
    assert state.decision_adapter_name == "decision"


def test_init_state_ignores_the_images_default_marker(tok, monkeypatch):
    state = _init_state(tok, hf_config(specs()), monkeypatch, DECISION_INVOCATION_MARKER="### DECISION")
    assert isinstance(state.decision_renderer, SpecRenderer)


def test_init_state_serves_the_checkpoints_own_decision_adapter(tok, monkeypatch):
    config = hf_config(
        specs(adapters=("decision", "other")), decision_adapter="other", adapter_names=("decision", "other")
    )
    assert _init_state(tok, config, monkeypatch).decision_adapter_name == "other"
    # An explicit DECISION_ADAPTER_NAME still chooses, and must have a spec.
    assert _init_state(tok, config, monkeypatch, DECISION_ADAPTER_NAME="decision").decision_adapter_name == "decision"


def test_the_image_does_not_default_the_adapter_name():
    root = pathlib.Path(__file__).parent.parent
    for name in ("Dockerfile", "serve.sh"):
        for line in (root / name).read_text().splitlines():
            if "DECISION_ADAPTER_NAME" in line:
                assert line.lstrip().startswith("#"), f"{name} sets DECISION_ADAPTER_NAME: {line}"


def test_init_state_passes_the_served_chat_template_to_the_probe(tok, monkeypatch):
    conditional = chat_template(activation_condition="activate is defined and activate")
    attrs = {"chat_template": conditional, "default_chat_template_kwargs": {"activate": True}}
    assert isinstance(
        _init_state(tok, hf_config(specs()), monkeypatch, chat_attrs=attrs).decision_renderer, SpecRenderer
    )
    with pytest.raises(RuntimeError, match="<|decision|>"):
        _init_state(tok, hf_config(specs()), monkeypatch, chat_attrs={"chat_template": conditional})


def test_init_state_stops_if_chat_template_is_set_but_unreadable(tok, monkeypatch):
    with pytest.raises(RuntimeError, match="--chat-template"):
        _init_state(tok, hf_config(specs()), monkeypatch, args_attrs={"chat_template": "/x/t.jinja"})


def test_init_state_refuses_a_custom_renderer_next_to_specs(tok, monkeypatch):
    with pytest.raises(RuntimeError, match="DECISION_RENDERER"):
        _init_state(tok, hf_config(specs()), monkeypatch, DECISION_RENDERER="x:y")


def test_init_state_refuses_the_experimental_system_prompt_next_to_specs(tok, monkeypatch):
    with pytest.raises(RuntimeError, match="DECISION_EXPERIMENTAL_SYSTEM_PROMPT"):
        _init_state(tok, hf_config(specs()), monkeypatch, DECISION_EXPERIMENTAL_SYSTEM_PROMPT="1")


def test_init_state_refuses_an_adapter_name_that_has_no_spec(tok, monkeypatch):
    config = hf_config(specs(), adapter_names=("decision", "other"))
    with pytest.raises(RuntimeError, match="DECISION_ADAPTER_NAME='other'"):
        _init_state(tok, config, monkeypatch, DECISION_ADAPTER_NAME="other")


def test_init_state_stops_when_the_template_does_not_activate_the_adapter(tok, monkeypatch):
    tampered = _Tampered(tok)
    tampered.alter = lambda text: text.replace(CONTROL_TOKEN, "<|start_of_role|>")
    with pytest.raises(RuntimeError, match="<|decision|>"):
        _init_state(tampered, hf_config(specs()), monkeypatch)


# --------------------------------------------------------------------------------------------
# Legacy path: a checkpoint without decision_specs renders as origin/main did
# --------------------------------------------------------------------------------------------


def _golden_cases():
    return json.loads(GOLDEN.read_text(encoding="utf-8"))["cases"]


@pytest.mark.parametrize("golden", _golden_cases(), ids=lambda g: f"{g['name']}-sys{g['system_prompt']}")
def test_legacy_prompts_are_byte_identical_to_origin_main(tok, monkeypatch, golden):
    """tests/golden/legacy_prompts.json was generated by running origin/main's renderer.py
    (48a1173a9eec8c063b2080f7faf35b084c8d191a) over decision_cases.LEGACY_CASES."""
    monkeypatch.setenv("DECISION_INVOCATION_MARKER", golden["marker"])
    monkeypatch.setenv("DECISION_EXPERIMENTAL_SYSTEM_PROMPT", golden["system_prompt"])
    messages, label_ids = legacy_renderer.render(tok, golden["state"], golden["instructions"], golden["descriptions"])
    assert messages == golden["messages"]
    assert label_ids == golden["label_ids"]
    assert _ids(tok, messages, thinking=None) == golden["prompt_ids"]


def test_the_golden_file_covers_every_legacy_case():
    assert {g["name"] for g in _golden_cases()} == {c[0] for c in LEGACY_CASES}


def test_init_state_without_specs_keeps_the_legacy_renderer_and_its_marker_requirement(tok, monkeypatch):
    with pytest.raises(RuntimeError, match="DECISION_INVOCATION_MARKER is not set"):
        _init_state(tok, hf_config(None), monkeypatch)
    state = _init_state(tok, hf_config(None), monkeypatch, DECISION_INVOCATION_MARKER="### DECISION")
    assert state.decision_renderer is legacy_renderer.render
    assert state.decision_adapter_name == "decision"


def test_the_legacy_route_still_refuses_request_instructions_and_adapter_name(monkeypatch):
    app = FastAPI()
    app.include_router(sp.router)
    app.state.decision_chat = object()
    app.state.decision_tokenizer = lambda text, add_special_tokens=False: {"input_ids": [0]}
    app.state.decision_max_model_len = 8192
    app.state.decision_served_model = "m"
    app.state.decision_renderer = lambda *a: ([], [])
    app.state.decision_limiter = sp._Limiter(0)
    client = TestClient(app)
    base = {"model": "m", "state": "s", "questions": {"q": {"type": "noul", "instructions": "?"}}}
    assert client.post("/v1/systemone", json={**base, "instructions": "x"}).status_code == 422
    assert (
        client.post("/v1/systemone", json={**base, "chat_template_kwargs": {"adapter_name": "x"}}).status_code == 422
    )


def test_vllm_question_copy_matches_vllm():
    """`vllm_question` transcribes vLLM 0.32.0's build_question; compare it with the real one when vLLM has it."""
    real = pytest.importorskip("vllm.entrypoints.generate.structured_decisions.question_types")
    for qtype, criteria in [
        *(v for v in LIMIT_CASES.values()),
        ("noul", None),
        ("choice", {"a": {"k": 1}, "b": None}),
    ]:
        try:
            expected = real.build_question("q", qtype, {"i": 1}, criteria, 26)
        except real.StructuredDecisionError as e:
            with pytest.raises(StructuredDecisionError) as raised:
                vllm_question("q", qtype, {"i": 1}, criteria, 26)
            assert str(raised.value) == str(e)
            continue
        mine = vllm_question("q", qtype, {"i": 1}, criteria, 26)
        assert mine.instructions == expected.instructions
        assert [(o.name, o.description) for o in mine.options] == [(o.name, o.description) for o in expected.options]
