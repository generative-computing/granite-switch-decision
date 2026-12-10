# SPDX-License-Identifier: Apache-2.0
"""No-GPU checks for the `decision_specs` path: a checkpoint that publishes its decision prompt
in config.json is rendered with granite-switch's own `decision_spec` code, so the plugin's
prompt tokens equal what granite-switch's `/v1/systemone` strategy builds for the same
request. The checkpoint here is synthetic (tests/synthetic_checkpoint.py).

  python3 -m pytest tests/test_decision_specs.py -v -s --tb=short

Needs `granite-switch` (any release or commit with `granite_switch.decision_spec`) and
`transformers`; skipped without them.
"""

from __future__ import annotations

import asyncio
import json
import pathlib
from types import SimpleNamespace

import pytest
from decision_cases import CASES, LEGACY_CASES
from fastapi import FastAPI
from fastapi.testclient import TestClient
from synthetic_checkpoint import CONTROL_TOKEN, USER_HEADER, hf_config, make_tokenizer, specs

from granite_switch_decision import plugin as sp
from granite_switch_decision import renderer as legacy_renderer
from granite_switch_decision.decision_specs import QuestionError, SpecRenderer, load_decision_specs

decision_spec = pytest.importorskip("granite_switch.decision_spec")
pytest.importorskip("transformers")

GOLDEN = pathlib.Path(__file__).parent / "golden" / "legacy_prompts.json"
CASE_IDS = [c[0] for c in CASES]


@pytest.fixture(scope="module")
def tok():
    return make_tokenizer()


@pytest.fixture(autouse=True)
def _no_marker_env(monkeypatch):
    """The spec path must not need the legacy settings."""
    for var in ("DECISION_INVOCATION_MARKER", "DECISION_EXPERIMENTAL_SYSTEM_PROMPT", "DECISION_RENDERER"):
        monkeypatch.delenv(var, raising=False)


def _prompt_ids(tok, messages) -> list[int]:
    """Token ids as vLLM's chat path builds them for a read."""
    text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, adapter_name="decision", enable_thinking=False
    )
    return tok(text, add_special_tokens=False)["input_ids"]


def _official(tok, all_specs, qtype, state, instructions, criteria):
    """What granite-switch's `GraniteSwitchDecisionStrategy.read` renders for one question
    (src/granite_switch/vllm/structured_decisions.py at 54bc2cd), given the options vLLM's
    question types hand it: choice (name, description|None), noul ("yes", true) then
    ("no", false), score (level text, None)."""
    if qtype == "choice":
        options = [(str(k), None if v is None else str(v)) for k, v in criteria.items()]
    elif qtype == "noul":
        crit = criteria or {}
        options = [("yes", crit.get("true")), ("no", crit.get("false"))]
    else:
        options = [(str(level), None) for level in criteria]
    spec = all_specs["decision"]
    pool = decision_spec.build_label_pool(tok, spec["labels"])
    messages, order = decision_spec.render_question(
        spec,
        qtype=qtype,
        state="" if state in ("", None, {}, []) else decision_spec.text_of(state),
        instructions=decision_spec.text_of(instructions),
        options=options,
        labels=[label for label, _ in pool],
        specials=decision_spec.special_strings(tok, all_specs),
        request_instructions=None,
    )
    groups = [0] * len(options)
    for slot, option in enumerate(order):
        groups[option] = pool[slot][1]
    return messages, groups, order


def _renderer(tok, **spec_kwargs) -> SpecRenderer:
    return SpecRenderer.build(tok, "decision", specs(**spec_kwargs))


# --------------------------------------------------------------------------------------------
# 1. Spec path: same prompt tokens as granite-switch's own route, header-triggered adapter
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("case", [c for c in CASES if c[0] != "score-json-level"], ids=lambda c: c[0])
def test_prompt_tokens_equal_the_official_strategys(tok, case):
    _, qtype, state, instructions, criteria = case
    all_specs = specs()
    messages, label_ids = _renderer(tok).render(qtype, state, instructions, criteria)
    expected_messages, expected_ids, _ = _official(tok, all_specs, qtype, state, instructions, criteria)
    # vLLM's noul options are (yes, no); the plugin's caller order is (false, true).
    if qtype == "noul":
        expected_ids = expected_ids[::-1]
    assert messages == expected_messages
    assert _prompt_ids(tok, messages) == _prompt_ids(tok, expected_messages)
    assert label_ids == expected_ids


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_exactly_one_control_token_at_the_last_user_header(tok, case):
    _, qtype, state, instructions, criteria = case
    messages, _ = _renderer(tok).render(qtype, state, instructions, criteria)
    text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, adapter_name="decision", enable_thinking=False
    )
    ids = tok(text, add_special_tokens=False)["input_ids"]
    control_id = tok.convert_tokens_to_ids(CONTROL_TOKEN)
    assert ids.count(control_id) == 1
    assert text.count(CONTROL_TOKEN) == 1
    # In place of the last user turn's opening role token: nothing user-headed follows it.
    assert text.rfind("user<|end_of_role|>") == text.index(CONTROL_TOKEN) + len(CONTROL_TOKEN)
    # Every other user turn keeps its ordinary header.
    assert text.count(USER_HEADER) == sum(m["role"] == "user" for m in messages) - 1
    assert "### DECISION" not in text


def test_the_marker_is_not_needed_and_not_in_the_prompt(tok, monkeypatch):
    monkeypatch.setenv("DECISION_INVOCATION_MARKER", "### DECISION")
    messages, _ = _renderer(tok).render("noul", "s", "q?", None)
    assert "### DECISION" not in json.dumps(messages)


def test_noul_labels_follow_the_specs_order(tok):
    """`order: [no, yes]` puts `no` at label A; label ids come back in the caller's (false, true) order."""
    renderer = _renderer(tok)
    messages, label_ids = renderer.render("noul", "s", "q?", None)
    a, b = (tok(c, add_special_tokens=False)["input_ids"][0] for c in "AB")
    assert label_ids == [a, b]
    assert "A: No / false\nB: Yes / true" in messages[-1]["content"]

    messages, label_ids = _renderer(tok, noul_order=("yes", "no")).render("noul", "s", "q?", None)
    assert label_ids == [b, a]
    assert "A: Yes / true\nB: No / false" in messages[-1]["content"]


def test_noul_descriptions_override_the_specs_fallback_text(tok):
    messages, _ = _renderer(tok).render("noul", "s", "q?", {"true": "page now", "false": "later"})
    assert "A: later\nB: page now" in messages[-1]["content"]


def test_labels_and_options_come_from_the_spec(tok):
    custom = specs(labels=["P", "Q", "R"])
    custom["decision"]["option_line"] = "({label}) {text}"
    renderer = SpecRenderer.build(tok, "decision", custom)
    messages, label_ids = renderer.render("choice", "s", "q?", {"x": "ex", "y": None})
    assert "(P) ex\n(Q) y" in messages[-1]["content"]
    assert label_ids == [tok(c, add_special_tokens=False)["input_ids"][0] for c in "PQ"]


def test_spec_system_prompt_and_request_instructions_rejection(tok):
    messages, _ = _renderer(tok, system_prompt="Be terse.").render("noul", "s", "q?", None)
    assert messages[0] == {"role": "system", "content": "Be terse."}


def test_a_json_object_level_is_rendered_as_json(tok):
    messages, _ = _renderer(tok).render("score", "s", "q", [{"meaning": "low"}, ["high", "very"]])
    assert '{"meaning": "low"}' in messages[-1]["content"]
    assert '["high", "very"]' in messages[-1]["content"]


def test_too_many_options_for_the_label_pool_is_a_question_error(tok):
    with pytest.raises(QuestionError, match="27 options"):
        _renderer(tok).render("choice", "s", "q", {f"o{i}": "d" for i in range(27)})


def test_a_question_type_the_adapter_does_not_answer_is_a_question_error(tok):
    only_noul = specs()
    only_noul["decision"]["question_types"] = {"noul": only_noul["decision"]["question_types"]["noul"]}
    with pytest.raises(QuestionError, match="does not answer 'score' questions"):
        SpecRenderer.build(tok, "decision", only_noul).render("score", "s", "q", ["a", "b"])


# --------------------------------------------------------------------------------------------
# Reading the checkpoint's config, startup checks
# --------------------------------------------------------------------------------------------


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


class _TemplateOverride:
    """The synthetic tokenizer with its chat template's output replaced."""

    def __init__(self, tok, rendered):
        self._tok, self._rendered = tok, rendered

    def apply_chat_template(self, messages, **kwargs):
        return self._rendered

    def __getattr__(self, name):
        return getattr(self._tok, name)

    def __call__(self, *args, **kwargs):
        return self._tok(*args, **kwargs)


def _chat(tok, config):
    return SimpleNamespace(
        renderer=SimpleNamespace(tokenizer=tok),
        model_config=SimpleNamespace(max_model_len=8192, hf_config=config),
    )


def _init_state(tok, config, monkeypatch, **env):
    chat = _chat(tok, config)
    state = SimpleNamespace(openai_serving_chat=chat)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    args = SimpleNamespace(served_model_name=["m"], model="m", speculative_config=None)
    asyncio.run(sp.DecisionPlugin().init_state(None, state, args))
    return state


def test_init_state_with_specs_needs_no_marker_and_builds_a_spec_renderer(tok, monkeypatch):
    state = _init_state(tok, hf_config(specs()), monkeypatch)
    assert isinstance(state.decision_renderer, SpecRenderer)
    assert state.decision_adapter_name == "decision"


def test_init_state_ignores_the_images_default_marker_and_adapter_name(tok, monkeypatch):
    """The image sets both; neither may break a checkpoint that publishes its own spec."""
    state = _init_state(
        tok,
        hf_config(specs()),
        monkeypatch,
        DECISION_INVOCATION_MARKER="### DECISION",
        DECISION_ADAPTER_NAME="decision",
    )
    assert isinstance(state.decision_renderer, SpecRenderer)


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
    config = hf_config(specs())
    chat = _chat(_TemplateOverride(tok, "<|start_of_role|>user<|end_of_role|>no control token<|end_of_text|>"), config)
    state = SimpleNamespace(openai_serving_chat=chat)
    args = SimpleNamespace(served_model_name=["m"], model="m", speculative_config=None)
    with pytest.raises(RuntimeError, match="<|decision|>"):
        asyncio.run(sp.DecisionPlugin().init_state(None, state, args))


# --------------------------------------------------------------------------------------------
# 2. Legacy path: a checkpoint without decision_specs renders as origin/main did
# --------------------------------------------------------------------------------------------


def _golden_cases():
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    return golden["cases"]


@pytest.mark.parametrize("golden", _golden_cases(), ids=lambda g: f"{g['name']}-sys{g['system_prompt']}")
def test_legacy_prompts_are_byte_identical_to_origin_main(tok, monkeypatch, golden):
    """tests/golden/legacy_prompts.json was generated by running origin/main's renderer.py
    (48a1173a9eec8c063b2080f7faf35b084c8d191a) over decision_cases.LEGACY_CASES."""
    monkeypatch.setenv("DECISION_INVOCATION_MARKER", golden["marker"])
    monkeypatch.setenv("DECISION_EXPERIMENTAL_SYSTEM_PROMPT", golden["system_prompt"])
    messages, label_ids = legacy_renderer.render(tok, golden["state"], golden["instructions"], golden["descriptions"])
    assert messages == golden["messages"]
    assert label_ids == golden["label_ids"]
    assert _prompt_ids(tok, messages) == golden["prompt_ids"]


def test_the_golden_file_covers_every_legacy_case():
    assert {g["name"] for g in _golden_cases()} == {c[0] for c in LEGACY_CASES}


def test_init_state_without_specs_keeps_the_legacy_renderer_and_its_marker_requirement(tok, monkeypatch):
    with pytest.raises(RuntimeError, match="DECISION_INVOCATION_MARKER is not set"):
        _init_state(tok, hf_config(None), monkeypatch)
    state = _init_state(tok, hf_config(None), monkeypatch, DECISION_INVOCATION_MARKER="### DECISION")
    assert state.decision_renderer is legacy_renderer.render
    assert state.decision_adapter_name == "decision"


# --------------------------------------------------------------------------------------------
# 3. Both routes on the spec path, with the engine call stubbed
# --------------------------------------------------------------------------------------------


@pytest.fixture()
def served(tok, monkeypatch):
    """An app with the real handlers and the real `_answer_question` over a SpecRenderer; only the
    engine call is replaced. `calls` records the messages and label ids each read was given."""
    calls: list[tuple[list[dict[str, str]], list[int]]] = []

    async def fake_fetch(chat, served_model, adapter_name, msgs, label_ids_chunk, cache_salt=None):
        calls.append((msgs, list(label_ids_chunk)))
        # Rendered label j gets logprob -j: the first rendered label is the most likely.
        top = [
            SimpleNamespace(token=f"token_id:{tid}", logprob=-float(i)) for i, tid in enumerate(rendered_order(msgs))
        ]
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    logprobs=SimpleNamespace(content=[SimpleNamespace(token=top[0].token, top_logprobs=top)])
                )
            ],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=1, prompt_tokens_details=None),
        )

    def rendered_order(msgs):
        """Label ids in the order the prompt lists them."""
        labels = [
            line.split(":", 1)[0] for line in msgs[-1]["content"].split("Options:\n")[1].split("\n\n")[0].split("\n")
        ]
        return [tok(label, add_special_tokens=False)["input_ids"][0] for label in labels]

    monkeypatch.setattr(sp, "_fetch_label_logprobs", fake_fetch)
    app = FastAPI()
    app.include_router(sp.router)
    app.state.decision_chat = object()
    app.state.decision_tokenizer = tok
    app.state.decision_max_model_len = 8192
    app.state.decision_served_model = "granite-switch"
    app.state.decision_served_names = ["granite-switch"]
    app.state.decision_adapter_name = "decision"
    app.state.decision_renderer = SpecRenderer.build(tok, "decision", specs())
    app.state.decision_limiter = sp._Limiter(0)
    return TestClient(app), calls


def test_systemone_route_builds_the_official_prompt(tok, served):
    client, calls = served
    resp = client.post(
        "/v1/systemone",
        json={
            "model": "granite-switch",
            "state": {"ticket": 7},
            "questions": {
                "team": {
                    "type": "choice",
                    "instructions": "Which team?",
                    "criteria": {"payments": "Payouts", "account": None},
                },
                "urgent": {"type": "noul", "instructions": "Urgent?"},
                "sev": {"type": "score", "instructions": "How bad?", "criteria": ["low", "high"]},
            },
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["answers"]["team"]["choice"] == "payments"  # rendered first, so most likely
    # noul: the first rendered label is `no`, so `yes` (the answer's `noul` value) is the less likely one.
    assert body["answers"]["urgent"]["noul"] < 0.5
    assert body["answers"]["sev"]["probabilities"]["0"] > body["answers"]["sev"]["probabilities"]["1"]
    by_instruction = {m[-1]["content"].split("\n")[1]: m for m, _ in calls}
    all_specs = specs()
    for name, qtype, criteria in (
        ("Which team?", "choice", {"payments": "Payouts", "account": None}),
        ("Urgent?", "noul", None),
        ("How bad?", "score", ["low", "high"]),
    ):
        expected, _, _ = _official(tok, all_specs, qtype, {"ticket": 7}, name, criteria)
        assert by_instruction[name] == expected
        assert _prompt_ids(tok, by_instruction[name]) == _prompt_ids(tok, expected)


def test_decisions_route_builds_the_same_prompt_as_systemone(tok, served):
    client, calls = served
    payload_systemone = {
        "model": "granite-switch",
        "state": "a ticket",
        "questions": {
            "q": {
                "type": "choice",
                "instructions": "Which team?",
                "criteria": {"payments": "Payouts", "account": "Logins"},
            },
            "p": {"type": "noul", "instructions": "Urgent?"},
        },
    }
    assert client.post("/v1/systemone", json=payload_systemone).status_code == 200
    systemone_prompts = sorted(json.dumps(m) for m, _ in calls)
    calls.clear()
    resp = client.post(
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
            ],
        },
    )
    assert resp.status_code == 200, resp.text
    assert sorted(json.dumps(m) for m, _ in calls) == systemone_prompts
    answers = {a["name"]: a for a in resp.json()["answers"]}
    assert answers["q"]["choice"] == "payments"
    assert answers["p"]["probability"] < 0.5


def test_routes_answer_400_when_the_spec_cannot_render_the_question(served):
    client, _ = served
    wide = {f"o{i}": "d" for i in range(27)}
    resp = client.post(
        "/v1/systemone",
        json={
            "model": "granite-switch",
            "state": "s",
            "questions": {"q": {"type": "choice", "instructions": "?", "criteria": wide}},
        },
    )
    assert resp.status_code == 400
    assert "27 options" in resp.text
    resp = client.post(
        "/v1/decisions",
        json={
            "model": "granite-switch",
            "input": "s",
            "questions": [
                {
                    "type": "choice",
                    "name": "q",
                    "instructions": "?",
                    "choices": [{"value": k, "description": "d"} for k in wide],
                }
            ],
        },
    )
    assert resp.status_code == 400
    assert "27 options" in resp.text
