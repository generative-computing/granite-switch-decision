# SPDX-License-Identifier: Apache-2.0 AND MIT
"""`/v1/decisions` (OpenAI) and `/v1/systemone` (jev) as vLLM endpoint plugin routes.

Both routes validate their own wire format, translate to one internal question shape and
answer through `openai_serving_chat.create_chat_completion`, the same engine call
`/v1/chat/completions` uses. Each question is one exact read of its option labels'
logprobs (`logprob_token_ids`, chunked above vLLM's 128-id cap). The adapter-specific
prompt is built from the checkpoint's own `decision_specs` when it publishes them (see
`decision_specs.py`), else by the renderer named in `DECISION_RENDERER`.

Mostly superseded: Granite Switch now has its own `/v1/systemone` route
(`granite_switch.vllm.structured_decisions`, vLLM 0.32). Use that unless you need `/v1/decisions`,
`choice` questions with more than 26 options, or a vLLM older than 0.32. This plugin is still fixed
and tested for those cases.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import json
import logging
import math
import os
from http import HTTPStatus
from typing import TYPE_CHECKING, Annotated, Any, Literal, NamedTuple

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, StrictBool, ValidationInfo, field_validator, model_validator
from pydantic import ValidationError as PydanticValidationError
from starlette.routing import Match

from granite_switch_decision.decision_specs import QuestionError, SpecRenderer, load_decision_specs

if TYPE_CHECKING:
    from argparse import Namespace

    from starlette.datastructures import State
    from vllm.engine.protocol import EngineClient

_log = logging.getLogger(__name__)

_RENDERER_ENV = "DECISION_RENDERER"
_DEFAULT_RENDERER = "granite_switch_decision.renderer:render"
_ADAPTER_NAME_ENV = "DECISION_ADAPTER_NAME"
_DEFAULT_ADAPTER_NAME = "decision"

# jev: request body <= 32 MiB.
MAX_BODY_BYTES = 32 * 1024 * 1024
# jev: at most 64 nested levels inside each of `state`, `instructions` and `criteria`.
MAX_NESTING_DEPTH = 64
# jev's context limits in tokens, raised by its long-context header; also capped by --max-model-len.
DEFAULT_PER_QUESTION_TOKEN_LIMIT = 32_000
DEFAULT_PER_REQUEST_TOKEN_LIMIT = 64_000
DANGER_ZONE_TOKEN_LIMIT = 262_144
DANGER_ZONE_HEADER = "typesafe-danger-zone-long-context"
# vLLM's MAX_LOGPROB_TOKEN_IDS; a choice with more labels is read in chunks of this size.
MAX_LABEL_OPTIONS = 128
# Questions per request on both routes (OpenAI's limit on /v1/decisions).
MAX_QUESTIONS = 400
_MAX_CONCURRENT_ENV = "DECISION_MAX_CONCURRENT_REQUESTS"
# Engine reads in flight per request, so one wide request cannot flood the engine.
MAX_READS_PER_REQUEST = 16


def _load_renderer():
    """Resolve `DECISION_RENDERER` to a callable at plugin init. It is loaded by name, so
    this module never imports the configured renderer directly."""
    path = os.environ.get(_RENDERER_ENV, _DEFAULT_RENDERER)
    if ":" not in path:
        raise RuntimeError(f"{_RENDERER_ENV}={path!r} is not a valid 'module:function' path")
    module_name, func_name = path.rsplit(":", 1)
    module = importlib.import_module(module_name)
    try:
        return getattr(module, func_name)
    except AttributeError as e:
        raise RuntimeError(f"{_RENDERER_ENV}={path!r}: module {module_name!r} has no attribute {func_name!r}") from e


def _resolve_spec_adapter_name(default_adapter: str | None, decision_specs: dict[str, Any]) -> str:
    """The decision adapter to serve when the checkpoint publishes `decision_specs`:
    `DECISION_ADAPTER_NAME` if set (it must have a spec), else the checkpoint's `decision_adapter`."""
    override = os.environ.get(_ADAPTER_NAME_ENV)
    if override:
        if override in decision_specs:
            return override
        raise RuntimeError(
            f"{_ADAPTER_NAME_ENV}={override!r} has no entry in this checkpoint's "
            f"decision_specs {sorted(decision_specs)!r}"
        )
    if default_adapter is None:
        raise RuntimeError("this checkpoint's decision_specs name no default decision_adapter")
    return default_adapter


def _served_chat_template(chat, args) -> tuple[str | None, dict[str, Any]]:
    """The chat template and default chat-template kwargs the server renders with (`--chat-template`,
    `--default-chat-template-kwargs`), so the startup probes check what a read is served with."""
    template = getattr(chat, "chat_template", None)
    if template is None and getattr(args, "chat_template", None):
        raise RuntimeError(
            "--chat-template is set, but the served chat template cannot be read from vLLM's chat serving "
            "object, so the activation probe cannot use it"
        )
    kwargs = getattr(chat, "default_chat_template_kwargs", None) or getattr(args, "default_chat_template_kwargs", None)
    return template, dict(kwargs or {})


def _refuse_legacy_renderer_settings() -> None:
    """With `decision_specs` the checkpoint owns the prompt. A custom renderer or the experimental
    system prompt would be silently ignored, so refuse them; the marker is ignored on purpose (the
    image sets a default)."""
    if os.environ.get(_RENDERER_ENV):
        raise RuntimeError(
            f"{_RENDERER_ENV} is set, but this checkpoint publishes decision_specs, which build the prompt: "
            f"unset {_RENDERER_ENV}"
        )
    if os.environ.get("DECISION_EXPERIMENTAL_SYSTEM_PROMPT", "0") != "0":
        raise RuntimeError(
            "DECISION_EXPERIMENTAL_SYSTEM_PROMPT is set, but this checkpoint publishes decision_specs, "
            "whose own system_prompt applies: unset it"
        )


def _resolve_adapter_name(chat) -> str:
    """The decision adapter's name, checked against the checkpoint's own adapter list:
    `DECISION_ADAPTER_NAME` if set, else the only adapter, else one named `decision`.
    A wrong name must fail startup: the chat template silently activates no adapter
    for a name it does not know."""
    adapter_names = getattr(chat.model_config.hf_config, "adapter_names", None) or []
    override = os.environ.get(_ADAPTER_NAME_ENV)
    if override:
        if override in adapter_names:
            return override
        raise RuntimeError(
            f"{_ADAPTER_NAME_ENV}={override!r} is not among this checkpoint's adapters {adapter_names!r}"
        )
    if len(adapter_names) == 1:
        return adapter_names[0]
    if _DEFAULT_ADAPTER_NAME in adapter_names:
        return _DEFAULT_ADAPTER_NAME
    raise RuntimeError(
        f"{_ADAPTER_NAME_ENV} is not set, and this checkpoint's adapters {adapter_names!r} "
        f"include no {_DEFAULT_ADAPTER_NAME!r}. Set {_ADAPTER_NAME_ENV} to the decision adapter's name."
    )


# jev's system-one request shapes (https://api.typesafe.ai/openapi.json).


class Question(BaseModel):
    """One jev question, validated against jev's OpenAPI schema (`box` is not supported)."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["noul", "choice", "score"]
    # jev: string | object | array | null, and NOT required, for every question
    # type's instructions.
    instructions: Any = None
    criteria: Any = None

    @model_validator(mode="after")
    def _check_criteria(self) -> Question:
        if self.type == "choice":
            # jev: ChoiceQuestion.criteria minProperties=1, maxProperties=255.
            if not isinstance(self.criteria, dict) or not (1 <= len(self.criteria) <= 255):
                raise ValueError("a `choice` question needs `criteria` as an object with 1..255 options")
            # jev: a choice criteria value is string | object | array | null.
            if not all(v is None or isinstance(v, (str, dict, list)) for v in self.criteria.values()):
                raise ValueError(
                    "a `choice` question's `criteria` values must each be a string, object, array, or null"
                )
        elif self.type == "score":
            # jev: ScoreQuestion.criteria minItems=1, maxItems=10.
            if not isinstance(self.criteria, list) or not (1 <= len(self.criteria) <= 10):
                raise ValueError("a `score` question needs `criteria` as an array of 1..10 level descriptions")
            # jev: a score level description is string | object | array (unlike choice,
            # not documented as nullable, so every level needs an actual description).
            if not all(isinstance(v, (str, dict, list)) for v in self.criteria):
                raise ValueError("a `score` question's `criteria` entries must each be a string, object, or array")
        elif self.criteria is not None and not isinstance(self.criteria, dict):
            raise ValueError("a `noul` question's `criteria`, if given, must be an object")
        return self


_CACHE_SALT_FORBIDDEN = frozenset("@/\\\x00")
_MAX_CACHE_SALT = 128


def _check_cache_salt(value: str | None) -> str | None:
    """vLLM's own rule for a cache salt, checked up front so a bad value is a 4xx, not a 500."""
    if value is None:
        return None
    if not value or len(value) > _MAX_CACHE_SALT or any(c in _CACHE_SALT_FORBIDDEN for c in value):
        raise ValueError(
            "`cache_salt` must be a non-empty string of at most 128 characters without '@', '/', '\\' or NUL"
        )
    return value


def _check_joint(value: bool) -> bool:
    if value:
        raise ValueError("`joint` is not supported: this model reads each question on its own")
    return value


_NO_REQUEST_CONTEXT = (
    "request-level `instructions` are not supported: the decision adapter reads the state and each question's "
    "own instructions. Put the context in the state."
)


class SystemOneRequest(BaseModel):
    """jev's request plus the fields vLLM's `/v1/systemone` takes. `chat_template_kwargs` is checked and
    never forwarded, because the chat template renders some of its keys unescaped. Request-level
    `instructions` and non-empty media are refused."""

    model_config = ConfigDict(extra="forbid")

    state: Any
    model: str
    questions: dict[str, Question]

    instructions: Any = None
    chat_template_kwargs: dict[str, Any] | None = None
    cache_salt: str | None = None
    joint: StrictBool = False
    images: list[Any] | None = None
    audio: list[Any] | None = None
    videos: list[Any] | None = None
    priority: int = 0
    request_id: str | None = None

    @model_validator(mode="after")
    def _check_vllm_fields(self, info: ValidationInfo) -> SystemOneRequest:
        # With `decision_specs` (context {"specs": True}) the checkpoint's spec decides about request-level
        # instructions and the handler checks `chat_template_kwargs` (see SpecRenderer.select_adapter).
        specs = bool((info.context or {}).get("specs"))
        if specs and self.instructions is not None and not isinstance(self.instructions, str):
            raise ValueError("`instructions` must be a string")
        if self.instructions is not None and not specs:
            raise ValueError(_NO_REQUEST_CONTEXT)
        _check_cache_salt(self.cache_salt)
        _check_joint(self.joint)
        for field in ("images", "audio", "videos"):
            if getattr(self, field):
                raise ValueError(f"`{field}` is not supported: this server serves a text decision adapter")
        if self.priority != 0:
            raise ValueError("`priority` is not supported: requests are not scheduled by priority")
        if specs:
            return self
        kwargs = self.chat_template_kwargs or {}
        if "adapter_name" in kwargs:
            raise ValueError("`chat_template_kwargs.adapter_name` is set by the server")
        unknown = sorted(set(kwargs) - {"enable_thinking"})
        if unknown:
            raise ValueError(f"`chat_template_kwargs` keys {unknown} are not supported: only `enable_thinking: false`")
        if kwargs.get("enable_thinking"):
            raise ValueError("`chat_template_kwargs.enable_thinking` must be false: a read is the reply's first token")
        return self

    @model_validator(mode="after")
    def _question_count(self) -> SystemOneRequest:
        # jev requires at least one question and sets no maximum; each is an engine request.
        if not 1 <= len(self.questions) <= MAX_QUESTIONS:
            raise ValueError(f"`questions` must have 1-{MAX_QUESTIONS} entries")
        return self


# OpenAI's Decisions request shapes (openai/openai-openapi, `POST /decisions`).


def _choice_key(value: str | bool) -> str:
    """A choice value as option text; booleans become "true"/"false"."""
    return value if isinstance(value, str) else ("true" if value else "false")


class DecisionChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: str | bool
    description: str | None = None


class DecisionLevel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    description: str | None = None


class DecisionCacheBreakpoint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["explicit"] = "explicit"


class DecisionQuestionText(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["input_text"] = "input_text"
    text: str


class DecisionQuestionImage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["input_image"] = "input_image"
    image_url: str
    detail: Literal["low", "high", "auto", "original"] | None = None


class DecisionInputJson(BaseModel):
    """A JSON object, or an array of objects, rendered as single-line JSON text, like an object `state`."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["input_json"] = "input_json"
    data: dict[str, Any] | list[dict[str, Any]]


class DecisionInputText(DecisionQuestionText):
    """`prompt_cache_breakpoint` is accepted and ignored: vLLM's prefix cache reuses
    every full block of a matching prefix on its own, with no breakpoints to place."""

    prompt_cache_breakpoint: DecisionCacheBreakpoint | None = None


class DecisionInputImage(DecisionQuestionImage):
    prompt_cache_breakpoint: DecisionCacheBreakpoint | None = None


_QuestionPart = Annotated[
    DecisionQuestionText | DecisionQuestionImage | DecisionInputJson, Field(discriminator="type")
]
_MessagePart = Annotated[DecisionInputText | DecisionInputImage | DecisionInputJson, Field(discriminator="type")]


class DecisionQuestion(BaseModel):
    """One OpenAI Decisions question (`predicate`/`choice`/`score`), with the field
    constraints of OpenAI's published spec: `instructions` required (a string, or text and
    JSON parts), 2-255 unique choices, 2-10 score levels. `name` is optional, since
    answers are positional, so duplicate or missing names cannot collide (the response
    echoes the name or null)."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["predicate", "choice", "score"]
    instructions: str | Annotated[list[_QuestionPart], Field(min_length=1)]
    name: str | None = None
    choices: list[DecisionChoice] | None = None
    levels: list[DecisionLevel] | None = None

    @model_validator(mode="after")
    def _check_type_fields(self) -> DecisionQuestion:
        if self.type == "choice":
            if self.levels is not None:
                raise ValueError("a `choice` question takes no `levels`")
            if not self.choices or not (2 <= len(self.choices) <= 255):
                raise ValueError("a `choice` question needs `choices` with 2-255 entries")
            values = [c.value for c in self.choices]
            if len({repr(v) for v in values}) != len(values):
                raise ValueError("choice values must be unique")
            if len({_choice_key(v) for v in values}) != len(values):
                raise ValueError(
                    "boolean and string choice values with the same text are distinct in "
                    "OpenAI's spec but indistinguishable to the model; use one or the other"
                )
        elif self.type == "score":
            if self.choices is not None:
                raise ValueError("a `score` question takes no `choices`")
            if not self.levels or not (2 <= len(self.levels) <= 10):
                raise ValueError("a `score` question needs `levels` with 2-10 entries")
        elif self.choices is not None or self.levels is not None:
            raise ValueError("a `predicate` question takes no `choices` or `levels`")
        return self


class DecisionInputMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["message"] = "message"
    role: Literal["user"]
    content: str | list[_MessagePart]


_UNSUPPORTED_ITEM_TYPES = ("function_call", "function_call_output", "custom_tool_call", "custom_tool_call_output")


class DecisionRequest(BaseModel):
    """OpenAI's Decisions request body. `prompt_cache_key`, `prompt_cache_options` and
    `safety_identifier` are accepted, since the official SDKs send them, and ignored:
    the prefix cache is shared automatically and access control belongs to the host."""

    model_config = ConfigDict(extra="forbid")

    model: str
    input: str | list[DecisionInputMessage]
    questions: list[DecisionQuestion]

    prompt_cache_key: str | None = None
    prompt_cache_options: Any = None
    safety_identifier: str | None = None

    # vLLM's extensions to this route (its own `/v1/decisions` accepts exactly these two).
    cache_salt: str | None = None
    joint: StrictBool = False

    @field_validator("input", mode="before")
    @classmethod
    def _name_the_unsupported_items(cls, value: Any) -> Any:
        """Valid in OpenAI's schema but not read here: say which part, and what to do instead."""
        if isinstance(value, list):
            for item in value:
                if not isinstance(item, dict):
                    continue
                kind = item["type"] if item.get("type") in _UNSUPPORTED_ITEM_TYPES else item.get("role")
                if kind in _UNSUPPORTED_ITEM_TYPES or kind in ("developer", "system", "assistant"):
                    what = f"`{kind}` items" if kind in _UNSUPPORTED_ITEM_TYPES else f"`{kind}` messages"
                    raise ValueError(
                        f"{what} are not supported: the decision adapter reads user text. "
                        "Put what the questions are about in a user message."
                    )
        return value

    @model_validator(mode="after")
    def _check_vllm_extensions(self) -> DecisionRequest:
        _check_cache_salt(self.cache_salt)
        _check_joint(self.joint)
        return self

    @model_validator(mode="after")
    def _check_questions(self) -> DecisionRequest:
        # OpenAI: "Ask 1-400 questions about the input. ... Answers come back in the
        # same order."
        if not 1 <= len(self.questions) <= MAX_QUESTIONS:
            raise ValueError(f"`questions` must contain 1-{MAX_QUESTIONS} entries")
        return self


# Body checks before pydantic: encoding, size, UTF-8, nesting and finite numbers.


def _check_content_headers(headers) -> tuple[int, str] | None:
    """Content-Encoding (415) and a Content-Length-header fast path for 413. Returns
    `(status_code, message)` on violation, else None. `headers` only needs `.get`, so
    this is testable with a plain dict as well as Starlette's real `Headers`."""
    if headers.get("content-encoding", "identity").strip().lower() != "identity":
        return (HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Content-Encoding is not supported")
    content_length = headers.get("content-length")
    if content_length is not None:
        try:
            n = int(content_length)
        except ValueError:
            n = None
        if n is not None and n > MAX_BODY_BYTES:
            return (
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                f"request body exceeds {MAX_BODY_BYTES} bytes",
            )
    return None


async def _read_capped_body(raw_request: Request) -> bytes | None:
    """The request body, or None once it passes MAX_BODY_BYTES. Reads the stream with a
    running cap, so a chunked request with no Content-Length is stopped at the cap rather
    than buffered whole first."""
    body = bytearray()
    async for chunk in raw_request.stream():
        body += chunk
        if len(body) > MAX_BODY_BYTES:
            return None
    return bytes(body)


def _reject_json_constant(token: str) -> None:
    """`parse_constant` callback: json.loads's one hook for the literal tokens `NaN`,
    `Infinity`, `-Infinity`. Overflowing numeric literals like `1e400` parse to `inf`
    without going through this hook at all, which is why `_check_json_value` below
    ALSO does a recursive `math.isfinite` scan over every parsed number."""
    raise ValueError(f"non-finite number literal {token!r} is not allowed")


def _check_json_value(value: Any, depth: int | None = None) -> None:
    """Enforce finite numbers and valid text everywhere, and jev's nesting rule: at most
    64 nested levels inside each of `state`, `instructions` and `criteria` (depth is
    None until one of those fields is entered)."""
    if depth is not None and depth > MAX_NESTING_DEPTH:
        raise ValueError(f"request body nesting exceeds {MAX_NESTING_DEPTH} levels")
    if isinstance(value, dict):
        for k, v in value.items():
            _check_json_value(k, depth)
            _check_json_value(v, _NESTED_FIELDS.get(k, depth) if depth is None else depth + 1)
    elif isinstance(value, list):
        for v in value:
            _check_json_value(v, None if depth is None else depth + 1)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"number {value!r} is not finite")
    elif isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as e:
            raise ValueError("request body contains a lone surrogate escape, which is not valid text") from e


# The fields whose contents jev's nesting limit applies to; the field itself is level 0.
_NESTED_FIELDS = {"state": 0, "instructions": 0, "criteria": 0}


def _max_bracket_depth(text: str) -> int:
    """Deepest `[`/`{` nesting outside strings; cheap, and run before json.loads, which
    recurses and raises RecursionError on very deep input."""
    depth = deepest = 0
    in_string = escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "[{":
            depth += 1
            deepest = max(deepest, depth)
        elif ch in "]}":
            depth -= 1
    return deepest


def _parse_strict_json(body: bytes) -> Any:
    """UTF-8 (no BOM) + JSON, rejecting non-finite numbers and excess nesting. Raises
    ValueError on any violation; the route maps that to HTTP 400."""
    if body[:3] == b"\xef\xbb\xbf":
        raise ValueError("request body must not start with a UTF-8 BOM")
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError as e:
        raise ValueError(f"request body is not valid UTF-8: {e}") from e
    # Envelope (body, questions map, question) plus 64 levels inside a field.
    if _max_bracket_depth(text) > MAX_NESTING_DEPTH + 3:
        raise ValueError(f"request body nesting exceeds {MAX_NESTING_DEPTH} levels")
    try:
        data = json.loads(text, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, RecursionError) as e:
        raise ValueError(f"request body is not valid JSON: {e}") from e
    _check_json_value(data)
    return data


def _validation_error_response(e: PydanticValidationError) -> JSONResponse:
    """jev's 422 body: pydantic's errors with `loc` rooted at "body", limited to jev's keys."""
    detail = []
    for err in e.errors():
        item: dict[str, Any] = {"loc": ["body", *err["loc"]], "msg": err["msg"], "type": err["type"]}
        if "input" in err:
            item["input"] = err["input"]
        if "ctx" in err:
            # A validator's ValueError sits in ctx as an exception object.
            item["ctx"] = {k: (str(v) if isinstance(v, BaseException) else v) for k, v in err["ctx"].items()}
        detail.append(item)
    return JSONResponse(content={"detail": detail}, status_code=int(HTTPStatus.UNPROCESSABLE_ENTITY))


def _error(status: int, message: str) -> JSONResponse:
    """Error body for 413 and 415, which jev's spec does not document; 422 is
    `_validation_error_response`."""
    return JSONResponse(
        content={"error": {"message": message, "code": int(status)}},
        status_code=int(status),
    )


def _openai_error(status: int, message: str, param: str | None = None, code: str | None = None) -> JSONResponse:
    """OpenAI's documented error body for the /v1/decisions route
    (`{"error": {"message", "type", "param", "code"}}`): the official SDKs parse
    this shape on this route."""
    return JSONResponse(
        content={
            "error": {
                "message": message,
                "type": "invalid_request_error" if int(status) < 500 else "server_error",
                "param": param,
                "code": code,
            }
        },
        status_code=int(status),
    )


# Context-limit guard: counts state, instructions and options, so it rejects oversized
# requests before any engine work. Template boilerplate is not counted; vLLM's own
# prompt-length check is the backstop.


def _text_of(x: Any) -> str:
    if isinstance(x, (dict, list)):
        return json.dumps(x, ensure_ascii=False)
    return "" if x is None else str(x)


def _count_tokens(tok, text: str) -> int:
    return len(tok(text, add_special_tokens=False)["input_ids"])


def _enforce_context_limits(
    tok,
    max_model_len: int,
    danger_zone: bool,
    state: Any,
    questions: dict[str, Question],
) -> None:
    per_question_cap = min(
        DANGER_ZONE_TOKEN_LIMIT if danger_zone else DEFAULT_PER_QUESTION_TOKEN_LIMIT,
        max_model_len,
    )
    total_cap = min(
        DANGER_ZONE_TOKEN_LIMIT if danger_zone else DEFAULT_PER_REQUEST_TOKEN_LIMIT,
        max_model_len,
    )
    state_text = _text_of(state) if state not in ("", None, {}, []) else "(empty)"
    state_tokens = _count_tokens(tok, state_text)
    # jev: a request is the state plus all its questions; a question is the state plus that question.
    total = state_tokens
    for name, q in questions.items():
        options = q.criteria.items() if isinstance(q.criteria, dict) else enumerate(q.criteria or [])
        option_text = "\n".join(f"{key} {_text_of(desc)}" for key, desc in options)
        question_tokens = _count_tokens(tok, f"{_text_of(q.instructions)}\n{option_text}")
        n = state_tokens + question_tokens
        if n > per_question_cap:
            raise ValueError(
                f"question {name!r} is approximately {n} tokens, exceeding the "
                f"{per_question_cap}-token maximum context length per question "
                f"(max_tokens_exceeded)"
            )
        total += question_tokens
    if total > total_cap:
        raise ValueError(
            f"request is approximately {total} tokens total, exceeding the "
            f"{total_cap}-token maximum context length per request "
            f"(max_tokens_exceeded)"
        )


# jev's confidence formulas, adapted from typesafe-ai/system-one-adapter-python (MIT,
# Copyright (c) 2026 TypeSafe AI); see THIRD_PARTY_NOTICES.md.


def _softmax(logps: list[float]) -> list[float]:
    m = max(logps)
    exps = [math.exp(x - m) for x in logps]
    s = sum(exps)
    return [v / s for v in exps]


def _normalize_probs(probs: list[float]) -> list[float]:
    """First step of both confidence formulas: normalize, falling back to uniform if the total is zero."""
    total = sum(probs)
    if total == 0:
        return [1.0 / len(probs)] * len(probs)
    return [p / total for p in probs]


def _choice_confidence(probs: list[float]) -> float:
    """jev's `confidence` for a choice: the top probability rescaled so a uniform distribution
    gives 0 and all mass on one option gives 1, `(max(p) - 1/n) / (1 - 1/n)`."""
    if len(probs) == 1:
        return 1.0
    normalized = _normalize_probs(probs)
    uniform = 1.0 / len(normalized)
    return (max(normalized) - uniform) / (1.0 - uniform)


def _score_confidence(probs: list[float]) -> float:
    """jev's `confidence` for a score: 1 minus the expected distance from the modal level over
    the mean distance of a uniform distribution (levels measured from the scale's midpoint),
    floored at 0. With two levels it equals `_choice_confidence`."""
    if len(probs) == 1:
        return 1.0
    normalized = _normalize_probs(probs)
    mode = max(range(len(normalized)), key=lambda i: normalized[i])
    distance_from_mode = sum(p * abs(i - mode) for i, p in enumerate(normalized))
    center = (len(normalized) - 1) / 2
    uniform_mean_distance = sum(abs(i - center) for i in range(len(normalized))) / len(normalized)
    return max(0.0, 1.0 - distance_from_mode / uniform_mean_distance)


# One question, one answer, through the chat route's serving object.


def _chunk_label_ids(label_ids: list[int]) -> list[list[int]]:
    """Split label ids into `MAX_LABEL_OPTIONS`-sized groups, one `logprob_token_ids`
    request per group. Pure list math, no engine/vLLM dependency, so it's unit-testable
    without a GPU. The common case (<= MAX_LABEL_OPTIONS labels) returns a single chunk,
    so callers don't need a separate code path for it."""
    return [label_ids[i : i + MAX_LABEL_OPTIONS] for i in range(0, len(label_ids), MAX_LABEL_OPTIONS)]


class TokenUsage(NamedTuple):
    """One question's token counts. `cached_tokens` and `cache_write_tokens` are vLLM's
    prefix-cache read and write counts for the prompt; vLLM reports them only when the
    server runs with `--enable-prompt-tokens-details` (serve.sh sets it), and they are
    0 otherwise."""

    input_tokens: int
    output_tokens: int
    cached_tokens: int = 0
    cache_write_tokens: int = 0


def _sum_usage(usages: list[TokenUsage]) -> TokenUsage:
    return TokenUsage(*(sum(column) for column in zip(*usages))) if usages else TokenUsage(0, 0)


def _chunk_usage(usage) -> TokenUsage:
    details = usage.prompt_tokens_details
    return TokenUsage(
        input_tokens=usage.prompt_tokens,
        output_tokens=usage.completion_tokens or 0,
        cached_tokens=(details.cached_tokens or 0) if details else 0,
        cache_write_tokens=(getattr(details, "created_cache_tokens", None) or 0) if details else 0,
    )


class EngineError(Exception):
    """An engine-side failure (vLLM's ErrorResponse) with the status the route returns."""

    def __init__(self, message: str, status: int) -> None:
        super().__init__(message)
        self.status = status if 400 <= status < 600 else 500


def _error_response_type() -> type:
    """vLLM's ErrorResponse, which moved from `entrypoints/openai/engine/protocol` (0.26-0.28)
    to `entrypoints/serve/engine/protocol` (0.29+); granite-switch 0.1.1 supports 0.26-0.30."""
    try:
        from vllm.entrypoints.serve.engine.protocol import ErrorResponse
    except ImportError:
        from vllm.entrypoints.openai.engine.protocol import ErrorResponse
    return ErrorResponse


def _sampled_token_id(resp) -> int | None:
    """The id of the token the engine sampled (`token_id:<n>`), or None if it is not reported."""
    try:
        return int(resp.choices[0].logprobs.content[0].token.split(":", 1)[1])
    except (AttributeError, IndexError, TypeError, ValueError):
        return None


def _label_logprobs_by_id(top_logprobs) -> dict[int, float]:
    """`token_id:<n>` entries from a response's top_logprobs, keyed by id."""
    try:
        return {int(t.token.split(":", 1)[1]): t.logprob for t in top_logprobs}
    except (AttributeError, IndexError, ValueError) as e:
        raise EngineError("the engine returned a malformed label token", 500) from e


_LABEL_MASS_WARN = 0.9


def _log_label_mass(name: str, label_logprobs: list[float]) -> float:
    """Log, and return, the probability mass the option labels hold before normalizing. Low mass
    means the model wanted a token outside the labels (a wrong marker, a broken layout).
    Observation only: answers are never gated on it."""
    mass = sum(math.exp(lp) for lp in label_logprobs)
    if mass < _LABEL_MASS_WARN:
        _log.warning("decision %r: option labels hold only %.3f of the probability mass", name, mass)
    else:
        _log.debug("decision %r: label mass %.4f", name, mass)
    return mass


class QuestionDiagnostics(NamedTuple):
    """vLLM's `diagnostics` for one question: the probability the model put on the option labels
    over its whole vocabulary, and whether its most likely token was one of them."""

    label_mass: float
    argmax_is_label: bool


class ReadOptions(NamedTuple):
    """Per-request settings every engine read of a request shares."""

    cache_salt: str | None = None
    # With `decision_specs`: the adapter this request reads with, and its request-level instructions.
    adapter_name: str | None = None
    request_instructions: str | None = None


def _check_activation(tok, renderer, adapter_name: str) -> None:
    """Refuse to start unless a rendered probe question carries exactly one adapter control
    token, placed inside the conversation. With a wrong marker the chat template either adds
    none or falls back to putting one just before the assistant header, so the question would
    silently run on the base model."""
    control = f"<|{adapter_name}|>"
    control_id = tok.convert_tokens_to_ids(control) if hasattr(tok, "convert_tokens_to_ids") else None
    if not hasattr(tok, "apply_chat_template") or control_id in (None, getattr(tok, "unk_token_id", None)):
        _log.warning("cannot check adapter activation: no chat template or no %s token", control)
        return
    messages, _ = renderer(tok, "probe state", "Is this a probe?", ["No / false", "Yes / true"])

    def ids(add_generation_prompt: bool) -> list[int]:
        text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt, adapter_name=adapter_name
        )
        return tok(text, add_special_tokens=False)["input_ids"]

    full, conversation = ids(True), ids(False)
    in_conversation = control_id in conversation[:-1]
    if full.count(control_id) != 1 or not in_conversation:
        raise RuntimeError(
            f"a probe decision prompt does not carry exactly one {control} inside the question turn: "
            "check DECISION_INVOCATION_MARKER and DECISION_ADAPTER_NAME "
            "against the checkpoint's chat template"
        )


def _warn_if_speculative(args) -> None:
    """Every read uses logprob_token_ids, which vLLM crashes on when a speculative-decoding
    request shares the batch (vllm-project/vllm#42592, fix #44727)."""
    if getattr(args, "speculative_config", None):
        _log.warning(
            "speculative decoding is enabled: decision reads use logprob_token_ids, which can crash "
            "the engine when a speculative request shares the batch (vllm-project/vllm#42592)"
        )


async def _fetch_label_logprobs(
    chat,
    served_model: str,
    adapter_name: str,
    msgs: list[dict[str, str]],
    label_ids_chunk: list[int],
    cache_salt: str | None = None,
    template_kwargs: dict[str, Any] | None = None,
):
    """One `create_chat_completion` call for the logprobs of `label_ids_chunk` over the
    rendered `msgs`. Returns the raw response; a question with more than
    `MAX_LABEL_OPTIONS` labels needs several."""
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
        ChatCompletionResponse,
    )

    ErrorResponse = _error_response_type()
    req = ChatCompletionRequest(
        model=served_model,
        messages=msgs,
        max_completion_tokens=1,
        temperature=0.0,
        logprobs=True,
        top_logprobs=1,
        logprob_token_ids=label_ids_chunk,
        return_tokens_as_token_ids=True,
        # Never caller-supplied: the template renders other keys unescaped, and the adapter is the server's.
        chat_template_kwargs={"adapter_name": adapter_name, **(template_kwargs or {})},
        cache_salt=cache_salt,
    )
    resp = await chat.create_chat_completion(req)
    if isinstance(resp, ErrorResponse):
        raise EngineError(resp.error.message, resp.error.code)
    if not isinstance(resp, ChatCompletionResponse):
        raise EngineError(f"unexpected engine response {type(resp).__name__}", 500)
    return resp


async def _answer_question(
    name: str,
    q: Question,
    state: Any,
    chat,
    tok,
    served_model: str,
    adapter_name: str,
    renderer,
    reads: asyncio.Semaphore,
    options: ReadOptions = ReadOptions(),
) -> tuple[str, dict[str, Any], TokenUsage, QuestionDiagnostics]:
    """Returns (name, jev-shaped answer dict, this question's TokenUsage, its diagnostics).
    `reads` bounds the engine reads in flight across one request's questions."""
    if q.type == "choice":
        keys = list(q.criteria)
        # An option without a description is described by its key.
        descs = [k if q.criteria[k] in (None, "") else q.criteria[k] for k in keys]
    elif q.type == "noul":
        crit = q.criteria if isinstance(q.criteria, dict) else {}
        keys = ["false", "true"]
        descs = [crit.get("false") or "No / false", crit.get("true") or "Yes / true"]
    else:  # "score"
        descs = list(q.criteria)
        keys = [str(i) for i in range(len(descs))]

    template_kwargs: dict[str, Any] | None = None
    if isinstance(renderer, SpecRenderer):
        adapter_name = options.adapter_name or adapter_name
        try:
            parsed = renderer.parse_question(name, q.type, q.instructions, q.criteria)
            msgs, label_ids = renderer.render(adapter_name, parsed, state, options.request_instructions)
        except QuestionError as e:
            raise EngineError(str(e), 400) from e
        if q.type == "noul":
            # vLLM's noul options are (yes, no); this plugin's answer order is (false, true).
            label_ids = label_ids[::-1]
        # The official route reads with thinking off.
        template_kwargs = {"enable_thinking": False}
    else:
        msgs, label_ids = renderer(tok, state, q.instructions, descs)

    # Over 128 labels: one request per chunk over the same prompt, so chunks can share the prefix cache.
    async def read(chunk: list[int]):
        async with reads:
            if template_kwargs is None:
                return await _fetch_label_logprobs(chat, served_model, adapter_name, msgs, chunk, options.cache_salt)
            return await _fetch_label_logprobs(
                chat, served_model, adapter_name, msgs, chunk, options.cache_salt, template_kwargs
            )

    tasks = [asyncio.ensure_future(read(chunk)) for chunk in _chunk_label_ids(label_ids)]
    try:
        responses = await asyncio.gather(*tasks)
    except BaseException:
        await _cancel_pending(tasks)
        raise

    by_id: dict[int, float] = {}
    for resp in responses:
        try:
            top_logprobs = resp.choices[0].logprobs.content[0].top_logprobs
        except (AttributeError, IndexError, TypeError) as e:
            raise EngineError("the engine returned no label logprobs", 500) from e
        by_id.update(_label_logprobs_by_id(top_logprobs))
    missing = [tid for tid in label_ids if tid not in by_id]
    if missing:
        raise EngineError(f"the engine returned no logprob for {len(missing)} option labels", 500)
    # Every chunk is a separate engine request over the same prompt, so usage counts each.
    usage = _sum_usage([_chunk_usage(resp.usage) for resp in responses])

    label_mass = _log_label_mass(name, [by_id[tid] for tid in label_ids])
    probs = _softmax([by_id[tid] for tid in label_ids])
    diagnostics = QuestionDiagnostics(label_mass, _sampled_token_id(responses[0]) in set(label_ids))

    if q.type == "choice":
        j = max(range(len(keys)), key=lambda i: probs[i])
        answer = {
            "type": "choice",
            "choice": keys[j],
            "probabilities": dict(zip(keys, probs)),
            "confidence": _choice_confidence(probs),
        }
    elif q.type == "noul":
        answer = {"type": "noul", "noul": probs[1]}
    else:  # "score"
        answer = {
            "type": "score",
            "score": sum(i * p for i, p in enumerate(probs)),
            "legend": {str(i): d for i, d in enumerate(descs)},
            "probabilities": dict(zip(keys, probs)),
            "confidence": _score_confidence(probs),
        }

    return name, answer, usage, diagnostics


class _Limiter:
    """Caps decision requests in flight; 0 means no cap. Full means reject, not queue."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.in_flight = 0

    @contextlib.asynccontextmanager
    async def slot(self):
        if self.limit and self.in_flight >= self.limit:
            yield False
            return
        self.in_flight += 1
        try:
            yield True
        finally:
            self.in_flight -= 1


_BUSY = "too many decision requests in flight; retry later"


def _max_concurrent() -> int:
    value = os.environ.get(_MAX_CONCURRENT_ENV, "0")
    if not (value.isascii() and value.isdigit()):
        raise RuntimeError(f"{_MAX_CONCURRENT_ENV}={value!r} must be a non-negative integer")
    return int(value)


async def _run_until_disconnect(request: Request, work):
    """Await `work`, cancelling it if the client disconnects first (returns None then).
    Same pattern as vLLM's `with_cancellation`, started after the body has been read."""

    async def disconnected() -> None:
        while (await request.receive())["type"] != "http.disconnect":
            pass

    work_task = asyncio.ensure_future(work)
    watch_task = asyncio.ensure_future(disconnected())
    try:
        done, _ = await asyncio.wait([work_task, watch_task], return_when=asyncio.FIRST_COMPLETED)
        if work_task in done:
            return work_task.result()
        return None
    finally:
        await _cancel_pending([work_task, watch_task])


async def _answer_all(
    state, state_value: Any, questions: list[tuple[str, Question]], options: ReadOptions = ReadOptions()
) -> list:
    """Answer every question concurrently, at most MAX_READS_PER_REQUEST engine reads at a
    time; if one fails, cancel the rest and re-raise."""
    reads = asyncio.Semaphore(MAX_READS_PER_REQUEST)
    tasks = [
        asyncio.ensure_future(
            _answer_question(
                key,
                q,
                state_value,
                state.decision_chat,
                state.decision_tokenizer,
                state.decision_served_model,
                state.decision_adapter_name,
                state.decision_renderer,
                reads,
                options,
            )
        )
        for key, q in questions
    ]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        await _cancel_pending(tasks)
        raise


async def _cancel_pending(tasks: list[asyncio.Task]) -> None:
    """Cancel unfinished tasks and wait for the cancellations to land."""
    for task in tasks:
        if not task.done():
            task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


def _flatten_parts(parts: list[Any]) -> str:
    """Content parts as one string, joined with blank lines: text as it is, JSON as single-line
    JSON (the rule an object `state` follows on the systemone route). Image parts are
    rejected, as `box` questions are on the systemone route."""
    texts: list[str] = []
    for part in parts:
        if isinstance(part, (DecisionQuestionImage, DecisionInputImage)):
            raise ValueError("image input is not supported: this server serves a text decision adapter")
        texts.append(part.text if isinstance(part, DecisionQuestionText) else _text_of(part.data))
    return "\n\n".join(texts)


def _decisions_input_to_state(data: str | list[DecisionInputMessage]) -> str:
    """Flatten OpenAI's `input` (a string, or user messages with text and JSON parts) into the state
    string both routes share: the messages' texts joined with blank lines."""
    if isinstance(data, str):
        return data
    return "\n\n".join(m.content if isinstance(m.content, str) else _flatten_parts(m.content) for m in data)


def _instructions_text(instructions: str | list[Any]) -> str:
    return instructions if isinstance(instructions, str) else _flatten_parts(instructions)


def _decisions_question_to_internal(question: DecisionQuestion, index: int) -> tuple[str, Question, dict[str, Any]]:
    """An OpenAI question as the internal jev question, keyed by position, plus what maps the answer back."""
    instructions = _instructions_text(question.instructions)
    if question.type == "predicate":
        internal = Question(type="noul", instructions=instructions)
        extras: dict[str, Any] = {}
    elif question.type == "choice":
        assert question.choices is not None  # the validator guarantees it for choice
        criteria = {_choice_key(c.value): c.description for c in question.choices}
        internal = Question(type="choice", instructions=instructions, criteria=criteria)
        extras = {"value_map": {_choice_key(c.value): c.value for c in question.choices}}
    else:
        assert question.levels is not None  # the validator guarantees it for score
        descriptions = [level.description or level.label for level in question.levels]
        internal = Question(type="score", instructions=instructions, criteria=descriptions)
        extras = {"labels": [level.label for level in question.levels]}
    return str(index), internal, extras


def _internal_answer_to_decisions(
    question: DecisionQuestion, extras: dict[str, Any], answer: dict[str, Any]
) -> dict[str, Any]:
    """Map one internal (jev-shaped) answer onto OpenAI's Decisions answer. `predicate`
    gives P(true), `choice` the picked value with per-value probabilities and confidence,
    and `score` the expected level, labelled with the caller's original level labels
    (the internal legend holds the rendered descriptions)."""
    if question.type == "predicate":
        return {"type": "predicate", "name": question.name, "probability": answer["noul"]}
    if question.type == "choice":
        value_map: dict[str, str | bool] = extras["value_map"]
        return {
            "type": "choice",
            "name": question.name,
            "choice": value_map[answer["choice"]],
            "probabilities": [
                {"value": value_map[key], "probability": probability}
                for key, probability in answer["probabilities"].items()
            ],
            "confidence": answer["confidence"],
        }
    labels: list[str] = extras["labels"]
    return {
        "type": "score",
        "name": question.name,
        "score": answer["score"],
        "probabilities": [
            {
                "value": index,
                "label": labels[index],
                "probability": answer["probabilities"][str(index)],
            }
            for index in range(len(labels))
        ],
        "confidence": answer["confidence"],
    }


def _check_spec_questions(renderer: SpecRenderer, questions: list[tuple[str, Question]]) -> None:
    """With `decision_specs`, each question's option rules (vLLM 0.32's build_question), checked before any
    read. The question count is the request models' MAX_QUESTIONS, as without specs (granite-switch's route
    allows 64). Raises QuestionError with the question's name in `loc`."""
    for name, q in questions:
        try:
            renderer.parse_question(name, q.type, q.instructions, q.criteria)
        except QuestionError as e:
            raise QuestionError(str(e), ("questions", name)) from e


def _question_error_response(e: QuestionError) -> JSONResponse:
    """jev's 422 body for a request the checkpoint's spec refuses, shaped as `_validation_error_response`'s."""
    detail = [{"loc": ["body", *e.loc], "msg": str(e), "type": "value_error"}]
    return JSONResponse(content={"detail": detail}, status_code=int(HTTPStatus.UNPROCESSABLE_ENTITY))


async def _handle_systemone(raw_request: Request) -> Response:
    state = raw_request.app.state
    chat = getattr(state, "decision_chat", None)
    if chat is None:
        return _error(HTTPStatus.NOT_IMPLEMENTED, "the model does not support generation")

    header_check = _check_content_headers(raw_request.headers)
    if header_check is not None:
        code, msg = header_check
        return _error(HTTPStatus(code), msg)

    body = await _read_capped_body(raw_request)
    if body is None:
        return _error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, f"request body exceeds {MAX_BODY_BYTES} bytes")

    try:
        data = _parse_strict_json(body)
    except ValueError as e:
        return _error(HTTPStatus.BAD_REQUEST, str(e))

    renderer = getattr(state, "decision_renderer", None)
    try:
        req = SystemOneRequest.model_validate(data, context={"specs": isinstance(renderer, SpecRenderer)})
    except PydanticValidationError as e:
        return _validation_error_response(e)

    read_options = ReadOptions(req.cache_salt)
    if isinstance(renderer, SpecRenderer):
        # What the spec refuses gets jev's 422, as on a checkpoint without specs (the official route answers 400).
        try:
            adapter = renderer.select_adapter(req.chat_template_kwargs)
        except QuestionError as e:
            return _question_error_response(QuestionError(str(e), ("chat_template_kwargs",)))
        try:
            renderer.check_request_instructions(adapter, req.instructions)
        except QuestionError as e:
            return _question_error_response(QuestionError(str(e), ("instructions",)))
        try:
            _check_spec_questions(renderer, list(req.questions.items()))
        except QuestionError as e:
            return _question_error_response(e)
        read_options = ReadOptions(req.cache_salt, adapter, req.instructions or None)

    danger_zone = raw_request.headers.get(DANGER_ZONE_HEADER, "").strip().lower() == "true"
    try:
        _enforce_context_limits(
            state.decision_tokenizer,
            state.decision_max_model_len,
            danger_zone,
            req.state,
            req.questions,
        )
    except ValueError as e:
        return _error(HTTPStatus.BAD_REQUEST, str(e))

    async with state.decision_limiter.slot() as admitted:
        if not admitted:
            return _error(HTTPStatus.SERVICE_UNAVAILABLE, _BUSY)
        try:
            results = await _run_until_disconnect(
                raw_request,
                _answer_all(state, req.state, list(req.questions.items()), read_options),
            )
        except EngineError as e:
            return _error(e.status, str(e))
    if results is None:
        return Response(status_code=499)

    answers = {name: answer for name, answer, _, _ in results}
    usage = _sum_usage([question_usage for _, _, question_usage, _ in results])

    return JSONResponse(
        content={
            "model": state.decision_served_model,
            "answers": answers,
            "usage": {"input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens},
            "diagnostics": {
                name: {"label_mass": d.label_mass, "argmax_is_label": d.argmax_is_label} for name, _, _, d in results
            },
        }
    )


async def _handle_decisions(raw_request: Request) -> Response:
    """POST /v1/decisions: OpenAI's wire format over the same engine path as /v1/systemone."""
    state = raw_request.app.state
    chat = getattr(state, "decision_chat", None)
    if chat is None:
        return _openai_error(HTTPStatus.NOT_IMPLEMENTED, "the model does not support generation")

    header_check = _check_content_headers(raw_request.headers)
    if header_check is not None:
        code, msg = header_check
        return _openai_error(HTTPStatus(code), msg)

    body = await _read_capped_body(raw_request)
    if body is None:
        return _openai_error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, f"request body exceeds {MAX_BODY_BYTES} bytes")

    try:
        data = _parse_strict_json(body)
    except ValueError as e:
        return _openai_error(HTTPStatus.BAD_REQUEST, str(e))

    try:
        req = DecisionRequest.model_validate(data)
    except PydanticValidationError as e:
        return _openai_error(
            HTTPStatus.BAD_REQUEST,
            "; ".join(f"{'.'.join(str(loc) for loc in err['loc']) or 'request'}: {err['msg']}" for err in e.errors()),
        )

    try:
        state_text = _decisions_input_to_state(req.input)
        translated = [_decisions_question_to_internal(question, index) for index, question in enumerate(req.questions)]
    except ValueError as e:
        return _openai_error(HTTPStatus.BAD_REQUEST, str(e))

    try:
        _enforce_context_limits(
            state.decision_tokenizer,
            state.decision_max_model_len,
            False,  # no danger-zone concept on the OpenAI route
            state_text,
            {key: internal for key, internal, _ in translated},
        )
    except ValueError as e:
        return _openai_error(HTTPStatus.BAD_REQUEST, str(e))

    renderer = getattr(state, "decision_renderer", None)
    if isinstance(renderer, SpecRenderer):
        try:
            _check_spec_questions(renderer, [(key, internal) for key, internal, _ in translated])
        except QuestionError as e:
            return _openai_error(HTTPStatus.BAD_REQUEST, str(e))
    work = _answer_all(
        state, state_text, [(key, internal) for key, internal, _ in translated], ReadOptions(req.cache_salt)
    )
    async with state.decision_limiter.slot() as admitted:
        if not admitted:
            work.close()
            return _openai_error(HTTPStatus.SERVICE_UNAVAILABLE, _BUSY)
        try:
            results = await _run_until_disconnect(raw_request, work)
        except EngineError as e:
            return _openai_error(e.status, str(e))
    if results is None:
        return Response(status_code=499)

    answers = [
        _internal_answer_to_decisions(req.questions[int(key)], extras, answer)
        for (_, _, extras), (key, answer, _, _) in zip(translated, results)
    ]
    usage = _sum_usage([question_usage for _, _, question_usage, _ in results])

    return JSONResponse(
        content={
            "model": req.model
            if req.model in getattr(state, "decision_served_names", ())
            else state.decision_served_model,
            "answers": answers,
            "usage": {
                "input_tokens": usage.input_tokens,
                "input_tokens_details": {
                    "cached_tokens": usage.cached_tokens,
                    "cache_write_tokens": usage.cache_write_tokens,
                },
                "output_tokens": usage.output_tokens,
                # A one-token label read never reasons.
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": usage.input_tokens + usage.output_tokens,
            },
        }
    )


router = APIRouter()
_ROUTE_PATHS = ("/v1/systemone", "/v1/decisions")


@router.post("/v1/systemone")
async def create_systemone(raw_request: Request) -> Response:
    return await _handle_systemone(raw_request)


@router.post("/v1/decisions")
async def create_decisions(raw_request: Request) -> Response:
    return await _handle_decisions(raw_request)


def _route_exists(app: FastAPI, path: str) -> bool:
    """Whether a POST to `path` already matches a route. Asks the router rather than reading
    `route.path`, which routers added with include_router (as vLLM does) do not expose."""
    scope = {"type": "http", "method": "POST", "path": path, "root_path": "", "headers": []}
    return any(route.matches(scope)[0] == Match.FULL for route in app.routes)


class DecisionPlugin:
    """`vllm.endpoint_plugins` entry point. Loaded only when `granite_switch_decision` is in
    `VLLM_PLUGINS`; see this repo's README and Dockerfile."""

    name = "granite_switch_decision"
    required_tasks: tuple[str, ...] | None = ("generate",)

    def attach_router(self, app: FastAPI) -> None:
        # Newer vLLM also ships these routes. Whichever registers first would silently shadow
        # the other (the wire details differ), so refuse to start.
        taken = sorted(path for path in _ROUTE_PATHS if _route_exists(app, path))
        if taken:
            raise RuntimeError(
                f"granite_switch_decision would shadow routes already registered by vLLM: {', '.join(taken)}. "
                "Remove it from VLLM_PLUGINS, or use vLLM's own endpoints."
            )
        app.include_router(router)

    async def init_state(self, engine_client: EngineClient | None, state: State, args: Namespace) -> None:
        chat = getattr(state, "openai_serving_chat", None)
        if chat is None:
            _log.warning("granite_switch_decision: no chat serving object; decision routes return 501")
            return
        state.decision_chat = chat
        state.decision_tokenizer = chat.renderer.tokenizer
        state.decision_max_model_len = chat.model_config.max_model_len
        state.decision_served_names = list(args.served_model_name or [args.model])
        state.decision_served_model = state.decision_served_names[0]
        _warn_if_speculative(args)
        # A bad adapter name or renderer must stop the server, not serve wrong answers.
        default_adapter, decision_specs = load_decision_specs(chat.model_config.hf_config)
        if decision_specs:
            # The checkpoint publishes its own prompt: render from it, and ignore the legacy
            # marker (a header-triggered adapter has none). `SpecRenderer` runs the activation probes.
            _refuse_legacy_renderer_settings()
            chat_template, template_kwargs = _served_chat_template(chat, args)
            state.decision_renderer = SpecRenderer(
                state.decision_tokenizer,
                _resolve_spec_adapter_name(default_adapter, decision_specs),
                decision_specs,
                chat_template=chat_template,
                template_kwargs=template_kwargs,
            )
            state.decision_adapter_name = state.decision_renderer.default_adapter
            state.decision_limiter = _Limiter(_max_concurrent())
            return
        state.decision_adapter_name = _resolve_adapter_name(chat)
        state.decision_renderer = _load_renderer()
        state.decision_limiter = _Limiter(_max_concurrent())
        _check_renderer_settings(state.decision_renderer)
        _check_activation(state.decision_tokenizer, state.decision_renderer, state.decision_adapter_name)


def _check_renderer_settings(renderer) -> None:
    """Fail startup on a bad renderer setting rather than on the first request."""
    module = getattr(renderer, "__module__", None) or getattr(getattr(renderer, "func", None), "__module__", None)
    check = getattr(importlib.import_module(module), "check_settings", None) if module else None
    if check:
        check()


def register() -> DecisionPlugin:
    return DecisionPlugin()
