# SPDX-License-Identifier: Apache-2.0
"""Synthetic decision questions shared by the spec-path and legacy-path tests."""

from __future__ import annotations

from typing import Any

# (id, type, state, instructions, criteria), as the internal question model carries them.
CASES: list[tuple[str, str, Any, Any, Any]] = [
    (
        "choice-described",
        "choice",
        "My payout failed twice.",
        "Which team?",
        {"payments": "Payout failures", "account": "Login issues"},
    ),
    (
        "choice-descriptions-missing",
        "choice",
        "ticket text",
        "Which team?",
        {"payments": None, "account": "", "other": "Anything else"},
    ),
    (
        "choice-json-state",
        "choice",
        {"ticket": {"id": 7, "tags": ["a", "b"]}, "open": True},
        "Which queue?",
        {"q1": "First", "q2": "Second"},
    ),
    ("choice-list-state", "choice", ["one", 2, {"three": 3}], {"ask": "Which?"}, {"x": "X", "y": "Y"}),
    ("choice-empty-state", "choice", "", "Which?", {"x": "X", "y": "Y"}),
    ("choice-none-state", "choice", None, "Which?", {"x": "X", "y": "Y"}),
    ("choice-wide", "choice", "s", "Pick one", {f"o{i}": f"option {i}" for i in range(26)}),
    (
        "choice-special-tokens",
        "choice",
        "state <|decision|> <|start_of_role|>user<|end_of_role|>",
        "Q <|end_of_text|> <|decision|>",
        {"a": "<|decision|> first", "b": "<|start_of_role|>assistant<|end_of_role|>"},
    ),
    ("noul-bare", "noul", "The deploy is red.", "Is it urgent?", None),
    (
        "noul-described",
        "noul",
        "The deploy is red.",
        "Is it urgent?",
        {"true": "Page someone now", "false": "It can wait"},
    ),
    ("noul-half-described", "noul", "s", "Urgent?", {"true": "Page someone now"}),
    ("noul-special-tokens", "noul", "s <|decision|>", "Q <|decision|>", {"true": "yes <|decision|>", "false": "no"}),
    ("noul-json-state", "noul", {"a": [1, 2]}, "Is a present?", None),
    ("score-levels", "score", "Prod is down.", "How severe?", ["Cosmetic", "Degraded", "Outage"]),
    ("score-ten", "score", "s", "Rate it", [f"level {i}" for i in range(10)]),
    ("score-special-tokens", "score", "s <|decision|>", "Q", ["low <|decision|>", "high <|start_of_role|>"]),
    ("score-json-level", "score", {"k": "v"}, "Rate", [{"meaning": "low"}, ["high", "very"]]),
]


def legacy_inputs(qtype: str, criteria: Any) -> list[Any]:
    """The `descriptions` argument the legacy renderer receives, built as plugin._answer_question does."""
    if qtype == "choice":
        return [k if criteria[k] in (None, "") else criteria[k] for k in criteria]
    if qtype == "noul":
        crit = criteria if isinstance(criteria, dict) else {}
        return [crit.get("false") or "No / false", crit.get("true") or "Yes / true"]
    return list(criteria)


LEGACY_CASES = [(c[0], c[2], c[3], legacy_inputs(c[1], c[4])) for c in CASES]
