# SPDX-License-Identifier: Apache-2.0
"""A tiny synthetic checkpoint for the decision-spec tests: no weights and no network.

It is a byte-level tokenizer (every ASCII letter is one token, `AA` is two), a chat template
that activates the `decision` adapter at the last user turn's role header (the way a
header-triggered adapter's template does), and a `decision_specs` config for it.
Everything here is written for the tests; none of it is a real model's.
"""

from __future__ import annotations

from types import SimpleNamespace

SPECIAL_TOKENS = [
    "<|end_of_text|>",
    "<|start_of_role|>",
    "<|end_of_role|>",
    "<|decision|>",
    "<|pad|>",
    "<|unk|>",
]

# `<|decision|>` replaces the last user turn's `<|start_of_role|>`: the adapter is triggered
# by that header, so the question text carries no invocation marker.
CHAT_TEMPLATE = (
    "{%- set ns = namespace(last_user=-1) -%}"
    "{%- for m in messages -%}"
    "{%- if m.role == 'user' -%}{%- set ns.last_user = loop.index0 -%}{%- endif -%}"
    "{%- endfor -%}"
    "{%- for m in messages -%}"
    "{%- if adapter_name is defined and adapter_name == 'decision' and loop.index0 == ns.last_user -%}"
    "<|decision|>"
    "{%- else -%}<|start_of_role|>{%- endif -%}"
    "{{ m.role }}<|end_of_role|>{{ m.content }}<|end_of_text|>\n"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}<|start_of_role|>assistant<|end_of_role|>{%- endif -%}"
)

USER_HEADER = "<|start_of_role|>user<|end_of_role|>"
CONTROL_TOKEN = "<|decision|>"


def make_tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    alphabet = pre_tokenizers.ByteLevel.alphabet()
    vocab = {ch: i for i, ch in enumerate(sorted(alphabet))}
    core = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token=None))
    core.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    core.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=core,
        eos_token="<|end_of_text|>",
        pad_token="<|pad|>",
        unk_token="<|unk|>",
        chat_template=CHAT_TEMPLATE,
    )
    # The role and control tokens, as the real checkpoint's added tokens.
    tok.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS[1:4]})
    return tok


def specs(*, noul_order=("no", "yes"), noul_fallback=None, system_prompt=None, labels="letters"):
    """A `decision_specs` entry shaped like the composer writes it into config.json."""
    return {
        "decision": {
            "activation": "generation",
            "empty_state": "(empty)",
            "invocation_marker": "",
            "labels": labels,
            "messages": [
                {"role": "user", "content": "State:\n{state}"},
                {
                    "role": "user",
                    "content": (
                        "Question:\n{instructions}\n\nOptions:\n{options}\n\nReply with exactly one option label."
                    ),
                },
            ],
            "option_line": "{label}: {text}",
            "option_separator": "\n",
            "question_types": {
                "choice": {"fallback_text": {}, "order": None},
                "noul": {
                    "fallback_text": noul_fallback
                    if noul_fallback is not None
                    else {"no": "No / false", "yes": "Yes / true"},
                    "order": list(noul_order),
                },
                "score": {"fallback_text": {}, "order": None},
            },
            "request_instructions": "reject",
            "system_prompt": system_prompt,
        }
    }


def hf_config(decision_specs=None, *, decision_adapter="decision", adapter_names=("decision",)):
    """The attributes of a granite-switch HF config the plugin reads."""
    return SimpleNamespace(
        adapter_names=list(adapter_names),
        adapter_kinds=["lora"] * len(adapter_names),
        decision_adapter=decision_adapter if decision_specs else None,
        decision_specs=decision_specs,
    )
