# SPDX-License-Identifier: Apache-2.0
"""granite-switch-decision: OpenAI Decisions (`POST /v1/decisions`) and jev system-one
(`POST /v1/systemone`) endpoints for granite-switch's vLLM backend, mounted on the same
server that already serves `/v1/chat/completions`: one engine, one KV cache, one container.

Mostly superseded: Granite Switch now has its own `/v1/systemone` route
(`granite_switch.vllm.structured_decisions`, vLLM 0.32). Use that unless you need `/v1/decisions`,
`choice` questions with more than 26 options, or a vLLM older than 0.32. This plugin is still fixed
and tested for those cases.

See `plugin.py`'s module docstring for the full design. The prompt comes from the checkpoint's
`decision_specs` when it has them (`decision_specs.py`, rendered with granite-switch's own code),
else from `renderer.py` (the published 4.1 adapter's trained prompt convention); `plugin.py` itself
has no knowledge of any specific adapter.
"""

__version__ = "0.2.0"
