# SPDX-License-Identifier: Apache-2.0
"""Checks to run before `vllm serve` starts; `serve.sh` calls this module when
DECISION_SPEECH_INPUT=1 (with speech input off the speech model is never loaded).

Granite Switch's audio processor loads a speech model while the engine profiles memory. The 8b
and 30b checkpoints enable it (`asr_enabled`) without naming a model, so granite-switch falls
back to a default one. The container runs with the Hub offline, so a speech model that is not in
the cache stops the engine deep in startup with a Hub lookup error that does not say what to do.
This check fails earlier and names the cause and the fixes.

    python3 -m granite_switch_decision.preflight /repository
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path

# What vLLM's `audio` extra needs to decode an audio request. Without them the server starts and
# passes /health, then answers every audio request with HTTP 500 "install vllm[audio]".
AUDIO_MODULES = ("av", "scipy", "soundfile", "soxr")
# Test hook: a comma-separated list of the modules to treat as installed (an empty value checks nothing).
_AUDIO_MODULES_ENV = "DECISION_PREFLIGHT_AUDIO_MODULES"

# granite-switch's DEFAULT_ASR_MODEL_ID (0.1.1: granite_switch/vllm/audio/asr.py; later:
# granite_switch/config.py). granite-switch 0.1.1 loaded it when a checkpoint's `asr_model_id` was null, which
# the published 4.1 checkpoints are; the pinned commit refuses a null id. `asr_overrides` restores the
# 0.1.1 behaviour by naming this model, at DEFAULT_ASR_REVISION, which is the revision the `-asr` image bakes
# (Dockerfile ASR_REVISION). tests/test_preflight.py compares both with the Dockerfile and the installed copy.
DEFAULT_ASR_MODEL_ID = "ibm-granite/granite-speech-5.0-470m-turboctc"
DEFAULT_ASR_REVISION = "1dd23f46f6d4e6eae2531982ba2e33220086dd97"
# The image sets these from its ASR_MODEL and ASR_REVISION build arguments.
_ASR_MODEL_ENV = "DECISION_DEFAULT_ASR_MODEL"
_ASR_REVISION_ENV = "DECISION_DEFAULT_ASR_REVISION"

_TRUE = {"1", "ON", "YES", "TRUE"}


def _offline(env: Mapping[str, str]) -> bool:
    return any(env.get(name, "").strip().upper() in _TRUE for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"))


def hub_cache_dir(env: Mapping[str, str]) -> Path:
    """Where huggingface_hub looks for cached models: HF_HUB_CACHE, HUGGINGFACE_HUB_CACHE, then HF_HOME
    (default ~/.cache/huggingface). XDG_CACHE_HOME is not consulted."""
    for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        if env.get(name):
            return Path(env[name])
    home = Path(env["HF_HOME"]) if env.get("HF_HOME") else Path.home() / ".cache" / "huggingface"
    return home / "hub"


def _cached(model_id: str, cache: Path, revision: str | None = None) -> bool:
    if Path(model_id).is_dir():  # a local path, as `asr_model_id` may be
        return True
    snapshots = cache / f"models--{model_id.replace('/', '--')}" / "snapshots"
    if not snapshots.is_dir():
        return False
    if revision:  # a pinned revision needs its own snapshot; no revision loads main
        return (snapshots / revision / "config.json").is_file()
    return any((snap / "config.json").is_file() for snap in snapshots.iterdir())


def _config(model_dir: Path) -> dict:
    config_path = model_dir / "config.json"
    return json.loads(config_path.read_text()) if config_path.is_file() else {}


def _user_overrides(user: str) -> dict:
    if not user.strip():
        return {}
    extra = json.loads(user)
    if not isinstance(extra, dict):
        raise ValueError(f"--hf-overrides must be a JSON object, not {user!r}")
    return extra


def asr_overrides(model_dir: Path, env: Mapping[str, str], user: str = "") -> dict[str, str]:
    """The `--hf-overrides` that give a null `asr_model_id` the speech model granite-switch 0.1.1 fell back
    to, or {}. Only for a checkpoint with speech input that names no model and bundles none; one that names
    its own `asr_model_id`, in its config or in the caller's `user` overrides JSON, is left alone: the fallback
    model and revision are never paired with a model the caller chose."""
    config = _config(model_dir)
    if not config.get("asr_enabled") or config.get("asr_bundled_path") or config.get("asr_model_id"):
        return {}
    if _user_overrides(user).get("asr_model_id"):
        return {}
    return {
        "asr_model_id": env.get(_ASR_MODEL_ENV) or DEFAULT_ASR_MODEL_ID,
        "asr_model_revision": env.get(_ASR_REVISION_ENV) or DEFAULT_ASR_REVISION,
    }


def merged_overrides(model_dir: Path, *, speech_input: bool, user: str, env: Mapping[str, str]) -> dict:
    """Every `--hf-overrides` key serve.sh sets, merged with the caller's own `--hf-overrides` JSON, whose
    values win: speech off, or the speech-model fallback."""
    merged: dict = {"asr_enabled": False} if not speech_input else asr_overrides(model_dir, env, user)
    merged.update(_user_overrides(user))
    return merged


def missing_asr_model(model_dir: Path, env: Mapping[str, str], user: str = "") -> str | None:
    """The speech model the checkpoint needs but the offline cache lacks, or None. Checks the model and
    revision that will be used: the checkpoint's config with the fallback and the caller's `user`
    `--hf-overrides` JSON applied."""
    config_path = model_dir / "config.json"
    if not config_path.is_file():
        return None  # not a local checkpoint directory; vLLM reports that itself
    config = json.loads(config_path.read_text())
    if not config.get("asr_enabled") or not _offline(env):
        return None  # speech input off, or online so the model downloads on first use
    if config.get("asr_bundled_path"):
        return None  # the speech model is bundled inside the checkpoint
    effective = {**config, **merged_overrides(model_dir, speech_input=True, user=user, env=env)}
    if not effective.get("asr_enabled") or effective.get("asr_bundled_path"):
        return None  # the caller switched speech off, or bundled the model
    model_id = effective.get("asr_model_id")
    if not model_id:
        return None
    revision = effective.get("asr_model_revision")
    return None if _cached(model_id, hub_cache_dir(env), revision) else model_id


def missing_audio_modules(model_dir: Path) -> list[str]:
    """The audio libraries a speech-enabled checkpoint needs but this environment lacks."""
    config_path = model_dir / "config.json"
    if not config_path.is_file() or not json.loads(config_path.read_text()).get("asr_enabled"):
        return []  # not a local checkpoint, or speech input is off in it
    required = AUDIO_MODULES
    if _AUDIO_MODULES_ENV in os.environ:
        required = tuple(n for n in os.environ[_AUDIO_MODULES_ENV].split(",") if n)
    return [name for name in required if importlib.util.find_spec(name) is None]


def main(argv: list[str]) -> int:
    if argv[:1] == ["--hf-overrides"]:
        # serve.sh: print the merged --hf-overrides JSON for MODEL_DIR (nothing if there is none).
        if len(argv) != 4 or argv[2] not in ("0", "1"):
            print(
                "usage: python3 -m granite_switch_decision.preflight --hf-overrides MODEL_DIR 0|1 USER_JSON",
                file=sys.stderr,
            )
            return 2
        try:
            merged = merged_overrides(Path(argv[1]), speech_input=argv[2] == "1", user=argv[3], env=os.environ)
        except ValueError as e:  # includes json.JSONDecodeError
            print(f"granite-switch-decision: invalid --hf-overrides: {e}", file=sys.stderr)
            return 2
        if merged:
            print(json.dumps(merged))
        return 0
    if len(argv) not in (1, 2):
        print(
            "usage: python3 -m granite_switch_decision.preflight MODEL_DIR [USER_HF_OVERRIDES_JSON]", file=sys.stderr
        )
        return 2
    user = argv[1] if len(argv) == 2 else ""
    try:
        _user_overrides(user)
    except ValueError as e:  # includes json.JSONDecodeError
        print(f"granite-switch-decision: invalid --hf-overrides: {e}", file=sys.stderr)
        return 2
    modules = missing_audio_modules(Path(argv[0]))
    if modules:
        print(
            "granite-switch-decision: speech input is on, but these audio libraries are not installed: "
            f"{', '.join(modules)}.\n"
            "Without them the server starts and passes /health, then answers every audio request with "
            'HTTP 500 "Please install vllm[audio]". Install vllm[audio] (or granite-switch[audio]) into '
            "this environment, or use a release image, which includes them. "
            "Leave DECISION_SPEECH_INPUT unset or 0 if you do not need audio.",
            file=sys.stderr,
        )
        return 1
    model_id = missing_asr_model(Path(argv[0]), os.environ, user)
    if model_id is None:
        return 0
    print(
        f"granite-switch-decision: this checkpoint enables speech input (asr_enabled in config.json) and needs\n"
        f'the speech model "{model_id}", but the Hub is offline and it is not in the cache at\n'
        f"{hub_cache_dir(os.environ)}. Do one of:\n"
        "  - use an image built with --build-arg WITH_ASR=1, which bakes the model in (if the config pins\n"
        "    asr_model_revision, build with --build-arg ASR_REVISION=<that revision>)\n"
        "  - leave speech input off (DECISION_SPEECH_INPUT unset or 0), which decisions do not need\n"
        "  - mount a cache that holds it and point HF_HUB_CACHE at that directory\n"
        "  - set HF_HUB_OFFLINE=0 so the model can be downloaded at startup",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
