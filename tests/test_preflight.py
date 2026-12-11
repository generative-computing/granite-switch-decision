# SPDX-License-Identifier: Apache-2.0
"""No-GPU checks for preflight.py, the speech-model check `serve.sh` runs before `vllm serve`.

python3 -m pytest tests/test_preflight.py -v --tb=short
"""

import importlib.util
import json
import re
from pathlib import Path

import pytest

from granite_switch_decision import preflight

DEFAULT = preflight.DEFAULT_ASR_MODEL_ID


def _checkpoint(tmp_path: Path, **config) -> Path:
    model_dir = tmp_path / "model"
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text(json.dumps(config))
    return model_dir


def _cache_model(cache: Path, model_id: str, with_config: bool = True, revision: str = "abc123") -> None:
    snap = cache / f"models--{model_id.replace('/', '--')}" / "snapshots" / revision
    snap.mkdir(parents=True)
    if with_config:
        (snap / "config.json").write_text("{}")


def _offline(cache: Path) -> dict[str, str]:
    return {"HF_HUB_OFFLINE": "1", "HF_HUB_CACHE": str(cache)}


def test_no_config_json_is_not_checked(tmp_path):
    assert preflight.missing_asr_model(tmp_path, _offline(tmp_path / "cache")) is None


def test_speech_input_disabled_needs_nothing(tmp_path):
    model_dir = _checkpoint(tmp_path, asr_enabled=False, asr_model_id=None)
    assert preflight.missing_asr_model(model_dir, _offline(tmp_path / "cache")) is None


def test_online_will_download_so_nothing_is_missing(tmp_path):
    model_dir = _checkpoint(tmp_path, asr_enabled=True, asr_model_id=DEFAULT)
    assert preflight.missing_asr_model(model_dir, {"HF_HUB_CACHE": str(tmp_path / "cache")}) is None


def test_offline_with_default_model_missing_names_the_default(tmp_path):
    model_dir = _checkpoint(tmp_path, asr_enabled=True, asr_model_id=DEFAULT)
    assert preflight.missing_asr_model(model_dir, _offline(tmp_path / "cache")) == DEFAULT


def test_offline_with_named_model_missing_names_that_model(tmp_path):
    model_dir = _checkpoint(tmp_path, asr_enabled=True, asr_model_id="acme/speech-1")
    assert preflight.missing_asr_model(model_dir, _offline(tmp_path / "cache")) == "acme/speech-1"


def test_offline_with_model_cached_passes(tmp_path):
    cache = tmp_path / "cache"
    _cache_model(cache, DEFAULT)
    model_dir = _checkpoint(tmp_path, asr_enabled=True, asr_model_id=DEFAULT)
    assert preflight.missing_asr_model(model_dir, _offline(cache)) is None


def test_cache_entry_without_a_snapshot_config_counts_as_missing(tmp_path):
    cache = tmp_path / "cache"
    _cache_model(cache, DEFAULT, with_config=False)
    model_dir = _checkpoint(tmp_path, asr_enabled=True, asr_model_id=DEFAULT)
    assert preflight.missing_asr_model(model_dir, _offline(cache)) == DEFAULT


def test_a_pinned_revision_needs_its_own_snapshot(tmp_path):
    """granite-switch's composer writes asr_model_revision; main's snapshot is not that revision."""
    cache = tmp_path / "cache"
    _cache_model(cache, DEFAULT, revision="aaa111")
    model_dir = _checkpoint(tmp_path, asr_enabled=True, asr_model_id=DEFAULT, asr_model_revision="bbb222")
    assert preflight.missing_asr_model(model_dir, _offline(cache)) == DEFAULT
    _cache_model(cache, DEFAULT, revision="bbb222")
    assert preflight.missing_asr_model(model_dir, _offline(cache)) is None


BAKED_REVISION = "1dd23f46f6d4e6eae2531982ba2e33220086dd97"  # the -asr image's ASR_REVISION (Dockerfile)


def test_the_baked_defaults_match_the_dockerfile():
    dockerfile = (Path(__file__).parent.parent / "Dockerfile").read_text()
    assert f"ARG ASR_MODEL={DEFAULT}\n" in dockerfile
    assert f"ARG ASR_REVISION={preflight.DEFAULT_ASR_REVISION}\n" in dockerfile
    assert preflight.DEFAULT_ASR_REVISION == BAKED_REVISION


@pytest.mark.parametrize("config", [{"asr_enabled": True}, {"asr_enabled": True, "asr_model_id": None}])
def test_a_null_asr_model_id_falls_back_to_the_baked_model_like_granite_switch_0_1_1(tmp_path, config):
    """0.1.1 used the default speech model for a null id; the pinned granite-switch refuses it, so serve.sh
    names the same model, at the revision the -asr image bakes."""
    model_dir = _checkpoint(tmp_path, **config)
    assert preflight.asr_overrides(model_dir, {}) == {"asr_model_id": DEFAULT, "asr_model_revision": BAKED_REVISION}


def test_a_checkpoint_that_names_its_own_speech_model_is_left_alone(tmp_path):
    model_dir = _checkpoint(tmp_path, asr_enabled=True, asr_model_id="acme/speech-1", asr_model_revision=None)
    assert preflight.asr_overrides(model_dir, {}) == {}
    local = _checkpoint(tmp_path / "x", asr_enabled=True, asr_model_id=None, asr_bundled_path="asr")
    assert preflight.asr_overrides(local, {}) == {}
    off = _checkpoint(tmp_path / "y", asr_enabled=False, asr_model_id=None)
    assert preflight.asr_overrides(off, {}) == {}


def test_the_fallback_follows_the_images_build_arguments(tmp_path):
    env = {"DECISION_DEFAULT_ASR_MODEL": "acme/speech-2", "DECISION_DEFAULT_ASR_REVISION": "feed" * 10}
    model_dir = _checkpoint(tmp_path, asr_enabled=True, asr_model_id=None)
    assert preflight.asr_overrides(model_dir, env) == {
        "asr_model_id": "acme/speech-2",
        "asr_model_revision": "feed" * 10,
    }


def test_the_fallback_model_is_checked_in_the_offline_cache_at_the_baked_revision(tmp_path):
    cache = tmp_path / "cache"
    model_dir = _checkpoint(tmp_path, asr_enabled=True, asr_model_id=None, asr_model_revision=None)
    assert preflight.missing_asr_model(model_dir, _offline(cache)) == DEFAULT
    _cache_model(cache, DEFAULT, revision="other")
    assert preflight.missing_asr_model(model_dir, _offline(cache)) == DEFAULT  # not the baked revision
    _cache_model(cache, DEFAULT, revision=BAKED_REVISION)
    assert preflight.missing_asr_model(model_dir, _offline(cache)) is None


@pytest.mark.parametrize(
    ("user", "expected"),
    [
        ('{"asr_model_id": "acme/speech-1"}', {"asr_model_id": "acme/speech-1"}),
        (
            '{"asr_model_id": "acme/speech-1", "asr_model_revision": "r1"}',
            {"asr_model_id": "acme/speech-1", "asr_model_revision": "r1"},
        ),
        ("", {"asr_model_id": DEFAULT, "asr_model_revision": BAKED_REVISION}),
    ],
    ids=["caller-id-only", "caller-id-and-revision", "no-caller-id"],
)
def test_a_callers_asr_model_id_is_never_paired_with_the_baked_revision(tmp_path, user, expected):
    model_dir = _checkpoint(tmp_path, asr_enabled=True, asr_model_id=None, asr_model_revision=None)
    merged = preflight.merged_overrides(model_dir, speech_input=True, user=user, env={})
    assert merged == expected


def test_preflight_checks_the_model_and_revision_that_will_be_used(tmp_path):
    cache = tmp_path / "cache"
    _cache_model(cache, DEFAULT, revision=BAKED_REVISION)  # the baked model is there, the caller's is not
    model_dir = _checkpoint(tmp_path, asr_enabled=True, asr_model_id=None, asr_model_revision=None)
    env = _offline(cache)
    assert preflight.missing_asr_model(model_dir, env) is None
    assert preflight.missing_asr_model(model_dir, env, '{"asr_model_id": "acme/speech-1"}') == "acme/speech-1"
    _cache_model(cache, "acme/speech-1", revision="r1")
    # Their id with no revision loads main, which any cached snapshot serves.
    assert preflight.missing_asr_model(model_dir, env, '{"asr_model_id": "acme/speech-1"}') is None
    both = '{"asr_model_id": "acme/speech-1", "asr_model_revision": "r2"}'
    assert preflight.missing_asr_model(model_dir, env, both) == "acme/speech-1"


def test_main_takes_the_callers_overrides_into_the_check(tmp_path, monkeypatch, capsys):
    cache = tmp_path / "cache"
    _cache_model(cache, DEFAULT, revision=BAKED_REVISION)
    model_dir = _checkpoint(tmp_path, asr_enabled=True, asr_model_id=None, asr_model_revision=None)
    monkeypatch.setenv("DECISION_PREFLIGHT_AUDIO_MODULES", "")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    assert preflight.main([str(model_dir), '{"asr_model_id": "acme/speech-1"}']) == 1
    assert "acme/speech-1" in capsys.readouterr().err
    assert preflight.main([str(model_dir), "not json"]) == 2


def test_main_passes_a_published_style_checkpoint_against_the_baked_cache(tmp_path, monkeypatch, capsys):
    cache = tmp_path / "cache"
    _cache_model(cache, DEFAULT, revision=BAKED_REVISION)
    model_dir = _checkpoint(tmp_path, asr_enabled=True, asr_model_id=None, asr_model_revision=None)
    monkeypatch.setenv("DECISION_PREFLIGHT_AUDIO_MODULES", "")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    assert preflight.main([str(model_dir)]) == 0
    assert capsys.readouterr().err == ""


def test_hf_overrides_merges_speech_off_the_fallback_and_the_users_own(tmp_path, capsys):
    null_id = _checkpoint(tmp_path, asr_enabled=True, asr_model_id=None)
    fallback = {"asr_model_id": DEFAULT, "asr_model_revision": BAKED_REVISION}
    assert preflight.merged_overrides(null_id, speech_input=False, user="", env={}) == {"asr_enabled": False}
    assert preflight.merged_overrides(null_id, speech_input=True, user="", env={}) == fallback
    assert preflight.merged_overrides(null_id, speech_input=True, user='{"max_position_embeddings": 9}', env={}) == {
        **fallback,
        "max_position_embeddings": 9,
    }
    # The user's own value for the same key wins.
    assert preflight.merged_overrides(null_id, speech_input=False, user='{"asr_enabled": true}', env={}) == {
        "asr_enabled": True
    }
    named = _checkpoint(tmp_path / "n", asr_enabled=True, asr_model_id="acme/speech-1")
    assert preflight.merged_overrides(named, speech_input=True, user="", env={}) == {}
    with pytest.raises(ValueError, match="JSON object"):
        preflight.merged_overrides(named, speech_input=True, user="[1]", env={})


def test_a_bundled_speech_model_needs_no_id_or_cache(tmp_path):
    model_dir = _checkpoint(tmp_path, asr_enabled=True, asr_model_id=None, asr_bundled_path="asr")
    assert preflight.asr_overrides(model_dir, {}) == {}
    assert preflight.missing_asr_model(model_dir, _offline(tmp_path / "cache")) is None


def test_local_path_model_passes(tmp_path):
    local = tmp_path / "speech"
    local.mkdir()
    model_dir = _checkpoint(tmp_path, asr_enabled=True, asr_model_id=str(local))
    assert preflight.missing_asr_model(model_dir, _offline(tmp_path / "cache")) is None


def test_transformers_offline_also_counts_as_offline(tmp_path):
    model_dir = _checkpoint(tmp_path, asr_enabled=True, asr_model_id=DEFAULT)
    env = {"TRANSFORMERS_OFFLINE": "true", "HF_HUB_CACHE": str(tmp_path / "cache")}
    assert preflight.missing_asr_model(model_dir, env) == DEFAULT


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"HF_HUB_CACHE": "/a", "HF_HOME": "/b"}, Path("/a")),
        ({"HUGGINGFACE_HUB_CACHE": "/c", "HF_HOME": "/b"}, Path("/c")),
        ({"HF_HOME": "/b"}, Path("/b/hub")),
    ],
)
def test_hub_cache_dir_follows_huggingface_hub_precedence(env, expected):
    assert preflight.hub_cache_dir(env) == expected


def test_main_exits_1_and_says_what_to_do(tmp_path, monkeypatch, capsys):
    model_dir = _checkpoint(tmp_path, asr_enabled=True, asr_model_id=DEFAULT)
    monkeypatch.setenv("DECISION_PREFLIGHT_AUDIO_MODULES", "")  # this test is about the speech model
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "cache"))
    assert preflight.main([str(model_dir)]) == 1
    err = capsys.readouterr().err
    assert DEFAULT in err
    assert str(tmp_path / "cache") in err
    assert "WITH_ASR=1" in err
    assert "DECISION_SPEECH_INPUT" in err
    assert "HF_HUB_OFFLINE=0" in err


def test_audio_modules_missing_are_named_when_speech_is_on(tmp_path, monkeypatch):
    model_dir = _checkpoint(tmp_path, asr_enabled=True)
    monkeypatch.setattr(
        preflight.importlib.util, "find_spec", lambda name: None if name in {"av", "soxr"} else object()
    )
    assert preflight.missing_audio_modules(model_dir) == ["av", "soxr"]


def test_audio_modules_are_not_checked_when_the_checkpoint_has_speech_off(tmp_path, monkeypatch):
    model_dir = _checkpoint(tmp_path, asr_enabled=False)
    monkeypatch.setattr(preflight.importlib.util, "find_spec", lambda name: None)
    assert preflight.missing_audio_modules(model_dir) == []


def test_audio_modules_are_not_checked_without_a_local_config(tmp_path, monkeypatch):
    monkeypatch.setattr(preflight.importlib.util, "find_spec", lambda name: None)
    assert preflight.missing_audio_modules(tmp_path) == []


def test_main_exits_1_and_names_the_missing_audio_libraries(tmp_path, monkeypatch, capsys):
    model_dir = _checkpoint(tmp_path, asr_enabled=True, asr_model_id=DEFAULT)
    cache = tmp_path / "cache"
    _cache_model(cache, DEFAULT)  # the speech model is fine; only the libraries are missing
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(preflight.importlib.util, "find_spec", lambda name: None if name == "soundfile" else object())
    assert preflight.main([str(model_dir)]) == 1
    err = capsys.readouterr().err
    assert "soundfile" in err
    assert "HTTP 500" in err
    assert "vllm[audio]" in err


def test_main_exits_0_quietly_when_nothing_is_missing(tmp_path, monkeypatch, capsys):
    model_dir = _checkpoint(tmp_path, asr_enabled=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert preflight.main([str(model_dir)]) == 0
    assert capsys.readouterr().err == ""


def test_main_rejects_wrong_arguments(capsys):
    assert preflight.main([]) == 2
    assert "usage" in capsys.readouterr().err


def test_default_matches_the_installed_granite_switch():
    """The constant is copied from granite-switch; fail if the installed copy has moved on.
    0.1.1 defines it in vllm/audio/asr.py, later commits in config.py."""
    spec = importlib.util.find_spec("granite_switch")
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("granite-switch is not installed")
    root = Path(next(iter(spec.submodule_search_locations)))
    sources = [path for path in (root / "vllm" / "audio" / "asr.py", root / "config.py") if path.is_file()]
    if not sources:
        pytest.skip("this granite-switch has neither vllm/audio/asr.py nor config.py")
    pattern = re.compile(r'^DEFAULT_ASR_MODEL_ID\s*=\s*"([^"]+)"', re.MULTILINE)
    found = next((m for path in sources if (m := pattern.search(path.read_text()))), None)
    assert found, "DEFAULT_ASR_MODEL_ID not found in granite-switch's asr.py or config.py"
    assert found.group(1) == DEFAULT
