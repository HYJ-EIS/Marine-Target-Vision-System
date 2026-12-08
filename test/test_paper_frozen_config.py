import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from target_module.image_detect_module.paper_config import apply_frozen_paper_config


def _inputs(tmp_path):
    spec = {"class_names": ["USV", "fishship", "UAV"],
            "frozen_parameters": {
                "full_profile": {"MSDC_PREID_LOST_ONLY": True, "MSDC_ASSOC_USE_CENTER_GATE": True,
                                 "MSDC_CANDIDATE_CONFIRM_SCORE": 2.5},
                "baseline_and_detector_config": {"CLASSES": ["USV", "fishship", "UAV"],
                                                 "BYTETRACK_LOST_BUFFER": 40}},
            "variants": [{"name": "paper_no_a", "overrides": {"MSDC_ASSOC_USE_CENTER_GATE": False}}]}
    config = SimpleNamespace(MSDC_PREID_LOST_ONLY=True, MSDC_ASSOC_USE_CENTER_GATE=False, MSDC_CANDIDATE_CONFIRM_SCORE=9.0,
                             CLASSES=["old"], BYTETRACK_LOST_BUFFER=99)
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    return spec, config, path


def test_applies_full_and_baseline_before_registry_without_replacing_dicts(tmp_path):
    spec, config, path = _inputs(tmp_path)
    profile, env = {"stale": 4}, {"stale": "4"}
    profile_alias, env_alias = profile, env
    apply_frozen_paper_config(config, profile, env, path)
    assert config.BYTETRACK_LOST_BUFFER == 40
    assert config.MSDC_CANDIDATE_CONFIRM_SCORE == 2.5
    assert profile_alias == spec["frozen_parameters"]["full_profile"]
    assert env_alias == {"MSDC_PREID_LOST_ONLY": "1", "MSDC_ASSOC_USE_CENTER_GATE": "1", "MSDC_CANDIDATE_CONFIRM_SCORE": "2.5"}
    config.CLASSES.append("other")
    assert spec["class_names"] == ["USV", "fishship", "UAV"]


def test_retired_fields_are_omitted_from_frozen_and_builtin_profiles(tmp_path):
    from target_module.image_detect_module.config import Config, FORMAL_V4_ENV, MSDC_V4_CONFIG

    retired = {
        "MSDC_DEBUG_LOW_DET": False, "MSDC_DEBUG_LOW_DET_OUTPUT_DIR": "/old/debug",
        "MSDC_ENABLE": False, "MSDC_PENDING_RECOVERY_ENABLE": False,
        "MSDC_PENDING_RECOVERY_FRAMES": 2, "MSDC_PENDING_RECOVERY_REQUIRE_CLASS_MATCH": True,
        "MSDC_PENDING_RECOVERY_MAX_LOST_AGE": 40, "MSDC_PENDING_RECOVERY_REMOVED_GUARD_FRAMES": 80,
    }
    spec, config, path = _inputs(tmp_path)
    legacy = copy.deepcopy(spec)
    legacy["frozen_parameters"]["full_profile"].update(retired)
    legacy["variants"][0]["overrides"].update(retired)
    path.write_text(json.dumps(legacy), encoding="utf-8")

    profile, env = {}, {}
    assert apply_frozen_paper_config(config, profile, env, path) == spec
    assert profile == spec["frozen_parameters"]["full_profile"]
    for fields in (vars(Config), MSDC_V4_CONFIG, FORMAL_V4_ENV, env, vars(config)):
        assert retired.keys().isdisjoint(fields)
    assert json.loads(path.read_text(encoding="utf-8")) == legacy


@pytest.mark.parametrize("in_variant", [False, True])
def test_enabled_retired_recovery_requires_historical_tracker(tmp_path, in_variant):
    spec, config, path = _inputs(tmp_path)
    before = vars(config).copy()
    fields = spec["variants"][0]["overrides"] if in_variant else spec["frozen_parameters"]["full_profile"]
    fields["MSDC_PENDING_RECOVERY_ENABLE"] = True
    path.write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(ValueError, match="historical tracker"):
        apply_frozen_paper_config(config, {}, {}, path)
    assert vars(config) == before


@pytest.mark.parametrize("bad", ["unknown", "type", "class_order", "variant_key", "v3_full"])
def test_rejects_incompatible_specs_before_mutating_config(tmp_path, bad):
    spec, config, path = _inputs(tmp_path)
    before = copy.deepcopy(vars(config))
    if bad == "unknown":
        spec["frozen_parameters"]["full_profile"]["MSDC_MISSING"] = True
    elif bad == "type":
        spec["frozen_parameters"]["full_profile"]["MSDC_ASSOC_USE_CENTER_GATE"] = "false"
    elif bad == "v3_full":
        del spec["frozen_parameters"]["full_profile"]["MSDC_PREID_LOST_ONLY"]
    elif bad == "class_order":
        spec["class_names"].reverse()
    else:
        spec["variants"][0]["overrides"] = {"MSDC_NOT_FROZEN": 2}
    path.write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(ValueError):
        apply_frozen_paper_config(config, {}, {}, path)
    assert vars(config) == before
