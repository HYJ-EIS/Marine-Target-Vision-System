import numpy as np
import pytest

from target_module.image_detect_module.config import MSDC_V4_CONFIG
from target_module.image_detect_module.utils.lifecycle_tracker import MSDCLifecycleTracker
from target_module.image_detect_module.utils.msdc_types import TrackState
from target_module.image_detect_module.utils.tracking_update import lifecycle_config


def test_video_and_mot_default_to_the_formal_v4_profile(monkeypatch):
    import sys
    import video_main
    from tools.evaluation import export_mot_results

    monkeypatch.setattr(sys, "argv", ["export_mot_results.py", "--input", "sample.mp4"])
    assert video_main._resolve_tracker_type("") == export_mot_results.parse_args().tracker == "msdc_v4"
    for selector in ("msdc_v4", "msdc_elt"):
        config = lifecycle_config(selector)
        assert {key: getattr(config, key) for key in MSDC_V4_CONFIG} == MSDC_V4_CONFIG


def box(x, width=10, score=0.95):
    return {"x": x, "y": 10, "w": width, "h": 10, "confidence": score, "class": "UAV"}


def step(tracker, index, high, *, low=None, shift=0, reliable=True):
    warp = {"ok": reliable, "H": [[1, 0, shift], [0, 1, 0]]}
    return tracker.update(np.zeros((1, 1, 3), np.uint8), index, "visible", high,
                          high if low is None else low, warp=warp)


@pytest.mark.parametrize("reliable, expected_id", [(True, 1), (False, 2)])
def test_v4_reuses_only_a_published_id_with_continuous_motion(tmp_path, reliable, expected_id):
    tracker = MSDCLifecycleTracker(lifecycle_config("msdc_v4"), debug_dir=tmp_path)
    tracker.enable_paper_logging(tmp_path / "paper", "sample", "msdc_v4")
    for index in range(3):
        output = step(tracker, index, [box(10)])
    assert output[0]["track_id"] == 1
    step(tracker, 3, [], shift=400, reliable=reliable)
    for index in range(4, 7):
        step(tracker, index, [])
    for index in range(7, 10):
        output = step(tracker, index, [box(410)])
    assert [b["track_id"] for b in output] == [expected_id]
    assert tracker.evidence_updater.next_public_id == 3
    assert tracker.last_events[-1].extra["public_id"] == expected_id
    assert tracker.evidence_updater.last_paper_trace["events"][-1]["public_id"] == expected_id
    tracker.reset()
    assert not tracker.evidence_updater.identity_recovery.published
    assert not tracker.evidence_updater.identity_recovery.camera.transforms


def test_retired_source_cannot_claim_a_new_id_even_with_matching_motion(tmp_path):
    tracker = MSDCLifecycleTracker(lifecycle_config("msdc_v4"), debug_dir=tmp_path)
    for index in range(3):
        step(tracker, index, [box(10)])
    for index in range(3, 7):
        step(tracker, index, [], shift=400 if index == 3 else 0)
    source = tracker.tracks[0]
    assert source.state == TrackState.LOST
    source.state = TrackState.REMOVED
    source.retired_signature = {"removed_frame_idx": 6, "skip_removed_guard": True}
    for index in range(7, 10):
        output = step(tracker, index, [box(410)])
    assert [b["track_id"] for b in output] == [2]


def test_competing_candidates_keep_separate_ids(tmp_path):
    tracker = MSDCLifecycleTracker(lifecycle_config("msdc_v4"), debug_dir=tmp_path)
    for index in range(3):
        step(tracker, index, [box(10, width=180)])
    for index in range(3, 7):
        step(tracker, index, [], shift=500 if index == 3 else 0)
    for index in range(7, 10):
        output = step(tracker, index, [box(530), box(660)])
    assert {b["track_id"] for b in output} == {2, 3}


def test_v4_three_hits_and_matched_low_update(tmp_path):
    assert MSDC_V4_CONFIG["MSDC_CONFIRM_MIN_REAL_DET_HITS"] == 3
    tracker = MSDCLifecycleTracker(lifecycle_config("msdc_v4"), debug_dir=tmp_path)
    assert not step(tracker, 0, [box(10, width=2)])
    assert not step(tracker, 1, [box(10, width=2)])
    assert step(tracker, 2, [box(10, width=2)])[0]["track_id"] == 1
    output = step(tracker, 3, [], low=[box(11, width=2, score=0.4)])
    assert output[0]["x"] == 11
    assert tracker.tracks[0].velocity == [1, 0]
