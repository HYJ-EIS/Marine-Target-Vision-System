import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from target_module.image_detect_module.utils.msdc4_motion import CameraMotion


def test_cached_motion_predicts_in_target_coordinates_and_breaks_on_bad_warp():
    motion = CameraMotion()
    step = {"ok": True, "H": [[1, 0, 10], [0, 1, -2]]}
    for index in range(4):
        motion.update(index, None, [], warp=step)
    # Each frame the camera shifts (+10, -2) and the target moves another (+2, +1).
    history = [(0, [0, 0, 4, 4]), (1, [12, -1, 16, 3]), (2, [24, -2, 28, 2])]
    np.testing.assert_allclose(motion.predict(history, 3), [38, -1])
    motion.update(4, None, [], warp={"ok": False})
    assert motion.predict(history, 4) is None
    motion.update(6, None, [], warp=step)
    assert motion.predict([(4, history[-1][1])], 6) is None
    motion.reset()
    assert motion.predict([(6, history[-1][1])], 6) is None


def test_sparse_flow_uses_original_pixel_distances_and_masks_foreground():
    rng = np.random.default_rng(42)
    image = rng.integers(0, 256, (144, 192, 3), dtype=np.uint8)
    image = image.repeat(4, axis=0).repeat(4, axis=1)
    shifted = np.roll(image, 8, axis=1)
    history = [(0, [100, 100, 120, 120])]
    motion = CameraMotion()
    motion.update(0, image, [])
    motion.update(1, shifted, [])
    np.testing.assert_allclose(motion.predict(history, 1), [118, 110], atol=0.5)
    motion.update(2, shifted, [dict(x=0, y=0, w=768, h=576)])
    assert motion.predict(history, 2) is None
