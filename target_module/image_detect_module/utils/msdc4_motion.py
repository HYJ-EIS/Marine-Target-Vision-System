"""Foreground-masked sparse optical flow and camera-compensated prediction for MSDCv4."""
from __future__ import annotations

import cv2
import numpy as np

from .msdc_types import xywh_to_xyxy


def _quarter_gray(frame):
    # Pad odd dimensions so every working pixel spans four original pixels.
    height, width = frame.shape[:2]
    if height % 4 or width % 4:
        frame = cv2.copyMakeBorder(frame, 0, -height % 4, 0, -width % 4, cv2.BORDER_REPLICATE)
    small = cv2.resize(frame, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small


def _background_mask(shape, boxes):
    height, width = shape
    mask = np.full(shape, 255, dtype=np.uint8)
    for box in boxes:
        x1, y1, x2, y2 = xywh_to_xyxy(box) if isinstance(box, dict) else box[:4]
        dx = max(3.0, 0.1 * (x2 - x1))
        dy = max(3.0, 0.1 * (y2 - y1))
        left = max(0, int(np.floor((x1 - dx) / 4)))
        top = max(0, int(np.floor((y1 - dy) / 4)))
        right = min(width, max(0, int(np.ceil((x2 + dx) / 4))))
        bottom = min(height, max(0, int(np.ceil((y2 + dy) / 4))))
        mask[top:bottom, left:right] = 0
    return mask


def _coverage(points, shape):
    height, width = shape
    cells = np.floor(points * [4 / width, 3 / height]).astype(int)
    return len(np.unique(cells, axis=0))


def _estimate(previous, current, corners, mask):
    """Return a reliable previous-to-current transform in original pixels."""
    if corners is None or len(corners) < 20:
        return None
    lk = dict(winSize=(21, 21), maxLevel=3,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    tracked, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, corners, None, **lk)
    if tracked is None:
        return None
    original = corners.reshape(-1, 2)
    tracked = tracked.reshape(-1, 2)
    height, width = mask.shape
    valid = (status.ravel().astype(bool)
             & (tracked[:, 0] >= 0) & (tracked[:, 0] <= width - 1)
             & (tracked[:, 1] >= 0) & (tracked[:, 1] <= height - 1))
    original, tracked = original[valid], tracked[valid]
    pixels = np.rint(tracked).astype(int)
    background = mask[pixels[:, 1], pixels[:, 0]] != 0
    original, tracked = original[background], tracked[background]
    if len(original) < 20:
        return None
    reverse, status, _ = cv2.calcOpticalFlowPyrLK(current, previous, tracked, None, **lk)
    if reverse is None:
        return None
    valid = status.ravel().astype(bool) & (np.linalg.norm(reverse.reshape(-1, 2) - original, axis=1) <= 1)
    src, dst = original[valid], tracked[valid]
    if len(src) < 20:
        return None
    matrix, inliers = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=2, maxIters=2000,
        confidence=0.99, refineIters=10,
    )
    if matrix is None or inliers is None or not np.isfinite(matrix).all():
        return None
    keep = inliers.ravel().astype(bool)
    if keep.sum() < 20 or keep.mean() < 0.6 or not 0.9 <= np.linalg.norm(matrix[:, 0]) <= 1.1:
        return None
    src, dst = src[keep], dst[keep]
    if min(_coverage(src, mask.shape), _coverage(dst, mask.shape)) < 4:
        return None
    residuals = np.linalg.norm(src @ matrix[:, :2].T + matrix[:, 2] - dst, axis=1)
    if np.median(residuals) > 1:
        return None
    matrix[:, 2] *= 4
    return matrix


class CameraMotion:
    """Keep transforms for recent real observations within one reliable motion segment."""

    def __init__(self, max_age=40):
        # Up to three real observations, which can themselves be separated by misses.
        self.window = 3 * max_age + 3
        self.reset()

    def reset(self):
        self.previous_idx = None
        self.previous = None
        self.corners = None
        self.transforms = {}

    def update(self, frame_idx, frame, boxes, *, warp=None):
        """Use live pixels or a frozen {ok, H} record for the incoming frame pair."""
        consecutive = self.previous_idx is not None and frame_idx == self.previous_idx + 1
        matrix = None
        if warp is not None:
            if consecutive and warp["ok"]:
                matrix = np.asarray(warp["H"], dtype=float)
                if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
                    raise ValueError("Invalid cached camera transform")
            self.previous = self.corners = None
        else:
            gray = _quarter_gray(frame)
            mask = _background_mask(gray.shape, boxes)
            if consecutive and self.previous is not None and self.previous.shape == gray.shape:
                matrix = _estimate(self.previous, gray, self.corners, mask)
            self.corners = cv2.goodFeaturesToTrack(
                gray, maxCorners=600, qualityLevel=0.01, minDistance=4, mask=mask, blockSize=3,
            )
            self.previous = gray

        if matrix is None:
            # A missing transform breaks the chain. An identity fallback across
            # this boundary could incorrectly attach a new object to an old ID.
            self.transforms.clear()
            transform = np.eye(3)
        else:
            transform = np.vstack((matrix, [0.0, 0.0, 1.0])) @ self.transforms[self.previous_idx][0]
        self.transforms[frame_idx] = (transform, np.linalg.inv(transform))
        self.transforms.pop(frame_idx - self.window, None)
        self.previous_idx = frame_idx

    def predict(self, history, target):
        """Fit velocity to historical xyxy centers expressed in the target frame."""
        if target not in self.transforms:
            return None
        target_transform = self.transforms[target][0]
        times, points = [], []
        for index, box in history:
            if index not in self.transforms:
                return None
            center = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2, 1.0]
            points.append((target_transform @ self.transforms[index][1] @ center)[:2])
            times.append(index)
        if not times:
            return None
        if len(times) == 1:
            return points[-1]
        offsets = np.asarray(times, dtype=float) - np.mean(times)
        velocity = (offsets @ np.asarray(points)) / (offsets @ offsets)
        return points[-1] + (target - times[-1]) * velocity
