"""Reconcile newly allocated public IDs with previously emitted LOST tracks."""
from collections import Counter, deque

import numpy as np

from .msdc4_motion import CameraMotion
from .msdc_types import TrackState


class LostIdentityRecovery:
    def __init__(self, max_age):
        self.max_age = max_age
        self.camera = CameraMotion(max_age)
        self.history = {}
        self.birth = {}
        self.published = set()

    def mark_published(self, tracks, boxes):
        visible = {box["track_id"] for box in boxes}
        self.published.update(
            (t.gid, t.public_id) for t in tracks
            if t.state == TrackState.ACTIVE and t.public_id in visible
        )

    def _consistent(self, source, candidate, frame_idx):
        history = self.history[source.gid]
        last_frame, last_box = history[-1]
        if self.birth[candidate.gid] - last_frame < 2 or frame_idx - last_frame > self.max_age:
            return False
        diagonal = max(1.0, np.linalg.norm(last_box[2:] - last_box[:2]))
        for index, box in self.history[candidate.gid]:
            prediction = self.camera.predict(history, index)
            center = (box[:2] + box[2:]) / 2
            if prediction is None or np.linalg.norm(prediction - center) > diagonal:
                return False
        return True

    def matches(self, tracks, frame_idx, first_unused):
        """Resolve all claims together so iteration order cannot break a tie."""
        retained = {t.gid for t in tracks}
        for gid in self.history.keys() - retained:
            del self.history[gid], self.birth[gid]
        self.published.intersection_update((t.gid, t.public_id) for t in tracks)
        for track in tracks:
            if track.last_real_det_frame != frame_idx or track.last_real_det_box is None:
                continue
            self.birth.setdefault(track.gid, frame_idx)
            history = self.history.setdefault(track.gid, deque(maxlen=3))
            history.append((frame_idx, np.array(track.last_real_det_box, dtype=float).reshape(4)))

        sources = [
            t for t in tracks if t.state == TrackState.LOST
            and (t.gid, t.public_id) in self.published and t.gid in self.history
        ]
        claims = Counter()
        proposals = []
        for candidate in tracks:
            if (candidate.state != TrackState.ACTIVE or candidate.public_id is None
                    or candidate.public_id < first_unused):
                continue
            frames = [index for index, _ in self.history.get(candidate.gid, ())]
            if frames != [frame_idx - 2, frame_idx - 1, frame_idx]:
                continue
            possible = [s for s in sources if self._consistent(s, candidate, frame_idx)]
            claims.update(s.gid for s in possible)
            if len(possible) == 1:
                proposals.append((possible[0], candidate))
        return [(s, c) for s, c in proposals if claims[s.gid] == 1]
