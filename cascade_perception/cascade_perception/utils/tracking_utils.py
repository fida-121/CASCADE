"""Two-hand association and constant-velocity filtering, independent of ROS.

Positions in metres, timestamps in seconds (observation clock). Predicted
positions are diagnostics, not measurements or protective safety data.
"""
from dataclasses import dataclass
from itertools import product
import numpy as np

VISIBLE, OCCLUDED, LOST = 1, 2, 3


@dataclass
class Detection:
    position: np.ndarray
    handedness: str = 'Unknown'
    confidence: float = 0.0


@dataclass
class Track:
    id: int
    position: np.ndarray
    velocity: np.ndarray
    covariance: np.ndarray  # shared 2x2 position/velocity covariance per axis
    stamp: float
    handedness: str
    confidence: float
    missed: bool = False
    velocity_valid: bool = False


class HandTracker:
    def __init__(self, gate=0.22, lost_timeout=3.0, max_velocity_gap=0.15,
                 ambiguity_margin=0.015, handedness_penalty=0.06,
                 measurement_std=0.02, acceleration_std=3.0,
                 max_tracks=2, lost_history=16, prediction_timeout=0.30,
                 reacquisition_gate=0.40):
        if not (gate > 0 and lost_timeout > 0 and 0 < max_velocity_gap <= lost_timeout
                and ambiguity_margin >= 0 and handedness_penalty >= 0
                and measurement_std > 0 and acceleration_std > 0
                and max_tracks == 2 and lost_history >= 1
                and 0 < prediction_timeout <= lost_timeout
                and reacquisition_gate >= gate):
            raise ValueError('Invalid tracking parameters')
        self.gate = gate
        self.lost_timeout = lost_timeout
        self.prediction_timeout = prediction_timeout
        self.reacquisition_gate = reacquisition_gate
        self.max_velocity_gap = max_velocity_gap
        self.ambiguity_margin = ambiguity_margin
        self.handedness_penalty = handedness_penalty
        self.r = measurement_std**2
        self.q = acceleration_std**2
        self.max_tracks = max_tracks
        self.lost_history = lost_history
        self.tracks = {}
        self.retired = {}
        self.next_id = 1
        self.last_stamp = None
        # Sticky diagnostic: absence after a lost track is not clearance.
        self.unresolved_loss = False

    def _predict(self, track, stamp):
        dt = max(0., stamp - track.stamp)
        f = np.array([[1., dt], [0., 1.]])
        g = np.array([0.5*dt*dt, dt])
        cov = f @ track.covariance @ f.T + self.q * np.outer(g, g)
        return track.position + dt*track.velocity, cov

    def _new_track(self, detection, stamp):
        t = Track(self.next_id, detection.position.copy(), np.zeros(3),
                  np.diag([self.r, 1.0]), stamp,
                  detection.handedness, detection.confidence)
        self.next_id += 1
        self.tracks[t.id] = t
        return t

    def _retire(self, track_id):
        t = self.tracks.pop(track_id)
        t.missed = True
        t.velocity_valid = False
        self.retired[track_id] = t
        while len(self.retired) > self.lost_history:
            del self.retired[next(iter(self.retired))]
        self.unresolved_loss = True

    def retire_all(self):
        for tid in list(self.tracks):
            self._retire(tid)

    def mark_missing(self):
        for t in self.tracks.values():
            t.missed = True
            t.velocity_valid = False

    def _update_track(self, t, d, stamp):
        dt = stamp - t.stamp
        if t.missed or dt > self.max_velocity_gap or dt < 0.001:
            # A reacquisition does not provide a trustworthy instantaneous velocity.
            t.position = d.position.copy()
            t.velocity = np.zeros(3)
            t.covariance = np.diag([self.r, 1.0])
            t.velocity_valid = False
        else:
            pred, cov = self._predict(t, stamp)
            gain = cov[:, 0] / (cov[0, 0] + self.r)
            innovation = d.position - pred
            t.position = pred + gain[0]*innovation
            t.velocity = t.velocity + gain[1]*innovation
            # Joseph form for numerical stability.
            a = np.eye(2) - np.outer(gain, [1., 0.])
            t.covariance = a @ cov @ a.T + self.r*np.outer(gain, gain)
            t.velocity_valid = bool(np.isfinite(t.velocity).all())
        if d.handedness in ('Left', 'Right') and (
                t.handedness == 'Unknown' or d.confidence >= t.confidence or
                d.handedness == t.handedness):
            t.handedness = d.handedness
            t.confidence = d.confidence
        t.stamp = stamp
        t.missed = False

    def step(self, detections, stamp, observation_valid=True):
        """Return mapping detection-index -> Track, and uncertainty flag.

        A None detection means a visible hand without trustworthy palm depth.
        Missing/ambiguous tracks are never added to the measured output.
        """
        if not np.isfinite(stamp) or stamp <= 0:
            self.mark_missing()
            return {}, True
        if self.last_stamp is not None and stamp <= self.last_stamp:
            # Reject duplicates/out-of-order stamps rather than differentiating them.
            self.mark_missing()
            return {}, True
        self.last_stamp = stamp
        for tid, t in list(self.tracks.items()):
            if stamp - t.stamp > self.lost_timeout:
                self._retire(tid)
        if not observation_valid or len(detections) > 2:
            self.mark_missing()
            return {}, True
        valid = {i: d for i, d in enumerate(detections)
                 if d is not None and np.isfinite(d.position).all()}
        costs = {}
        # Limit extrapolation even for association. After the prediction horizon,
        # compare with the last measured/filtered location, not a runaway model.
        predictions = {tid: self._predict(t, stamp)[0]
                       if stamp - t.stamp <= self.prediction_timeout else t.position
                       for tid, t in self.tracks.items()}
        for i, d in valid.items():
            for tid, t in self.tracks.items():
                dist = float(np.linalg.norm(d.position - predictions[tid]))
                mismatch = (d.handedness in ('Left', 'Right') and
                            t.handedness in ('Left', 'Right') and
                            d.handedness != t.handedness and
                            min(d.confidence, t.confidence) >= .75)
                same_label = (d.handedness in ('Left', 'Right') and
                              d.handedness == t.handedness and
                              min(d.confidence, t.confidence) >= .80)
                # A confident matching handedness permits a wider gate on
                # reacquisition. Never use that wider gate for a conflicting
                # or unknown identity. Handedness is still not a unique ID.
                if t.missed or stamp - t.stamp > self.max_velocity_gap:
                    dist = min(dist, float(np.linalg.norm(d.position - t.position)))
                    limit = self.reacquisition_gate if same_label else self.gate
                else:
                    limit = self.gate
                if dist > limit:
                    continue
                costs[i, tid] = dist + (self.handedness_penalty if mismatch else 0.)
        # Exact global one-to-one assignment, at most two detections and two
        # retained tracks: <=9 combinations, no external tracking dependency.
        indices = list(valid)
        choices = [[None] + [tid for tid in self.tracks if (i, tid) in costs]
                   for i in indices]
        candidates = []
        for assignment in product(*choices):
            used = [tid for tid in assignment if tid is not None]
            if len(used) != len(set(used)):
                continue
            cost = sum(costs[i, tid] for i, tid in zip(indices, assignment)
                       if tid is not None)
            candidates.append((len(used), cost, assignment))
        candidates.sort(key=lambda c: (-c[0], c[1]))
        best = candidates[0]
        near = [c[2] for c in candidates if c[0] == best[0]
                and c[1] <= best[1] + self.ambiguity_margin]
        ambiguous = {i for j, i in enumerate(indices)
                     if len({a[j] for a in near}) > 1}
        assigned = {}
        used = set()
        # Do not create a new identity while a retained identity is unmatched.
        # A second hand can be born only after all existing tracks have been
        # unambiguously associated in this observation.
        matched_existing = {tid for i, tid in zip(indices, best[2])
                            if tid is not None and i not in ambiguous}
        allow_birth = matched_existing == set(self.tracks)
        for i, tid in zip(indices, best[2]):
            if i in ambiguous:
                continue
            if tid is not None:
                t = self.tracks[tid]
                self._update_track(t, valid[i], stamp)
            else:
                # Do not spawn a competing identity when an existing track
                # could plausibly explain this observation.
                if (not allow_birth or any(j == i for j, _ in costs)
                        or len(self.tracks) >= self.max_tracks):
                    continue
                t = self._new_track(valid[i], stamp)
            assigned[i] = t
            used.add(t.id)
        for tid, t in self.tracks.items():
            if tid not in used:
                t.missed = True
                t.velocity_valid = False
        uncertain = (len(assigned) != len(detections) or
                     any(t.missed for t in self.tracks.values()) or self.unresolved_loss)
        return assigned, uncertain

    def statuses(self, stamp, allow_prediction=True):
        """Yield (track, state, predicted XYZ or None, position std in m)."""
        for t in self.tracks.values():
            state = OCCLUDED if t.missed else VISIBLE
            prediction = None
            std = float('nan')
            if state == OCCLUDED and allow_prediction and 0 <= stamp-t.stamp <= self.prediction_timeout:
                prediction, cov = self._predict(t, stamp)
                std = float(np.sqrt(max(0., cov[0, 0])))
            yield t, state, prediction, std
        for t in self.retired.values():
            yield t, LOST, None, float('nan')
