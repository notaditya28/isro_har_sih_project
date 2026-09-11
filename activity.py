"""Human activity recognition for the cube-stacking experiment.

Recognises what the *operator* is doing, not just what the cubes look like:
reach, grasp, transport, place, retract, idle. Each hand runs its own state
machine driven by hand-to-cube distance and cube motion, so the output is an
explainable action timeline rather than a black-box clip label -- which is
what a mission-critical assistant needs in order to justify what it reports.

No training data is required. Distances are expressed in cube widths and
speeds in cube widths per second, so the rules transfer across the differing
camera distances, resolutions and frame rates in the corpus.
"""

from collections import deque
from dataclasses import dataclass, field

IDLE = "idle"
REACH = "reach"
GRASP = "grasp"
TRANSPORT = "transport"
PLACE = "place"
RETRACT = "retract"

ACTIONS = (IDLE, REACH, GRASP, TRANSPORT, PLACE, RETRACT)


@dataclass(frozen=True)
class Hand:
    x: float
    y: float
    label: str = "right"
    conf: float = 1.0


@dataclass
class ActivityParams:
    """Radii are in cube widths, speeds in cube widths per second."""
    r_near: float = 2.0        # close enough to count as reaching for a cube
    r_grasp: float = 0.75      # hand effectively on the cube
    v_move: float = 0.8        # cube is being carried
    v_still: float = 0.25      # cube has come to rest
    still_frames: int = 3      # frames at rest before a place is committed
    smooth: int = 3            # frames of position history used for velocity


@dataclass
class ActionSegment:
    action: str
    cube: str
    hand: str
    start: int
    end: int

    @property
    def frames(self):
        return self.end - self.start + 1

    def __str__(self):
        tail = f" [{self.cube}]" if self.cube else ""
        return f"f{self.start:05d}-{self.end:05d} {self.hand:<5} {self.action}{tail}"


class _CubeMotion:
    """Smoothed per-cube speed, in cube widths per second."""

    def __init__(self, smooth):
        self.hist = {}
        self.smooth = smooth

    def update(self, cubes, t):
        speeds = {}
        for c in cubes:
            h = self.hist.setdefault(c.name, deque(maxlen=self.smooth + 1))
            h.append((t, c.x, c.y, c.w))
            if len(h) < 2:
                speeds[c.name] = 0.0
                continue
            (t0, x0, y0, _), (t1, x1, y1, w1) = h[0], h[-1]
            dt = t1 - t0
            if dt <= 0 or w1 <= 0:
                speeds[c.name] = 0.0
            else:
                travel = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
                speeds[c.name] = travel / w1 / dt
        return speeds


class _HandState:
    """One hand's progress through reach -> grasp -> transport -> place."""

    def __init__(self, label, params):
        self.label = label
        self.p = params
        self.action = IDLE
        self.cube = None
        self.since = 0
        self.still = 0
        self.prev_dist = None

    def step(self, hand, cubes, speeds, frame):
        p = self.p
        if hand is None or not cubes:
            return self._to(IDLE, None, frame)

        def dist(c):
            w = c.w if c.w > 0 else 1.0
            return (((hand.x - c.x) ** 2 + (hand.y - c.y) ** 2) ** 0.5) / w

        near = min(cubes, key=dist)
        d = dist(near)
        # Once engaged, stay with the held cube rather than whichever is
        # nearest: a carried cube passes close over the ones on the table.
        held = next((c for c in cubes if c.name == self.cube), None)
        if self.action in (GRASP, TRANSPORT, PLACE) and held is not None:
            near, d = held, dist(held)

        speed = speeds.get(near.name, 0.0)
        approaching = self.prev_dist is not None and d < self.prev_dist - 1e-6
        self.prev_dist = d

        if self.action in (IDLE, REACH, RETRACT):
            if d <= p.r_grasp:
                return self._to(GRASP, near.name, frame)
            if d <= p.r_near and approaching:
                return self._to(REACH, near.name, frame)
            if d > p.r_near and self.action in (REACH, RETRACT):
                return self._to(IDLE, None, frame)
            return self._to(self.action, self.cube, frame)

        if self.action == GRASP:
            if speed >= p.v_move:
                return self._to(TRANSPORT, self.cube, frame)
            if d > p.r_near:
                return self._to(RETRACT, self.cube, frame)
            return self._to(GRASP, self.cube, frame)

        if self.action == TRANSPORT:
            self.still = self.still + 1 if speed <= p.v_still else 0
            if self.still >= p.still_frames:
                self.still = 0
                return self._to(PLACE, self.cube, frame)
            if d > p.r_near:                      # cube slipped or was dropped
                return self._to(RETRACT, self.cube, frame)
            return self._to(TRANSPORT, self.cube, frame)

        if self.action == PLACE:
            if d > p.r_grasp:
                return self._to(RETRACT, self.cube, frame)
            if speed >= p.v_move:                 # picked straight back up
                return self._to(TRANSPORT, self.cube, frame)
            return self._to(PLACE, self.cube, frame)

        return self._to(IDLE, None, frame)

    def _to(self, action, cube, frame):
        if action != self.action or cube != self.cube:
            self.action, self.cube, self.since = action, cube, frame
        return self.action, self.cube


@dataclass
class ActivityRecognizer:
    """Turns per-frame hands plus cube detections into an action timeline."""

    params: ActivityParams = field(default_factory=ActivityParams)
    fps: float = 30.0
    segments: list = field(default_factory=list)
    _hands: dict = field(default_factory=dict)
    _motion: object = None
    _open: dict = field(default_factory=dict)

    def __post_init__(self):
        self._motion = _CubeMotion(self.params.smooth)

    def update(self, hands, cubes, frame):
        """hands: iterable of Hand. cubes: iterable of stack_verifier.Detection."""
        t = frame / self.fps if self.fps else float(frame)
        cubes = list(cubes)
        speeds = self._motion.update(cubes, t)

        current, seen = {}, set()
        for hand in hands or []:
            st = self._hands.setdefault(hand.label,
                                        _HandState(hand.label, self.params))
            current[hand.label] = st.step(hand, cubes, speeds, frame)
            seen.add(hand.label)
        for label, st in self._hands.items():
            if label not in seen:                  # hand left the frame
                current[label] = st.step(None, [], speeds, frame)

        for label, (action, cube) in current.items():
            self._record(label, action, cube, frame)
        return current

    def _record(self, label, action, cube, frame):
        open_seg = self._open.get(label)
        if open_seg and open_seg.action == action and open_seg.cube == cube:
            open_seg.end = frame
            return
        if open_seg:
            self.segments.append(open_seg)
        self._open[label] = ActionSegment(action, cube, label, frame, frame)

    def timeline(self, drop_idle=True, min_frames=1):
        """Completed action segments, in order."""
        segs = self.segments + [s for s in self._open.values() if s]
        segs = [s for s in segs if s.frames >= min_frames
                and not (drop_idle and s.action == IDLE)]
        return sorted(segs, key=lambda s: (s.start, s.hand))

    def placement_order(self):
        """Colours in the order they were placed.

        This is the operator's actual sequence of actions, read from the hands
        rather than inferred from the finished tower, so it still reports
        something when the tower is occluded or never completed.
        """
        out = []
        for s in self.timeline():
            if s.action == PLACE and s.cube and (not out or out[-1] != s.cube):
                out.append(s.cube)
        return out
