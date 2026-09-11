"""Stacking state machine for the ISRO BAS cube-stacking assessment.

Turns per-frame cube detections into a bottom-to-top stack reading, smooths that
reading over time, and emits a trial verdict of Correct / Incorrect /
Partially finished.

Geometry convention: all coordinates are PIXELS in image space, so y grows
downward and the bottom of a stack has the LARGEST y.
"""

from collections import Counter, deque
from dataclasses import dataclass

CLASS_NAMES = {0: "green", 1: "yellow", 2: "red", 3: "blue"}
TARGET_ORDER = ("green", "yellow", "red", "blue")  # bottom -> top

CORRECT = "Correct"          # all four cubes, protocol order
INCORRECT = "Incorrect"      # a full tower, but the wrong order
PARTIAL = "Partially finished"   # stacking began but stopped short of four
BACKGROUND = "Background"    # no stacking attempt: cubes never left the table

# A single cube resting on the surface is not a stack, so a reading has to
# reach two levels before the trial counts as an attempt at all.
MIN_STACK_FOR_ATTEMPT = 2


@dataclass(frozen=True)
class Detection:
    cls: int
    x: float          # centre x, pixels
    y: float          # centre y, pixels
    w: float          # width, pixels
    h: float          # height, pixels
    conf: float = 1.0

    @property
    def name(self) -> str:
        return CLASS_NAMES[self.cls]


@dataclass
class StackParams:
    """Tolerances for deciding that one cube rests on another.

    Rises are quoted in cube heights. They are far below 1.0 because every
    camera here looks down at some angle, so a box covers a cube's top face as
    well as its front face and consecutive levels overlap heavily -- measured
    rises run 0.23h in the top-diagonal view up to ~0.9h head-on. The rise
    floor is what separates a real column from cubes lying side by side on the
    table, which sit at a rise of ~0.0h.
    """
    min_conf: float = 0.35
    gap_min: float = 0.15     # min centre-to-centre rise, in cube heights
    gap_max: float = 1.60     # max centre-to-centre rise, in cube heights
    x_overlap: float = 0.20   # min horizontal overlap, as a fraction of the
                              # narrower box; tolerates strongly leaning
                              # columns in oblique side views
    min_scale: float = 0.65   # min width ratio between two levels of a tower.
                              # Looking across a desk, image height encodes
                              # DEPTH as well as height: a cube further back
                              # appears higher in frame and would otherwise
                              # read as stacked on a nearer one. It also
                              # appears smaller, which is the giveaway --
                              # genuine stacked pairs measure 0.74 at the 10th
                              # percentile and 0.90 median, while a
                              # depth-separated pair runs nearer 0.5.
    min_aspect: float = 0.45  # a cube projects roughly square; these bounds
    max_aspect: float = 2.20  # drop long thin boxes on clothing and bedding
    lift_min: float = 0.45    # with a calibrated desk, how much higher above
    lift_max: float = 1.70    # the surface the next level must sit, in cube
                              # heights. A cube merely standing behind another
                              # measures ~0 and is rejected.


def plausible_cube(d, p: "StackParams") -> bool:
    """Reject boxes that cannot be a cube, whatever the classifier scored.

    Clothing in a cube colour is the common false positive, and it is usually
    the wrong shape.
    """
    return d.w > 0 and d.h > 0 and p.min_aspect <= d.w / d.h <= p.max_aspect


def _scale_ratio(a, b) -> float:
    """How alike two boxes are in apparent width; 1.0 is identical."""
    if a.w <= 0 or b.w <= 0:
        return 0.0
    return min(a.w, b.w) / max(a.w, b.w)


def dedupe_one_per_colour(dets):
    """Each trial uses exactly one cube per colour, so keep the best of each."""
    best = {}
    for d in dets:
        if d.cls not in best or d.conf > best[d.cls].conf:
            best[d.cls] = d
    return list(best.values())


def _x_overlap_frac(a, b) -> float:
    """Overlap of two boxes' horizontal spans, over the narrower box's width."""
    narrow = min(a.w, b.w)
    if narrow <= 0:
        return 0.0
    lo = max(a.x - a.w / 2, b.x - b.w / 2)
    hi = min(a.x + a.w / 2, b.x + b.w / 2)
    return max(0.0, hi - lo) / narrow


def _rise(lower, upper) -> float:
    """Centre-to-centre rise from `lower` to `upper`, in cube heights."""
    h_ref = (lower.h + upper.h) / 2.0
    return (lower.y - upper.y) / h_ref if h_ref > 0 else 0.0


def _rests_on(lower, upper, p: StackParams) -> bool:
    """True if `upper` looks like it is sitting directly on `lower`."""
    return (p.gap_min <= _rise(lower, upper) <= p.gap_max
            and _x_overlap_frac(lower, upper) >= p.x_overlap)


def extract_stack(dets, params: StackParams = StackParams(), desk=None):
    """Read the tallest column of cubes, bottom -> top, as colour names.

    Cubes are visited in vertical order and a tower is grown upward, keeping a
    cube only when it overlaps the one below it and sits a plausible step
    above it. Two failure modes this shape avoids:

    Searching freely over pairwise "rests on" links lets the search *reorder*
    the tower. In the angled views levels rise only ~0.23 box-heights and
    overlap heavily, so several orderings satisfy adjacency equally well.
    Fixing the order by vertical position removes that freedom entirely.

    Grouping cubes into a column by transitive overlap instead lets the tower
    *absorb* the bench. Overlap is not transitive in practice: a cube lying in
    front of the tower overlaps its base, so a chain of overlaps sweeps up
    everything on the desk and yields a confident four-cube stack in a
    nonsense order. Requiring each cube to overlap the one directly below it
    keeps the test local.

    `desk`, when a DeskPlane has been calibrated, settles the case none of
    the above can: two cubes at similar depth, one merely standing behind the
    other. Image position and apparent size both say "stacked"; only height
    above the measured work surface says otherwise.
    """
    dets = [d for d in dets
            if d.conf >= params.min_conf and plausible_cube(d, params)]
    if desk is not None:
        # Anything off the work surface is not part of the experiment. This is
        # what removes clothing: a red t-shirt is square enough to survive the
        # shape test, but it is not on the desk.
        dets = [d for d in dets if desk.in_region(d)]
    if not dets:
        return []

    # Deliberately NOT deduplicated to one box per colour first. Picking the
    # highest-confidence box of each colour independently is what breaks the
    # tower at higher resolutions: the detector emits several boxes per colour
    # scattered across the frame, and a spurious one can outscore the cube
    # that is actually in the column. Instead every box stays a candidate and
    # the tower itself decides, taking at most one of each colour.
    order = sorted(dets, key=lambda d: -d.y)     # bottom of the image first
    best, best_score = [], (0, 0.0)
    for start in range(len(order)):
        tower = [order[start]]
        used = {order[start].cls}
        worst_overlap = 1.0
        for cube in order[start + 1:]:
            if cube.cls in used:
                continue
            top = tower[-1]
            overlap = _x_overlap_frac(top, cube)
            if desk is not None:
                lift = desk.elevation(cube) - desk.elevation(top)
                if not params.lift_min <= lift <= params.lift_max:
                    continue
            if (overlap >= params.x_overlap
                    and params.gap_min <= _rise(top, cube) <= params.gap_max
                    and _scale_ratio(top, cube) >= params.min_scale):
                tower.append(cube)
                used.add(cube.cls)
                worst_overlap = min(worst_overlap, overlap)
        # Ties go to the better-aligned column. A cube lying in front of the
        # base sits at almost the same height, so starting from it yields a
        # tower just as tall -- but a sloppier one, and the real tower wins.
        score = (len(tower), worst_overlap)
        if score > best_score:
            best, best_score = tower, score
    return [d.name for d in best]


def classify_stack(stack) -> str:
    """Verdict for a single fully-resolved stack reading.

    Incorrect means a tower was built in the wrong order. A trial where the
    cubes never came off the table is not a failed attempt but Background --
    no experiment took place -- and is kept separate so it cannot be scored
    as though the operator got the order wrong.
    """
    if len(stack) < MIN_STACK_FOR_ATTEMPT:
        return BACKGROUND
    if len(stack) < len(TARGET_ORDER):
        return PARTIAL
    return CORRECT if tuple(stack) == TARGET_ORDER else INCORRECT


class TrialTracker:
    """Accumulates per-frame stack readings and reports the trial verdict.

    Scattered cubes can line up by chance into a tall but bogus chain for a
    frame or two, especially early on while the subject is still reaching for
    them, so height alone is not enough to identify the tower. The verdict
    therefore comes from the tallest reading that actually *persisted*: a
    reading must be seen for at least `min_dwell` frames to be eligible. A
    correct tower knocked over at the end still reads as Correct, because its
    dwell time is already banked.
    """

    def __init__(self, stability_frames: int = 30, min_dwell: int = None,
                 params: StackParams = StackParams(), desk=None,
                 agreement: float = 0.6):
        self.desk = desk
        self.stability_frames = stability_frames
        self.min_dwell = stability_frames if min_dwell is None else min_dwell
        self.agreement = agreement
        self.params = params
        self._recent = deque(maxlen=stability_frames)
        self._dwell = Counter()          # stack reading -> frames observed
        self.frames_seen = 0
        self.stable_history = []         # (frame_idx, stack) when a stack settles
        self._last_committed = None

    def update(self, dets, frame_idx=None):
        """Feed one frame of detections. Returns the current stable stack.

        A reading is committed when it wins a clear majority of the window --
        not when the whole window agrees. Unanimity sounds safer and is
        useless live: while the operator is building, a hand crosses the cubes
        every second or so, and a run of identical frames never occurs. The
        finished tower sits still and commits either way, so the strict rule
        silently reported only the final state and missed every step on the
        way to it.
        """
        if frame_idx is None:
            frame_idx = self.frames_seen
        self.frames_seen += 1

        stack = tuple(extract_stack(dets, self.params, self.desk))
        self._dwell[stack] += 1
        self._recent.append(stack)

        if len(self._recent) < self.stability_frames:
            return list(self._last_committed or [])

        winner, votes = Counter(self._recent).most_common(1)[0]
        if votes / len(self._recent) < self.agreement:
            return list(self._last_committed or [])

        if winner != self._last_committed:
            self._last_committed = winner
            self.stable_history.append((frame_idx, list(winner)))
        return list(winner)

    def best_stack(self):
        """Tallest reading that held for at least `min_dwell` frames."""
        held = {st: n for st, n in self._dwell.items() if n >= self.min_dwell}
        pool = held or self._dwell
        if not pool:
            return []
        return list(max(pool.items(), key=lambda kv: (len(kv[0]), kv[1]))[0])

    def verdict(self):
        """(label, stack) for the trial."""
        stack = self.best_stack()
        return classify_stack(stack), stack


def stack_from_yolo_label(path, img_w, img_h):
    """Read one YOLO-format label file into pixel-space detections."""
    dets = []
    with open(path) as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 5:
                continue
            c, x, y, w, h = int(parts[0]), *map(float, parts[1:5])
            dets.append(Detection(c, x * img_w, y * img_h, w * img_w, h * img_h))
    return dets
