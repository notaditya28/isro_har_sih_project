"""Step-level validation of the cube-stacking protocol.

The stack state machine answers "what is built right now". This answers the
question the experiment actually asks: *is the operator following the
procedure, and if not, where did it go wrong* -- which is what an on-board
assistant has to say out loud while the work is happening.

The procedure is five steps:

    1. lay all four cubes out on the work surface
    2. place yellow on green, wherever green happens to be
    3. place red on yellow
    4. place blue on red
    5. done

Only step 1 depends on what the camera can *see*; steps 2 to 4 depend on what
has been *built*. Green is never "placed" as a step of its own -- it is
wherever the operator left it in step 1, and the tower grows on top of it.

Re-touching a cube that is already placed is allowed, so a deviation is a
recoverable event and not a terminal failure: progress can go down as well as
up.
"""

from dataclasses import dataclass, field

from stack_verifier import (BACKGROUND, CORRECT, INCORRECT,
                            MIN_STACK_FOR_ATTEMPT, PARTIAL, TARGET_ORDER)

ON_TRACK = "on_track"
DEVIATED = "deviated"
COMPLETE = "complete"

STEP_COMPLETED = "step_completed"
DEVIATION = "deviation"
CORRECTED = "corrected"
REGRESSION = "regression"

SETUP_ACTION = "lay all four cubes on the work surface"


def correct_prefix(stack, target=TARGET_ORDER):
    """How many levels from the base match the protocol."""
    n = 0
    for placed, expected in zip(stack, target):
        if placed != expected:
            break
        n += 1
    return n


@dataclass
class Event:
    kind: str
    frame: int
    step: int                 # 1-based protocol step
    detail: str

    def __str__(self):
        return f"[f{self.frame:05d}] step {self.step}: {self.detail}"


@dataclass
class ProtocolValidator:
    """Consumes stable stack readings and narrates progress through the steps.

    Feed it the committed reading from TrialTracker.update() rather than raw
    per-frame output, so momentary detection dropouts do not read as the tower
    collapsing.
    """

    target: tuple = TARGET_ORDER
    events: list = field(default_factory=list)
    progress: int = 0                 # steps completed right now
    max_progress: int = 0
    status: str = ON_TRACK
    completed_at: dict = field(default_factory=dict)   # step -> frame
    setup_done: bool = False
    _last_stack: tuple = ()
    _last_key: tuple = None
    _open_deviation: int = None       # step number of an uncorrected deviation

    # -- shape of the procedure ------------------------------------------
    def steps_total(self):
        """Setup, one step per cube placed on another, and completion."""
        return len(self.target) + 1

    def step_label(self, index):
        """Human-readable description of step `index`, 1-based."""
        if index <= 1:
            return SETUP_ACTION
        if index >= self.steps_total():
            return "protocol complete"
        colour = self.target[index - 1]
        return f"place {colour} on {self.target[index - 2]}"

    def next_action(self):
        """What the operator should do next, or None when finished."""
        if self.progress >= self.steps_total():
            return None
        return self.step_label(self.progress + 1)

    @property
    def current_step(self):
        return min(self.progress + 1, self.steps_total())

    # -- ingest ----------------------------------------------------------
    def _score(self, stack, present):
        """-> (steps completed, correct tower prefix).

        Step 1 latches once satisfied, so a cube disappearing behind a hand
        mid-build does not drop the operator back to "lay the cubes out".
        It un-latches only when the bench has plainly been cleared -- nothing
        built and almost nothing in view -- which is a new trial starting,
        not an occlusion.
        """
        observed = correct_prefix(stack, self.target)
        if present is None or set(self.target).issubset(present):
            self.setup_done = True
        elif not stack and len(present) < MIN_STACK_FOR_ATTEMPT:
            self.setup_done = False

        if not self.setup_done:
            return 0, observed
        if observed >= len(self.target):
            return self.steps_total(), observed        # built, so complete
        # A tower n cubes tall has finished step n: two cubes means yellow is
        # on green, which is step 2.
        return max(1, observed), observed

    def update(self, stack, frame=0, present=None, placed=None):
        """Advance the protocol on a stable stack reading.

        `present` is the set of colours the camera can currently see, which is
        what step 1 is judged on. Passing None treats setup as satisfied --
        appropriate when scoring a recorded trial, where the question is what
        was built rather than whether the bench was laid out.

        `placed` is accepted for corroboration from the activity recogniser,
        but nothing waits on it: an earlier version withheld progress until
        the hands had been seen placing a cube, and since the recogniser
        misses most placements the operator was told to repeat a step they
        had already done.
        """
        stack = tuple(stack)
        key = (stack, None if present is None else frozenset(present))
        if key == self._last_key:
            return self.status
        self._last_key = key
        self._last_stack = stack

        prev = self.progress
        self.progress, observed = self._score(stack, present)

        for step in range(prev + 1, self.progress + 1):
            self.completed_at.setdefault(step, frame)
            self.events.append(Event(STEP_COMPLETED, frame, step,
                                     f"{self.step_label(step)} - done"))

        if self.progress < prev:
            self.events.append(Event(
                REGRESSION, frame, prev,
                f"fell back from step {prev} to step {self.progress}"))

        self.max_progress = max(self.max_progress, self.progress)

        # A cube sitting directly above the correct prefix is the wrong
        # colour. A lone cube is not a deviation, for the same reason it is
        # not a stack: nothing has been placed on anything yet.
        wrong = (len(stack) >= MIN_STACK_FOR_ATTEMPT
                 and len(stack) > observed and observed < len(self.target))
        if wrong:
            step = observed + 1
            if self._open_deviation != step:
                self.events.append(Event(
                    DEVIATION, frame, step,
                    f"expected {self.target[observed]}, "
                    f"found {stack[observed]}"))
                self._open_deviation = step
            self.status = DEVIATED
        else:
            if self._open_deviation is not None:
                self.events.append(Event(CORRECTED, frame,
                                         self._open_deviation,
                                         "deviation corrected"))
                self._open_deviation = None
            self.status = (COMPLETE if self.progress >= self.steps_total()
                           else ON_TRACK)
        return self.status

    # -- summary ---------------------------------------------------------
    def verdict(self, final_stack=None):
        """Trial verdict, consistent with stack_verifier.classify_stack."""
        stack = tuple(final_stack) if final_stack is not None else self._last_stack
        if correct_prefix(stack, self.target) >= len(self.target):
            return CORRECT
        if self.max_progress >= self.steps_total():
            return CORRECT
        if len(stack) >= len(self.target):
            return INCORRECT
        if len(stack) < MIN_STACK_FOR_ATTEMPT:
            return BACKGROUND
        return PARTIAL

    def report(self, final_stack=None):
        n = self.steps_total()
        return {
            "verdict": self.verdict(final_stack),
            "protocol": [self.step_label(i) for i in range(1, n + 1)],
            "steps_total": n,
            "steps_completed": self.max_progress,
            "completed_at_frame": dict(sorted(self.completed_at.items())),
            "deviations": sum(e.kind == DEVIATION for e in self.events),
            "deviations_corrected": sum(e.kind == CORRECTED for e in self.events),
            "regressions": sum(e.kind == REGRESSION for e in self.events),
            "status": self.status,
            "next_action": self.next_action(),
            "timeline": [str(e) for e in self.events],
        }
