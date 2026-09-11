"""Tests for the hand-driven activity recogniser."""

import unittest

from activity import (ActivityParams, ActivityRecognizer, Hand, GRASP, IDLE,
                      PLACE, REACH, RETRACT, TRANSPORT)
from stack_verifier import Detection

CUBE, BASE_X, BASE_Y = 60, 320, 400
CID = {"green": 0, "yellow": 1, "red": 2, "blue": 3}
TABLE = {"green": 80, "yellow": 190, "red": 470, "blue": 570}
ORDER = ["green", "yellow", "red", "blue"]


class Scene:
    """Drives a recogniser through a scripted pick-and-place."""

    def __init__(self, fps=30.0, params=None):
        self.rec = ActivityRecognizer(fps=fps,
                                      params=params or ActivityParams())
        self.state = {c: (TABLE[c], BASE_Y) for c in TABLE}
        self.frame = 0
        self.seen = []

    def cubes(self):
        return [Detection(CID[c], x, y, CUBE, CUBE, 0.9)
                for c, (x, y) in self.state.items()]

    def run(self, n, hand_at, move=None):
        for i in range(n):
            if move:
                move(i, n)
            hxy = hand_at(i, n)
            out = self.rec.update([Hand(hxy[0], hxy[1], label="right")],
                                  self.cubes(), self.frame)
            self.seen.append(out["right"][0])
            self.frame += 1

    def place(self, colour, level):
        sx, sy = self.state[colour]
        tx, ty = BASE_X, BASE_Y - level * CUBE
        self.run(8, lambda i, n: (600, 80))
        self.run(12, lambda i, n: (600 + (sx - 600) * i / (n - 1),
                                   80 + (sy - 80) * i / (n - 1)))
        self.run(4, lambda i, n: (sx, sy))
        self.run(15, lambda i, n: self.state[colour],
                 move=lambda i, n: self.state.__setitem__(
                     colour, (sx + (tx - sx) * i / (n - 1),
                              sy + (ty - sy) * i / (n - 1))))
        self.run(8, lambda i, n: self.state[colour])
        self.run(10, lambda i, n: (tx + (600 - tx) * i / (n - 1),
                                   ty + (80 - ty) * i / (n - 1)))

    def actions_for(self, colour):
        return [s.action for s in self.rec.timeline() if s.cube == colour]


class TestSingleCube(unittest.TestCase):
    def setUp(self):
        self.sc = Scene()
        self.sc.place("green", 0)

    def test_full_cycle_is_recognised_in_order(self):
        seq = [a for a in self.sc.actions_for("green")]
        for expected in (REACH, GRASP, TRANSPORT, PLACE, RETRACT):
            self.assertIn(expected, seq, f"{expected} never recognised")
        self.assertLess(seq.index(GRASP), seq.index(TRANSPORT))
        self.assertLess(seq.index(TRANSPORT), seq.index(PLACE))
        self.assertLess(seq.index(PLACE), seq.index(RETRACT))

    def test_place_is_emitted_once(self):
        self.assertEqual(self.sc.actions_for("green").count(PLACE), 1)

    def test_idle_is_recognised_before_engagement(self):
        self.assertEqual(self.sc.seen[0], IDLE)


class TestSequence(unittest.TestCase):
    def test_placement_order_comes_from_the_hands(self):
        sc = Scene()
        for level, colour in enumerate(ORDER):
            sc.place(colour, level)
        self.assertEqual(sc.rec.placement_order(), ORDER)

    def test_wrong_order_is_reported_as_performed(self):
        """The action timeline reflects what was done, not what was intended."""
        sc = Scene()
        wrong = ["green", "red", "yellow", "blue"]
        for level, colour in enumerate(wrong):
            sc.place(colour, level)
        self.assertEqual(sc.rec.placement_order(), wrong)

    def test_transport_is_not_claimed_for_a_stationary_cube(self):
        """Resting a hand on a cube without moving it is a grasp, not a carry."""
        sc = Scene()
        sx, sy = sc.state["green"]
        sc.run(8, lambda i, n: (600, 80))
        sc.run(12, lambda i, n: (600 + (sx - 600) * i / (n - 1),
                                 80 + (sy - 80) * i / (n - 1)))
        sc.run(30, lambda i, n: (sx, sy))
        self.assertNotIn(TRANSPORT, sc.actions_for("green"))
        self.assertIn(GRASP, sc.actions_for("green"))


class TestFrameRateInvariance(unittest.TestCase):
    def test_same_actions_at_15_and_60_fps(self):
        """Speeds are per-second, so the corpus's 14-60 fps spread is safe."""
        got = {}
        for fps in (15.0, 60.0):
            sc = Scene(fps=fps)
            for level, colour in enumerate(ORDER):
                sc.place(colour, level)
            got[fps] = sc.rec.placement_order()
        self.assertEqual(got[15.0], ORDER)
        self.assertEqual(got[60.0], ORDER)


class TestRobustness(unittest.TestCase):
    def test_hand_leaving_the_frame_goes_idle(self):
        sc = Scene()
        sc.place("green", 0)
        for _ in range(5):
            out = sc.rec.update([], sc.cubes(), sc.frame)
            sc.frame += 1
        self.assertEqual(out["right"][0], IDLE)

    def test_no_cubes_detected_is_survivable(self):
        rec = ActivityRecognizer(fps=30.0)
        for f in range(10):
            out = rec.update([Hand(100, 100)], [], f)
        self.assertEqual(out["right"][0], IDLE)
        self.assertEqual(rec.placement_order(), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
