"""Tests for the calibrated work-surface model.

Both cases here come from real webcam failures: a cube standing behind
another reading as stacked on it, and a person's red t-shirt reading as a
cube. Neither is separable from image geometry alone.
"""

import unittest

from desk import DeskCalibrator, DeskPlane
from stack_verifier import Detection, StackParams, extract_stack

CID = {"green": 0, "yellow": 1, "red": 2, "blue": 3}

# bottom_y = 2.0 * apparent_height + 100: further away is smaller AND higher.
# Region is generous vertically for the same reason the calibrator adds
# headroom: a finished tower stands well above the cubes it was fitted from.
PLANE = DeskPlane(slope=2.0, intercept=500.0, region=(0, 0, 1280, 800),
                  frame_size=(1280, 800))


def on_desk(colour, height, x=640):
    """A cube of this apparent size resting on the calibrated surface."""
    bottom = PLANE.desk_y(height)
    return Detection(CID[colour], x, bottom - height / 2, height, height, 0.9)


def stacked_on(colour, below):
    """A cube of the same size sitting directly on `below`."""
    bottom = below.y - below.h / 2
    return Detection(CID[colour], below.x, bottom - below.h / 2,
                     below.w, below.h, 0.9)


class TestElevation(unittest.TestCase):
    def test_a_cube_on_the_desk_measures_zero(self):
        self.assertAlmostEqual(PLANE.elevation(on_desk("green", 120)), 0.0,
                               places=6)

    def test_a_cube_one_level_up_measures_one(self):
        base = on_desk("green", 120)
        self.assertAlmostEqual(PLANE.elevation(stacked_on("yellow", base)),
                               1.0, places=6)

    def test_elevation_is_size_independent(self):
        """Near or far, resting on the desk is still zero."""
        for h in (120, 200, 310):
            self.assertAlmostEqual(PLANE.elevation(on_desk("green", h)), 0.0,
                                   places=6)


class TestBehindIsNotAbove(unittest.TestCase):
    """The failure that motivated all of this."""

    def setUp(self):
        self.near = on_desk("green", 120, x=640)
        self.far = on_desk("yellow", 90, x=640)

    def test_the_pair_fools_every_image_space_test(self):
        from stack_verifier import _rise, _scale_ratio, _x_overlap_frac
        p = StackParams()
        self.assertGreater(_rise(self.near, self.far), p.gap_min)
        self.assertLess(_rise(self.near, self.far), p.gap_max)
        self.assertGreater(_x_overlap_frac(self.near, self.far), p.x_overlap)
        self.assertGreater(_scale_ratio(self.near, self.far), p.min_scale)
        self.assertEqual(len(extract_stack([self.near, self.far])), 2)

    def test_the_desk_rejects_it(self):
        self.assertEqual(len(extract_stack([self.near, self.far],
                                           desk=PLANE)), 1)

    def test_a_genuine_stack_still_reads(self):
        base = on_desk("green", 120)
        second = stacked_on("yellow", base)
        self.assertEqual(extract_stack([base, second], desk=PLANE),
                         ["green", "yellow"])

    def test_a_full_tower_still_reads(self):
        cubes = [on_desk("green", 120)]
        for colour in ("yellow", "red", "blue"):
            cubes.append(stacked_on(colour, cubes[-1]))
        self.assertEqual(extract_stack(cubes, desk=PLANE),
                         ["green", "yellow", "red", "blue"])


class TestOffDeskIsIgnored(unittest.TestCase):
    def test_a_red_shirt_outside_the_desk_is_dropped(self):
        """Square enough to pass the shape test, but not on the desk.

        Box proportions are those measured from the live-demo frame where a
        person's t-shirt was detected as a red cube.
        """
        plane = DeskPlane(slope=2.0, intercept=100.0,
                          region=(300, 400, 1000, 700), frame_size=(1572, 869))
        shirt = Detection(CID["red"], 1136, 307, 337, 370, 0.81)
        from stack_verifier import plausible_cube
        self.assertTrue(plausible_cube(shirt, StackParams()))   # shape passes
        self.assertFalse(plane.in_region(shirt))                # position does not
        self.assertEqual(extract_stack([shirt], desk=plane), [])


class TestCalibrator(unittest.TestCase):
    def test_it_refuses_when_cubes_are_all_one_size(self):
        c = DeskCalibrator()
        for _ in range(12):
            c.add([on_desk("green", 200, x=500)], (720, 1280, 3))
        plane, msg = c.fit()
        self.assertIsNone(plane)
        self.assertIn("spread the cubes out", msg)

    def test_it_refuses_on_too_few_sightings(self):
        c = DeskCalibrator()
        c.add([on_desk("green", 200)], (720, 1280, 3))
        plane, msg = c.fit()
        self.assertIsNone(plane)
        self.assertIn("cube sightings", msg)

    def test_it_recovers_a_known_surface(self):
        c = DeskCalibrator()
        for h in (140, 170, 200, 230, 260, 290):
            for x in (400, 700):
                c.add([on_desk("green", h, x=x)], (720, 1280, 3))
        plane, msg = c.fit()
        self.assertIsNotNone(plane)
        self.assertAlmostEqual(plane.slope, 2.0, places=3)
        self.assertAlmostEqual(plane.intercept, 500.0, places=2)

    def test_it_round_trips_through_a_file(self):
        import os, tempfile
        path = os.path.join(tempfile.mkdtemp(), "cal.json")
        PLANE.save(path)
        back = DeskPlane.load(path)
        self.assertAlmostEqual(back.slope, PLANE.slope)
        self.assertEqual(back.region, PLANE.region)

    def test_missing_file_loads_as_none(self):
        self.assertIsNone(DeskPlane.load("no_such_calibration.json"))


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestBadCalibrationIsRefused(unittest.TestCase):
    """A wrong surface is worse than none: it rejects the real tower's links.

    Observed for real -- calibrating on frames where stacking had already
    begun produced a slope of -0.90, and the clip went from Correct to
    Partially finished.
    """

    def test_a_negative_slope_is_rejected(self):
        c = DeskCalibrator()
        # Bigger cubes sitting higher: impossible for a camera above a desk.
        for h, bottom in ((120, 700), (160, 660), (200, 620), (240, 580)):
            for _ in range(3):
                c.add([Detection(0, 640, bottom - h / 2, h, h, 0.9)],
                      (720, 1280, 3))
        plane, msg = c.fit()
        self.assertIsNone(plane)
        self.assertIn("impossible", msg)
        self.assertIn("stacked or held", msg)

    def test_a_plausible_surface_is_accepted(self):
        c = DeskCalibrator()
        for h in (120, 160, 200, 240):
            for _ in range(3):
                bottom = 2.0 * h + 300
                c.add([Detection(0, 640, bottom - h / 2, h, h, 0.9)],
                      (720, 1280, 3))
        plane, msg = c.fit()
        self.assertIsNotNone(plane)
        self.assertGreater(plane.slope, 0)
