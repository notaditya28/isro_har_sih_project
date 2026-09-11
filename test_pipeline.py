"""End-to-end check of run_trial.score_video on synthetic trials.

Renders trials where the ground truth is known by construction, then scores
them through the real video path with a detector that reports the cubes it
drew. Exercises everything except the YOLO weights.
"""

import os, tempfile, unittest

import cv2
import numpy as np

from run_trial import score_video
from stack_verifier import (BACKGROUND, CORRECT, INCORRECT, PARTIAL,
                            Detection, StackParams, TrialTracker,
                            extract_stack)

W, H, CUBE = 640, 480, 60
BASE_X, BASE_Y = 320, 400
COLOUR_ID = {"green": 0, "yellow": 1, "red": 2, "blue": 3}
BGR = {"green": (0, 200, 0), "yellow": (0, 215, 255),
       "red": (0, 0, 220), "blue": (220, 60, 0)}
TABLE_X = {"green": 80, "yellow": 190, "red": 470, "blue": 570}


def layout(stacked, table):
    """-> {colour: (x, y)} for cubes stacked bottom-up, rest on the table."""
    pos = {c: (TABLE_X[c], BASE_Y) for c in table}
    for level, c in enumerate(stacked):
        pos[c] = (BASE_X, BASE_Y - level * CUBE)
    return pos


def render_trial(path, phases, fps=30):
    """phases: [(n_frames, stacked, table)]. Returns per-frame detections."""
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    per_frame = []
    for n, stacked, table in phases:
        pos = layout(stacked, table)
        dets = [Detection(COLOUR_ID[c], x, y, CUBE, CUBE, 0.9)
                for c, (x, y) in pos.items()]
        frame = np.full((H, W, 3), 40, np.uint8)
        for c, (x, y) in pos.items():
            cv2.rectangle(frame, (x - CUBE // 2, y - CUBE // 2),
                          (x + CUBE // 2, y + CUBE // 2), BGR[c], -1)
        for _ in range(n):
            writer.write(frame.copy())
            per_frame.append(dets)
    writer.release()
    return per_frame


def replay_detector(per_frame):
    """Detector that hands back what was drawn, frame by frame."""
    it = iter(per_frame)
    return lambda frame: next(it, [])


ALL = ["green", "yellow", "red", "blue"]
BUILD_UP = [
    (40, [], ALL),                                  # scattered on the table
    (40, ["green"], ["yellow", "red", "blue"]),
    (40, ["green", "yellow"], ["red", "blue"]),
    (40, ["green", "yellow", "red"], ["blue"]),
]


class TestGeometry(unittest.TestCase):
    def test_table_cubes_are_not_a_stack(self):
        pos = layout([], ALL)
        dets = [Detection(COLOUR_ID[c], x, y, CUBE, CUBE, 0.9)
                for c, (x, y) in pos.items()]
        self.assertEqual(len(extract_stack(dets)), 1)

    def test_reads_bottom_to_top(self):
        pos = layout(ALL, [])
        dets = [Detection(COLOUR_ID[c], x, y, CUBE, CUBE, 0.9)
                for c, (x, y) in pos.items()]
        self.assertEqual(extract_stack(dets), ALL)

    def test_low_confidence_boxes_are_dropped(self):
        pos = layout(ALL, [])
        dets = [Detection(COLOUR_ID[c], x, y, CUBE, CUBE,
                          0.9 if c != "blue" else 0.05)
                for c, (x, y) in pos.items()]
        self.assertEqual(extract_stack(dets), ["green", "yellow", "red"])

    def test_duplicate_boxes_of_one_colour_collapse(self):
        pos = layout(ALL, [])
        dets = [Detection(COLOUR_ID[c], x, y, CUBE, CUBE, 0.9)
                for c, (x, y) in pos.items()]
        dets.append(Detection(COLOUR_ID["red"], 50, 100, CUBE, CUBE, 0.4))
        self.assertEqual(extract_stack(dets), ALL)


class TestTracker(unittest.TestCase):
    def test_brief_fluke_loses_to_the_persistent_tower(self):
        """A one-frame bogus 4-chain must not outrank a held tower."""
        t = TrialTracker(stability_frames=5, min_dwell=5)
        fluke = [Detection(COLOUR_ID[c], 100 + 45 * i, 300 - 22 * i, CUBE, CUBE, 0.9)
                 for i, c in enumerate(["blue", "green", "yellow", "red"])]
        self.assertEqual(len(extract_stack(fluke)), 4)   # it is genuinely tall
        t.update(fluke, 0)
        pos = layout(ALL, [])
        tower = [Detection(COLOUR_ID[c], x, y, CUBE, CUBE, 0.9)
                 for c, (x, y) in pos.items()]
        for i in range(40):
            t.update(tower, i + 1)
        self.assertEqual(t.verdict(), (CORRECT, ALL))


class TestEndToEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def _run(self, phases, **kw):
        path = os.path.join(self.tmp, "trial.mp4")
        per_frame = render_trial(path, phases)
        # rendered at 30 fps, so 0.5s == 15 frames
        return score_video(path, replay_detector(per_frame), stability_sec=0.5,
                           min_dwell_sec=0.5, params=StackParams(), **kw)

    def test_correct_trial(self):
        r = self._run(BUILD_UP + [(80, ALL, [])])
        self.assertEqual(r["verdict"], CORRECT)
        self.assertEqual(r["stack_bottom_to_top"], ALL)

    def test_incorrect_order(self):
        wrong = ["green", "red", "yellow", "blue"]
        r = self._run(BUILD_UP + [(80, wrong, [])])
        self.assertEqual(r["verdict"], INCORRECT)
        self.assertEqual(r["stack_bottom_to_top"], wrong)

    def test_ran_out_of_time_at_three_cubes(self):
        r = self._run(BUILD_UP + [(80, ["green", "yellow", "red"], ["blue"])])
        self.assertEqual(r["verdict"], PARTIAL)
        self.assertEqual(r["stack_bottom_to_top"], ["green", "yellow", "red"])

    def test_tower_knocked_over_at_the_end_still_counts(self):
        r = self._run(BUILD_UP + [(80, ALL, []), (60, [], ALL)])
        self.assertEqual(r["verdict"], CORRECT)

    def test_annotated_video_is_written(self):
        out = os.path.join(self.tmp, "annot.mp4")
        self._run(BUILD_UP + [(80, ALL, [])], annotate_to=out)
        self.assertTrue(os.path.getsize(out) > 0)
        cap = cv2.VideoCapture(out)
        self.assertTrue(cap.isOpened())
        self.assertGreater(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 0)
        cap.release()

    def test_stride_skips_frames(self):
        r = self._run(BUILD_UP + [(80, ALL, [])], stride=5)
        self.assertEqual(r["frames_read"], 240)
        self.assertEqual(r["frames_scored"], 48)



class TestProtocol(unittest.TestCase):
    """Step-level validation: the 'is the operator following procedure' half."""

    def setUp(self):
        from protocol import ProtocolValidator
        self.v = ProtocolValidator()

    def feed(self, stacks):
        for i, s in enumerate(stacks):
            self.v.update(s, i * 10)
        return self.v

    def test_clean_run_completes_every_step(self):
        v = self.feed([["green"], ["green", "yellow"],
                       ["green", "yellow", "red"], ALL])
        r = v.report()
        self.assertEqual(r["verdict"], CORRECT)
        self.assertEqual(r["steps_total"], 5)
        self.assertEqual(r["steps_completed"], 5)
        self.assertEqual(r["deviations"], 0)
        self.assertIsNone(v.next_action())

    def test_next_action_names_the_supporting_cube(self):
        self.assertIn("work surface", self.v.next_action())
        self.feed([["green"], ["green", "yellow"]])
        self.assertEqual(self.v.next_action(), "place red on yellow")

    def test_the_five_steps_read_as_specified(self):
        self.assertEqual([self.v.step_label(i) for i in range(1, 6)],
                         ["lay all four cubes on the work surface",
                          "place yellow on green",
                          "place red on yellow",
                          "place blue on red",
                          "protocol complete"])

    def test_green_alone_leaves_yellow_as_the_next_action(self):
        """Green is not placed as a step of its own -- it is laid out in
        step 1 and the tower is built on top of wherever it ended up."""
        self.feed([["green"]])
        self.assertEqual(self.v.progress, 1)
        self.assertEqual(self.v.next_action(), "place yellow on green")

    def test_setup_is_step_one_and_waits_on_all_four_cubes(self):
        self.v.update([], 0, present={"green", "yellow"})
        self.assertEqual(self.v.progress, 0)
        self.assertEqual(self.v.next_action(),
                         "lay all four cubes on the work surface")
        self.v.update([], 1, present=set(ALL))
        self.assertEqual(self.v.progress, 1)
        self.assertEqual(self.v.next_action(), "place yellow on green")

    def test_setup_latches_so_an_occluded_cube_does_not_undo_it(self):
        self.v.update([], 0, present=set(ALL))
        self.v.update(["green", "yellow"], 1, present={"green", "yellow"})
        self.assertEqual(self.v.progress, 2)

    def test_activity_layer_confirms_the_base_cube(self):
        """Once the hands are seen placing green, step 1 is credited."""
        self.v.update(["green"], 0, placed={"green"})
        self.assertEqual(self.v.progress, 1)
        self.assertEqual(self.v.next_action(), "place yellow on green")
        self.assertEqual(self.v.report()["steps_completed"], 1)

    def test_deviation_is_flagged_at_the_right_step(self):
        v = self.feed([["green"], ["green", "red"]])
        self.assertEqual(v.status, "deviated")
        dev = [e for e in v.events if e.kind == "deviation"]
        self.assertEqual(len(dev), 1)
        self.assertEqual(dev[0].step, 2)
        self.assertIn("expected yellow", dev[0].detail)

    def test_correction_is_allowed_and_still_scores_correct(self):
        """Re-touching a placed cube is permitted, so a fixed slip is not fatal."""
        v = self.feed([["green"], ["green", "red"], ["green"],
                       ["green", "yellow"], ["green", "yellow", "red"], ALL])
        r = v.report()
        self.assertEqual(r["verdict"], CORRECT)
        self.assertEqual(r["deviations"], 1)
        self.assertEqual(r["deviations_corrected"], 1)

    def test_repeated_frames_of_one_deviation_log_a_single_event(self):
        v = self.feed([["green"], ["green", "red"], ["green", "red"],
                       ["green", "red"]])
        self.assertEqual(v.report()["deviations"], 1)

    def test_collapse_is_logged_as_a_regression(self):
        v = self.feed([["green"], ["green", "yellow"],
                       ["green", "yellow", "red"], ["green"]])
        self.assertEqual(v.report()["regressions"], 1)
        self.assertEqual(v.report()["steps_completed"], 3)

    def test_a_tower_on_the_wrong_base_makes_no_building_progress(self):
        v = self.feed([["yellow"], ["yellow", "green"]])
        self.assertEqual(v.report()["steps_completed"], 1)   # setup only
        self.assertEqual(v.next_action(), "place yellow on green")
        self.assertEqual(v.status, "deviated")

    def test_four_cubes_in_the_wrong_order_is_incorrect(self):
        v = self.feed([["green", "red", "yellow", "blue"]])
        self.assertEqual(v.report()["verdict"], INCORRECT)

    def test_stopping_short_is_partial(self):
        v = self.feed([["green"], ["green", "yellow"]])
        self.assertEqual(v.report()["verdict"], PARTIAL)


class TestBackgroundClass(unittest.TestCase):
    """Cubes that never leave the table are Background, not a failed attempt."""

    def test_cubes_flat_on_the_table_are_background(self):
        from stack_verifier import classify_stack
        pos = layout([], ALL)
        dets = [Detection(COLOUR_ID[c], x, y, CUBE, CUBE, 0.9)
                for c, (x, y) in pos.items()]
        self.assertEqual(classify_stack(extract_stack(dets)), BACKGROUND)

    def test_two_cubes_stacked_is_a_real_attempt(self):
        from stack_verifier import classify_stack
        pos = layout(["green", "yellow"], ["red", "blue"])
        dets = [Detection(COLOUR_ID[c], x, y, CUBE, CUBE, 0.9)
                for c, (x, y) in pos.items()]
        self.assertEqual(classify_stack(extract_stack(dets)), PARTIAL)

    def test_trial_with_no_stacking_verdicts_background(self):
        """Nothing was stacked, so the trial is Background -- even though the
        green cube lying on the bench does satisfy step 1 on its own."""
        r = self._run_flat()
        self.assertEqual(r["verdict"], BACKGROUND)
        self.assertEqual(r["protocol"]["verdict"], BACKGROUND)
        self.assertLessEqual(r["protocol"]["steps_completed"], 1)

    def _run_flat(self):
        import os, tempfile
        tmp = tempfile.mkdtemp()
        path = os.path.join(tmp, "flat.mp4")
        per_frame = render_trial(path, [(120, [], ALL)])
        return score_video(path, replay_detector(per_frame), stability_sec=0.5,
                           min_dwell_sec=0.5, params=StackParams())


class TestColumnGrouping(unittest.TestCase):
    """Order is read off vertical position, not searched over adjacency."""

    @staticmethod
    def _dets(spec):
        """spec: [(colour, x, y)] -> detections with uniform cube size."""
        return [Detection(COLOUR_ID[c], x, y, CUBE, CUBE, 0.9)
                for c, x, y in spec]

    def test_leaning_oblique_column_reads_in_order(self):
        """Angled views lean the column and compress the rise to ~0.25h."""
        dets = self._dets([(c, 300 + 22 * i, 460 - 15 * i)
                           for i, c in enumerate(ALL)])
        self.assertEqual(extract_stack(dets), ALL)

    def test_a_gap_too_wide_for_one_level_ends_the_tower(self):
        """Deliberate: a cube floating well above the last one is not the next
        level. Bridging any gap is what let the tower swallow the bench."""
        dets = self._dets([("green", 300, 460), ("yellow", 300, 430),
                           ("red", 300, 290), ("blue", 300, 250)])
        self.assertEqual(extract_stack(dets), ["green", "yellow"])

    def test_a_cube_lying_in_front_of_the_base_is_not_absorbed(self):
        """It overlaps the base horizontally, but sits at the same height."""
        dets = self._dets([("green", 300, 460), ("yellow", 300, 400),
                           ("red", 300, 340), ("blue", 315, 465)])
        self.assertEqual(extract_stack(dets), ["green", "yellow", "red"])

    def test_cubes_at_one_height_are_not_levels(self):
        """Overlapping horizontally but level with each other: bench, not tower."""
        dets = self._dets([("green", 300, 400), ("yellow", 330, 402),
                           ("red", 360, 399), ("blue", 390, 401)])
        self.assertEqual(len(extract_stack(dets)), 1)

    def test_taller_column_wins_over_a_shorter_one(self):
        dets = self._dets([("green", 200, 460), ("yellow", 200, 400),
                           ("red", 200, 340), ("blue", 600, 460)])
        self.assertEqual(extract_stack(dets), ["green", "yellow", "red"])

    def test_separate_columns_are_not_merged(self):
        """Two towers far apart must not be read as one tall one."""
        dets = self._dets([("green", 150, 460), ("yellow", 150, 400),
                           ("red", 600, 460), ("blue", 600, 400)])
        self.assertEqual(len(extract_stack(dets)), 2)

if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestDepthNotHeight(unittest.TestCase):
    """Looking across a desk, image height also encodes depth.

    A cube further back sits higher in frame and overlaps a nearer one, so it
    reads as stacked on it. What gives it away is apparent size. Proportions
    below are measured from a real webcam frame where this misfired.
    """

    def test_far_cube_behind_a_near_one_is_not_a_stack(self):
        near = Detection(COLOUR_ID["green"], 710, 605, 290, 250, 0.9)
        far = Detection(COLOUR_ID["yellow"], 787, 407, 150, 170, 0.9)
        from stack_verifier import _rise, _x_overlap_frac
        # It passes every test except scale, which is why scale was needed.
        self.assertGreater(_rise(near, far), StackParams.gap_min)
        self.assertLess(_rise(near, far), StackParams.gap_max)
        self.assertGreater(_x_overlap_frac(near, far), StackParams.x_overlap)
        self.assertEqual(len(extract_stack([near, far])), 1)

    def test_same_size_cubes_at_that_rise_are_still_a_stack(self):
        """The scale test must not reject a genuine tower."""
        lower = Detection(COLOUR_ID["green"], 710, 605, 290, 250, 0.9)
        upper = Detection(COLOUR_ID["yellow"], 715, 380, 275, 240, 0.9)
        self.assertEqual(extract_stack([lower, upper]), ["green", "yellow"])

    def test_clothing_shaped_box_is_rejected(self):
        """A long thin box in a cube colour is not a cube."""
        pos = layout(ALL, [])
        dets = [Detection(COLOUR_ID[c], x, y, CUBE, CUBE, 0.9)
                for c, (x, y) in pos.items()]
        shirt = Detection(COLOUR_ID["red"], 100, 200, 240, 60, 0.95)
        self.assertEqual(extract_stack(dets + [shirt]), ALL)


class TestLoneCubeIsNotADeviation(unittest.TestCase):
    """Cubes still lying on the bench must not be called a mistake.

    Seen in a real trace: with only a red cube read, the assistant announced
    "wrong cube, expected green, found red" before the operator had touched
    anything.
    """

    def setUp(self):
        from protocol import ProtocolValidator
        self.v = ProtocolValidator()

    def test_a_single_wrong_cube_is_not_a_deviation(self):
        self.v.update(["red"], 0)
        self.assertEqual(self.v.status, "on_track")
        self.assertEqual(self.v.report()["deviations"], 0)

    def test_two_cubes_in_the_wrong_order_still_are(self):
        self.v.update(["green", "red"], 0)
        self.assertEqual(self.v.status, "deviated")
        self.assertEqual(self.v.report()["deviations"], 1)

    def test_a_wrong_base_pair_is_a_deviation(self):
        self.v.update(["yellow", "green"], 0)
        self.assertEqual(self.v.status, "deviated")


class TestStabilityUnderFlicker(unittest.TestCase):
    """Intermediate states must survive a hand crossing the cubes.

    Requiring the whole window to agree meant no partial tower was ever
    committed live -- only the finished one, which sits still long enough.
    The operator heard nothing between "step 1" and "protocol complete".
    """

    @staticmethod
    def _tower(colours):
        pos = layout(colours, [c for c in ALL if c not in colours])
        return [Detection(COLOUR_ID[c], x, y, CUBE, CUBE, 0.9)
                for c, (x, y) in pos.items()]

    def _run(self, agreement, drop_every=4):
        """Feed a steady 2-cube tower, losing one frame in `drop_every`."""
        t = TrialTracker(stability_frames=12, min_dwell=12,
                         params=StackParams(), agreement=agreement)
        full = self._tower(["green", "yellow"])
        out = []
        for i in range(60):
            dets = [] if i % drop_every == 0 else full
            out.append(tuple(t.update(dets, i)))
        return out

    def test_unanimity_never_commits_under_flicker(self):
        self.assertNotIn(("green", "yellow"), self._run(agreement=1.0))

    def test_majority_commits_under_flicker(self):
        self.assertIn(("green", "yellow"), self._run(agreement=0.6))

    def test_majority_still_ignores_a_minority_misread(self):
        """A reading seen in a quarter of frames must not win."""
        t = TrialTracker(stability_frames=12, min_dwell=12,
                         params=StackParams(), agreement=0.6)
        good = self._tower(["green", "yellow"])
        bogus = self._tower(["green", "yellow", "red", "blue"])
        seen = []
        for i in range(60):
            seen.append(tuple(t.update(bogus if i % 4 == 0 else good, i)))
        self.assertNotIn(("green", "yellow", "red", "blue"), seen)
        self.assertIn(("green", "yellow"), seen)


class TestSetupLatch(unittest.TestCase):
    """Step 1 must survive occlusion but reset when the bench is cleared."""

    def setUp(self):
        from protocol import ProtocolValidator
        self.v = ProtocolValidator()

    def _build(self):
        self.v.update([], 0, present=set(ALL))
        for i, s in enumerate([["green", "yellow"],
                               ["green", "yellow", "red"], ALL], start=1):
            self.v.update(s, i, present=set(ALL))

    def test_occlusion_mid_build_does_not_reset_setup(self):
        self.v.update([], 0, present=set(ALL))
        self.v.update(["green", "yellow"], 1, present={"green", "yellow"})
        self.assertTrue(self.v.setup_done)
        self.assertEqual(self.v.progress, 2)

    def test_clearing_the_bench_returns_to_step_one(self):
        """Finish the protocol, take everything away, start again."""
        self._build()
        self.assertEqual(self.v.progress, 5)
        self.v.update([], 10, present=set())
        self.assertFalse(self.v.setup_done)
        self.assertEqual(self.v.progress, 0)
        self.assertEqual(self.v.next_action(),
                         "lay all four cubes on the work surface")

    def test_putting_them_back_restarts_the_protocol(self):
        self._build()
        self.v.update([], 10, present=set())
        self.v.update([], 20, present=set(ALL))
        self.assertEqual(self.v.progress, 1)
        self.assertEqual(self.v.next_action(), "place yellow on green")

    def test_one_cube_left_on_the_bench_still_counts_as_cleared(self):
        self._build()
        self.v.update([], 10, present={"blue"})
        self.assertEqual(self.v.progress, 0)
