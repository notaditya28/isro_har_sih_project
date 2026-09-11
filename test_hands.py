"""Tests for the MediaPipe hand wrapper.

Skipped wholesale when MediaPipe or its model asset is absent, so the rest of
the suite still runs on a machine without them.
"""

import os
import unittest

import numpy as np

from hands import DEFAULT_MODEL, null_tracker

try:
    import mediapipe  # noqa: F401
    HAVE_MP = True
except ImportError:
    HAVE_MP = False

HAVE_MODEL = os.path.exists(DEFAULT_MODEL)
reason = ("mediapipe not installed" if not HAVE_MP
          else "hand_landmarker.task not downloaded")


class TestNullTracker(unittest.TestCase):
    def test_returns_no_hands(self):
        self.assertEqual(null_tracker(None), [])

    def test_accepts_a_frame_index(self):
        self.assertEqual(null_tracker(None, 42), [])


@unittest.skipUnless(HAVE_MP and HAVE_MODEL, reason)
class TestHandTracker(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from hands import HandTracker
        cls.tracker = HandTracker(fps=30.0)

    @classmethod
    def tearDownClass(cls):
        cls.tracker.close()

    def test_blank_frame_yields_no_hands(self):
        blank = np.full((480, 640, 3), 30, np.uint8)
        self.assertEqual(self.tracker(blank, 0), [])

    def test_timestamps_must_advance(self):
        """VIDEO mode rejects a rewound clock; reset() makes reuse safe."""
        blank = np.full((480, 640, 3), 30, np.uint8)
        self.tracker.reset()
        for i in range(3):
            self.tracker(blank, i)
        self.tracker.reset()
        self.assertEqual(self.tracker(blank, 0), [])   # no exception

    def test_missing_model_gives_an_actionable_error(self):
        from hands import HandTracker
        with self.assertRaises(FileNotFoundError) as ctx:
            HandTracker(model_path="does/not/exist.task")
        self.assertIn("curl", str(ctx.exception))


@unittest.skipUnless(HAVE_MP and HAVE_MODEL, reason)
class TestOnRealFootage(unittest.TestCase):
    """Hands must actually be found in the corpus, not merely not crash."""

    VIDEO = ("videos/SIH data/Correct/front view (laptop)/"
             "WIN_20260907_22_54_28_Pro.mp4")

    @unittest.skipUnless(os.path.exists(VIDEO), "corpus not extracted")
    def test_finds_hands_in_a_real_clip(self):
        import cv2
        from hands import HandTracker

        cap = cv2.VideoCapture(self.VIDEO)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        tracker = HandTracker(fps=fps)
        found = total = 0
        try:
            for i in range(120):
                ok, frame = cap.read()
                if not ok:
                    break
                total += 1
                hs = tracker(frame, i)
                found += bool(hs)
                for h in hs:
                    # A partially out-of-frame hand legitimately extrapolates
                    # past the edge; only wild values indicate a bug.
                    self.assertTrue(-frame.shape[1] < h.x < 2 * frame.shape[1])
                    self.assertTrue(-frame.shape[0] < h.y < 2 * frame.shape[0])
        finally:
            cap.release()
            tracker.close()
        self.assertGreater(total, 0)
        self.assertGreater(found / total, 0.2,
                           "hands found in under 20% of frames")

    @unittest.skipUnless(os.path.exists(VIDEO), "corpus not extracted")
    def test_hand_labels_are_unique_per_frame(self):
        """The recogniser keys state machines by label, so collisions matter."""
        import cv2
        from hands import HandTracker

        cap = cv2.VideoCapture(self.VIDEO)
        tracker = HandTracker(fps=cap.get(cv2.CAP_PROP_FPS) or 30.0)
        try:
            for i in range(120):
                ok, frame = cap.read()
                if not ok:
                    break
                labels = [h.label for h in tracker(frame, i)]
                self.assertEqual(len(labels), len(set(labels)))
        finally:
            cap.release()
            tracker.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestFrameRateSanity(unittest.TestCase):
    """A driver reporting a nonsense frame rate must not poison the clocks.

    DirectShow on this laptop returns -1.0, and `value or 30.0` does not
    catch it because -1.0 is truthy. Every threshold expressed in seconds
    then collapses: a 0.4s smoothing window becomes a single frame.
    """

    def test_nonsense_rates_are_rejected(self):
        from camera import sane_fps
        for bad in (-1.0, 0.0, None, 1e9, "x", 2.0, 500.0):
            self.assertEqual(sane_fps(bad), (None, None), f"accepted {bad!r}")

    def test_plausible_rates_are_kept(self):
        from camera import sane_fps
        for good in (15.0, 24.0, 29.97, 30.0, 60.0, 120.0):
            fps, source = sane_fps(good)
            self.assertAlmostEqual(fps, good)
            self.assertEqual(source, "reported")
