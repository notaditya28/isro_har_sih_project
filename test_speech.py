"""Tests for the spoken guidance.

The announcer is exercised with the engine disabled, so these run anywhere
and never make a sound.
"""

import unittest

from protocol import ProtocolValidator
from speech import Announcer, ProtocolNarrator, spoken_action


class Recorder(Announcer):
    """An announcer that writes lines down instead of speaking them."""

    def __init__(self, cooldown=6.0):
        super().__init__(enabled=False)
        self.enabled = True
        self.available = True
        self.cooldown = cooldown
        self.lines = []
        self.urgent = []

    def say(self, text, key=None, urgent=False):
        key = key or text
        import time
        now = time.monotonic()
        if now - self._said.get(key, -1e9) < self.cooldown:
            return False
        self._said[key] = now
        self.lines.append(text)
        if urgent:
            self.urgent.append(text)
        return True


class TestAnnouncer(unittest.TestCase):
    def test_disabled_announcer_says_nothing(self):
        a = Announcer(enabled=False)
        self.assertFalse(a.say("hello"))
        a.close()

    def test_a_line_is_not_repeated_inside_the_cooldown(self):
        r = Recorder(cooldown=60)
        self.assertTrue(r.say("place the yellow cube", key="k"))
        self.assertFalse(r.say("place the yellow cube", key="k"))
        self.assertEqual(len(r.lines), 1)

    def test_forget_allows_it_again(self):
        r = Recorder(cooldown=60)
        r.say("x", key="k")
        r.forget("k")
        self.assertTrue(r.say("x", key="k"))

    def test_different_keys_are_independent(self):
        r = Recorder(cooldown=60)
        r.say("a", key="one")
        self.assertTrue(r.say("b", key="two"))


class TestNarration(unittest.TestCase):
    def setUp(self):
        self.r = Recorder()
        self.p = ProtocolValidator()
        self.n = ProtocolNarrator(self.r)

    def feed(self, stacks, placed=None, hold=40):
        """`hold` frames per state, so a settled deviation is actually spoken."""
        f = 0
        for s in stacks:
            self.p.update(s, f, placed=placed or {"green"})
            for _ in range(2):
                self.n.update(self.p, frame=f, fps=30.0)
                f += hold

    def test_it_greets_with_the_first_action(self):
        self.n.start(self.p)
        self.assertIn("step one", self.r.lines[0].lower())
        self.assertIn("all four cubes", self.r.lines[0].lower())

    def test_each_completed_step_is_announced_with_the_next_one(self):
        self.feed([["green"], ["green", "yellow"]])
        joined = " ".join(self.r.lines).lower()
        self.assertIn("step 1 done", joined)
        self.assertIn("place the yellow on green", joined)
        self.assertIn("step 2 done", joined)

    def test_two_levels_landing_at_once_give_one_line(self):
        """Not one stale line per event."""
        self.feed([["green", "yellow"]])
        steps = [l for l in self.r.lines if "done" in l.lower()]
        self.assertEqual(len(steps), 1)
        self.assertIn("step 2 done", steps[0].lower())
        self.assertIn("place the red on yellow", steps[0].lower())

    def test_a_flicker_is_not_called_a_mistake(self):
        """A deviation gone by the next frame must never be announced."""
        self.p.update(["green"], 0, placed={"green"})
        self.n.update(self.p, frame=0, fps=30.0)
        self.p.update(["green", "red"], 1, placed={"green"})
        self.n.update(self.p, frame=1, fps=30.0)
        self.p.update(["green"], 2, placed={"green"})
        self.n.update(self.p, frame=2, fps=30.0)
        self.assertFalse(any("wrong cube" in l.lower() for l in self.r.lines))
        self.assertFalse(any("corrected" in l.lower() for l in self.r.lines))

    def test_a_deviation_is_urgent(self):
        self.feed([["green"], ["green", "red"]])
        self.assertTrue(any("wrong cube" in l.lower() for l in self.r.urgent))
        self.assertTrue(any("expected yellow" in l.lower()
                            for l in self.r.lines))

    def test_a_correction_is_announced_and_rearms_the_warning(self):
        self.feed([["green"], ["green", "red"], ["green"]])
        self.assertTrue(any("corrected" in l.lower() for l in self.r.lines))
        # The same mistake made again must warn again, not be swallowed.
        before = len(self.r.lines)
        self.feed([["green", "red"]])
        self.assertGreater(len(self.r.lines), before)

    def test_completion_is_announced_once(self):
        self.feed([["green"], ["green", "yellow"],
                   ["green", "yellow", "red"],
                   ["green", "yellow", "red", "blue"]])
        done = [l for l in self.r.lines if "protocol complete" in l.lower()]
        self.assertEqual(len(done), 1)

    def test_a_collapse_is_announced(self):
        self.feed([["green"], ["green", "yellow"],
                   ["green", "yellow", "red"], ["green"]])
        self.assertTrue(any("come apart" in l.lower() for l in self.r.lines))


class TestSceneHelp(unittest.TestCase):
    def setUp(self):
        self.r = Recorder()
        self.n = ProtocolNarrator(self.r)

    def test_a_briefly_missing_cube_is_not_announced(self):
        """Cubes vanish for a frame constantly as a hand passes over them."""
        for f in range(10):
            self.n.report_scene(["red"], "ok", f, 30)
        self.assertEqual(self.r.lines, [])

    def test_a_persistently_missing_cube_is_announced(self):
        for f in range(0, 200, 5):
            self.n.report_scene(["red"], "ok", f, 30)
        self.assertTrue(any("red cube is not visible" in l.lower()
                            for l in self.r.lines))

    def test_an_empty_scene_is_announced_at_once(self):
        self.n.report_scene(["green", "yellow", "red", "blue"], "ok", 0, 30)
        self.assertTrue(any("no cubes in view" in l.lower()
                            for l in self.r.lines))

    def test_poor_light_is_announced(self):
        self.n.report_scene([], "dark", 0, 30)
        self.assertTrue(any("light is too low" in l.lower()
                            for l in self.r.lines))


class TestPhrasing(unittest.TestCase):
    def test_actions_read_naturally(self):
        self.assertEqual(spoken_action("place yellow on green"),
                         "place the yellow on green")

    def test_empty_action_is_empty(self):
        self.assertEqual(spoken_action(None), "")


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestFlickeringCube(unittest.TestCase):
    """A cube that blinks in and out must still be reported missing.

    The first version reset the missing-timer on any single sighting, so a
    flickering cube was never announced -- which is what made the live demo
    fall silent after the opening line.
    """

    def setUp(self):
        self.r = Recorder()
        self.n = ProtocolNarrator(self.r, missing_seconds=2.0)

    def test_a_cube_gone_for_two_seconds_is_reported(self):
        for f in range(0, 120):
            self.n.report_scene(["red"], "ok", f, 30)
        self.assertTrue(any("red cube is not visible" in l.lower()
                            for l in self.r.lines))

    def test_recovery_is_announced_after_a_warning(self):
        for f in range(0, 120):
            self.n.report_scene(["red"], "ok", f, 30)
        for f in range(120, 140):
            self.n.report_scene([], "ok", f, 30)
        self.assertTrue(any("red cube is visible again" in l.lower()
                            for l in self.r.lines))

    def test_recovery_is_silent_if_nothing_was_warned(self):
        self.n.report_scene(["red"], "ok", 0, 30)
        self.n.report_scene([], "ok", 5, 30)
        self.assertFalse(any("visible again" in l.lower()
                             for l in self.r.lines))

    def test_nothing_is_said_before_the_window_fills(self):
        self.n.report_scene(["red"], "ok", 500, 30, ready=False)
        self.assertEqual(self.r.lines, [])


class TestReminders(unittest.TestCase):
    """The assistant must not go quiet exactly when the operator is stuck."""

    def setUp(self):
        self.r = Recorder(cooldown=0.0)
        self.p = ProtocolValidator()
        self.n = ProtocolNarrator(self.r, remind_seconds=10.0)

    def test_the_current_step_is_restated_after_a_silence(self):
        self.n.remind(self.p, 0, 30)          # starts the clock
        self.n.remind(self.p, 100, 30)        # too soon
        self.assertEqual(self.r.lines, [])
        self.n.remind(self.p, 400, 30)        # >10s later
        self.assertTrue(any("all four cubes" in l.lower()
                            for l in self.r.lines))

    def test_speaking_resets_the_silence_clock(self):
        self.n.remind(self.p, 0, 30)
        self.p.update(["green"], 10, placed={"green"})
        self.n.update(self.p, frame=10, fps=30)   # says "step 1 done"
        before = len(self.r.lines)
        self.n.remind(self.p, 200, 30)            # <10s since that line
        self.assertEqual(len(self.r.lines), before)

    def test_a_finished_protocol_is_not_nagged(self):
        for i, s in enumerate([["green"], ["green", "yellow"],
                               ["green", "yellow", "red"],
                               ["green", "yellow", "red", "blue"]]):
            self.p.update(s, i, placed={"green"})
            self.n.update(self.p, frame=i, fps=30)
        before = len(self.r.lines)
        self.n.remind(self.p, 10000, 30)
        self.assertEqual(len(self.r.lines), before)


class TestCalibrationWarning(unittest.TestCase):
    def test_it_says_so_when_the_desk_is_not_calibrated(self):
        r = Recorder()
        n = ProtocolNarrator(r)
        n.start(ProtocolValidator(), calibrated=False)
        self.assertTrue(any("not calibrated" in l.lower() for l in r.lines))

    def test_it_stays_quiet_when_calibrated(self):
        r = Recorder()
        n = ProtocolNarrator(r)
        n.start(ProtocolValidator(), calibrated=True)
        self.assertFalse(any("calibrat" in l.lower() for l in r.lines))


class TestLatestWins(unittest.TestCase):
    """Speech must describe the situation now, not work through a backlog."""

    def setUp(self):
        from speech import Announcer
        self.a = Announcer(enabled=False)      # no engine, no thread
        self.a.enabled = True
        self.a.cooldown = 0.0

    def test_a_newer_line_replaces_an_unspoken_one(self):
        self.a.say("step one done", key="a")
        self.a.say("step two done", key="b")
        self.a.say("step three done", key="c")
        self.assertEqual(self.a._pending, "step three done")

    def test_an_urgent_line_is_not_displaced_by_a_routine_one(self):
        self.a.say("wrong cube", key="dev", urgent=True)
        self.a.say("the red cube is not visible", key="miss")
        self.assertEqual(self.a._pending, "wrong cube")

    def test_an_urgent_line_replaces_a_routine_one(self):
        self.a.say("the red cube is not visible", key="miss")
        self.a.say("wrong cube", key="dev", urgent=True)
        self.assertEqual(self.a._pending, "wrong cube")
        self.assertTrue(self.a._purge.is_set())

    def test_a_later_urgent_line_replaces_an_earlier_one(self):
        self.a.say("wrong cube", key="dev", urgent=True)
        self.a.say("protocol complete", key="done", urgent=True)
        self.assertEqual(self.a._pending, "protocol complete")


class TestDisplacedLinesAreNotLost(unittest.TestCase):
    """A line dropped unspoken must not also be silenced by its cooldown.

    Latest-wins means a line can be replaced before it is ever said. If the
    cooldown were stamped when the line was *offered*, that line would then
    stay suppressed for the whole window and simply never be heard -- which
    is how missing-cube warnings went quiet.
    """

    def setUp(self):
        from speech import Announcer
        self.a = Announcer(enabled=False)
        self.a.enabled = True
        self.a.cooldown = 60.0

    def test_a_displaced_line_can_be_offered_again(self):
        self.a.say("the red cube is not visible", key="miss")
        self.a.say("step 2 done", key="step")        # displaces it, unspoken
        self.assertEqual(self.a._pending, "step 2 done")
        # The displaced warning must still be sayable.
        self.assertTrue(self.a.say("the red cube is not visible", key="miss"))

    def test_a_line_that_was_actually_taken_still_respects_cooldown(self):
        self.a.say("the red cube is not visible", key="miss")
        with self.a._lock:                            # simulate the worker
            self.a._pending = None
            self.a._pending_key = None
        self.assertFalse(self.a.say("the red cube is not visible", key="miss"))


class TestAdvisoriesFireOnlyWhenTrue(unittest.TestCase):
    """Room advisories are worth one line when they start, not a chant."""

    def setUp(self):
        self.r = Recorder(cooldown=0.0)
        self.n = ProtocolNarrator(self.r)

    def test_good_light_says_nothing(self):
        for f in range(200):
            self.n.report_scene([], "ok", f, 30)
        self.assertEqual(self.r.lines, [])

    def test_low_light_is_announced_once_while_it_persists(self):
        for f in range(200):
            self.n.report_scene([], "dark", f, 30)
        dark = [l for l in self.r.lines if "too low" in l.lower()]
        self.assertEqual(len(dark), 1)

    def test_it_warns_again_after_the_light_recovers(self):
        for f in range(50):
            self.n.report_scene([], "dark", f, 30)
        for f in range(50, 100):
            self.n.report_scene([], "ok", f, 30)
        for f in range(100, 150):
            self.n.report_scene([], "dark", f, 30)
        dark = [l for l in self.r.lines if "too low" in l.lower()]
        self.assertEqual(len(dark), 2)

    def test_washed_out_light_has_its_own_line(self):
        for f in range(60):
            self.n.report_scene([], "bright", f, 30)
        self.assertTrue(any("washed out" in l.lower() for l in self.r.lines))
