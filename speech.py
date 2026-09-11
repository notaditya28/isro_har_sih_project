"""Spoken guidance for the assistant.

An operator building a tower is looking at their hands, not at a screen, so
the useful half of this system is the half you can hear. Speech runs on the
offline Windows voice -- no network, which is the whole premise of an
on-board assistant.

Two rules keep it bearable rather than maddening. Nothing is said twice
inside a cooldown, and routine guidance is dropped the moment something
urgent needs saying: being told "next, place red on yellow" after you have
already been warned you made a mistake is worse than silence.

Synthesis happens on its own thread. The video loop never waits for it -- a
frame dropped for speech would show up as a stutter exactly when the operator
is being corrected.
"""

import threading
import time

from protocol import CORRECTED, DEVIATION, REGRESSION, STEP_COMPLETED


# SAPI Speak() flags.
SVSF_ASYNC = 1
SVSF_PURGE = 2


class Announcer:
    """Speaks lines in the background, without repeating itself.

    Uses the Windows speech API directly rather than pyttsx3. Measured on
    this machine, a persistent pyttsx3 engine speaks the first line and then
    silently does nothing -- `runAndWait()` returns in 0.06s having produced
    no audio -- and re-creating the engine per line does not help, because
    its driver state is process-global. SAPI called directly speaks every
    line. pyttsx3 is kept only as a fallback off Windows.
    """

    def __init__(self, enabled=True, rate=170, voice=None, cooldown=6.0,
                 volume=1.0):
        self.enabled = enabled
        self.cooldown = cooldown
        self.available = False
        self.error = None
        self.backend = None
        # One slot, not a queue: whatever is true *now* is what gets said
        # next. A backlog would have the assistant narrating a situation the
        # operator has already moved past.
        self._pending = None
        self._pending_key = None
        self._pending_urgent = False
        self._said = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._purge = threading.Event()
        self._wake = threading.Event()
        self._thread = None
        if not enabled:
            return
        self._thread = threading.Thread(
            target=self._run, args=(rate, voice, volume), daemon=True)
        self._thread.start()
        for _ in range(60):
            if self.available or self.error:
                break
            time.sleep(0.05)

    # -- engines ----------------------------------------------------------
    def _open_sapi(self, rate, voice, volume):
        import comtypes
        import comtypes.client
        comtypes.CoInitialize()
        sapi = comtypes.client.CreateObject("SAPI.SpVoice")
        # SAPI rate is -10..10 around roughly 175 words per minute.
        sapi.Rate = max(-10, min(10, round((rate - 175) / 25)))
        sapi.Volume = max(0, min(100, int(volume * 100)))
        if voice:
            for token in sapi.GetVoices():
                if voice.lower() in token.GetDescription().lower():
                    sapi.Voice = token
                    break
        return sapi

    def _run(self, rate, voice, volume):
        sapi = None
        try:
            sapi = self._open_sapi(rate, voice, volume)
            self.backend = "sapi"
            self.available = True
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"

        engine = None
        if sapi is None:                       # not Windows, or no SAPI
            try:
                import pyttsx3
                engine = pyttsx3.init()
                engine.setProperty("rate", rate)
                engine.setProperty("volume", volume)
                self.backend = "pyttsx3"
                self.available = True
                self.error = None
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
                return

        while not self._stop.is_set():
            if not self._wake.wait(0.2):
                continue
            self._wake.clear()
            with self._lock:
                text = self._pending
                self._pending = None
                self._pending_key = None
                self._pending_urgent = False
            if text is None:
                if self._stop.is_set():
                    break
                continue
            try:
                if sapi is not None:
                    self._speak_sapi(sapi, text)
                else:
                    engine.say(text)
                    engine.runAndWait()
            except Exception:
                pass                            # one bad line must not end speech

        if sapi is not None:
            try:
                import comtypes
                sapi.Speak("", SVSF_PURGE)
                comtypes.CoUninitialize()
            except Exception:
                pass
        elif engine is not None:
            try:
                engine.stop()
            except Exception:
                pass

    def _speak_sapi(self, sapi, text):
        """Speak asynchronously, so an urgent line can cut this one short."""
        self._purge.clear()
        sapi.Speak(text, SVSF_ASYNC)
        while not sapi.WaitUntilDone(100):
            if self._purge.is_set() or self._stop.is_set():
                sapi.Speak("", SVSF_PURGE)
                return

    # -- api --------------------------------------------------------------
    def say(self, text, key=None, urgent=False):
        """Offer a line. It is spoken when the current one finishes.

        Only the most recent offer survives -- a line that arrives while
        another is being spoken replaces whatever was waiting, so the
        assistant always says the current situation rather than working
        through a stale backlog. An urgent line additionally cuts off
        whatever is talking, and is never displaced by a routine one.
        """
        if not self.enabled or not text:
            return False
        key = key or text
        now = time.monotonic()
        with self._lock:
            if now - self._said.get(key, -1e9) < self.cooldown:
                return False
            if self._pending_urgent and not urgent:
                return False              # do not bury a warning
            # Whatever was waiting is about to be dropped unspoken. Clear its
            # cooldown, or a displaced line stays silently suppressed for the
            # whole cooldown window and the operator simply never hears it.
            if self._pending_key and self._pending_key != key:
                self._said.pop(self._pending_key, None)
            self._said[key] = now
            self._pending = text
            self._pending_key = key
            self._pending_urgent = urgent
        if urgent:
            self._purge.set()             # cut off whatever is talking
        self._wake.set()
        return True

    def forget(self, key):
        """Allow `key` to be spoken again immediately."""
        with self._lock:
            self._said.pop(key, None)

    def close(self):
        self._stop.set()
        self._purge.set()
        self._wake.set()
        if self._thread:
            self._thread.join(timeout=3.0)


def spoken_action(action):
    """Turn 'place yellow on green' into something worth hearing."""
    if not action:
        return ""
    return action.replace("place ", "place the ").replace(
        " on the work surface", " on the work surface")


class ProtocolNarrator:
    """Speaks the protocol as it changes.

    Deliberately driven by *state*, not by the event log. Several events can
    land in one update -- two levels completing at once, or a slip made and
    fixed between frames -- and narrating each in turn produces a pile-up of
    lines that all quote the same next action, one of them describing a step
    that is already two steps stale.

    Deviations also have to settle before they are spoken. Detection flickers
    while a hand crosses the cubes, and being told you made a mistake you did
    not make is worse than being told nothing.
    """

    def __init__(self, announcer, speak_missing=True, hold_seconds=0.6,
                 missing_seconds=2.0, remind_seconds=18.0,
                 advisory_seconds=45.0):
        self.voice = announcer
        self.speak_missing = speak_missing
        self.hold_seconds = hold_seconds
        self.missing_seconds = missing_seconds
        self.remind_seconds = remind_seconds
        # Advisories are about the room, not the work. They are worth saying
        # when they start being true and not again for a long while.
        self.advisory_seconds = advisory_seconds
        self._light_state = "ok"
        self._last_spoke = None
        self._greeted = False
        self._progress = 0
        self._events_seen = 0
        self._deviation_since = None
        self._deviation_spoken = False
        self._deviation_key = None
        self._missing_since = {}

    def _say(self, text, key=None, urgent=False, frame=None):
        """Speak, and remember when -- the reminder is silence-triggered."""
        spoke = self.voice.say(text, key=key, urgent=urgent)
        if spoke and frame is not None:
            self._last_spoke = frame
        return spoke

    def start(self, protocol, calibrated=True):
        if self._greeted:
            return
        self._greeted = True
        if not calibrated:
            self._say("Desk not calibrated. Stacking may be misread. "
                      "Run calibrate dot pie for reliable results.",
                      key="uncalibrated", frame=0)
        self._say(
            f"Ready. Step one of {protocol.steps_total()}. "
            f"{spoken_action(protocol.next_action()).capitalize()}.",
            key="ready", frame=0)

    def update(self, protocol, frame=0, fps=30.0):
        """Speak whatever the change in state warrants -- at most two lines."""
        new_events = protocol.events[self._events_seen:]
        self._events_seen = len(protocol.events)
        hold = max(1, int(self.hold_seconds * max(fps, 1)))
        nxt = spoken_action(protocol.next_action())

        # A collapse outranks everything else worth saying.
        if any(e.kind == REGRESSION for e in new_events):
            self._say(
                f"The tower has come apart. {nxt.capitalize()}." if nxt
                else "The tower has come apart.",
                key=f"fell{protocol.progress}", urgent=True, frame=frame)
            self._progress = protocol.progress
            return

        if protocol.status == "deviated":
            if self._deviation_since is None:
                self._deviation_since = frame
            elif (frame - self._deviation_since >= hold
                    and not self._deviation_spoken):
                bad = next((e for e in reversed(protocol.events)
                            if e.kind == DEVIATION), None)
                if bad:
                    self._deviation_key = f"dev{bad.step}"
                    self._say(f"Wrong cube. {bad.detail.capitalize()}.",
                              key=self._deviation_key, urgent=True, frame=frame)
                    self._deviation_spoken = True
            return

        # Back on track. Only mention the fix if the warning was actually said.
        if self._deviation_since is not None:
            was_spoken = self._deviation_spoken
            self._deviation_since = None
            self._deviation_spoken = False
            if self._deviation_key:
                # Re-arm: making the same mistake again must warn again.
                self.voice.forget(self._deviation_key)
                self._deviation_key = None
            if was_spoken:
                self._say(
                    f"Corrected. {nxt.capitalize()}." if nxt else "Corrected.",
                    key=f"fix{protocol.progress}", frame=frame)
                self._progress = protocol.progress
                return

        if protocol.progress > self._progress:
            done = protocol.progress
            self._progress = done
            if protocol.status == "complete":
                self._say(
                    "Protocol complete. All four cubes in the correct order.",
                    key="complete", urgent=True, frame=frame)
            else:
                # One line for however many levels landed since last time.
                self._say(f"Step {done} done. {nxt.capitalize()}.",
                          key=f"step{done}", frame=frame)
        elif protocol.progress < self._progress:
            self._progress = protocol.progress

    def report_scene(self, missing, light_state, frame_index, fps,
                     ready=True):
        """Spoken help about what the camera can and cannot see.

        A cube is only reported missing once it has been gone for a couple of
        seconds. Reporting per frame would talk over every hand movement --
        but the timer must not reset on a single stray detection either, or a
        flickering cube is never reported at all, which is the failure this
        replaced.
        """
        if not self.speak_missing or not ready:
            return

        # Spoken on the transition into bad light, not while it persists --
        # and re-armed once the light recovers, so a later dimming is heard.
        if light_state != self._light_state:
            if light_state in ("dark", "bright"):
                self.voice.forget(f"light{light_state}")
                self._say(
                    "The light is too low for reliable detection."
                    if light_state == "dark"
                    else "The picture is washed out. Reduce the light.",
                    key=f"light{light_state}", frame=frame_index)
            self._light_state = light_state

        gone = set(missing)
        threshold = self.missing_seconds * max(fps, 1)

        if len(gone) >= 4:
            self._say("No cubes in view. Point the camera at the desk.",
                           key="nocubes", frame=frame_index)
        else:
            self.voice.forget("nocubes")
            for colour in sorted(gone):
                first = self._missing_since.setdefault(colour, frame_index)
                if frame_index - first > threshold:
                    self._say(f"The {colour} cube is not visible.",
                                   key=f"missing{colour}", frame=frame_index)

        for colour in list(self._missing_since):
            if colour not in gone:
                had_warned = (frame_index - self._missing_since[colour]
                              > threshold)
                self._missing_since.pop(colour, None)
                self.voice.forget(f"missing{colour}")
                if had_warned:
                    self._say(f"The {colour} cube is visible again.",
                                   key=f"back{colour}", frame=frame_index)

    def remind(self, protocol, frame_index, fps):
        """Re-state the current step when nothing has happened for a while.

        Without this the assistant goes quiet exactly when the operator is
        stuck, which is when they most need to hear what it is waiting for.
        """
        if protocol.status == "complete":
            return
        gap = self.remind_seconds * max(fps, 1)
        if self._last_spoke is None:
            self._last_spoke = frame_index
            return
        if frame_index - self._last_spoke < gap:
            return
        nxt = spoken_action(protocol.next_action())
        if not nxt:
            return
        self.voice.forget("remind")
        self._say(f"Step {protocol.current_step} of {protocol.steps_total()}. "
                  f"{nxt.capitalize()}.", key="remind", frame=frame_index)

    def note_spoke(self, frame_index):
        self._last_spoke = frame_index
