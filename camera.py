"""Opening a webcam on Windows, without the long blank wait.

OpenCV's default Windows backend (MSMF) can take many seconds to hand over a
usable stream, and during that time it returns frames that are blank or a
driver placeholder -- which looks exactly like a broken program. DirectShow
opens far faster, so it is tried first, and either way the caller is told
when the picture is genuinely live rather than being shown grey.
"""

import time

import cv2

# A placeholder or lens-capped frame is almost flat; real scenes are not.
BLANK_STD = 12.0


def open_camera(source, width=1280, height=720, warmup=6.0, on_status=None):
    """Open `source` and wait for a real picture.

    Returns (capture, info). `info` reports which backend worked, how long the
    warm-up took, and whether a live picture ever arrived -- a shuttered or
    disabled camera opens fine and streams a placeholder forever, so "opened"
    is not the same as "working".
    """
    def say(msg):
        if on_status:
            on_status(msg)

    attempts = []
    if isinstance(source, int):
        # DirectShow first: on this platform it is the fast one.
        attempts = [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF),
                    ("default", None)]
    else:
        attempts = [("default", None)]

    cap, backend = None, None
    for name, api in attempts:
        say(f"opening camera via {name}...")
        t0 = time.perf_counter()
        c = cv2.VideoCapture(source, api) if api is not None \
            else cv2.VideoCapture(source)
        if c.isOpened():
            cap, backend = c, name
            say(f"opened via {name} in {time.perf_counter() - t0:.1f}s")
            break
        c.release()
    if cap is None:
        return None, {"error": f"could not open source {source!r}",
                      "backend": None, "live": False}

    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    say("waiting for the sensor to wake up...")
    t0, frames, live, last = time.perf_counter(), 0, False, None
    first_good = None
    while time.perf_counter() - t0 < warmup:
        ok, frame = cap.read()
        if not ok:
            continue
        frames += 1
        last = frame
        if not is_blank(frame):
            if first_good is None:
                first_good = time.perf_counter()
                live = True
            # Keep reading briefly to time the real frame rate.
            if time.perf_counter() - first_good > 0.7:
                break
    took = time.perf_counter() - t0
    say(f"picture live after {took:.1f}s" if live else
        "camera is streaming a blank picture")

    fps, fps_source = sane_fps(cap.get(cv2.CAP_PROP_FPS))
    if fps is None and first_good and frames > 4:
        measured = frames / max(took, 1e-6)
        fps, fps_source = sane_fps(measured)
        fps_source = "measured" if fps else None
    if fps is None:
        fps, fps_source = 30.0, "assumed"

    return cap, {"backend": backend, "warmup_s": round(took, 2),
                 "warmup_frames": frames, "live": live,
                 "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                 "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                 "fps": fps, "fps_source": fps_source,
                 "sample": last}


def sane_fps(value):
    """-> (fps, "reported") or (None, None) if the driver is talking nonsense.

    DirectShow on this laptop reports -1.0. The obvious `value or 30.0` does
    not catch that -- -1.0 is truthy -- so the bogus rate propagates into
    every threshold expressed in seconds: a 0.4s smoothing window becomes one
    frame, and an 18s reminder fires every 18 frames.
    """
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None, None
    if 5.0 <= value <= 240.0:
        return value, "reported"
    return None, None


def is_blank(frame):
    """True for a placeholder, a capped lens, or a not-yet-woken sensor."""
    if frame is None or frame.size == 0:
        return True
    small = cv2.resize(frame, (96, 54), interpolation=cv2.INTER_AREA)
    return float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).std()) < BLANK_STD


def brightness(frame):
    """Mean luma, 0-255."""
    small = cv2.resize(frame, (96, 54), interpolation=cv2.INTER_AREA)
    return float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean())


def exposure_advice(value):
    """-> (state, advice) for a mean-luma reading."""
    if value < 55:
        return "dark", "too dark - add a lamp or turn on the room light"
    if value < 75:
        return "dim", "a little dark - more light would steady the detections"
    if value > 205:
        return "bright", "washed out - move away from the window or dim the lamp"
    return "ok", ""


BLANK_HELP = (
    "The camera opened but is sending a blank picture. Usually one of:\n"
    "  - the privacy shutter is closed, or F8 / the camera key has muted it\n"
    "  - another app (Teams, Zoom, the Camera app) is holding the camera\n"
    "  - Windows camera permission is off for desktop apps\n"
    "  - a different device is on index 0; try --source 1"
)
