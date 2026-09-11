"""Real-time on-board assistant demo.

Runs the whole stack live -- webcam or video file -- and shows what the
assistant would tell the operator while the experiment is happening: which
step they are on, which cubes it can actually see, what to do next, and an
immediate alert when the sequence deviates. Nothing here talks to a network;
the point of the exercise is that it works with no ground link.

    python live_demo.py                 # default camera
    python live_demo.py --source clip.mp4 --loop
    python live_demo.py --record out.mp4

Keys:  q quit   r reset the trial   space pause
"""

import argparse, time
from collections import deque

import cv2
import numpy as np

from activity import ActivityRecognizer
from camera import (BLANK_HELP, brightness, exposure_advice, is_blank,
                    open_camera)
from desk import DeskPlane
from hands import HandTracker, null_tracker
from protocol import ProtocolValidator
from run_trial import yolo_detector
from speech import Announcer, ProtocolNarrator
from stack_verifier import CLASS_NAMES, StackParams, TrialTracker

BGR = {"green": (0, 200, 0), "yellow": (0, 215, 255),
       "red": (0, 0, 220), "blue": (220, 60, 0)}
DIM = (130, 130, 130)
PANEL_BG = (28, 28, 28)
PANEL_W = 290
WINDOW = "BAS cube-stacking assistant"


class Session:
    """One trial's worth of state, cheap to throw away and recreate."""

    def __init__(self, fps, params, stability_sec, desk=None, speaking=False):
        n = max(1, round(stability_sec * fps))
        self.desk = desk
        self.speaking = speaking
        self.tracker = TrialTracker(stability_frames=n, min_dwell=n,
                                    params=params, desk=desk)
        self.activity = ActivityRecognizer(fps=fps)
        self.protocol = ProtocolValidator()
        self.frame = 0
        # Presence is judged over a window, not a single frame: detections
        # flicker constantly as a hand crosses the cubes, and a cube that
        # blinks in for one frame must not read as reliably present.
        self._window = deque(maxlen=max(4, int(1.0 * fps)))
        self.last_stack = []

    def step(self, dets, hands):
        self._window.append({d.name for d in dets})
        stack = self.tracker.update(dets, self.frame)
        self.last_stack = stack
        self.activity.update(hands, dets, self.frame)
        self.protocol.update(stack, self.frame, present=self.present(),
                             placed=set(self.activity.placement_order()))
        self.frame += 1
        return stack

    def seen_fraction(self, colour):
        """Share of the last second of frames this colour appeared in."""
        if not self._window:
            return 0.0
        return sum(colour in s for s in self._window) / len(self._window)

    def present(self, threshold=0.25):
        """Colours the camera is reliably seeing right now."""
        return {c for c in CLASS_NAMES.values()
                if self.seen_fraction(c) >= threshold}

    def warmed_up(self):
        return len(self._window) == self._window.maxlen


def text(img, s, xy, size=0.5, colour=(235, 235, 235), weight=1):
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, size, colour, weight,
                cv2.LINE_AA)


def wrap(s, width):
    out, line = [], ""
    for word in s.split():
        if len(line) + len(word) + 1 > width:
            out.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    if line:
        out.append(line)
    return out


def draw_panel(frame, sess, fps_now, scene):
    strip = frame[:, :PANEL_W]
    frame[:, :PANEL_W] = cv2.addWeighted(
        strip, 0.18, (strip * 0 + PANEL_BG).astype(strip.dtype), 0.82, 0)
    p = sess.protocol

    y = 30
    text(frame, "PROTOCOL", (14, y), 0.58, weight=2)
    y += 24
    for i in range(1, p.steps_total() + 1):
        done = i <= p.progress
        label = p.step_label(i)
        colour = next((c for c in BGR if label.startswith(f"place {c} ")), None)
        tint = BGR[colour] if (done and colour) else (
            (150, 210, 150) if done else DIM)
        line = label if len(label) < 30 else label[:28] + ".."
        text(frame, f"{'[x]' if done else '[ ]'} {i}. {line}", (14, y), 0.44,
             tint, 2 if done else 1)
        y += 21

    # Which cubes the camera can actually see, and which it cannot. Without
    # this the operator cannot tell a missing cube from a missed detection.
    y += 16
    text(frame, "CUBES IN VIEW", (14, y), 0.5, weight=2)
    y += 22
    seen = sess.present()
    for colour in CLASS_NAMES.values():
        here = colour in seen
        text(frame, f"{'*' if here else '.'}  {colour}", (14, y), 0.48,
             BGR[colour] if here else DIM, 2 if here else 1)
        if not here:
            text(frame, "not visible", (155, y), 0.42, (110, 110, 210))
        y += 21

    y += 14
    text(frame, "SCENE", (14, y), 0.5, weight=2)
    y += 21
    lit, advice = scene
    text(frame, f"voice: {'on' if sess.speaking else 'off'}", (185, y - 19),
         0.45, (150, 210, 150) if sess.speaking else DIM)
    text(frame, "desk: calibrated" if sess.desk else "desk: not calibrated",
         (14, y), 0.45,
         (150, 210, 150) if sess.desk else (110, 140, 235))
    y += 19
    text(frame, f"light: {lit}", (14, y), 0.45,
         (235, 235, 235) if lit == "ok" else (90, 160, 235))
    text(frame, f"{fps_now:.0f} fps", (185, y), 0.45, (150, 150, 150))
    y += 22

    missing = [c for c in CLASS_NAMES.values() if c not in seen]
    if not sess.desk:
        hint = ("desk not calibrated - run calibrate.py, or a cube behind "
                "another may read as stacked on it")
    elif advice:
        hint = advice
    elif len(missing) == len(CLASS_NAMES):
        hint = "no cubes found - point the camera at the desk"
    elif missing:
        hint = (f"{', '.join(missing)} not visible: move it clear of the "
                "others, or pull the camera back")
    else:
        hint = "all four cubes visible"
    for line in wrap(hint, 33)[:4]:
        text(frame, line, (14, y), 0.42, (170, 190, 210))
        y += 17

    text(frame, f"reading: {'/'.join(sess.last_stack) or '-'}",
         (14, frame.shape[0] - 96), 0.44, (215, 215, 215))
    text(frame, f"verified: {sess.protocol.progress} of "
                f"{sess.protocol.steps_total()} steps",
         (14, frame.shape[0] - 78), 0.42, (170, 170, 170))
    return frame


def draw_banner(frame, sess):
    h, w = frame.shape[:2]
    p = sess.protocol
    deviated = p.status == "deviated"
    colour = (0, 0, 200) if deviated else (
        (0, 140, 0) if p.status == "complete" else (45, 45, 45))
    cv2.rectangle(frame, (0, h - 58), (w, h), colour, -1)
    if deviated:
        last = next((e for e in reversed(p.events) if e.kind == "deviation"),
                    None)
        msg = f"DEVIATION - {last.detail}" if last else "DEVIATION"
        sub = f"fix step {p.current_step}: {p.next_action()}"
    elif p.status == "complete":
        msg, sub = "PROTOCOL COMPLETE", "all four cubes in the correct order"
    else:
        msg = f"STEP {p.current_step} OF {p.steps_total()}"
        sub = f"next: {p.next_action()}"
    text(frame, msg, (14, h - 34), 0.66, (255, 255, 255), 2)
    text(frame, sub, (14, h - 12), 0.5, (240, 240, 240))
    return frame


def draw_scene(frame, dets, hands, stack, sess, fps_now, scene):
    for d in dets:
        c = BGR[d.name]
        x1, y1 = int(d.x - d.w / 2), int(d.y - d.h / 2)
        x2, y2 = int(d.x + d.w / 2), int(d.y + d.h / 2)
        cv2.rectangle(frame, (x1, y1), (x2, y2), c, 2)
        text(frame, f"{d.name} {d.conf:.2f}", (x1, max(14, y1 - 5)), 0.42, c)
    for hd in hands:
        cv2.circle(frame, (int(hd.x), int(hd.y)), 8, (255, 255, 255), 2)
    # Number the cubes in the order the tower was read, so a wrong reading is
    # visible on screen instead of only in the verdict. Badges go on the left
    # edge at mid-height: the bottom edge collides with the banner and with
    # the class label of the cube below.
    for level, name in enumerate(stack, 1):
        for d in dets:
            if d.name == name:
                cx = max(16, int(d.x - d.w / 2) + 16)
                cy = min(frame.shape[0] - 74, max(16, int(d.y)))
                cv2.circle(frame, (cx, cy), 14, BGR[name], -1)
                cv2.circle(frame, (cx, cy), 14, (255, 255, 255), 1)
                text(frame, str(level), (cx - 5, cy + 6), 0.6,
                     (255, 255, 255), 2)
                break
    draw_panel(frame, sess, fps_now, scene)
    return draw_banner(frame, sess)


def splash(message, base=None):
    canvas = base if base is not None else np.full((720, 1280, 3), 24, "uint8")
    canvas = (canvas * 0.35).astype("uint8") if base is not None else canvas
    text(canvas, "BAS cube-stacking assistant", (30, canvas.shape[0] // 2 - 34),
         0.8, (235, 235, 235), 2)
    for i, line in enumerate(message.split("\n")):
        text(canvas, line, (30, canvas.shape[0] // 2 + 4 + 24 * i), 0.55,
             (200, 200, 200))
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="camera index or video path")
    ap.add_argument("--weights", default="best.pt")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=640,
                    help="640 matches how best.pt was trained; 1280 scores "
                         "76.2%% against 85.4%% across the corpus")
    ap.add_argument("--device", default="0")
    ap.add_argument("--stability", type=float, default=0.4, metavar="SEC")
    ap.add_argument("--no-hands", action="store_true",
                    help="about 3x faster; loses only step-1 confirmation")
    ap.add_argument("--loop", action="store_true", help="restart a video file")
    ap.add_argument("--record", default=None, help="write the overlay to mp4")
    ap.add_argument("--log", default=None, metavar="FILE",
                    help="write a per-second trace of what was detected and "
                         "read, for diagnosing a misreading tower")
    ap.add_argument("--no-desk", action="store_true",
                    help="ignore desk_calibration.json")
    ap.add_argument("--no-speak", action="store_true",
                    help="silence the spoken guidance")
    ap.add_argument("--voice", default=None,
                    help="substring of a installed voice name, e.g. Zira")
    ap.add_argument("--rate", type=int, default=170,
                    help="speech rate, words per minute")
    args = ap.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1280, 720)

    def status(msg):
        print(f"  {msg}")
        cv2.imshow(WINDOW, splash(msg))
        cv2.waitKey(1)

    cap, info = open_camera(source, on_status=status)
    if cap is None:
        raise SystemExit(info["error"])
    if not info["live"]:
        print("\n" + BLANK_HELP + "\n")
    fps = info["fps"]
    print(f"  {info['width']}x{info['height']} @ {fps:.0f} fps "
          f"({info.get('fps_source')}) via {info['backend']} "
          f"(warm-up {info['warmup_s']}s)")

    status("loading the detector (first run takes a few seconds)...")
    detect = yolo_detector(args.weights, args.conf, args.imgsz, args.device)
    track = null_tracker if args.no_hands else HandTracker(fps=fps)
    ok, warm = cap.read()
    if ok:
        detect(warm)                  # pay the CUDA warm-up before the loop
        if not args.no_hands:
            track(warm, 0)
    status("ready")

    desk = None if args.no_desk else DeskPlane.load()
    if desk is not None:
        print(f"  desk calibration loaded ({desk.samples} sightings, "
              f"residual {desk.residual}px)")
    else:
        print("  no desk calibration -- run calibrate.py so a cube standing "
              "behind another is not read as stacked on it")
    voice = Announcer(enabled=not args.no_speak, rate=args.rate,
                      voice=args.voice)
    if not args.no_speak:
        print("  voice: " + ("ready" if voice.available
                             else f"unavailable ({voice.error})"))
    narrator = ProtocolNarrator(voice)

    trace = open(args.log, "w", encoding="utf8") if args.log else None
    if trace:
        print("time | detected | stack read | progress | status", file=trace)

    params = StackParams(min_conf=args.conf)
    sess = Session(fps, params, args.stability, desk, voice.available)
    narrator.start(sess.protocol, calibrated=desk is not None)
    writer, paused, smooth, blanks = None, False, fps, 0
    print("\nq quit   r reset   space pause")

    try:
        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    if args.loop and not isinstance(source, int):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        sess = Session(fps, params, args.stability, desk, voice.available)
                        narrator = ProtocolNarrator(voice)
                        continue
                    break

                if is_blank(frame):
                    blanks += 1
                    if blanks > 5:
                        cv2.imshow(WINDOW, splash(
                            "camera is sending a blank picture\n"
                            "check the privacy shutter or the camera key",
                            frame))
                        if cv2.waitKey(30) & 0xFF == ord("q"):
                            break
                        continue
                else:
                    blanks = 0

                t0 = time.perf_counter()
                dets = detect(frame)
                hands = track(frame, sess.frame)
                stack = sess.step(dets, hands)
                smooth = 0.9 * smooth + 0.1 / max(time.perf_counter() - t0,
                                                  1e-6)
                scene = exposure_advice(brightness(frame))
                narrator.update(sess.protocol, sess.frame, fps)
                narrator.report_scene(
                    [c for c in CLASS_NAMES.values()
                     if c not in sess.present()], scene[0], sess.frame, fps,
                    ready=sess.warmed_up())
                narrator.remind(sess.protocol, sess.frame, fps)
                frame = draw_scene(frame, dets, hands, stack, sess, smooth,
                                   scene)

                if trace and sess.frame % max(1, int(fps)) == 0:
                    seen = ",".join(sorted(d.name for d in dets)) or "-"
                    read = "/".join(stack) or "-"
                    print(f"{sess.frame / fps:6.1f} | {seen} | {read} | "
                          f"{sess.protocol.progress} | {sess.protocol.status}",
                          file=trace, flush=True)

                if args.record:
                    if writer is None:
                        writer = cv2.VideoWriter(
                            args.record, cv2.VideoWriter_fourcc(*"mp4v"),
                            float(fps), (frame.shape[1], frame.shape[0]))
                        if not writer.isOpened():
                            print(f"  could not open {args.record} for "
                                  f"writing at {fps} fps - not recording")
                            args.record = None
                            writer = None
                    if writer is not None:
                        writer.write(frame)
                cv2.imshow(WINDOW, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                sess = Session(fps, params, args.stability, desk, voice.available)
                narrator = ProtocolNarrator(voice)
                # Already warned about calibration at startup; do not repeat.
                narrator.start(sess.protocol, calibrated=True)
                print("  reset")
            if key == ord(" "):
                paused = not paused
    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        if trace:
            trace.close()
            print(f"  wrote trace to {args.log}")
        if not args.no_hands and hasattr(track, "close"):
            track.close()
        voice.close()

    label, stack = sess.tracker.verdict()
    print(f"\nverdict: {label}  stack={stack}")
    for line in sess.protocol.report(stack)["timeline"]:
        print("  ", line)


if __name__ == "__main__":
    main()
