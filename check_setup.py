"""Verify a camera setup before running the live demo.

Runs the real pipeline on a short capture and reports what it actually sees:
per-cube detection rate, hand detection rate, the stack it reads, and the
frame rate. Writes a few annotated stills so you can see what the model sees
rather than guessing from numbers.

    python check_setup.py                      # default camera, 8 seconds
    python check_setup.py --source 1 --seconds 12
    python check_setup.py --source clip.mp4    # or check against a file

Arrange the cubes as a finished tower (green, yellow, red, blue bottom to
top) with your hand out of shot, and it should report every cube at a high
rate and read the full stack.
"""

import argparse, collections, os, time

import cv2

from activity import ActivityRecognizer
from protocol import ProtocolValidator
from run_trial import draw, yolo_detector
from desk import DeskPlane
from stack_verifier import (CLASS_NAMES, StackParams, TrialTracker,
                            TARGET_ORDER)

GOOD, WARN, BAD = "OK", "WARN", "FAIL"


def verdict_line(label, value, good, warn, fmt="{:.0%}"):
    state = GOOD if value >= good else (WARN if value >= warn else BAD)
    return f"  [{state:<4}] {label:<34} {fmt.format(value)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="camera index or video path")
    ap.add_argument("--weights", default="best.pt")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=640,
                    help="640 matches how best.pt was trained. 1280 finds the yellow cube more often but puts front-view cubes at ~2x the trained scale, and scores 76.2%% against 85.4%%. Revisit after retraining at 1280.")
    ap.add_argument("--device", default="0")
    ap.add_argument("--seconds", type=float, default=8.0,
                    help="wall-clock for a camera; video-seconds for a file")
    ap.add_argument("--no-hands", action="store_true")
    ap.add_argument("--save", default="setup_check",
                    help="directory for annotated stills")
    args = ap.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"cannot open source {args.source!r} -- is the camera "
                         f"free, and is the index right? try --source 1")
    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    print(f"source {args.source!r}: {w}x{h} @ {fps:.0f} fps reported")

    detect = yolo_detector(args.weights, args.conf, args.imgsz, args.device)
    track = None
    if not args.no_hands:
        try:
            from hands import HandTracker
            track = HandTracker(fps=fps)
        except Exception as exc:
            print(f"  hand tracking unavailable ({type(exc).__name__}): "
                  f"continuing without it")

    desk = DeskPlane.load()
    print("desk calibration: " + (
        f"loaded ({desk.samples} sightings, residual {desk.residual}px)"
        if desk else "NONE -- run calibrate.py, or a cube standing behind "
                     "another will read as stacked on it"))
    tracker = TrialTracker(stability_frames=max(1, int(0.4 * fps)),
                           min_dwell=max(1, int(0.4 * fps)),
                           params=StackParams(min_conf=args.conf), desk=desk)
    activity = ActivityRecognizer(fps=fps) if track else None
    protocol = ProtocolValidator()

    seen = collections.Counter()
    depth = collections.Counter()
    hand_frames = 0
    stills, n = [], 0
    os.makedirs(args.save, exist_ok=True)

    # A camera is bounded by wall clock; a file by its own length, or the
    # check reads only the opening seconds and misses the finished tower.
    live = isinstance(source, int)
    budget = args.seconds * fps if not live else None
    t0 = time.perf_counter()
    while True:
        if live and time.perf_counter() - t0 >= args.seconds:
            break
        if not live and budget is not None and n >= budget:
            break
        ok, frame = cap.read()
        if not ok:
            break
        dets = detect(frame)
        for name in {d.name for d in dets}:   # per frame, not per box
            seen[name] += 1
        stack = tracker.update(dets, n)
        depth[len(stack)] += 1
        hands = []
        if activity is not None:
            hands = track(frame, n)
            activity.update(hands, dets, n)
            hand_frames += bool(hands)
            protocol.update(stack, n, placed=set(activity.placement_order()))
        else:
            protocol.update(stack, n)
        if n % 40 == 0 and len(stills) < 4:
            stills.append(draw(frame.copy(), dets, stack, protocol, hands))
        n += 1
    elapsed = time.perf_counter() - t0
    cap.release()
    if track:
        track.close()

    if not n:
        raise SystemExit("no frames captured")

    print(f"\ncaptured {n} frames in {elapsed:.1f}s -> {n/elapsed:.1f} fps "
          f"through the full pipeline\n")
    print("detection rate per cube (aim for >0.9 with the tower in shot):")
    for name in CLASS_NAMES.values():
        print(verdict_line(name, seen[name] / n, 0.90, 0.60))
    if activity is not None:
        print("\nhand tracking:")
        print(verdict_line("frames with a hand found", hand_frames / n,
                           0.50, 0.20))
        print("   (low is fine if your hands were out of shot)")

    print("\nstack depth read:")
    for d in sorted(depth):
        print(f"    {d} cube(s): {depth[d]:4d} frames  "
              f"({depth[d]/n:.0%})")
    label, stack = tracker.verdict()
    print(f"\nverdict: {label}")
    print(f"stack read bottom->top: {stack}")
    print(f"protocol target:        {list(TARGET_ORDER)}")

    for i, img in enumerate(stills):
        path = os.path.join(args.save, f"frame{i}.jpg")
        cv2.imwrite(path, img)
    if stills:
        print(f"\nwrote {len(stills)} annotated stills to {args.save}/ -- "
              f"open them to see what the model sees")

    worst = min((seen[c] / n for c in CLASS_NAMES.values()), default=0)
    if worst < 0.6:
        print("\nSome cubes are being missed. Things that usually help:")
        print("  - move the camera closer, or raise --imgsz")
        print("  - more even lighting; avoid a bright window behind the cubes")
        print("  - make sure no cube is hidden behind another from this angle")


if __name__ == "__main__":
    main()
