"""Score cube-stacking trial videos with best.pt + the stacking state machine.

    python run_trial.py path/to/trial.mp4
    python run_trial.py path/to/videos/ --json results.json --annotate out/

Detection is injected, so the state machine can be exercised without a model
(see tests) and the model is only loaded when it is actually needed.
"""

import argparse, json, os, sys

import cv2

from activity import ActivityRecognizer
from protocol import ProtocolValidator
from stack_verifier import (Detection, StackParams, TrialTracker,
                            TARGET_ORDER)

VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".webm")
BGR = {"green": (0, 200, 0), "yellow": (0, 215, 255),
       "red": (0, 0, 220), "blue": (220, 60, 0)}


def yolo_detector(weights, conf, imgsz, device):
    """-> callable(frame) -> [Detection]. Imports ultralytics lazily."""
    from ultralytics import YOLO
    model = YOLO(weights)

    def detect(frame):
        r = model.predict(frame, conf=conf, imgsz=imgsz, device=device,
                          verbose=False)[0]
        out = []
        for b in r.boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            out.append(Detection(cls=int(b.cls), x=(x1 + x2) / 2, y=(y1 + y2) / 2,
                                 w=x2 - x1, h=y2 - y1, conf=float(b.conf)))
        return out

    return detect


def draw(frame, dets, stack, protocol, hands=()):
    for d in dets:
        c = BGR[d.name]
        x1, y1 = int(d.x - d.w / 2), int(d.y - d.h / 2)
        x2, y2 = int(d.x + d.w / 2), int(d.y + d.h / 2)
        cv2.rectangle(frame, (x1, y1), (x2, y2), c, 2)
        cv2.putText(frame, f"{d.name} {d.conf:.2f}", (x1, max(14, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)
    # Stack reads bottom -> top; print it top -> bottom to match what is seen.
    for i, name in enumerate(reversed(stack)):
        cv2.putText(frame, f"{len(stack) - i}. {name}", (8, 22 + 18 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, BGR[name], 2, cv2.LINE_AA)
    for hd in hands:
        cv2.circle(frame, (int(hd.x), int(hd.y)), 7, (255, 255, 255), 2)
        cv2.putText(frame, hd.label, (int(hd.x) + 10, int(hd.y) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    # The assistant line: where we are in the procedure and what comes next.
    hud = (f"step {protocol.current_step}/{protocol.steps_total()} "
           f"[{protocol.status}]")
    nxt = protocol.next_action()
    tint = (0, 0, 255) if protocol.status == "deviated" else (255, 255, 255)
    cv2.putText(frame, hud, (8, frame.shape[0] - 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, tint, 2, cv2.LINE_AA)
    cv2.putText(frame, f"next: {nxt}" if nxt else "PROTOCOL COMPLETE",
                (8, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, tint, 2, cv2.LINE_AA)
    return frame


def score_video(path, detect, stability_sec, min_dwell_sec, params, stride=1,
                annotate_to=None, track_hands=None):
    """Score one trial through all three layers.

    Thresholds are given in SECONDS: clip frame rates here span 14-60 fps, so
    a fixed frame count would mean 0.5s in one clip and 2.1s in another.

    `track_hands` is an optional callable frame -> [Hand]. With it the
    activity recogniser runs and its placements confirm the base cube for the
    protocol; without it the object path still produces a verdict on its own.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    scored_fps = fps / stride
    to_frames = lambda sec: max(1, round(sec * scored_fps))
    if min_dwell_sec is None:
        min_dwell_sec = stability_sec
    tracker = TrialTracker(stability_frames=to_frames(stability_sec),
                           min_dwell=to_frames(min_dwell_sec), params=params)
    protocol = ProtocolValidator()
    activity = ActivityRecognizer(fps=scored_fps) if track_hands else None
    if track_hands is not None and hasattr(track_hands, "reset"):
        # VIDEO-mode tracking needs a monotonic clock per clip.
        track_hands.reset()
        track_hands._fps = fps
    writer = None
    if annotate_to:
        writer = cv2.VideoWriter(annotate_to,
                                 cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps / stride, (w, h))
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % stride == 0:
                dets = detect(frame)
                stack = tracker.update(dets, idx)
                hands = []
                if activity is not None:
                    hands = track_hands(frame, idx)
                    activity.update(hands, dets, idx)
                    placed = set(activity.placement_order())
                else:
                    placed = None
                protocol.update(stack, idx, placed=placed)
                if writer:
                    writer.write(draw(frame, dets, stack, protocol, hands))
            idx += 1
    finally:
        cap.release()
        if writer:
            writer.release()

    label, stack = tracker.verdict()
    return {
        "video": os.path.basename(path),
        "verdict": label,
        "stack_bottom_to_top": stack,
        "target_order": list(TARGET_ORDER),
        "fps": round(fps, 2),
        "duration_s": round(idx / fps, 2) if fps else None,
        "frames_read": idx,
        "frames_scored": tracker.frames_seen,
        "stable_transitions": [{"frame": f, "stack": s}
                               for f, s in tracker.stable_history],
        "protocol": protocol.report(stack),
        "activity": ({
            "placement_order": activity.placement_order(),
            "timeline": [str(s) for s in activity.timeline()],
        } if activity is not None else None),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target", help="video file or directory of videos")
    ap.add_argument("--weights", default="best.pt")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=640,
                    help="640 matches how best.pt was trained. 1280 finds the yellow cube more often but puts front-view cubes at ~2x the trained scale, and scores 76.2%% against 85.4%%. Revisit after retraining at 1280.")
    ap.add_argument("--device", default=None, help="e.g. 0 or cpu")
    ap.add_argument("--stride", type=int, default=1, help="score every Nth frame")
    ap.add_argument("--stability", type=float, default=0.5, metavar="SEC",
                    help="seconds a reading must hold to be committed")
    ap.add_argument("--min-dwell", type=float, default=None, metavar="SEC",
                    help="seconds a reading must total to be eligible "
                         "(default: --stability)")
    ap.add_argument("--annotate", default=None, help="directory for overlay videos")
    ap.add_argument("--json", default=None, help="write results here")
    ap.add_argument("--hands", action="store_true",
                    help="run MediaPipe hand tracking and activity recognition")
    args = ap.parse_args()

    if os.path.isdir(args.target):
        videos = sorted(os.path.join(args.target, f)
                        for f in os.listdir(args.target)
                        if f.lower().endswith(VIDEO_EXTS))
    else:
        videos = [args.target]
    if not videos:
        sys.exit(f"no videos found in {args.target}")

    detect = yolo_detector(args.weights, args.conf, args.imgsz, args.device)
    track_hands = None
    if args.hands:
        from hands import HandTracker
        track_hands = HandTracker()
    params = StackParams(min_conf=args.conf)
    if args.annotate:
        os.makedirs(args.annotate, exist_ok=True)

    results = []
    for v in videos:
        out = (os.path.join(args.annotate,
                            os.path.splitext(os.path.basename(v))[0] + "_annot.mp4")
               if args.annotate else None)
        r = score_video(v, detect, args.stability, args.min_dwell, params,
                        args.stride, out, track_hands=track_hands)
        results.append(r)
        pr = r["protocol"]
        act = f"  hands={r['activity']['placement_order']}" if r["activity"] else ""
        print(f"{r['verdict']:<20} {pr['steps_completed']}/{pr['steps_total']} steps  "
              f"dev={pr['deviations']}({pr['deviations_corrected']} fixed)  "
              f"{r['stack_bottom_to_top']}{act}  {r['video']}")

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(results, fh, indent=2)
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
