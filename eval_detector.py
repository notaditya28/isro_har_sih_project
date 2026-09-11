"""Measure the cube detector and the end-to-end frame rate.

Reports per-class mAP on the annotated frames, and separately how fast the
whole pipeline runs -- the on-board requirement is real-time inference with
no ground link, so throughput is a result, not an afterthought.
"""

import argparse, json, os, time

import cv2


def eval_map(weights, data, imgsz, device, split):
    from ultralytics import YOLO
    model = YOLO(weights)
    m = model.val(data=data, imgsz=imgsz, device=device, split=split,
                  verbose=False)
    names = model.names
    out = {
        "split": split,
        "mAP50": round(float(m.box.map50), 4),
        "mAP50_95": round(float(m.box.map), 4),
        "precision": round(float(m.box.mp), 4),
        "recall": round(float(m.box.mr), 4),
        "per_class": {},
    }
    for i, c in enumerate(m.box.ap_class_index):
        out["per_class"][names[int(c)]] = {
            "mAP50": round(float(m.box.ap50[i]), 4),
            "mAP50_95": round(float(m.box.ap[i]), 4),
        }
    return out


def bench(weights, video, imgsz, device, conf, n_frames, with_hands):
    """Wall-clock throughput of the real pipeline on a real clip."""
    from run_trial import yolo_detector
    from activity import ActivityRecognizer
    from protocol import ProtocolValidator
    from stack_verifier import StackParams, TrialTracker

    detect = yolo_detector(weights, conf, imgsz, device)
    track = None
    if with_hands:
        from hands import HandTracker
        track = HandTracker()

    cap = cv2.VideoCapture(video)
    frames = []
    while len(frames) < n_frames:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        raise SystemExit(f"no frames read from {video}")

    tracker = TrialTracker(stability_frames=12, params=StackParams())
    protocol = ProtocolValidator()
    activity = ActivityRecognizer(fps=30.0) if track else None

    detect(frames[0])                       # warm up CUDA / graph build
    if track:
        track(frames[0])

    t0 = time.perf_counter()
    for i, f in enumerate(frames):
        dets = detect(f)
        stack = tracker.update(dets, i)
        placed = None
        if activity is not None:
            hs = track(f)
            activity.update(hs, dets, i)
            placed = set(activity.placement_order())
        protocol.update(stack, i, placed=placed)
    el = time.perf_counter() - t0

    return {"frames": len(frames), "seconds": round(el, 3),
            "fps": round(len(frames) / el, 1),
            "ms_per_frame": round(1000 * el / len(frames), 2),
            "hands": bool(with_hands),
            "resolution": f"{frames[0].shape[1]}x{frames[0].shape[0]}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="best.pt")
    ap.add_argument("--data", default="dataset_yolo_clean/data.yaml")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--splits", nargs="*", default=["val", "test"])
    ap.add_argument("--bench-video", default=None)
    ap.add_argument("--bench-frames", type=int, default=200)
    ap.add_argument("--out", default="eval_results/detector.json")
    args = ap.parse_args()

    results = {}
    for split in args.splits:
        print(f"--- mAP on {split} ---")
        try:
            r = eval_map(args.weights, args.data, args.imgsz, args.device, split)
        except Exception as exc:
            print(f"  failed: {type(exc).__name__}: {exc}")
            continue
        results[split] = r
        print(f"  mAP50={r['mAP50']:.3f}  mAP50-95={r['mAP50_95']:.3f}  "
              f"P={r['precision']:.3f}  R={r['recall']:.3f}")
        for cls, v in r["per_class"].items():
            print(f"    {cls:<14} mAP50={v['mAP50']:.3f}  "
                  f"mAP50-95={v['mAP50_95']:.3f}")

    if args.bench_video:
        for with_hands in (False, True):
            print(f"--- throughput (hands={with_hands}) ---")
            try:
                b = bench(args.weights, args.bench_video, args.imgsz,
                          args.device, args.conf, args.bench_frames, with_hands)
            except Exception as exc:
                print(f"  failed: {type(exc).__name__}: {exc}")
                continue
            results[f"throughput_hands_{with_hands}"] = b
            print(f"  {b['fps']} fps  ({b['ms_per_frame']} ms/frame) "
                  f"at {b['resolution']}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
