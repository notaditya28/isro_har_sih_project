"""Generate a training set for the cube detector from the raw clips.

Self-training on a model's own 640px predictions would only teach it what it
already knows. Two things here give the labels information the student pass
does not have:

  * a stronger teacher -- inference at imgsz=1280. Measured on a
    top-diagonal clip, that lifts yellow from 137 detections in 339 frames to
    339/339: the cube was never occluded, it was falling below the detector's
    scale at 640. Resolution, not the confidence threshold, is what recovers
    it -- dropping conf below ~0.25 adds false positives, not recall.
  * temporal gap filling -- a colour bracketed by confident detections either
    side of a dropout is interpolated back in. Every cube is present for the
    whole clip, so a gap is a miss, not an absence.

Frames are assigned to splits via trials_split.json, which groups the four
simultaneous camera angles of one trial together, so no trial can appear in
both train and test.
"""

import argparse, collections, json, os, random

import cv2

NAMES = {0: "green", 1: "yellow", 2: "red", 3: "blue"}


def teacher(weights, imgsz, conf, device):
    from ultralytics import YOLO
    model = YOLO(weights)

    def run(frame):
        r = model.predict(frame, imgsz=imgsz, conf=conf, device=device,
                          verbose=False)[0]
        best = {}
        for b in r.boxes:
            c = int(b.cls)
            score = float(b.conf)
            if c not in best or score > best[c][4]:
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                best[c] = (x1, y1, x2, y2, score)
        return best

    return run


def fill_gaps(track, n, max_gap):
    """Interpolate a colour across frames where the teacher lost it.

    Two limits, both there to stop the filler inventing labels. A gap is only
    filled when there is a confident detection on *both* sides, and only when
    it is shorter than `max_gap` -- over a long gap the cube has usually been
    picked up and moved, so a straight line between the endpoints does not
    describe where it was, and training on that teaches the detector to
    hallucinate a cube that is not there.
    """
    filled = 0
    for cls, seen in track.items():
        idx = sorted(seen)
        for a, b in zip(idx, idx[1:]):
            if b - a < 2 or b - a > max_gap:
                continue
            xa, xb = seen[a], seen[b]
            for i in range(a + 1, b):
                t = (i - a) / (b - a)
                seen[i] = tuple(xa[k] + t * (xb[k] - xa[k]) for k in range(4)) + \
                          (min(xa[4], xb[4]),)
                filled += 1
    return filled


def to_yolo(box, w, h):
    x1, y1, x2, y2 = box[:4]
    return ((x1 + x2) / 2 / w, (y1 + y2) / 2 / h,
            (x2 - x1) / w, (y2 - y1) / h)


def process_clip(path, run, per_clip, max_side, stride, max_gap):
    """-> list of (image, [(cls, cx, cy, bw, bh)]) sampled from one clip."""
    cap = cv2.VideoCapture(path)
    frames, track = [], collections.defaultdict(dict)
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % stride == 0:
            scale = min(1.0, max_side / max(frame.shape[:2]))
            if scale < 1.0:
                frame = cv2.resize(frame, None, fx=scale, fy=scale,
                                   interpolation=cv2.INTER_AREA)
            for cls, box in run(frame).items():
                track[cls][len(frames)] = box
            frames.append(frame)
        i += 1
    cap.release()
    if not frames:
        return [], 0

    filled = fill_gaps(track, len(frames), max_gap)

    # Prefer well-covered frames, but do not insist on all four: demanding a
    # full set is what pushes a label onto a cube that is genuinely out of
    # shot. Three real boxes beat four with one invented.
    counts = [sum(k in track[c] for c in NAMES) for k in range(len(frames))]
    best = max(counts, default=0)
    pool = [k for k, c in enumerate(counts) if c >= max(2, best - 1)]
    pool = pool or list(range(len(frames)))
    if len(pool) > per_clip:
        step = len(pool) / per_clip
        pool = [pool[int(j * step)] for j in range(per_clip)]

    out = []
    for k in pool:
        h, w = frames[k].shape[:2]
        boxes = [(c, *to_yolo(track[c][k], w, h)) for c in NAMES if k in track[c]]
        if boxes:
            out.append((frames[k], boxes))
    return out, filled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="trials_split.json")
    ap.add_argument("--weights", default="best.pt")
    ap.add_argument("--out", default="dataset_auto")
    ap.add_argument("--imgsz", type=int, default=1280, help="teacher resolution")
    ap.add_argument("--conf", type=float, default=0.25,
                    help="teacher threshold: at 1280 this keeps yellow at "
                         "100%% and red at 96%%, without the weak boxes "
                         "that 0.15 lets through")
    ap.add_argument("--device", default="0")
    ap.add_argument("--per-clip", type=int, default=10)
    ap.add_argument("--stride", type=int, default=3, help="teacher frame stride")
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--max-gap", type=int, default=8,
                    help="longest dropout to interpolate, in sampled frames")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    with open(args.split) as fh:
        split = json.load(fh)

    run = teacher(args.weights, args.imgsz, args.conf, args.device)
    for name in ("train", "val", "test"):
        for kind in ("images", "labels"):
            os.makedirs(os.path.join(args.out, kind, name), exist_ok=True)

    totals, filled_total = collections.Counter(), 0
    for name in ("train", "val", "test"):
        clips = [(t["trial"], c) for t in split[name] for c in t["clips"]]
        if args.limit:
            clips = clips[:args.limit]
        for n, (trial, clip) in enumerate(clips, 1):
            samples, filled = process_clip(clip["path"], run, args.per_clip,
                                           args.max_side, args.stride,
                                           args.max_gap)
            filled_total += filled
            stem = f"{trial}_{os.path.splitext(clip['name'])[0]}"
            for k, (img, boxes) in enumerate(samples):
                base = f"{stem}_f{k:02d}"
                cv2.imwrite(os.path.join(args.out, "images", name,
                                         base + ".jpg"), img,
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
                with open(os.path.join(args.out, "labels", name,
                                       base + ".txt"), "w") as fh:
                    for cls, cx, cy, bw, bh in boxes:
                        fh.write(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
                totals[name] += 1
            if n % 20 == 0:
                print(f"  {name}: {n}/{len(clips)} clips, "
                      f"{totals[name]} frames")
        print(f"{name}: {totals[name]} frames from {len(clips)} clips")

    yaml = os.path.join(args.out, "data.yaml")
    with open(yaml, "w") as fh:
        fh.write(f"path: ./{args.out}\ntrain: images/train\nval: images/val\n"
                 "test: images/test\n\nnames:\n")
        for i, n in NAMES.items():
            fh.write(f"  {i}: {n}_cube\n")
    print(f"\nwrote {yaml}")
    print(f"boxes recovered by temporal gap filling: {filled_total}")


if __name__ == "__main__":
    main()
