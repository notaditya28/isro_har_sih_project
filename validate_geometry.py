"""Check the stacking logic against the hand-annotated frames.

Runs extract_stack() on ground-truth YOLO labels, so it measures the geometry
rules alone with a perfect detector -- any error here is a logic error, not a
detection error.
"""

import argparse, collections, glob, os, re
import cv2
from stack_verifier import (BACKGROUND, CORRECT, INCORRECT, StackParams,
                            TrialTracker, extract_stack,
                            stack_from_yolo_label)

FRAME_RE = re.compile(r"^(.*)_f(\d+)_jpg\.rf\.[0-9a-f]+\.txt$")


def load_frames(split_dirs):
    """-> {video_name: [(frame_idx, stack_input_dets)]} sorted by frame index."""
    videos = collections.defaultdict(list)
    for d in split_dirs:
        for label_path in glob.glob(os.path.join(d, "labels", "*", "*.txt")):
            m = FRAME_RE.match(os.path.basename(label_path))
            if not m:
                continue
            video, idx = m.group(1), int(m.group(2))
            img_path = (label_path.replace(os.sep + "labels" + os.sep,
                                           os.sep + "images" + os.sep)[:-4] + ".jpg")
            img = cv2.imread(img_path)
            if img is None:
                continue
            h, w = img.shape[:2]
            videos[video].append((idx, stack_from_yolo_label(label_path, w, h)))
    for frames in videos.values():
        frames.sort(key=lambda t: t[0])
    return videos


def truth_of(video):
    return CORRECT if video.lower().startswith("correct") else INCORRECT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="dataset_yolo_clean")
    ap.add_argument("--gap-min", type=float, default=StackParams.gap_min)
    ap.add_argument("--gap-max", type=float, default=StackParams.gap_max)
    ap.add_argument("--x-overlap", type=float, default=StackParams.x_overlap)
    ap.add_argument("--dwell", type=int, default=2,
                    help="sampled frames a reading must recur in to count")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    params = StackParams(gap_min=args.gap_min, gap_max=args.gap_max,
                         x_overlap=args.x_overlap)
    videos = load_frames([args.root])

    n_ok = n_total = n_background = 0
    confusion = collections.Counter()
    for video in sorted(videos):
        frames = videos[video]
        # Drive the real TrialTracker. These are ~8 sparse keyframes rather
        # than a 30fps stream, so the frame counts are scaled down: a reading
        # must recur in `dwell` sampled frames to count as having persisted.
        tracker = TrialTracker(stability_frames=1, min_dwell=args.dwell,
                               params=params)
        for idx, dets in frames:
            tracker.update(dets, idx)
        pred, stack = tracker.verdict()
        truth = truth_of(video)
        n_total += 1
        n_ok += pred == truth
        n_background += pred == BACKGROUND
        confusion[(truth, pred)] += 1
        if args.verbose or pred != truth:
            flag = "ok " if pred == truth else "MISS"
            print(f"{flag} {video} ({len(frames)} frames)")
            print(f"       truth={truth:<20} pred={pred:<20} stack={stack}")

    print(f"\ntrial verdict accuracy: {n_ok}/{n_total} = {n_ok/n_total:.1%}")
    if n_background:
        scored = n_total - n_background
        print(f"  {n_background} clip(s) read as {BACKGROUND} (no "
              f"stacking attempt in any sampled frame); over the "
              f"rest: {n_ok}/{scored} = {n_ok/scored:.1%}")
    print("confusion (truth -> pred):")
    for (t, p), c in sorted(confusion.items()):
        print(f"  {t:<20} -> {p:<20} {c}")

    # How often does a full 4-cube column get read out of any annotated frame?
    depth_hist = collections.Counter()
    for frames in videos.values():
        for _, dets in frames:
            depth_hist[len(extract_stack(dets, params))] += 1
    print("\nstack depth over all annotated frames:",
          dict(sorted(depth_hist.items())))


if __name__ == "__main__":
    main()
