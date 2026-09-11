"""Run the full pipeline over every clip and compare against the folder label.

Two jobs at once:

  * measure the system end to end on all 362 clips, and
  * find clips whose folder label cannot be right -- most importantly ones
    filed under Correct/Incorrect/Partially finished where no stacking
    happens at all, which belong to the Background class.

Results are written incrementally, so a long run can be interrupted and
resumed without redoing finished clips.
"""

import argparse, collections, json, os, sys, time

from build_trials import scan
from run_trial import score_video, yolo_detector
from stack_verifier import BACKGROUND, CORRECT, INCORRECT, PARTIAL, StackParams

# Folder names -> verdict vocabulary.
FOLDER_TO_LABEL = {
    "Correct": CORRECT,
    "Incorrect": INCORRECT,
    "Partially finished": PARTIAL,
    "Background": BACKGROUND,
}
LABELS = [CORRECT, INCORRECT, PARTIAL, BACKGROUND]


def load_done(path):
    if not os.path.exists(path):
        return {}
    with open(path) as fh:
        try:
            return {r["path"]: r for r in json.load(fh)}
        except (json.JSONDecodeError, KeyError, TypeError):
            return {}


def save(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(list(rows.values()), fh, indent=2)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="videos/SIH data")
    ap.add_argument("--weights", default="best.pt")
    ap.add_argument("--out", default="sweep_results.json")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=640,
                    help="640 matches how best.pt was trained. 1280 finds the yellow cube more often but puts front-view cubes at ~2x the trained scale, and scores 76.2%% against 85.4%%. Revisit after retraining at 1280.")
    ap.add_argument("--device", default=None)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--stability", type=float, default=0.4, metavar="SEC")
    ap.add_argument("--min-dwell", type=float, default=None, metavar="SEC")
    ap.add_argument("--hands", action="store_true",
                    help="also run hand tracking and activity recognition")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--restart", action="store_true")
    args = ap.parse_args()

    clips = scan(args.root)
    if args.limit:
        clips = clips[:args.limit]
    done = {} if args.restart else load_done(args.out)
    todo = [c for c in clips if c["path"] not in done]
    print(f"{len(clips)} clips, {len(done)} already scored, {len(todo)} to go")

    if todo:
        detect = yolo_detector(args.weights, args.conf, args.imgsz, args.device)
        track_hands = None
        if args.hands:
            from hands import HandTracker
            track_hands = HandTracker()
        params = StackParams(min_conf=args.conf)

        t0, frames = time.time(), 0
        for i, c in enumerate(todo, 1):
            try:
                r = score_video(c["path"], detect, args.stability,
                                args.min_dwell, params, args.stride,
                                track_hands=track_hands)
            except Exception as exc:                    # keep the sweep going
                print(f"  !! {c['name']}: {type(exc).__name__}: {exc}")
                continue
            r.update(path=c["path"], folder=c["outcome"], view=c["view"],
                     truth=FOLDER_TO_LABEL.get(c["outcome"], c["outcome"]))
            done[c["path"]] = r
            frames += r["frames_scored"]
            if i % 10 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"  [{i:3d}/{len(todo)}] {frames/el:6.1f} scored fps  "
                      f"eta {(len(todo)-i)*el/i/60:5.1f} min")
                save(args.out, done)
        save(args.out, done)

    report(list(done.values()))


def report(rows):
    if not rows:
        print("no results")
        return
    print(f"\n{'='*70}\nscored {len(rows)} clips")

    cm = collections.Counter((r["truth"], r["verdict"]) for r in rows)
    print("\nconfusion (rows = folder label, cols = predicted):")
    head = "".join(f"{l[:9]:>11}" for l in LABELS)
    print(f"  {'':<22}{head}")
    for t in LABELS:
        n = sum(cm[(t, p)] for p in LABELS)
        if not n:
            continue
        print(f"  {t:<22}" + "".join(f"{cm[(t, p)]:>11}" for p in LABELS)
              + f"   (n={n})")

    exact = sum(cm[(l, l)] for l in LABELS)
    print(f"\nexact agreement with folder labels: {exact}/{len(rows)} = "
          f"{exact/len(rows):.1%}")

    # A clip filed as a real outcome but showing no stacking cannot be right.
    suspects = [r for r in rows
                if r["verdict"] == BACKGROUND and r["truth"] != BACKGROUND]
    print(f"\n{len(suspects)} MISLABEL CANDIDATES "
          f"(filed as an outcome, but no stacking detected):")
    for r in sorted(suspects, key=lambda r: (r["folder"], r["video"])):
        print(f"  {r['folder']:<20} {r['view']:<13} {r['video']:<34} "
              f"stack={r['stack_bottom_to_top']} dur={r['duration_s']}s")

    # Where the system disagrees but still saw an attempt.
    other = [r for r in rows
             if r["verdict"] != r["truth"] and r["verdict"] != BACKGROUND]
    print(f"\n{len(other)} other disagreements:")
    for r in sorted(other, key=lambda r: (r["truth"], r["verdict"]))[:40]:
        print(f"  {r['truth']:<20} -> {r['verdict']:<20} {r['view']:<13} "
              f"{r['video']:<34} {r['stack_bottom_to_top']}")
    if len(other) > 40:
        print(f"  ... and {len(other)-40} more")

    by_view = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        b = by_view[r["view"]]
        b[1] += 1
        b[0] += r["verdict"] == r["truth"]
    print("\nagreement by camera view:")
    for v, (ok, n) in sorted(by_view.items()):
        print(f"  {v:<15} {ok:3d}/{n:3d} = {ok/n:6.1%}")


if __name__ == "__main__":
    main()
