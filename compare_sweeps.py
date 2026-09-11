"""Compare corpus sweeps side by side.

    python compare_sweeps.py sweep_results.json sweep_v3_640.json sweep_v3_1280.json

Sweeps are keyed by clip path, so only clips present in every file are
compared -- otherwise a run that skipped a clip would flatter itself.
"""

import argparse, collections, json, os

LABELS = ["Correct", "Incorrect", "Partially finished", "Background"]


def load(path):
    with open(path) as fh:
        return {r["path"]: r for r in json.load(fh)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sweeps", nargs="+")
    ap.add_argument("--changes", type=int, default=0,
                    help="list this many clips that differ between the last two")
    args = ap.parse_args()

    runs = [(os.path.basename(p).replace(".json", ""), load(p))
            for p in args.sweeps]
    common = set.intersection(*(set(r.keys()) for _, r in runs))
    print(f"{len(common)} clips common to all {len(runs)} sweeps\n")

    width = max(len(n) for n, _ in runs) + 2
    print(f"{'sweep':<{width}}{'overall':>10}" +
          "".join(f"{v[:9]:>11}" for v in
                  ["front", "left", "mid_right", "top_diag"]))
    for name, rows in runs:
        ok = sum(rows[p]["verdict"] == rows[p]["truth"] for p in common)
        by = collections.defaultdict(lambda: [0, 0])
        for p in common:
            b = by[rows[p]["view"]]
            b[1] += 1
            b[0] += rows[p]["verdict"] == rows[p]["truth"]
        cells = []
        for v in ["front", "left", "mid_right", "top_diagonal"]:
            o, n = by[v]
            cells.append(f"{o/n:.1%}" if n else "-")
        print(f"{name:<{width}}{ok/len(common):>9.1%} " +
              "".join(f"{c:>11}" for c in cells))

    print("\nper-class recall (share of each folder label recovered):")
    print(f"{'sweep':<{width}}" + "".join(f"{l[:11]:>13}" for l in LABELS[:3]))
    for name, rows in runs:
        cells = []
        for lab in LABELS[:3]:
            sel = [p for p in common if rows[p]["truth"] == lab]
            ok = sum(rows[p]["verdict"] == lab for p in sel)
            cells.append(f"{ok}/{len(sel)}" if sel else "-")
        print(f"{name:<{width}}" + "".join(f"{c:>13}" for c in cells))

    if args.changes and len(runs) >= 2:
        (an, a), (bn, b) = runs[-2], runs[-1]
        gained = [p for p in common
                  if b[p]["verdict"] == b[p]["truth"] != a[p]["verdict"]]
        lost = [p for p in common
                if a[p]["verdict"] == a[p]["truth"] != b[p]["verdict"]]
        print(f"\n{bn} vs {an}: +{len(gained)} fixed, -{len(lost)} broken")
        for tag, items in (("FIXED", gained), ("BROKE", lost)):
            for p in items[:args.changes]:
                r = b[p]
                print(f"  {tag} {r['truth']:<20} {r['view']:<13} "
                      f"{r['video']:<34} -> {r['verdict']}")


if __name__ == "__main__":
    main()
