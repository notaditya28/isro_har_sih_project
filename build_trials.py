"""Group the 362 clips into physical trials and emit a leak-free split.

The four cameras filmed the same trials at the same time, so a clip-level
random split puts the same physical trial in both train and test. Clips are
therefore grouped by capture time first, and the split is drawn over groups.

Timestamps come from the filename where the recorder wrote one, and from the
QuickTime `mvhd` atom otherwise. iPhone clips record UTC while the laptop and
Android recorders wrote local time, so QuickTime stamps are shifted to IST.
"""

import argparse, collections, datetime, glob, json, os, random, re, struct

import cv2

QT_EPOCH = datetime.datetime(1904, 1, 1)
IST = datetime.timedelta(hours=5, minutes=30)

NAME_PATTERNS = [
    re.compile(r"WIN_(\d{8})_(\d{2})_(\d{2})_(\d{2})_Pro"),
    re.compile(r"VID_?(\d{8})_?(\d{2})(\d{2})(\d{2})\d*"),
    re.compile(r"^(\d{8})_(\d{2})(\d{2})(\d{2})"),
]

# Folder names vary in spelling and spacing between outcomes.
VIEW_CANON = [("front", "front"), ("left", "left"),
              ("mid right", "mid_right"), ("mid_right", "mid_right"),
              ("diagonal", "top_diagonal"), ("diagnol", "top_diagonal")]


def canon_view(folder):
    f = folder.lower()
    for needle, canon in VIEW_CANON:
        if needle in f:
            return canon
    return re.sub(r"\W+", "_", f).strip("_")


def stamp_from_name(name):
    for pat in NAME_PATTERNS:
        m = pat.search(name)
        if m:
            d, hh, mm, ss = m.groups()
            return datetime.datetime.strptime(d, "%Y%m%d").replace(
                hour=int(hh), minute=int(mm), second=int(ss))
    return None


def stamp_from_quicktime(path):
    """Creation time from the mvhd atom; moov may sit at either end."""
    size = os.path.getsize(path)
    for seek in (0, max(0, size - (8 << 20))):
        with open(path, "rb") as fh:
            fh.seek(seek)
            data = fh.read(8 << 20)
        i = data.find(b"mvhd")
        if i < 0:
            continue
        ver, off = data[i + 4], i + 8
        secs = (struct.unpack(">Q", data[off:off + 8])[0] if ver == 1
                else struct.unpack(">I", data[off:off + 4])[0])
        try:
            return QT_EPOCH + datetime.timedelta(seconds=secs)
        except OverflowError:
            return None
    return None


def scan(root):
    clips = []
    for path in sorted(glob.glob(os.path.join(root, "*", "*", "*"))):
        if not path.lower().endswith((".mp4", ".mov", ".avi", ".mkv")):
            continue
        parts = path.replace("\\", "/").split("/")
        outcome, view_dir, name = parts[-3], parts[-2], parts[-1]
        t, src = stamp_from_name(name), "filename"
        if t is None:
            q = stamp_from_quicktime(path)
            t, src = (q + IST, "quicktime+IST") if q else (None, "none")
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        clips.append(dict(path=path.replace("\\", "/"), name=name,
                          outcome=outcome.strip(), view=canon_view(view_dir),
                          view_dir=view_dir.strip(), t=t, time_source=src,
                          fps=round(fps, 2), frames=n,
                          duration=round(n / fps, 2) if fps else 0.0,
                          width=w, height=h))
    return clips


def group_by_time(clips, gap):
    """Single-linkage over start time. Over-merging is safe -- it only makes
    the split coarser -- whereas under-merging leaks a trial across splits."""
    ordered = sorted((c for c in clips if c["t"]), key=lambda c: c["t"])
    groups, cur = [], [ordered[0]]
    for c in ordered[1:]:
        if (c["t"] - cur[-1]["t"]).total_seconds() <= gap:
            cur.append(c)
        else:
            groups.append(cur)
            cur = [c]
    groups.append(cur)
    return groups


def stratified_split(groups, ratios, seed):
    """Split whole groups, balancing each outcome independently."""
    rng = random.Random(seed)
    by_outcome = collections.defaultdict(list)
    for g in groups:
        by_outcome[collections.Counter(c["outcome"] for c in g).most_common(1)[0][0]].append(g)
    out = {"train": [], "val": [], "test": []}
    for outcome, gs in sorted(by_outcome.items()):
        gs = sorted(gs, key=lambda g: g[0]["t"])
        rng.shuffle(gs)
        n = len(gs)
        n_tr = round(n * ratios[0])
        n_va = round(n * ratios[1])
        for split, chunk in zip(("train", "val", "test"),
                                (gs[:n_tr], gs[n_tr:n_tr + n_va], gs[n_tr + n_va:])):
            out[split].extend(chunk)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="videos/SIH data")
    ap.add_argument("--gap", type=float, default=10.0,
                    help="seconds between clips of one trial")
    ap.add_argument("--min-duration", type=float, default=2.0,
                    help="clips shorter than this cannot hold a 4-cube build")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out", default="trials_split.json")
    ap.add_argument("--sweep", action="store_true", help="report gap choices and exit")
    args = ap.parse_args()

    clips = scan(args.root)
    print(f"scanned {len(clips)} clips")
    print("  time source:", dict(collections.Counter(c["time_source"] for c in clips)))

    if args.sweep:
        for gap in (6, 8, 10, 12, 15, 20, 25):
            gs = group_by_time(clips, gap)
            sizes = collections.Counter(len(g) for g in gs)
            impure = sum(len({c["outcome"] for c in g}) > 1 for g in gs)
            over4 = sum(len(g) > 4 for g in gs)
            print(f"  gap={gap:5.1f}s -> {len(gs):3d} groups, "
                  f"max={max(sizes.elements(), default=0) and max(len(g) for g in gs):3d}, "
                  f">4 clips: {over4:3d}, mixed-outcome: {impure}")
        return

    short = [c for c in clips if c["duration"] < args.min_duration]
    keep = [c for c in clips if c["duration"] >= args.min_duration]
    print(f"  dropped {len(short)} clips under {args.min_duration}s")

    groups = group_by_time(keep, args.gap)
    impure = [g for g in groups if len({c["outcome"] for c in g}) > 1]
    print(f"  {len(groups)} trial groups; {len(impure)} span >1 outcome label")
    for g in impure:
        print("    MIXED:", {c["outcome"] for c in g},
              [c["name"] for c in g])

    split = stratified_split(groups, (0.70, 0.15, 0.15), args.seed)
    payload = {}
    for name, gs in split.items():
        payload[name] = [
            dict(trial=f"{name}_{i:03d}",
                 clips=[{k: (v.isoformat() if isinstance(v, datetime.datetime) else v)
                         for k, v in c.items()} for c in g])
            for i, g in enumerate(gs)
        ]

    with open(args.out, "w") as fh:
        json.dump(payload, fh, indent=2)

    print(f"\nwrote {args.out}")
    for name in ("train", "val", "test"):
        gs = payload[name]
        nclips = sum(len(t["clips"]) for t in gs)
        oc = collections.Counter(c["outcome"] for t in gs for c in t["clips"])
        vc = collections.Counter(c["view"] for t in gs for c in t["clips"])
        print(f"  {name:<5} {len(gs):3d} trials {nclips:3d} clips  "
              f"{dict(oc)}  views={dict(vc)}")


if __name__ == "__main__":
    main()
