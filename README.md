# AI Human Activity Recognition for On-board BAS Experiments

An on-board assistant that watches an operator perform a pre-defined
experiment and validates, in real time and with no ground link, that the
procedure is being followed.

The reference experiment is a four-cube stacking task. The protocol is a
bottom-up build in a fixed colour order:

```
        [ blue  ]   step 4
        [ red   ]   step 3
        [ yellow]   step 2
        [ green ]   step 1   <- work surface
```

Re-touching an already-placed cube is permitted, so a deviation is a
recoverable event rather than a terminal failure.

## Why not a single video classifier

An end-to-end clip classifier would be the obvious approach and it is the
wrong one here, for two measured reasons.

**Clip duration leaks the label.** In this corpus Correct trials run 9.3 s
median, Incorrect 6.2 s, Partially finished 4.3 s. A classifier reading
*nothing but clip length* scores **80.1%** against a 53.9% majority baseline.
Any end-to-end number below ~80% is worse than counting frames, and a model
trained on whole clips has every incentive to learn duration instead of
behaviour.

**A verdict is not an assistant.** The brief asks the system to validate *the
sequence* and support execution while it happens. A label emitted after the
fact cannot tell an operator that they are about to place the wrong cube.

So the system is structured, explainable, and needs no action labels.

## Architecture

Three layers, two independent readings of the same trial:

```
                    frame
                      |
        +-------------+-------------+
        |                           |
   YOLO11n cubes               MediaPipe hands
        |                           |
        v                           v
  stack_verifier.py            activity.py
  geometry -> what is       hand/cube motion -> what the
  built right now           operator is DOING
        |                           |
        |   stack reading           |  placement order
        +-------------+-------------+
                      |
                 protocol.py
        step-by-step validation, deviation
        alerts, next-action guidance
```

The two paths cross-check each other. Where they disagree — the hands report
a placement the tower does not show — something is occluded or has collapsed,
and that disagreement is itself a signal.

The layers are not merely parallel. Geometry alone **cannot** verify step 1: a
green cube resting on the table is indistinguishable from a green cube
*placed* as a base. Only the activity layer can tell an experiment that has
begun from one that never started, so it confirms the base cube for the
protocol validator.

## Verdict classes

| Class | Meaning |
|---|---|
| `Correct` | all four cubes, protocol order |
| `Incorrect` | a full tower, wrong order |
| `Partially finished` | stacking began, stopped short of four |
| `Background` | no stacking attempt; cubes never left the table |

`Background` matters: without it a clip where nothing happens is scored as
though the operator got the order wrong.

## Modules

| File | Role |
|---|---|
| `stack_verifier.py` | cube geometry -> stack reading -> verdict |
| `activity.py` | hands + cube motion -> `reach/grasp/transport/place/retract` |
| `hands.py` | MediaPipe wrapper; reports the thumb/index pinch point |
| `protocol.py` | step-level validation, deviations, next-action guidance |
| `run_trial.py` | batch scoring of trial videos, JSON + overlay output |
| `live_demo.py` | real-time assistant (webcam or file) |
| `build_trials.py` | groups clips into trials, emits a leak-free split |
| `sweep_corpus.py` | scores the whole corpus, flags mislabelled clips |
| `eval_detector.py` | detector mAP and end-to-end throughput |
| `validate_geometry.py` | geometry accuracy against ground-truth labels |
| `check_setup.py` | headless camera/model/pipeline check before a live demo |
| `autolabel.py` | builds a training set from raw clips (strong teacher + gap filling) |
| `train_detector.py` | retrains the detector at 1280 on that set |

See [ROOM_TEST.md](ROOM_TEST.md) for running the demo on a laptop webcam.

## Setup

```bash
py -3.14 -m venv .venv
.venv/Scripts/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.venv/Scripts/python -m pip install ultralytics mediapipe
```

## Usage

Score one trial, or a directory of them:

```bash
.venv/Scripts/python run_trial.py "videos/SIH data/Correct/front view (laptop)" --hands --json results.json
```

Real-time assistant:

```bash
.venv/Scripts/python check_setup.py          # verify the camera first
.venv/Scripts/python live_demo.py --source 0
```

Everything defaults to `--imgsz 640 --conf 0.35`.
yellow cube, and dropping conf below ~0.25 adds false positives rather than
recall.

Score the whole corpus and find mislabelled clips:

```bash
.venv/Scripts/python sweep_corpus.py --out sweep_results.json
```

Detector metrics and throughput:

```bash
.venv/Scripts/python eval_detector.py --bench-video "videos/SIH data/Correct/front view (laptop)/WIN_20260907_22_54_28_Pro.mp4"
```

Tests:

```bash
.venv/Scripts/python -m unittest discover -p "test_*.py"
```

## Dataset notes

362 clips, 44 minutes, four camera views (front/laptop, left, mid-right,
top-diagonal) across three outcome folders.

**The four cameras filmed the same trials simultaneously.** 44 of 57 time
clusters span more than one view, so a clip-level random split puts the same
physical trial in both train and test. `build_trials.py` recovers the
grouping from capture time and splits over whole trials.

Recovering those timestamps needed two fixes: 117 clips carry no timestamp in
the filename, and the iPhone clips record **UTC** while the laptop recorded
local IST. With the +5:30 shift applied, all 362 clips group into 102 trials
with **zero mixed-outcome groups** — good evidence that both the timestamps
and the folder labels are self-consistent.

Four clips under 2 s (15 frames) are too short to contain a four-cube build
and are excluded.

Frame rates span 14–60 fps and resolutions include both portrait and
landscape, so every threshold in the system is expressed in **seconds** and
in **cube widths**, never in frames or pixels.

## Design notes

**Oblique cameras compress the stack.** Consecutive cubes in a tower rise only
0.23–0.73 box-heights in the top-diagonal and mid-right views, versus ~0.9
head-on: a downward-angled camera makes each box cover the cube's top face as
well as its front face. The intuitive "one cube-height apart and vertically
aligned" rule silently drops the bottom link and reads a four-cube tower as
three. Alignment therefore uses horizontal box **overlap**, and the rise floor
is low (~0.15h) — its real job is separating a tower from cubes lying flat on
the table, which sit at ~0.0h rise.

**Column grouping, not pairwise adjacency.** The tower is found by grouping
cubes that overlap horizontally into a column, then reading their order
straight off their vertical positions. The obvious alternative -- searching
for a chain of "this cube rests on that one" links -- is unreliable in the
angled views: with levels only ~0.23 box-heights apart and boxes overlapping
heavily, several orderings satisfy the adjacency test equally well, and the
search picks a wrong one. It also breaks a column outright when one level is
squashed enough to exceed the gap the rule allows. Vertical position is
unambiguous; the only per-pair test left is that a cube level with the one
below it is bench clutter, not a level of the tower.

**Resolution matters more than it looks.** At `imgsz=640` the detector found
the yellow cube in 137 of 339 frames of a top-diagonal clip; at `imgsz=1280`
it found it in 339/339. Yellow sits at the most foreshortened level and falls
below the detector's scale at 640 -- which reads exactly like occlusion in
per-frame output, and is not. Run this detector at 1280; the cost is 101.8 ->
77.0 fps, still real-time.

**Persistence, not height, identifies the tower.** Scattered cubes line up by
chance into a tall but bogus chain for a frame or two, especially early on
while the operator is still reaching. Taking the tallest-ever stack picks the
artifact; the verdict comes from the tallest reading that actually *persisted*.

**Microgravity.** `_rests_on` encodes "this cube is resting on that one",
which assumes gravity and an image-space "down". On-board there is neither:
cubes drift and there is no canonical vertical. A flight version needs an
anchor reference frame — the workbench or a fiducial marker — with the same
adjacency logic expressed in that frame rather than in image `y`.

## Results

Measured on an RTX 4060 Laptop (8 GB), `torch 2.14+cu126`.

### Cube detector (YOLO11n, 2.58 M params, 6.4 GFLOPs)

| Split | mAP@50 | mAP@50-95 | P | R |
|---|---|---|---|---|
| val | 0.903 | 0.730 | 0.942 | 0.825 |
| test | 0.867 | 0.687 | 0.893 | 0.796 |

Per class, mAP@50 — val: green 0.886, yellow 0.829, red 0.931, blue 0.964;
test: green 0.932, yellow 0.879, red 0.864, blue 0.794.

Recall at ~0.80 is the weak point: roughly one cube in five is missed on a
given frame. The temporal dwell rule absorbs most of that, because a stack
reading has to persist before it counts, but it is the first thing to improve
if more annotation time becomes available.

Note these splits are the *old* frame-level ones and are Correct-only; see
Dataset notes. The trial-grouped split in `trials_split.json` is the one to
use for any retraining.

### Geometry, with a perfect detector

Running the stack logic on ground-truth boxes isolates logic error from
detection error: **27/27 = 100%** on clips containing an actual stacking
attempt, with one further clip correctly identified as `Background`.

### Throughput

| Stage | fps |
|---|---|
| detector alone (1280x720, GPU) | 83.6 |
| MediaPipe hands alone (CPU) | 67.3 |

Both comfortably real-time; the two run sequentially per frame today and
could be overlapped since one is GPU-bound and the other CPU-bound.

### End-to-end on all 362 clips

Full pipeline against the folder labels: **313/362 = 86.5%**, versus the
80.1% duration-only baseline and the 53.9% majority baseline.

By camera view: left 96.9%, mid-right 92.8%, front 85.8%, top-diagonal 67.1%.

### What resolution to run at, and why it is not obvious

| configuration | overall | front | left | mid-right | top-diag |
|---|---|---|---|---|---|
| imgsz 640, highest-confidence box per colour | 85.1% | 86.8% | 93.8% | 90.4% | 65.8% |
| imgsz 1280, highest-confidence box per colour | 72.9% | 58.5% | 92.8% | 89.2% | 50.0% |
| imgsz 1280, tower-aware box choice | 76.2% | 58.5% | 94.8% | 88.0% | 64.5% |
| imgsz 640, tower-aware box choice | 85.4% | 86.8% | 93.8% | 89.2% | 68.4% |
| **as above, plus the scale test and majority-vote stability** | **86.5%** | 85.8% | 96.9% | 92.8% | 67.1% |

Raising the resolution looks like it should help, and in isolation it does:
at 1280 the yellow cube goes from 137 detections in 339 frames to 339/339.
Across the corpus it is nonetheless a large net loss, driven almost entirely
by the front view collapsing from 86.8% to 58.5%.

The reason is scale. `best.pt` was trained at 640 on 640x640 images. Front
clips are 1280x720, so at imgsz 1280 their cubes appear at roughly twice any
scale the detector saw in training. Top-diagonal clips are 1080x1920, where
640 shrinks the cubes *below* training scale -- which is why yellow
disappears there. The two views want opposite resolutions because neither
matches the model. Retraining at 1280 is the way to have both; until then,
640 wins on the corpus and is the default everywhere.

**Tower-aware box choice** is worth its own note. The detector emits several
boxes per colour, sometimes scattered far apart. Reducing to one box per
colour up front, by confidence, lets a spurious box outscore the cube that is
actually in the column and breaks the tower. Leaving every box a candidate
and letting the tower take at most one of each colour is worth +45 clips
against -12 at 1280, and a small net gain at 640.

### Retraining the detector: tried, measured, rejected

The detector was retrained at 1280 on 2,560 auto-labelled frames (a stronger
teacher at higher resolution, plus temporal gap filling). It scored **worse**
across the corpus -- 77.3% at 640 and 81.5% at 1280 against 86.5% -- so
`best.pt` is kept and `best_v2.pt` is retained only for reference.

The detection metrics said why in advance: mAP@50 held up but **mAP@50-95
fell from 0.730 to 0.579**. That measures box tightness, and the stack
geometry depends on precise box positions far more than on finding more
boxes. Roughly a third of the auto-labels were interpolated rather than
observed, and the model learned that looseness.

Self-training could not beat its own teacher here. More human annotation,
not more auto-labels, is the route to a better detector.

### Mislabelled clips found

Four clips are filed under an outcome but contain no stacking at all:

| Folder | Clip | Duration |
|---|---|---|
| Correct | WIN_20260907_23_50_59_Pro.mp4 | 0.83 s |
| Correct | WIN_20260909_01_05_23_Pro.mp4 | 0.88 s |
| Incorrect | WIN_20260909_01_46_14_Pro.mp4 | 0.79 s |
| Partially finished | WIN_20260909_02_04_12_Pro.mp4 | 3.19 s |

Three are the sub-1-second fragments already excluded by `build_trials.py`.
They belong to the `Background` class, or should be dropped.
