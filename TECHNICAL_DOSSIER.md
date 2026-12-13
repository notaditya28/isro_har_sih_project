# Technical dossier — On-board HAR Assistant

**Team Powerbank · S026 · PS SIH 26174**
Everything behind the pitch: what we built, how we trained it, what we
measured, what failed, and the answer to every question we could think of.

Numbers here were read off the code and the results files, not from memory.
Anything we did not do is marked **not done** rather than glossed over.

---

# 1. The problem, precisely

On the Bharatiya Antariksh Station an astronaut runs structured experiments
alone. Round-trip communication delay and limited downlink bandwidth mean no
continuous ground supervision. A procedure done out of order is discovered
only when data reaches the ground — by which point the experiment, and the
launch mass that carried it, are spent.

The brief asks for **human activity recognition** that **recognises and
validates the sequence** of a pre-defined experiment.

Our reference experiment is a five-step cube-stacking task:

| Step | Condition |
|---|---|
| 1. lay all four cubes on the work surface | all four colours visible |
| 2. place yellow on green | tower reads green/yellow |
| 3. place red on yellow | tower reads green/yellow/red |
| 4. place blue on red | tower reads green/yellow/red/blue |
| 5. protocol complete | — |

Green is never "placed" as a step of its own: it is laid out in step 1 and
the tower grows on top of wherever it ended up. Re-touching a placed cube is
allowed, so a deviation is recoverable, not terminal.

**Four verdict classes:**

| Class | Meaning |
|---|---|
| `Correct` | four cubes, protocol order |
| `Incorrect` | a full tower, wrong order |
| `Partially finished` | stacking began, stopped short of four |
| `Background` | no stacking attempt; cubes never left the surface |

`Background` matters: without it, a clip where nothing happens is scored as
though the operator got the order wrong.

---

# 2. Why not one end-to-end deep learning model

This is the first question a panel asks. We have two measured reasons.

## 2.1 Clip duration leaks the answer

In our corpus, trial length correlates strongly with outcome:

| Class | Median duration |
|---|---|
| Correct | 9.3 s |
| Incorrect | 6.2 s |
| Partially finished | 4.3 s |

A classifier reading **nothing but clip length** scores **80.1%** (best
two-threshold rule: Partial < 4.57 s ≤ Incorrect < 8.33 s ≤ Correct). The
majority-class baseline is 53.9%.

So an end-to-end video classifier could score ~80% having learned nothing
about cubes, hands or procedure. **80.1% is our floor, not 53.9%.** Any
result we report has to beat the number a cheat achieves.

## 2.2 A label is not an assistant

The brief asks the system to *support execution*. A verdict emitted after the
clip ends cannot tell an astronaut that they are about to place the wrong
cube. Structuring the system into detection → geometry → protocol is what
makes step-level, real-time, explainable guidance possible at all.

---

# 3. The data

## 3.1 What we recorded

- **362 clips**, 44 minutes total, filmed by the team
- **4 camera views**: front (laptop webcam), left (phone), mid-right (phone),
  top-diagonal (phone)
- **3 outcome folders**: Correct 136, Incorrect 195, Partially finished 31
- Durations: median 6.9 s, min 0.5 s, max 14.9 s
- Resolutions: 1280×720 (113), 1080×1920 (139), 1920×1080 (97), 720×1280 (13)
- Frame rates: **14 to 60 fps**, mostly 30

Four clips are under 2 s (15 frames) — too short to contain a four-cube build
— and are excluded.

## 3.2 The leakage problem we found

**The four cameras filmed the same trials simultaneously.** 44 of 57 time
clusters span more than one view. A clip-level random split therefore puts
the *same physical trial* in both train and test, which inflates any
held-out score.

Recovering the grouping needed two fixes:

1. 117 clips carry no timestamp in the filename. We parse the QuickTime
   `mvhd` atom for those.
2. The iPhone records **UTC** while the laptop recorded **local IST**.
   `IMG_2750` at 17:28:08 UTC is the 22:58 IST trial.

With the +5:30 shift applied, all 362 clips group into **102 genuine trials**
with **zero mixed-outcome groups** — strong evidence that both the timestamps
and the folder labels are self-consistent.

`build_trials.py` produces `trials_split.json`: **72 / 15 / 15 trials**
(256 / 51 / 51 clips), stratified so every split contains all three outcomes
and all four views.

## 3.3 The original annotation, and what was wrong with it

224 frames from 28 clips, labelled in Roboflow, four classes
(green/yellow/red/blue cube). The original split was **degenerate**: val was
4 Correct top-diagonal trials and test was 4 Correct mid-right trials — zero
Incorrect, zero Partially finished. Any val/test number on it measures one
class and one camera angle, so it cannot detect a model that over-predicts
Correct. We report over all 362 clips instead.

## 3.4 Mislabelled clips we found

Six clips are filed under an outcome but contain no stacking at all — the
cubes never leave the surface. Three are the sub-second fragments already
excluded. They belong to `Background`.

---

# 4. The detector

## 4.1 What it is

`best.pt` — **YOLO11n**, 2,582,932 parameters, 6.4 GFLOPs, four classes.
Trained on the 224 human-annotated frames at 640×640.

## 4.2 Measured performance

| Split | mAP@50 | mAP@50-95 | Precision | Recall |
|---|---|---|---|---|
| val | 0.903 | 0.730 | 0.942 | 0.825 |
| test | 0.867 | 0.687 | 0.893 | 0.796 |

Per class, val mAP@50: green 0.886, yellow 0.829, red 0.931, blue 0.964.

**Speed on an RTX 4060 Laptop (8 GB):** ~102 fps at imgsz 640, 77 fps at 1280.

**Recall ~0.80 is the weak point** — roughly one cube in five is missed on a
given frame. The temporal majority rule absorbs most of it.

## 4.3 Why we run at 640 and not 1280

Raising the resolution looks like an obvious win and is not.

At `imgsz=1280` on a top-diagonal clip, the **yellow cube goes from 137
detections in 339 frames to 339/339**. Yellow sits at the most foreshortened
level and falls below the detector's scale at 640.

Across the whole corpus, 1280 is a **large net loss**:

| Configuration | Overall | front | left | mid-right | top-diag |
|---|---|---|---|---|---|
| imgsz 640, highest-confidence box per colour | 85.1% | 86.8% | 93.8% | 90.4% | 65.8% |
| imgsz 1280, highest-confidence box per colour | 72.9% | 58.5% | 92.8% | 89.2% | 50.0% |
| imgsz 1280, tower-aware box choice | 76.2% | 58.5% | 94.8% | 88.0% | 64.5% |
| **imgsz 640, tower-aware + scale test + majority** | **86.5%** | 85.8% | 96.9% | 92.8% | 67.1% |

The cause is **scale mismatch**. `best.pt` was trained at 640 on 640×640
images. Front clips are 1280×720, so at 1280 their cubes appear at roughly
twice any scale the model saw — out of distribution, and front view collapses
from 86.8% to 58.5%. Top-diagonal clips are 1080×1920 portrait, where 640
shrinks the cubes *below* training scale, which is why yellow vanishes there.
**The two views want opposite resolutions because neither matches the model.**

Also measured: dropping the confidence threshold below ~0.25 adds false
positives, not recall. At 1280/conf 0.15 the detector emitted **2–7 boxes of
one colour per frame**, scattered up to 325 px apart.

**Shipping settings: `--imgsz 640 --conf 0.35`.**

---

# 5. The retraining we did — and rejected

This is worth knowing in full, because it is a negative result we chose to
publish rather than hide.

## 5.1 How we built the training set

`autolabel.py`. Self-training on a model's own 640 px predictions would only
teach it what it already knows, so two things give the labels information the
student pass does not have:

1. **A stronger teacher** — inference at `imgsz=1280`, `conf=0.25`, which is
   where yellow is actually visible.
2. **Temporal gap filling** — a colour bracketed by confident detections
   either side of a dropout is interpolated back in.

Sampling: every 3rd frame as teacher input, 10 frames kept per clip, longest
side capped at 1280, split leak-free via `trials_split.json`.

**Result: 3,571 images** (2,560 train / 510 val / 510 test), classes
balanced, **4,072 boxes recovered by gap filling**.

Two label-quality bugs we caught by rendering the labels and looking at them:

- Gap filling interpolated across gaps of *any* length. If yellow was seen at
  frame 5 and frame 200, every frame between got a fabricated box. Capped at
  8 sampled frames.
- The sampler insisted on all four cubes, so 99.4% of images carried exactly
  four boxes — forcing a label onto cubes genuinely out of shot. That is what
  produced a `yellow` box on a background object. Now 3-box frames are
  accepted.

## 5.2 Training configuration

```
model     yolo11n.pt (pretrained)
data      dataset_auto/data.yaml   (2,560 train images)
imgsz     1280          # deliberately, to make 1280 inference in-distribution
epochs    80
batch     8             # 8 GB VRAM at 1280 does not take much more
device    RTX 4060 Laptop
patience  20
augment   hsv_h 0.010, hsv_s 0.30, hsv_v 0.25   (one bench, steady light --
          degrees 5.0, translate 0.08,           heavy colour jitter would
          scale 0.35, shear 0.0,                 blur the one cue that
          fliplr 0.5, mosaic 0.5, mixup 0.0      separates the classes)
seed      1337
```

`fliplr` is on: the detector only localises coloured cubes, and stacking
order is decided downstream from geometry, so mirroring is free data.

Training took roughly 1.8 hours.

## 5.3 What it scored

On its **own** (auto-labelled) val set: mAP@50 0.932, mAP@50-95 0.779 — but
those labels came from the old model, so this partly measures agreement with
its teacher.

On the **human-annotated** set:

| Weights | val mAP@50 | val mAP@50-95 | test mAP@50 | test mAP@50-95 |
|---|---|---|---|---|
| `best.pt` @640 | **0.903** | **0.730** | 0.867 | 0.687 |
| `best_v2.pt` @640 | 0.878 | 0.567 | 0.890 | 0.683 |
| `best_v2.pt` @1280 | 0.892 | 0.579 | **0.915** | **0.721** |

End to end on all 362 clips: **77.3% at 640, 81.5% at 1280, against 86.5%**
for the original weights.

## 5.4 Why it lost

**mAP@50 held up but mAP@50-95 fell from 0.730 to 0.579.** That metric
measures box *tightness*. The stack geometry depends on precise box positions
far more than on finding more boxes — roughly a third of the auto-labels were
interpolated rather than observed, and the model learned that looseness.

**Self-training could not beat its own teacher here.** More human annotation,
not more auto-labels, is the route to a better detector.

`best.pt` is kept. `best_v2.pt` exists for reference and is not used.

---

# 6. How the system works

Three layers. Detection answers *what is there*, geometry answers *what is
built*, the protocol answers *is the procedure being followed*.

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
        step validation, deviation alerts,
        next-action guidance -> speech.py
```

## 6.1 Reading the tower (`stack_verifier.py`)

Cubes are visited in vertical order and a tower is grown upward, keeping a
cube only when it passes every test against the one below it.

| Parameter | Value | What it does |
|---|---|---|
| `min_conf` | 0.35 | detection confidence floor |
| `gap_min` | 0.15 | min centre-to-centre rise, in cube heights |
| `gap_max` | 1.60 | max rise — beyond this it is not the next level |
| `x_overlap` | 0.20 | min horizontal overlap, fraction of narrower box |
| `min_scale` | 0.65 | min width ratio between two levels |
| `min_aspect` / `max_aspect` | 0.45 / 2.20 | a cube projects roughly square |
| `lift_min` / `lift_max` | 0.45 / 1.70 | elevation step, with a calibrated desk |

**Why the rise floor is so low.** Every camera looks down at some angle, so a
box covers a cube's top face as well as its front face and consecutive levels
overlap heavily. Measured rises run **0.23 h** in the top-diagonal view up to
~0.9 h head-on — not the ~1.0 h intuition suggests. The floor's real job is
separating a tower from cubes lying side by side, which sit at ~0.0 h.

**Three design choices, each from a measured failure:**

1. **Order comes from vertical position, not from searching adjacency.** With
   levels 0.23 h apart, several orderings satisfy adjacency equally well and
   a search picks a wrong one.
2. **Each cube must overlap the one directly below it.** We tried grouping by
   *transitive* overlap and it was a disaster — a cube in front of the tower
   overlaps its base, so the chain swept up the whole bench and produced a
   confident four-cube stack in nonsense order. Corpus score fell to 72.4%.
3. **No upfront dedupe to one box per colour.** Picking the
   highest-confidence box of each colour independently lets a spurious box
   elsewhere in the frame displace the cube that is actually in the column.
   Letting the tower choose was worth **+45 clips against −12**.

## 6.2 The work surface (`desk.py`, `calibrate.py`)

**The failure:** looking across a desk, image height encodes **depth** as
well as height. A cube standing *behind* another appears *above* it and reads
as stacked on it. Apparent size does not always separate them — two cubes at
similar depth are similar sizes whether one is behind or on top.

**The fix:** for a fixed camera, cubes resting on the desk obey a lawful
relationship between apparent size and how low they sit in frame — further
away means smaller *and* higher, together. Fit that line once:

```
bottom_y = slope × apparent_height + intercept
elevation(cube) = (desk_y(h) − bottom_edge) / h      # in cube heights
```

A cube behind another measures ~0 and is on the desk; a cube on top of
another measures ~1.

Calibration also learns the **desk region**, which is what stops a red
t-shirt being read as the red cube — it is square enough to pass the shape
test, but it is not on the desk.

Two safeguards learned the hard way:

- **The fit is refused if slope < 0.25.** A camera above a surface must see
  distant cubes as smaller *and* higher, so slope > 0 always. We calibrated
  on frames where stacking had already begun, got slope **−0.90**, and the
  clip went from Correct to Partially finished. A wrong surface is worse than
  none, because it rejects the real tower's links.
- **The region gets four cube-heights of headroom.** Calibration sees cubes
  lying flat; a finished tower rises above them and its top cubes were being
  rejected as off-desk.

Calibration is per camera position. Re-run it if the camera or desk moves.

## 6.3 Temporal stability (`TrialTracker`)

Two rules, both from measured failures.

**Commit on a 60% majority of a one-second window, not on unanimity.** The
original rule required every frame in the window to agree. A finished tower
sits still and commits either way — but while the operator is building, a
hand crosses the cubes every second or so and a run of identical frames never
occurs. Measured on the same clip with the same 25% detection dropout:

```
unanimous (old rule)   steps announced: none
majority (new)         steps announced: step 2 at 4.1s, step 3 at 7.0s, step 4 at 9.4s
```

**The verdict is the tallest reading that persisted**, not the tallest ever
seen. Scattered cubes line up by chance into a tall but bogus chain for a
frame or two — in 6 of 16 Correct trials an early frame produced a spurious
four-cube reading like `['blue','green','yellow','red']` before the tower
existed. A reading must accumulate dwell time to be eligible.

All thresholds are in **seconds**, converted per clip, because frame rates in
the corpus span 14–60 fps.

## 6.4 Activity recognition (`activity.py`, `hands.py`)

Per-hand state machine over hand-to-cube distance and cube motion:

```
idle → reach → grasp → transport → place → retract
```

| Parameter | Value | Unit |
|---|---|---|
| `r_near` | 2.0 | cube widths — close enough to count as reaching |
| `r_grasp` | 0.75 | cube widths — hand effectively on the cube |
| `v_move` | 0.8 | cube widths/second — cube is being carried |
| `v_still` | 0.25 | cube widths/second — cube has come to rest |
| `still_frames` | 3 | frames at rest before a place is committed |

Distances in **cube widths** and speeds in **cube widths per second** is what
makes one rule set work across four camera distances, four resolutions and
14–60 fps. There is a test asserting identical output at 15 and 60 fps.

**It needs zero action labels.** Nobody had to annotate action boundaries.

Hands come from **MediaPipe HandLandmarker** in VIDEO mode, reporting the
**midpoint of the thumb and index fingertips** — the pinch point, where a
cube is actually gripped. The wrist can sit a full cube-width away while the
fingers are already on the cube.

**Honest limitation:** hands are found in ~59% of frames and the recogniser
recovers only some placements. The object path carries the verdict. Tuning
these parameters on real footage is **not done**.

## 6.5 Protocol validation (`protocol.py`)

Tracks the longest correct prefix of the tower and emits events:
`step_completed`, `deviation`, `corrected`, `regression`.

```
[f00000] step 1: lay all four cubes on the work surface - done
[f00010] step 2: expected yellow, found red
[f00020] step 2: deviation corrected
[f00030] step 2: place yellow on green - done
```

Design decisions:

- **Step 1 is judged on presence**, not on the tower — it is the only step
  that depends on what the camera *sees*.
- **Step 1 latches** so an occluded cube mid-build does not reset it, and
  **un-latches** when the bench is plainly cleared (nothing built, fewer than
  two cubes in view) — which is a new trial starting.
- **A lone cube is not a deviation.** Nothing has been placed on anything
  yet. Without this the assistant announced "wrong cube" at cubes still lying
  on the bench.
- **A corrected deviation still verdicts Correct**, because re-touching is
  permitted.

## 6.6 Speech (`speech.py`)

Offline **Windows SAPI**, called directly via `comtypes`. No network — which
is the whole premise.

**Why not pyttsx3:** measured on this machine, a persistent pyttsx3 engine
speaks the first line and then silently does nothing — `runAndWait()` returns
in 0.06 s having produced no audio. Re-creating the engine per line does not
help; its driver state is process-global. SAPI called directly speaks every
line (verified: 6 lines took 25.8 s of real audio).

**Latest-wins slot, not a queue.** When a line finishes, the assistant speaks
whatever is true *then*, discarding anything that went stale while it was
talking. Four rapid updates take 8.1 s instead of ~12 s spent narrating
history. Urgent lines (wrong cube, collapse, complete) interrupt and cannot
be displaced by a routine one.

| Trigger | Line |
|---|---|
| start | "Ready. Step one of five. Lay all four cubes on the work surface." |
| step lands | "Step 2 done. Place the red on yellow." |
| wrong cube | "Wrong cube. Expected yellow, found red." |
| corrected | "Corrected. Place the yellow on green." |
| collapse | "The tower has come apart." |
| cube missing 2 s | "The red cube is not visible." / "...visible again." |
| silence 18 s | "Step 3 of 5. Place the red on yellow." |
| bad light | "The light is too low for reliable detection." |
| finished | "Protocol complete. All four cubes in the correct order." |

A deviation must persist ~0.6 s before being spoken, so a flicker while a
hand crosses the cubes is never announced as a mistake. Nothing repeats
inside a 6-second cooldown. Advisories fire on the *transition* into a bad
state and re-arm when it recovers.

---

# 7. Results

## 7.1 Headline

**313 / 362 = 86.5%** verdict agreement with the folder labels, over the
entire corpus, at the shipping settings.

Against **80.1%** (duration-only cheat) and **53.9%** (majority class).

## 7.2 By camera view

| View | Agreement |
|---|---|
| left | 94/97 = 96.9% |
| mid-right | 77/83 = 92.8% |
| front | 91/106 = 85.8% |
| top-diagonal | 51/76 = 67.1% |

## 7.3 Confusion

| Folder label | → Correct | Incorrect | Partial | Background | n |
|---|---|---|---|---|---|
| Correct | **114** | 4 | 16 | 2 | 136 |
| Incorrect | 0 | **173** | 21 | 1 | 195 |
| Partially finished | 0 | 4 | **26** | 1 | 31 |

Note there are **no** Incorrect or Partial clips scored as Correct — the
system does not falsely pass a failed trial. Its errors are conservative: it
under-reports a tower it cannot fully see.

## 7.4 Geometry in isolation

Running the stack logic on **ground-truth boxes** removes detection from the
equation: **27/27 = 100%** on clips containing an actual stacking attempt,
with one further clip correctly identified as `Background`.

**So the remaining 13.5% of end-to-end error is detection, not reasoning** —
and it concentrates in the top-diagonal view, where cubes are smallest.

## 7.5 Throughput (RTX 4060 Laptop, 8 GB)

| Stage | fps |
|---|---|
| detector alone, imgsz 640 | ~102 |
| detector alone, imgsz 1280 | 77 |
| MediaPipe hands (CPU) | 67 |
| **full pipeline** (detect + hands + activity + protocol + speech) | **28.8** |

`--no-hands` roughly triples the full-pipeline rate and keeps the stack
reading and protocol validation.

## 7.6 Engineering

**117 automated tests**, covering geometry, the tracker, the protocol, the
activity recogniser, the desk model, speech, frame-rate sanity, and
end-to-end scoring of synthetic trials rendered to video.

---

# 8. Questions and answers

## About the result

**Q: 86.5% isn't very high.**
Against a baseline of 80.1% that a model reaches by cheating on clip length,
it is the honest figure. And with ground-truth boxes the logic is 27/27, so
the gap is detection quality, not reasoning. We also never score a failed
trial as Correct — our errors are conservative.

**Q: Why is top-diagonal so much worse?**
The cubes are smallest there and yellow sits at the most foreshortened level.
At 640 it falls below the detector's scale. Fixing it by raising resolution
breaks the front view worse than it fixes this one, so the real fix is
retraining at a matched scale with human labels.

**Q: Isn't testing on your own recordings circular?**
The labels are the folder the trial was filmed into, decided by the operator
at recording time, not by us afterwards. And we split by *trial* rather than
by clip, so no trial appears in both halves.

**Q: How do you know your accuracy isn't inflated?**
Three ways. We compute the duration-only baseline and report against it. We
regrouped the four simultaneous camera angles into 102 genuine trials so the
split cannot leak. And we run the whole 362-clip corpus rather than a
held-out subset, because the original val/test split was Correct-only and
therefore meaningless.

## About the method

**Q: Why not one end-to-end deep learning model?**
Two reasons, both measured. Clip length alone scores 80.1%, so an end-to-end
classifier can score well having learned nothing. And a clip label cannot
tell an astronaut *which* step went wrong while there is still time to fix
it, which is the actual product.

**Q: Is this just object detection?**
Detection is one of three layers. Geometry turns boxes into a tower reading;
the protocol validator turns the tower into step-by-step guidance; the hands
drive an activity recogniser. The spoken output is what the panel hears in
the demo.

**Q: What is actually novel here?**
Procedure-aware validation rather than action classification, and the
calibrated work surface. Without the surface, a cube standing behind another
is indistinguishable from one stacked on it — that is a genuine monocular
ambiguity and we resolve it with one 8-second calibration instead of a depth
camera.

**Q: Why rules instead of a learned temporal model?**
Three reasons: we have no action-boundary labels, so a TCN could not be
trained; rules run real-time on CPU alongside the detector; and every verdict
cites the evidence behind it, which matters for a mission-critical assistant.
A learned model is the upgrade path once labels exist.

**Q: How much data?**
362 trials, 44 minutes, four synchronised views, three outcome classes plus
background. 224 frames are human-annotated with bounding boxes.

## About training

**Q: What did you train?**
The cube detector is YOLO11n fine-tuned on 224 human-annotated frames at 640.
The activity recogniser and protocol validator are **not trained** — they are
rules, which is why they need zero action labels.

**Q: Did you try training on more data?**
Yes, and it lost. We auto-labelled 2,560 frames using a stronger teacher
(1280 px) plus temporal gap filling, trained 80 epochs at 1280, and it scored
77.3% against 86.5%. mAP@50 held but mAP@50-95 fell from 0.730 to 0.579 —
looser boxes, because a third of the labels were interpolated. The geometry
needs precise boxes more than it needs more boxes. We rejected it.

**Q: Why is that a good answer rather than a failure?**
Because we measured it and said so. The alternative was shipping a worse
model and not knowing.

**Q: What would you train next?**
More human-annotated frames, prioritising yellow and the top-diagonal view,
then retrain at a resolution matched to inference. That is a known, costed
task, not a research question.

## About deployment

**Q: Does this work in microgravity?**
Not as it stands. The geometry assumes gravity to know which way is up. On
station the fix is a fiducial marker on the rack, so the reference frame
comes from the workstation rather than from image `y`. The adjacency logic is
unchanged — only the frame it is expressed in.

**Q: What hardware does it need?**
A camera and a laptop-class GPU. No new instruments. We measured 28.8 fps for
the full pipeline on an RTX 4060 laptop.

**Q: What bandwidth does it use?**
None at run time. It sends compact step events, not video. Everything —
detection, hand tracking, speech — runs locally.

**Q: What if the astronaut's hand blocks the view?**
Designed for it. Readings commit on a majority of a one-second window rather
than per frame, and the assistant says aloud which cube it currently cannot
see. Step 1 latches so occlusion does not reset progress.

**Q: What if lighting changes?**
It reports it — "the light is too low for reliable detection" — rather than
silently degrading. `check_setup.py` gives per-cube detection rates before
you start.

**Q: How long does setup take on a new camera position?**
About 20 seconds: 8 seconds of calibration plus a 10-second setup check.

**Q: Can it handle a different experiment?**
The protocol is data, not code — an ordered list of steps. A different
ordered assembly task needs the new object classes trained and the step list
changed. No change to the geometry, tracker or speech.

## Awkward questions

**Q: How much of this did you write versus copy?**
The detector is fine-tuned YOLO11n and hand tracking is MediaPipe — both
off-the-shelf, and cited. Everything between them is ours: the stack
geometry, the work-surface calibration, the temporal tracker, the protocol
validator, the activity recogniser, the speech layer, and the evaluation
harness. 117 tests.

**Q: What doesn't work yet?**
Three things, honestly. The activity layer under-reports placements — hands
are visible in ~59% of frames, so the object path carries the verdict.
Top-diagonal accuracy is 67%. And we have no action-segmentation metrics
(F1@k, edit score) because that needs frame-level action labels we never
annotated.

**Q: What was the hardest bug?**
Our webcam reports a frame rate of **−1.0** through DirectShow, and the usual
guard `fps or 30.0` does not catch it because −1.0 is truthy. Every threshold
expressed in seconds silently collapsed — a 0.4-second smoothing window
became a single frame. It presented as unrelated logic bugs and cost several
rounds of debugging. Frame rates are now validated into a plausible band.

**Q: What would you do differently?**
Test on live hardware sooner. Our recorded clips all end with the tower
sitting still, which hid two bugs that only appear while someone is actually
building — and a mocked speech engine verified our logic while telling us
nothing about whether sound came out.

---

# 9. Repository map

| File | Role |
|---|---|
| `stack_verifier.py` | cube geometry → stack reading → verdict; `TrialTracker` |
| `desk.py` | work-surface model and calibrator |
| `calibrate.py` | one-off desk calibration from camera or clip |
| `activity.py` | hands + cube motion → reach/grasp/transport/place/retract |
| `hands.py` | MediaPipe wrapper; thumb/index pinch point |
| `protocol.py` | five-step validation, deviations, next action |
| `speech.py` | offline SAPI voice, latest-wins narration |
| `camera.py` | fast camera open, blank detection, frame-rate sanity |
| `live_demo.py` | the real-time assistant |
| `check_setup.py` | headless camera/model/pipeline check |
| `run_trial.py` | batch scoring, JSON + overlay output |
| `sweep_corpus.py` | scores all 362 clips, flags mislabels |
| `build_trials.py` | groups clips into trials, leak-free split |
| `autolabel.py` / `train_detector.py` | the retrain we rejected |
| `eval_detector.py` / `compare_sweeps.py` | metrics and A/B |
| `test_*.py` | 117 tests |

**Repo:** https://github.com/notaditya28/isro_har_sih_project

Run it:

```bash
.venv\Scripts\python calibrate.py          # once per camera position
.venv\Scripts\python check_setup.py        # verify before demoing
.venv\Scripts\python live_demo.py          # the assistant
```
