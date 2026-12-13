# Internal SIH 2026 — 4-minute pitch script

**Team Powerbank · S026 · PS SIH 26174 · 12 Sept, 10:30, CSED Ground Floor**

5 minutes total: **4 minutes pitch + 1 minute Q&A**. Panel expects Problem
Statement, Methodology, Outcome, **and Future Scope**.

## Before you walk in

- [ ] **Slide 4 badge still says `<<FILL>>`** — change it to "Powerbank"
- [ ] Laptop 2: `live_demo.py` already running, cubes laid out, calibrated
- [ ] Run `calibrate.py` **in the actual room**, on the actual table, once you
      arrive — the lighting and camera position will not match your room
- [ ] Then `check_setup.py --seconds 10` — all four cubes must read above 90%
- [ ] Volume up. The voice is half the demo.
- [ ] Have `demo.mp4` as a fallback if the room light is bad

## Roles

Three voices, not six. Every handover costs 3–5 seconds and breaks the thread.

| Who | Does |
|---|---|
| **Speaker A** | Problem + solution (0:00–1:05) |
| **Demo operator** | Drives laptop 2, says nothing, builds the tower on cue |
| **Speaker B** | Narrates demo + methodology (1:05–2:35) |
| **Speaker C** | Outcome + future scope (2:35–4:00) |

Everyone else stands with the team and answers in Q&A.

---

## 0:00 – 0:35 · Problem  (Speaker A, Slide 1 → 2)

> Good morning. We're team Powerbank, problem statement SIH 26174.
>
> On the Bharatiya Antariksh Station, an astronaut running a scientific
> experiment is on their own. A round trip to ground control takes time, and
> the bandwidth isn't there for continuous video supervision.
>
> So if a step gets done out of order, nobody finds out until the data comes
> down — by which point the experiment is spent, and so is the launch mass
> that carried it up.

*(~75 words, 33 seconds)*

## 0:35 – 1:05 · The solution  (Speaker A, Slide 2)

> We built an on-board assistant that watches the astronaut work and checks
> the procedure as it happens. It runs entirely on one laptop. No network,
> no downlink, nothing leaves the room.
>
> Our test procedure is a five-step cube-stacking task. Watch what it does.

*(~55 words, 24 seconds — then turn to laptop 2)*

## 1:05 – 2:00 · Demo  (Demo operator builds; Speaker B narrates)

**Operator:** place green. Then yellow on green. **Then deliberately put red
where blue goes.** Wait for the red banner. Then correct it. Then finish.

Speaker B talks over it, lightly — let the voice be heard:

> It knows all four cubes are on the table, so step one is done. It's asking
> for yellow on green.
>
> *(pause — let it say "Step 2 done. Place the red on yellow.")*
>
> Now watch — he's about to place the wrong cube.
>
> *(pause — red banner, "Wrong cube. Expected blue, found red.")*
>
> It caught it immediately, and it says which cube was expected. He corrects
> it, and it confirms. That's the whole point: the astronaut finds out now,
> not tomorrow.

*(~95 words spoken over ~55 seconds of demo — deliberately sparse)*

## 2:00 – 2:35 · Methodology  (Speaker B, Slide 3)

> Three layers. YOLO11n finds the cubes. MediaPipe tracks the hands. A
> protocol validator compares what's built against what should be built.
>
> The part we're proudest of is the middle one. Looking across a desk, a cube
> standing *behind* another appears *above* it — so it reads as stacked when
> it isn't. We solved that by calibrating the work surface once, which lets
> the system measure how high a cube actually sits. That same calibration is
> what stops a red t-shirt in the background being read as the red cube.

*(~100 words, 43 seconds)*

## 2:35 – 3:20 · Outcome  (Speaker C, Slides 5 and 6)

> We recorded 362 trials across four camera angles and tested on all of them.
>
> Before measuring accuracy, we checked whether the task was even honest. In
> our data, **clip length alone predicts the answer 80% of the time** — a
> model could score 80% having learned nothing at all. So that's our floor,
> not the 54% you'd get from guessing the majority class.
>
> Against that floor we get **86.5%** end to end, at 29 frames per second on
> one laptop. And given perfect detections the step logic is 27 out of 27 —
> so the error that remains is detection, and we know which cube and which
> camera angle it comes from.

*(~120 words, 51 seconds)*

## 3:20 – 4:00 · Future scope  (Speaker C, Slide 6)

> Three things next.
>
> **Microgravity.** Today the system assumes gravity to know which way is up.
> On station there is no up, so the work surface gets anchored to a marker on
> the rack instead of to the image. Same logic, different reference frame.
>
> **Generalising the procedure.** The protocol is a config, not code — any
> ordered assembly or checklist task can be dropped in without retraining.
>
> **A better detector.** We tried self-training on auto-labels and it scored
> *worse* — 77% against 86.5% — so we rejected it and measured why. The
> honest route is more human annotation, and that's costed and planned.
>
> We're team Powerbank. Thank you.

*(~130 words, 56 seconds)*

---

# Q&A — 1 minute

Answer in **two sentences**, then stop. Rambling is what kills the last
minute.

**"86.5% seems low."**
> Against a baseline of 80% that a model can reach by cheating on clip
> length, 86.5% is the honest figure. With ground-truth boxes our logic is
> 27/27, so the gap is detection quality, not reasoning.

**"Why not one end-to-end deep learning model?"**
> We tried the adjacent version of that and it lost — retraining on 2,560
> auto-labelled frames scored 77% against 86.5%. An end-to-end classifier
> also can't tell an astronaut *which* step went wrong, which is the whole
> product.

**"Does this actually work in microgravity?"**
> Not yet — it assumes gravity to know which way is up. The fix is a fiducial
> marker on the rack so the reference frame comes from the station instead of
> the image. The rest of the logic is unchanged.

**"What if the astronaut's hand blocks the view?"**
> It's built for that. Readings are committed on a majority of a one-second
> window rather than every frame, and the system says out loud which cube it
> can't currently see.

**"Is this just object detection?"**
> Detection is one of three layers. The hands drive the activity recogniser,
> and the protocol validator is what turns "what I see" into "what you should
> do next" — which is what you just heard it say.

**"How much data did you use?"**
> 362 trials, 44 minutes, four synchronised camera angles. We also found the
> four cameras filmed the same trials at once, so we regrouped into 102
> genuine trials to stop the same trial appearing in both train and test.

**"What hardware does it need on station?"**
> A camera and a laptop-class GPU. No new instruments, no bandwidth — it
> sends step events, not video.

## If the demo fails on stage

Don't debug. Say this and move on:

> The lighting here is different from where we calibrated — here's the
> recording of it working.

Play `demo.mp4`. You lose nothing; recovering calmly reads better than a
panicked fix.

## Three delivery notes

1. **Let the voice be heard.** The moment it says "Wrong cube, expected blue,
   found red" is your best 5 seconds. Don't talk over it.
2. **Do the deliberate mistake.** Anyone can show something working. Showing
   it *catch an error and recover* is what proves it validates a procedure.
3. **Finish at 3:50.** Running over gets you cut off mid-sentence, and the
   future-scope section is the one that answers a question they were about
   to ask.
