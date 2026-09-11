# Testing the assistant in your room

Laptop webcam, looking straight across the desk. That is the **front view**,
the angle the system handles best.

The procedure is five steps:

| Step | What it checks |
|---|---|
| 1. lay all four cubes on the work surface | all four colours visible to the camera |
| 2. place yellow on green | wherever green ended up in step 1 |
| 3. place red on yellow | |
| 4. place blue on red | |
| 5. protocol complete | |

Green is never "placed" as a step of its own -- it is laid out in step 1 and
the tower grows on top of wherever you left it. Step 1 latches once
satisfied, so a cube disappearing behind your hand mid-build will not send
you back to the start.

Run everything from the project folder:

```bash
cd C:\Users\LENOVO\Downloads\isro_bas_cube_project
```

## 1. Calibrate the desk (once per camera position)

Put **all four cubes flat on the desk, spread out** -- some near the camera,
some further back -- with nothing stacked on anything. Then:

```bash
.venv\Scripts\python calibrate.py
```

It watches for eight seconds and saves `desk_calibration.json`.

This matters more than it sounds. Looking straight across a desk, height in
the image also means *distance*: a cube standing behind another appears above
it and would otherwise be read as stacked on it. Calibration measures where
the work surface is, so the system can tell "one cube-height up" from "30 cm
further back". It also learns which part of the frame is desk, which is what
stops a red t-shirt being detected as the red cube.

Re-run it whenever you move the camera or the desk.

## 2. Check the setup (no window, ~15 seconds)

Build the finished tower — **green, yellow, red, blue, bottom to top** — put
it in clear view of the webcam, keep your hands out of shot, then run:

```bash
.venv\Scripts\python check_setup.py --seconds 10
```

You want every cube above 90% and the verdict to read `Correct` with
`['green', 'yellow', 'red', 'blue']`. It also writes annotated stills to
`setup_check/` so you can see exactly what the model sees.

If a cube reads low:

| Symptom | Try |
|---|---|
| One cube consistently missed | move it so no other cube overlaps it from the camera's angle |
| All cubes low | move the camera closer, or fill the frame more with the desk |
| Worse near a window | turn on a lamp; avoid a bright background behind the cubes |
| Still low | raise the resolution: `--imgsz 1536` |

If the camera does not open at all, try `--source 1` (an external or virtual
camera may be taking index 0).

If the window stays blank, the demo now says so on screen rather than showing
grey. That usually means the privacy shutter is closed, the camera key (often
F8) has muted it, another app is holding the camera, or Windows camera
permission is off for desktop apps.

## What the window shows

**PROTOCOL** ticks off each level as it is verified.

**CUBES IN VIEW** is the one to watch. Each colour shows `*` when the camera
can currently see it and `.` plus *not visible* when it cannot, so a cube
that is genuinely missing from the desk is distinguishable from one the
detector is failing on.

**SCENE** reports the light level and gives one line of advice -- which cube
to move, whether to add light, or whether to pull the camera back.

Numbered badges on the cubes show the order the tower was read, bottom to
top. If those numbers disagree with what you see, the geometry is
misreading the scene, not the detector.

## 3. Run the live assistant

```bash
.venv\Scripts\python live_demo.py
```

A window opens showing the protocol checklist on the left, the boxes and your
tracked hand, and a banner along the bottom with the current step and the next
expected action. Place a wrong cube and the banner turns red and names the
mistake.

| Key | Does |
|---|---|
| `q` | quit (prints the verdict and the full step timeline) |
| `r` | reset for a new trial |
| `space` | pause |

To capture it for the submission video:

```bash
.venv\Scripts\python live_demo.py --record demo.mp4
```

## Spoken guidance

The assistant talks. It uses the offline Windows voice, so nothing goes over
a network. You should hear:

| When | What it says |
|---|---|
| at the start | "Ready. Step one of four. Place the green on the work surface." |
| a level lands | "Step 2 done. Place the red on yellow." |
| a wrong cube | "Wrong cube. Expected yellow, found red." |
| after you fix it | "Corrected. Place the yellow on green." |
| the tower falls | "The tower has come apart." |
| a cube goes missing | "The red cube is not visible." / "...visible again." |
| nothing is happening | "Step 3 of 4. Place the red on yellow." (every ~18s) |
| finished | "Protocol complete. All four cubes in the correct order." |

A wrong cube has to persist for about half a second before it is called out,
so a flicker while your hand passes over the cubes is not announced as a
mistake. Nothing is repeated inside a six-second window.

```bash
.venv\Scripts\python live_demo.py --no-speak      # silence it
.venv\Scripts\python live_demo.py --rate 200      # talk faster
.venv\Scripts\python live_demo.py --voice Zira    # David or Zira
```

## 4. What to try on camera

Worth demonstrating, in this order:

1. **A clean run.** Build green → yellow → red → blue. The checklist ticks off
   a level at a time and the banner ends on `PROTOCOL COMPLETE`.
2. **A deviation.** Put red on green instead of yellow. The banner turns red:
   `DEVIATION - expected yellow, found red`.
3. **A correction.** Take the red back off and place yellow. The banner
   returns to normal — re-touching a placed cube is allowed, so a fixed slip
   still finishes as `Correct`.
4. **Stopping short.** Build only three and quit: `Partially finished`.
5. **Nothing at all.** Leave the cubes flat on the desk and quit:
   `Background` — no experiment took place.

Point 3 is the one worth dwelling on. It is the difference between a
classifier that labels a video afterwards and an assistant that tells the
operator something useful while there is still time to act on it.

## Speed

Measured on this laptop against a 1280x720 front-view clip, at the shipping
settings (`--imgsz 640`): **28.8 fps** through the whole pipeline -- detection,
hand tracking, activity recognition and protocol validation. Detection on its
own runs at ~100 fps; MediaPipe on the CPU is the slower half.

If the live view feels sluggish, `--no-hands` roughly triples it and still
gives you the full stack reading and protocol validation -- you lose only the
placement confirmation for step 1.

Do not raise `--imgsz` to 1280 hoping for better detection. It scores 76.2%
across the corpus against 85.4% at 640, because `best.pt` was trained at 640
and front-view cubes at 1280 land at roughly twice the scale it ever saw.

## If something looks wrong

`check_setup.py` is the diagnostic — it prints per-cube detection rates and
the stack it reads, which localises the problem to the camera, the detector,
or the geometry. The annotated stills in `setup_check/` usually make the
cause obvious at a glance.
