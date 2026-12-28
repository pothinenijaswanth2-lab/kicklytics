# Kicklytics

One ordinary camera names your taekwondo kick and which leg threw it, live, then shows a few stats and a short
note on what to work on. It knows four kicks: **front, side, roundhouse and hook**.

Built by **Jaswanth Pothineni**, lead developer, and **Sourish Varma Nampalli**, assistant developer, for ConstructEd 2026.

![The demo: a stick figure on the left, stats and notes on the right](docs/demo.png)

## Try it without a camera

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python demo.py
```

On Windows, use `.venv\Scripts\python` instead of `.venv/bin/python`.

| | Works from this repository alone? |
| --- | --- |
| `demo.py`: a stick figure goes through the real kick finder, stats, notes and window | Yes |
| Tests: `.venv/bin/python -m pip install pytest`, then `.venv/bin/python -m pytest` | Yes |
| `main.py --model c9_full.npz`: live kick names from your camera | No, it needs our private model file |

In the demo the movement is made up and the kick names come from a script. Naming real kicks needs the trained
model, called C9. We left it out because it stores body-position data from our own recordings.


## What it shows after each kick

- **Knee angle** at the knee lift, full reach and pull back
- **Kick height** compared with your standing hip height
- **Time**, from foot up to foot down
- **Foot speed**, in torso lengths per second
- **One or two notes**, like "Slower coming back than your usual right front kick. Snap the leg back."
  Green is what went better than usual (or stayed consistent), red is what to work on.

There are no grades. We don't have checked "ideal" numbers, so notes either describe a stage of the kick the camera
clearly saw, or compare the kick with your own earlier ones. If the picture and the estimated 3D angle disagree, it
says "Not clear" instead of guessing.

## How it works

1. MediaPipe finds 33 body points in every camera frame (`camera.py`).
2. The kick finder watches for one foot leaving the ground and coming back down (`finder.py`).
3. The recognizer compares that movement with the kicks it was trained on, then checks that the knee moved like a
   real kick (`recognizer.py`). It only uses frames it has already seen, which is why it works live.
4. The stats and notes only read the result. They never change which kick was called (`stats.py`).

## Results

- **206 of 216 kicks (95.4%)** named correctly, kick and leg, on recordings held out of training.
- **15 of 15** in a final live test, with nothing called on walking, knee raises or leg lifts.

**Please read these with their limits.** Every kick came from one athlete, in one room, with one camera position,
and the prompts were used as the answer key. Nobody outside the team has checked it. Side kicks and roundhouses with
the right foot forward are the weakest. From our camera position, the knee is often hidden on left side, roundhouse
and hook kicks, so those angles usually read "Not clear". The measurements are estimates from one camera and have not
been checked against other equipment.

## Privacy

The tracker saves no video and no body-position data. No recordings, labels or trained models are in this repository.

## Tools

Python, MediaPipe, OpenCV, NumPy and Pillow. We used AI coding assistants (OpenAI's ChatGPT/Codex and Anthropic's
Claude Code) to help write and test the code.
