# gesture-control

**Control a Linux laptop with hand gestures in front of the webcam: move the mouse, click, scroll,
switch apps and pause videos. CPU only, offline, and it works on Wayland.**

<p align="center"><img src="docs/demo.gif" width="720" alt="The cursor following an OK-sign hand gesture, with the camera view and tracked hand points in a small window"><br><sub>A real session: the small window is the camera with the 21 tracked hand points.</sub></p>

## Why this exists

Most webcam gesture demos stop at drawing dots on a hand. The hard parts are the ones that make it
usable all day: a relaxed hand must *not* click things, it has to work on Wayland (where `xdotool`
and friends can't send input), and it must not eat a laptop's battery. This project is about those
parts. It's useful when your hands are away from the keyboard (cooking with a recipe open,
presenting slides, watching from the sofa) or when a touchpad is hard to use.

## Gestures

| Gesture | Default action |
|---|---|
| OK sign (thumb and index tips touching, other fingers up), move the hand | Move the mouse |
| Quick OK-sign pinch, hand still | Click |
| Index and middle finger up, move up/down | Scroll |
| Swipe left/right | Switch app (Alt+Tab / Alt+Shift+Tab) |
| Open palm, held 0.5 s | Pause/play |
| Fist, held 1 s | Turn gesture control off / back on |

Pictures of each gesture: [docs/gestures.html](docs/gestures.html). Actions are set in
[`config.toml`](config.toml), with `default`, `slides` and `music` profiles.

## Features

- **Works without training.** Hand-written rules recognise the gestures out of the box. You can
  then train a small model on *your* hands in about 10 minutes, and it's only kept if it beats the
  rules on recordings it never saw.
- **Few accidental actions.** A gesture must hold for 4 frames, a click must be short and still,
  a swipe blocks the pause gesture, and with a trained model the app only acts when the model
  *and* the rules agree.
- **Wayland and X11.** Input goes through a virtual mouse and keyboard (`/dev/uinput`), which the
  desktop treats like real hardware.
- **Your own gestures.** Record a new hand shape and bind it to any key combo or program.
- **"Oops" learns.** Press `x` in the preview (or Super+Z) after a wrong action; the frames before
  it are saved as "not a gesture" and it retrains when you quit.
- **Runs in the background** as a systemd user service, with a battery saver when no hand is in view.
- **A C++ live program** (`cpp/`) that does the same with 1/6 of the memory, checked against the
  Python version frame by frame.

## Install (Ubuntu 22.04 / 24.04)

You need a webcam and Python 3.10 or newer.

```bash
sudo apt install git python3-venv libgl1 libglib2.0-0 libnotify-bin
git clone https://github.com/munhkuu/gesture-control.git
cd gesture-control
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -e .
gesture-control download-models        # ~16 MB, pinned versions, SHA-256 checked
```

### Let it create a virtual mouse and keyboard (one time, needs sudo)

To move the pointer and press keys, gesture-control creates a virtual input device through
`/dev/uinput`. On Wayland that's the only way: the compositor ignores programs that try to inject
input directly, but it accepts a new "mouse" from the kernel. By default only root may write to
`/dev/uinput`. The rule in [`setup/60-gesture-control-uinput.rules`](setup/60-gesture-control-uinput.rules)
gives access to the person logged in at the screen (the same `uaccess` mechanism that lets you
use your own sound card), not to remote or background users.

```bash
sudo cp setup/60-gesture-control-uinput.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules && sudo udevadm trigger --name-match=uinput
ls -l /dev/uinput     # a "+" after the permissions means it worked
```

Any program you run can then create virtual input devices, so only do this on your own computer.

### Check everything

```bash
gesture-control doctor
```

It checks the Python packages, the models, the camera, `/dev/uinput`, your desktop session
(Wayland or X11), notifications and the background service, and prints the fix for anything missing.

## Use

```bash
gesture-control run --dry-run           # try it: prints actions instead of doing them
gesture-control run                     # live, with a preview window (q quits, x = oops)
gesture-control run --profile slides    # swipes = next/previous slide
```

Start with `--dry-run` and watch the preview: the label at the top shows what it sees. Light from
the front helps; a bright window behind you hides the hand.

### Run it in the background

```bash
gesture-control service install     # starts now and at every login, no window, no sudo
gesture-control service status
gesture-control service logs
gesture-control service stop        # until next login
gesture-control service uninstall
gesture-control service shortcut    # GNOME: Super+Z = "oops, that last action was a mistake"
```

This writes a systemd *user* unit to `~/.config/systemd/user/gesture-control.service`. Desktop
notifications tell you when it turns on or pauses; a fist held 1 s still pauses it.

### Train it on your hands

No trained model ships with this repo, so out of the box it uses the rules. A model trained on
your own hands catches more gestures and fires fewer wrong ones:

```bash
gesture-control collect --user yourname   # press 1-5 to record each gesture, ~3 presses each
gesture-control train                     # compares rules, kNN and MLP; writes reports/train_report.md
```

Each key press is one recording *session*. Training tests each model on sessions it never trained
on (and on people it never saw, once two people have recorded), because neighbouring video
frames are near-copies and a random split would overstate accuracy. The model is saved only if it
beats the rules. Recordings stay in `data/` and models in `models/`; both are ignored by git.

### Your own gestures

```bash
gesture-control custom add thumbs_up --action "run: gnome-screenshot -i"
gesture-control custom add rock --action "super+l"
gesture-control custom list
```

Record the shape (3 × ~10 s), then hold it still for 0.6 s and it fires once. Commands run without
a shell, so pipes, `;` and `$VARS` aren't interpreted.

## C++ live program (optional)

The live part (camera → hand tracking → gesture → mouse/keyboard) also exists in C++: one 5 MB
binary plus ONNX Runtime, no Python needed to run it. Python is still used to record, train and
add custom gestures; `train` exports the model for C++ automatically.

```bash
sudo apt install g++ make curl unzip
make -C cpp deps                     # ONNX Runtime 1.20.1 from NuGet, SHA-256 checked
make -C cpp -j4                      # -> cpp/build/gesture-live
cpp/build/gesture-live --dry-run     # same flags as `gesture-control run`, no preview window
gesture-control service install --cpp
```

It reads the camera through V4L2 directly and runs MediaPipe's palm and hand models (the
opencv_zoo ONNX versions) with MediaPipe's crop/rotate/track pipeline rewritten by hand.

## Results

Measured on one laptop (Intel i7-1165G7, no GPU, 640×480 webcam) and **one person's hands**:
2,390 samples in 23 recording sessions. With other hands, cameras and lighting, results will vary.
Accuracy on people the model never saw is not measured yet.

| | Result |
|---|---|
| Rules only (what you get without training), unseen sessions | 79% accuracy |
| Trained kNN + rules must agree (default once trained): real gestures caught | 88.1% of frames |
| ...wrong gesture fired | 0.5% of frames |
| C++ live program, frame rate | 29–30 fps (camera max 30) |
| Peak memory, no hand in view | C++ 49 MB, Python 293 MB |
| C++ vs Python golden tests | 0 differences (28,987 engine frames, 2,390 real samples) |

**Main finding:** neither the rules nor the trained kNN is safe alone; each read a relaxed hand
as a gesture most of the time, but they make *different* mistakes. Acting only when the kNN is
fully sure (all 5 neighbours agree) **and** the rules agree is what got wrong actions down to 0.5%.
These are per-frame numbers; the app also needs 4 frames in a row before it acts.

## How it works

```
webcam ─▶ MediaPipe hand tracker ─▶ 21 points ─▶ normalise ─▶ classifier ─▶ state machine ─▶ uinput
                                                 (wrist at 0,   (rules, or    (holds, taps,      (virtual mouse
                                                  palm size=1)   kNN + rules)  swipes, on/off)    + keyboard)
```

- **Normalisation:** the wrist goes to the origin, everything is scaled by palm size and left hands
  are mirrored onto right hands, so the classifier sees hand *shape*, not position or distance.
- **State machine (`engine.py`):** a gesture must hold for 4 frames. A click is a separate tap
  detector on the thumb–index gap with hysteresis, and the fingers must have been open just before.
  A swipe is wrist travel of 18% of the frame width within 0.35 s. A lost hand never clicks.
- **Smoothing:** the cursor goes through a One Euro filter: steady when the hand is still, quick
  when it moves.
- **Battery saver:** after 8 s with no hand in view it only tracks every 6th frame.

## Limits

- One hand at a time.
- Needs light from the front.
- Profiles are picked at start-up. Switching per app would need a GNOME Shell extension, because
  Wayland doesn't tell other programs which window is focused.
- `gesture-control service shortcut` sets a GNOME shortcut; on other desktops bind
  `gesture-control oops` yourself.

## Development

```bash
pip install -e ".[dev]"
ruff check . && pytest -q
make -C cpp test       # regenerates golden data with Python, then checks the C++ port against it
```

The engine is tested with procedurally generated hands (`synth.py`). The C++ golden tests use
synthetic hands too, so they need nobody's recordings; `gesture-control export-cpp --golden --real`
adds a local check against your own samples and model. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Credits and license

MIT, see [LICENSE](LICENSE). Hand tracking uses Google's [MediaPipe](https://github.com/google-ai-edge/mediapipe)
Hand Landmarker and the [opencv_zoo](https://github.com/opencv/opencv_zoo) ONNX versions of
MediaPipe's palm and hand models (Apache-2.0), [ONNX Runtime](https://github.com/microsoft/onnxruntime)
(MIT), [OpenCV](https://github.com/opencv/opencv-python) (Apache-2.0) and
[python-evdev](https://github.com/gvalkov/python-evdev) (BSD-3-Clause). None of them are included in
this repository; they are downloaded at install time. Details in [NOTICE](NOTICE).
