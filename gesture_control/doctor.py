"""`gesture-control doctor`: check everything it needs, and say how to fix what's missing.

Checks the Python packages, the models, the camera, write access to /dev/uinput (needed to move
the mouse and press keys), the desktop session (Wayland or X11) and the optional extras.
"""
from __future__ import annotations

import argparse
import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .config import ROOT

OK, WARN, FAIL = "ok", "warn", "FAIL"
UDEV_RULE = Path("/etc/udev/rules.d/60-gesture-control-uinput.rules")


def check_packages() -> list[tuple[str, str, str]]:
    out = []
    for mod, pip_name in (("mediapipe", "mediapipe"), ("cv2", "opencv-python"), ("evdev", "evdev-binary"),
                          ("sklearn", "scikit-learn"), ("numpy", "numpy")):
        try:
            m = importlib.import_module(mod)
            out.append((OK, f"python package {pip_name}", getattr(m, "__version__", "")))
        except Exception as err:
            out.append((FAIL, f"python package {pip_name}", f"{err}. Fix: pip install -e ."))
    return out


def check_models() -> list[tuple[str, str, str]]:
    from .classifier import MODEL_PATH
    from .models import MODELS, is_ok
    out = []
    for m in MODELS:
        name = f"model {m.path.relative_to(ROOT)}"
        if is_ok(m):
            out.append((OK, name, f"checksum matches ({m.used_by})"))
        else:
            what = "wrong checksum" if m.path.exists() else "missing"
            level = FAIL if m.used_by == "Python" else WARN
            out.append((level, name, f"{what}. Fix: gesture-control download-models"))
    if MODEL_PATH.exists():
        out.append((OK, "trained gesture model", f"{MODEL_PATH.relative_to(ROOT)} (trained on your hands)"))
    else:
        out.append((OK, "trained gesture model", "none, using the built-in rules. Optional: "
                    "gesture-control collect, then gesture-control train"))
    return out


def check_camera(index: int) -> tuple[str, str, str]:
    dev = f"/dev/video{index}"
    if not os.path.exists(dev):
        return FAIL, f"camera {dev}", "not found. Is a webcam connected? Try --camera 1"
    try:
        import cv2
        cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        ok, frame = cap.read() if cap.isOpened() else (False, None)
        fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0
        cap.release()
    except Exception as err:
        return FAIL, f"camera {dev}", str(err)
    if not ok:
        return FAIL, f"camera {dev}", "can't read a frame. Is another app (a video call?) using it?"
    h, w = frame.shape[:2]
    return OK, f"camera {dev}", f"{w}x{h}, {fps:.0f} fps"


def check_uinput() -> list[tuple[str, str, str]]:
    out = []
    fix = ("Fix (one time): sudo cp setup/60-gesture-control-uinput.rules /etc/udev/rules.d/ && "
           "sudo udevadm control --reload-rules && sudo udevadm trigger --name-match=uinput")
    if not os.path.exists("/dev/uinput"):
        out.append((FAIL, "/dev/uinput", "missing. Fix: sudo modprobe uinput"))
        return out
    if os.access("/dev/uinput", os.W_OK):
        out.append((OK, "/dev/uinput", "writable: it can create the virtual mouse and keyboard"))
        try:
            from evdev import UInput
            from evdev import ecodes as ec
            UInput({ec.EV_REL: [ec.REL_X]}, name="gesture-control-doctor").close()
            out.append((OK, "virtual input device", "created and removed a test device"))
        except Exception as err:
            out.append((FAIL, "virtual input device", f"couldn't create one: {err}"))
    else:
        out.append((FAIL, "/dev/uinput", f"not writable by you (only --dry-run will work). {fix}"))
    if not UDEV_RULE.exists() and not os.access("/dev/uinput", os.W_OK):
        out.append((WARN, "udev rule", f"{UDEV_RULE} not installed"))
    return out


def check_session() -> list[tuple[str, str, str]]:
    out = []
    kind = os.environ.get("XDG_SESSION_TYPE", "")
    desktop = os.environ.get("XDG_CURRENT_DESKTOP", "unknown")
    if kind in ("wayland", "x11"):
        out.append((OK, "desktop session", f"{kind}, {desktop} (uinput works on both)"))
    elif not kind:
        out.append((WARN, "desktop session", "XDG_SESSION_TYPE not set: run doctor from your desktop, not over SSH"))
    else:
        out.append((WARN, "desktop session", f"{kind}: not a graphical session"))
    out.append((OK if shutil.which("notify-send") else WARN, "notify-send",
                "found" if shutil.which("notify-send") else "missing, no desktop notifications. "
                "Fix: sudo apt install libnotify-bin"))
    if shutil.which("systemctl"):
        r = subprocess.run(["systemctl", "--user", "is-active", "gesture-control.service"],
                           capture_output=True, text=True, check=False)
        state = r.stdout.strip() or "not installed"
        out.append((OK, "background service", f"{state} (gesture-control service install)"))
    return out


def check_cpp() -> tuple[str, str, str]:
    binary = ROOT / "cpp" / "build" / "gesture-live"
    if binary.exists():
        return OK, "C++ live program", str(binary.relative_to(ROOT))
    return OK, "C++ live program", "not built (optional): make -C cpp deps all"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="gesture-control doctor", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--no-camera", action="store_true", help="skip the camera check")
    args = ap.parse_args(argv)
    results = [(OK, "python", sys.version.split()[0])]
    results += check_packages()
    results += check_models()
    if not args.no_camera:
        results.append(check_camera(args.camera))
    results += check_uinput()
    results += check_session()
    results.append(check_cpp())
    for level, name, detail in results:
        print(f"[{level:>4}] {name}: {detail}")
    fails = sum(r[0] == FAIL for r in results)
    print("\nAll set. Try: gesture-control run --dry-run" if not fails
          else f"\n{fails} problem(s) to fix first.")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
