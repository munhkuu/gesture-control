"""Record training samples from the webcam.

    gesture-control collect --user yourname                      # the 5 built-in gestures
    gesture-control collect --user yourname --gesture thumbs_up  # a custom gesture

Built-in: press a number to record that gesture. Custom: press r. Move your hand around while it
records (turn it, go closer and farther, left and right); it stops by itself. Each press is one
"session"; training tests on sessions it never saw, so the accuracy number is honest.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import time
from collections import Counter
from pathlib import Path

import cv2

from . import draw
from .config import ROOT
from .landmarks import LABELS, N_FEATURES, check_custom_name, features
from .tracker import Camera, Tracker

DATA = ROOT / "data" / "samples.csv"
HEADER = ["label", "user", "session", "timestamp"] + [f"f{i}" for i in range(N_FEATURES)]
KEYS = {ord(str(i + 1)): label for i, label in enumerate(LABELS)}
HINT = {"pinch": "OK sign: thumb + index tips touching, other fingers up", "two_finger": "index + middle up",
        "open_palm": "all fingers open", "fist": "closed fist",
        "none": "anything else: pointing, relaxed hand, typing, phone"}


def now_iso() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def counts(path: Path = DATA) -> Counter:
    if not path.exists():
        return Counter()
    with path.open() as f:
        return Counter(row["label"] for row in csv.DictReader(f))


def append_rows(rows: list[list], path: Path = DATA) -> None:
    """Append sample rows (label, user, session, timestamp, f0..f62), writing the header if new."""
    path.parent.mkdir(exist_ok=True)
    new_file = not path.exists()
    with path.open("a", newline="") as f:
        out = csv.writer(f)
        if new_file:
            out.writerow(HEADER)
        out.writerows(rows)


def sample_row(label: str, user: str, session: str, feat) -> list:
    return [label, user, session, now_iso()] + [f"{v:.5f}" for v in feat]


def record(user: str, gesture: str | None = None, per_press: int = 150, every: int = 2, camera: int = 0,
           rounds: int = 0) -> Counter:
    """Opens the camera window and records. With `rounds`, closes after that many recordings."""
    if gesture:
        check_custom_name(gesture)
        keys, hint = {ord("r"): gesture}, {gesture: "your custom gesture"}
        idle_help = f"r = record '{gesture}' ({{n}})" + (f"  round {{done}}/{rounds}" if rounds else "")
    else:
        keys, hint = KEYS, HINT
        idle_help = None
    total = counts()
    cam, tracker = Camera(camera), Tracker()
    recording, session, got, frame_i, done, buf = None, None, 0, 0, 0, []
    try:
        while True:
            frame, t = cam.read()
            hand = tracker.process(frame, t)
            frame_i += 1
            if hand is not None:
                draw.hand(frame, hand.pts)
            if recording and hand is not None and frame_i % every == 0:
                buf.append(sample_row(recording, user, session, features(hand.pts, hand.handedness)))
                got += 1
                total[recording] += 1
                if got >= per_press:
                    append_rows(buf)
                    buf, recording, done = [], None, done + 1
                    if rounds and done >= rounds:
                        break
            if recording:
                lines = [f"RECORDING {recording}: {got}/{per_press}  ({hint[recording]})",
                         "move, turn, closer/farther   |   space = stop"]
            elif gesture:
                lines = [idle_help.format(n=total[gesture], done=done), "q = quit"]
            else:
                lines = ["  ".join(f"{i + 1}={lab}({total[lab]})" for i, lab in enumerate(LABELS)),
                         "press a number to record   |   q = quit"]
            if hand is None:
                lines.append("no hand in view")
            draw.status(frame, lines, warn=bool(recording))
            cv2.imshow("collect", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" ") and recording:
                append_rows(buf)
                buf, recording, done = [], None, done + 1
            elif key in keys and not recording:
                recording, got = keys[key], 0
                session = f"{user}-{keys[key]}-{int(time.time())}"
    finally:
        if buf:
            append_rows(buf)
        cam.close()
        tracker.close()
        cv2.destroyAllWindows()
    return total


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user", required=True, help="whose hand this is, e.g. your first name; lets training test on people it never saw")
    ap.add_argument("--per-press", type=int, default=150, help="samples per key press")
    ap.add_argument("--every", type=int, default=2, help="keep every Nth frame (neighbouring frames are near-copies)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--gesture", help="record a custom gesture with this name instead (press r to record)")
    ap.add_argument("--rounds", type=int, default=0, help="close after this many recordings")
    args = ap.parse_args(argv)
    total = record(args.user, gesture=args.gesture, per_press=args.per_press, every=args.every,
                   camera=args.camera, rounds=args.rounds)
    print("saved to", DATA)
    for lab, n in sorted(total.items()):
        print(f"  {lab:14s} {n}")


if __name__ == "__main__":
    main()
