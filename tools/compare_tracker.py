"""Compare the C++ hand tracker with Python MediaPipe on the same frames.

    ./cpp/build/gesture-live --check 150          # saves logs/check/: raw frames + C++ landmarks
    python tools/compare_tracker.py               # runs MediaPipe on those frames and compares

The two use the same MediaPipe models but different code, so small landmark differences are
expected. What matters is whether they agree on the gesture: that's what the last lines show.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gesture_control import rules  # noqa: E402
from gesture_control.classifier import Classifier  # noqa: E402
from gesture_control.landmarks import palm_size  # noqa: E402
from gesture_control.tracker import Tracker  # noqa: E402

CHECK = ROOT / "logs" / "check"


def main() -> None:
    w, h, n = (int(v) for v in (CHECK / "info.txt").read_text().split())
    raw = np.fromfile(CHECK / "frames.rgb", dtype=np.uint8)
    n = min(n, raw.size // (w * h * 3))
    frames = raw[: n * w * h * 3].reshape(n, h, w, 3)
    with (CHECK / "cpp_landmarks.csv").open() as f:
        cpp = list(csv.DictReader(f))[:n]

    tracker, clf = Tracker(), Classifier()
    both = only_py = only_cpp = other_hand = 0
    err, side_same, rules_same, clf_same, z_pairs = [], 0, 0, 0, []
    for i in range(n):
        hand = tracker.process(np.ascontiguousarray(frames[i][..., ::-1]), float(cpp[i]["t"]) + 1.0)
        c_found = cpp[i]["found"] == "1"
        if hand is None and not c_found:
            continue
        if hand is None:
            only_cpp += 1
            continue
        if not c_found:
            only_py += 1
            continue
        cp = np.array([float(cpp[i][f"p{k}"]) for k in range(63)]).reshape(21, 3)
        e = np.linalg.norm(cp[:, :2] - hand.pts[:, :2], axis=1).mean() / palm_size(hand.pts)
        if e > 1.0:              # two hands in view and each program picked a different one
            other_hand += 1
            continue
        both += 1
        c_side = "Left" if cpp[i]["left"] == "1" else "Right"
        err.append(e)
        z_pairs.append((hand.pts[:, 2], cp[:, 2]))
        side_same += c_side == hand.handedness
        rules_same += rules.classify(cp) == rules.classify(hand.pts)
        clf_same += clf.predict(cp, c_side)[0] == clf.predict(hand.pts, hand.handedness)[0]
    tracker.close()

    print(f"{n} frames: same hand found by both {both}, only MediaPipe {only_py}, only C++ {only_cpp}")
    if other_hand:
        print(f"{other_hand} frames skipped: two hands in view and each program followed a different one")
    if not both:
        print("no frames with a hand in both; record again with your hand in view")
        return
    e = np.array(err)
    zp, zc = np.concatenate([a for a, _ in z_pairs]), np.concatenate([b for _, b in z_pairs])
    print(f"landmark distance (palm sizes): median {np.median(e):.3f}, 95% {np.percentile(e, 95):.3f}")
    print(f"depth (z) correlation: {np.corrcoef(zp, zc)[0, 1]:.2f}, scale C++/MediaPipe {np.std(zc) / max(np.std(zp), 1e-9):.2f}")
    print(f"left/right agree: {side_same / both:.1%}" + ("   <- try --flip-handedness" if side_same / both < 0.5 else ""))
    print(f"rules gesture agree: {rules_same / both:.1%}")
    print(f"classifier gesture agree: {clf_same / both:.1%}  (model: {clf.kind})")


if __name__ == "__main__":
    main()
