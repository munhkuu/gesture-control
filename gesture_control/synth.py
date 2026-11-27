"""Procedural fake hands for tests and pipeline smoke runs. NOT training data for the real model:
real data comes from collect.py. Coordinates mimic MediaPipe's (x, y in 0..1, y down)."""
from __future__ import annotations

import math

import numpy as np

# palm units: wrist -> middle knuckle = 1
_MCP = {"index": (-0.35, -0.95), "middle": (0.0, -1.0), "ring": (0.32, -0.93), "pinky": (0.6, -0.8)}
_SEG = {"index": (0.45, 0.27, 0.22), "middle": (0.5, 0.3, 0.24), "ring": (0.46, 0.28, 0.22), "pinky": (0.36, 0.22, 0.2)}
_ORDER = ("index", "middle", "ring", "pinky")
CURLED = (75, 160, 235)
STRAIGHT = (0, 0, 0)
HALF = (30, 70, 100)


def _finger(name: str, bends, splay: float) -> list[np.ndarray]:
    base = np.array(_MCP[name])
    pts = [base]
    ang0 = -90 + splay
    for seg, bend in zip(_SEG[name], bends):
        a = math.radians(ang0 + bend)
        base = base + seg * np.array([math.cos(a), math.sin(a)])
        pts.append(base)
    return pts      # MCP, PIP, DIP, TIP


def hand(pose: str, rng: np.random.Generator | None = None, center=(0.5, 0.6), size=0.12,
         noise: float = 0.0, rotate_deg: float = 0.0) -> np.ndarray:
    """pose: pinch | two_finger | open_palm | fist | point (a 'none' example)."""
    rng = rng or np.random.default_rng(0)
    bends = {
        "open_palm": dict(index=STRAIGHT, middle=STRAIGHT, ring=STRAIGHT, pinky=STRAIGHT),
        "fist": dict(index=CURLED, middle=CURLED, ring=CURLED, pinky=CURLED),
        "two_finger": dict(index=STRAIGHT, middle=STRAIGHT, ring=CURLED, pinky=CURLED),
        "point": dict(index=STRAIGHT, middle=CURLED, ring=CURLED, pinky=CURLED),
        "pinch": dict(index=HALF, middle=STRAIGHT, ring=STRAIGHT, pinky=STRAIGHT),
    }[pose]
    splay = {"index": -8, "middle": 0, "ring": 7, "pinky": 15}
    fingers = {n: _finger(n, bends[n], splay[n] if pose == "open_palm" else splay[n] / 3) for n in _ORDER}

    if pose == "open_palm":
        thumb = [(-0.25, -0.25), (-0.5, -0.45), (-0.68, -0.6), (-0.82, -0.72)]
    elif pose == "pinch":
        tip = fingers["index"][3] + np.array([0.04, 0.05])
        thumb = [(-0.25, -0.25), (-0.45, -0.5), tuple((np.array((-0.45, -0.5)) + tip) / 2), tuple(tip)]
    else:   # folded across the palm
        thumb = [(-0.25, -0.25), (-0.38, -0.45), (-0.3, -0.62), (-0.12, -0.68)]

    pts2 = [np.zeros(2)] + [np.array(p) for p in thumb]
    for n in _ORDER:
        pts2 += fingers[n]
    xy = np.array(pts2)
    r = math.radians(rotate_deg)
    rot = np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]])
    xy = xy @ rot.T * size + np.array(center)
    if noise:
        xy = xy + rng.normal(0, noise, xy.shape)
    z = np.concatenate([[0.0], -0.2 * size * np.ones(20)])[:, None]    # depth scales with hand size, like MediaPipe
    return np.hstack([xy, z])


POSE_LABEL = {"pinch": "pinch", "two_finger": "two_finger", "open_palm": "open_palm", "fist": "fist", "point": "none"}


def dataset(n_per_pose: int = 200, seed: int = 0):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for pose, label in POSE_LABEL.items():
        for _ in range(n_per_pose):
            p = hand(pose, rng, center=(rng.uniform(0.3, 0.7), rng.uniform(0.4, 0.7)),
                     size=rng.uniform(0.08, 0.16), noise=0.002, rotate_deg=rng.uniform(-20, 20))
            X.append(p)
            y.append(label)
    return X, y
