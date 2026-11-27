"""Hand landmark helpers: indices, normalisation and the feature vector the classifier sees.

MediaPipe gives 21 points per hand in image coordinates (x, y in 0..1, z relative depth).
"""
from __future__ import annotations

import numpy as np

WRIST = 0
THUMB = (1, 2, 3, 4)      # CMC, MCP, IP, TIP
INDEX = (5, 6, 7, 8)      # MCP, PIP, DIP, TIP
MIDDLE = (9, 10, 11, 12)
RING = (13, 14, 15, 16)
PINKY = (17, 18, 19, 20)
FINGERS = {"index": INDEX, "middle": MIDDLE, "ring": RING, "pinky": PINKY}

LABELS = ("pinch", "two_finger", "open_palm", "fist", "none")      # built-in gestures
# Names a custom gesture can't use: built-in labels and the engine's own event names.
RESERVED = set(LABELS) | {"move", "click", "scroll", "swipe_left", "swipe_right", "toggle"}


def check_custom_name(name: str) -> str:
    import re
    if not re.fullmatch(r"[a-z][a-z0-9_]{1,24}", name):
        raise ValueError(f"'{name}': use 2-25 lowercase letters, digits or _, starting with a letter (e.g. thumbs_up)")
    if name in RESERVED:
        raise ValueError(f"'{name}' is a built-in name; pick another")
    return name
N_FEATURES = 63


def as_array(points) -> np.ndarray:
    """MediaPipe landmark list (objects with .x .y .z) or array-like -> (21, 3) float array."""
    if isinstance(points, np.ndarray):
        arr = points.astype(float)
    else:
        arr = np.array([[p.x, p.y, p.z] for p in points], dtype=float)
    if arr.shape != (21, 3):
        raise ValueError(f"expected 21x3 landmarks, got {arr.shape}")
    return arr


def palm_size(pts: np.ndarray) -> float:
    """Wrist to middle-finger knuckle distance in x/y. Used as the unit of length."""
    return float(np.linalg.norm(pts[MIDDLE[0], :2] - pts[WRIST, :2])) or 1e-6


def normalise(pts: np.ndarray, handedness: str = "Right") -> np.ndarray:
    """Move the wrist to the origin, scale by palm size, mirror left hands onto right hands.

    The result doesn't change when the hand moves around the frame or closer to the camera,
    so the classifier only has to learn hand shape.
    """
    out = pts - pts[WRIST]
    out = out / palm_size(pts)
    if handedness == "Left":
        out[:, 0] = -out[:, 0]
    return out


def features(pts: np.ndarray, handedness: str = "Right") -> np.ndarray:
    return normalise(pts, handedness).reshape(-1)


TIPS = (THUMB[3], INDEX[3], MIDDLE[3], RING[3], PINKY[3])


def measurements(feat: np.ndarray) -> np.ndarray:
    """15 rotation-proof numbers from a 63-value feature vector: how straight each finger is
    (tip-to-wrist / middle-joint-to-wrist) and the 10 fingertip-to-fingertip distances.
    With little data these generalise far better than raw coordinates (kNN 68% -> 80% on
    the first real recordings, 2026-11-20)."""
    p = feat.reshape(21, 3)[:, :2]
    out = [np.linalg.norm(p[tip]) / max(np.linalg.norm(p[pip]), 1e-6)       # wrist is at the origin
           for _mcp, pip, _dip, tip in (THUMB, INDEX, MIDDLE, RING, PINKY)]
    out += [np.linalg.norm(p[a] - p[b]) for i, a in enumerate(TIPS) for b in TIPS[i + 1:]]
    return np.array(out)


def model_input(feat: np.ndarray) -> np.ndarray:
    """What the trained models see: the 63 normalised coordinates + 15 measurements."""
    return np.concatenate([feat, measurements(feat)])


def pinch_distance(pts: np.ndarray) -> float:
    """Thumb tip to index tip, in palm sizes."""
    return float(np.linalg.norm(pts[THUMB[3], :2] - pts[INDEX[3], :2])) / palm_size(pts)


PALM = (WRIST, INDEX[0], MIDDLE[0], RING[0], PINKY[0])


def pinch_point(pts: np.ndarray) -> np.ndarray:
    """Centre of the palm (wrist + 4 knuckles) in image coordinates; drives the cursor.

    Not the fingertips: closing and opening a pinch moves the tips a lot, which nudged the
    cursor on every click and made most quick pinches count as moves (2 clicks in 73 s on
    the first live run, 2026-11-20). The palm stays still while the fingers move."""
    return pts[list(PALM), :2].mean(axis=0)
