"""Hand-written baseline classifier. The trained model has to beat this to be worth using."""
from __future__ import annotations

import numpy as np

from .landmarks import FINGERS, WRIST, pinch_distance

PINCH_MAX = 0.35      # thumb tip to index tip, in palm sizes
EXTEND_RATIO = 1.15   # tip must be this much farther from the wrist than the middle joint


def extended(pts: np.ndarray) -> dict[str, bool]:
    w = pts[WRIST, :2]
    out = {}
    for name, (_mcp, pip, _dip, tip) in FINGERS.items():
        out[name] = bool(np.linalg.norm(pts[tip, :2] - w) > EXTEND_RATIO * np.linalg.norm(pts[pip, :2] - w))
    return out


def index_open(pts: np.ndarray) -> bool:
    """Index tip farther from the wrist than its knuckle. False in a fist, where the thumb
    also lands near the curled index tip and would otherwise look like a pinch."""
    w = pts[WRIST, :2]
    mcp, _pip, _dip, tip = FINGERS["index"]
    return bool(np.linalg.norm(pts[tip, :2] - w) > np.linalg.norm(pts[mcp, :2] - w))


def classify(pts: np.ndarray) -> str:
    ext = extended(pts)
    n_up = sum(ext.values())
    # Pinch is an "OK sign": thumb + index touching AND at least 2 of the other 3 fingers up.
    # Without that, a relaxed hand (thumb resting on the index) and a fist both read as pinch:
    # on the first real recordings 105 of 150 relaxed-hand frames did (2026-11-20).
    others_up = ext["middle"] + ext["ring"] + ext["pinky"]
    if pinch_distance(pts) < PINCH_MAX and index_open(pts) and others_up >= 2:
        return "pinch"
    if n_up == 0:
        return "fist"
    if ext["index"] and ext["middle"] and not ext["ring"] and not ext["pinky"]:
        return "two_finger"
    if n_up == 4:
        return "open_palm"
    return "none"
