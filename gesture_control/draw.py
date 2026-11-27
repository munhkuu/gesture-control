"""Preview-window overlay: the 21 points, bones, and a status bar."""
from __future__ import annotations

import cv2
import numpy as np

BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
TEAL = (110, 125, 11)
WHITE = (255, 255, 255)
RED = (31, 57, 176)


def hand(frame: np.ndarray, pts: np.ndarray, color=TEAL) -> None:
    h, w = frame.shape[:2]
    xy = [(int(x * w), int(y * h)) for x, y, _ in pts]
    for a, b in BONES:
        cv2.line(frame, xy[a], xy[b], color, 2, cv2.LINE_AA)
    for p in xy:
        cv2.circle(frame, p, 4, WHITE, -1, cv2.LINE_AA)
        cv2.circle(frame, p, 4, color, 1, cv2.LINE_AA)


def status(frame: np.ndarray, lines: list[str], warn: bool = False) -> None:
    h = 22 * len(lines) + 12
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], h), (20, 24, 26), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (10, 24 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    RED if warn and i == 0 else WHITE, 1, cv2.LINE_AA)
