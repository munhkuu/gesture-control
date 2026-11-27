"""'Oops' corrections: when the app does something you didn't want, the hand shapes that led to
it are saved as 'none' (not a gesture) examples, so the next training makes that mistake rarer."""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from .collect import append_rows, sample_row


@dataclass
class Frame:
    t: float
    feat: np.ndarray      # 63 normalised values, same as the training data
    label: str


class Recent:
    """The last few seconds of hand frames and the last action, kept while the app runs."""

    def __init__(self, keep_s: float = 4.0):
        self.keep_s = keep_s
        self.frames: deque[Frame] = deque()
        self.last_action: tuple[float, str] | None = None     # (frame time, event kind)

    def add(self, t: float, feat: np.ndarray, label: str) -> None:
        self.frames.append(Frame(t, feat, label))
        while self.frames and t - self.frames[0].t > self.keep_s:
            self.frames.popleft()

    def action(self, t: float, kind: str) -> None:
        if kind != "move":
            self.last_action = (t, kind)

    def mistake_frames(self, now: float, before_s: float = 1.5, max_age_s: float = 10.0) -> tuple[str | None, list[Frame]]:
        """Frames from `before_s` before the last action up to the action itself.
        Nothing if the last action is older than `max_age_s` (you'd be correcting the wrong thing)."""
        if self.last_action is None or now - self.last_action[0] > max_age_s:
            return None, []
        t_act, kind = self.last_action
        return kind, [f for f in self.frames if t_act - before_s <= f.t <= t_act]


def save_as_none(frames: list[Frame], user: str = "oops") -> int:
    if not frames:
        return 0
    session = f"{user}-none-oops-{int(time.time())}"
    append_rows([sample_row("none", user, session, f.feat) for f in frames])
    return len(frames)
