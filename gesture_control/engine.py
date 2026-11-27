"""The gesture state machine: per-frame labels and landmarks in, actions out.

Pure logic with no camera or OS calls, so every rule here is unit-tested with fake hands.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from . import rules
from .config import Settings
from .filters import OneEuro
from .landmarks import INDEX, LABELS, WRIST, pinch_distance, pinch_point


@dataclass
class Event:
    kind: str                       # move | click | scroll | swipe_left | swipe_right | open_palm | toggle
    dx: float = 0.0
    dy: float = 0.0
    ticks: int = 0
    enabled: bool = True
    t: float = 0.0                  # frame time the event came from (for latency)


@dataclass
class _Run:
    label: str | None = None
    start: float = 0.0              # time of the first frame of this label
    last: float = 0.0               # time of the latest frame of this label
    n: int = 0


@dataclass
class Engine:
    s: Settings = field(default_factory=Settings)

    def __post_init__(self):
        self.enabled = True
        self.stable: str | None = None
        self._run = _Run()
        self._stable_since = 0.0
        self._cursor = OneEuro(min_cutoff=1.2, beta=8.0)
        self._scroll_f = OneEuro(min_cutoff=1.5, beta=4.0)
        self._wrist_hist: deque[tuple[float, float, float]] = deque()
        self._last_swipe = -1e9
        self.last_pinch = ""            # why the last pinch did or didn't click, for the preview window
        self._tap_t0 = None
        self._tap_last_open = -1e9
        self._tap_origin = None
        self._tap_frames = 0
        self._tap_move = 0.0
        self._reset_gesture_state()

    # ------------------------------------------------------------------ helpers
    def _reset_gesture_state(self) -> None:
        self._pinch_t0 = None
        self._pinch_origin = None
        self._pinch_last = None
        self._pinch_moved = False
        self._pinch_max_move = 0.0
        self._pinch_last_t = 0.0
        self._scroll_last = None
        self._scroll_acc = 0.0
        self._palm_t0 = None
        self._palm_origin = None
        self._palm_fired = False
        self._fist_fired = False
        self._cursor.reset()
        self._scroll_f.reset()

    def _end_stable(self, old: str | None, t: float, hand_lost: bool) -> list[Event]:
        self._reset_gesture_state()
        return []

    def _tap(self, t: float, pts: np.ndarray) -> list[Event]:
        """Click = thumb and index close then open again quickly, palm still.

        Runs on raw geometry every frame, NOT on the classifier's stable label: waiting for 4
        agreeing frames missed most quick pinches (4 clicks in 11 min, 2026-11-21), because
        the frames while fingers close and open are in-between shapes."""
        d = pinch_distance(pts)
        palm = pinch_point(pts)
        if self._tap_t0 is None:
            if d > self.s.tap_open:
                self._tap_last_open = t
                return []
            ext = rules.extended(pts)
            ok_sign = rules.index_open(pts) and ext["middle"] + ext["ring"] + ext["pinky"] >= 2
            # Must come from a clearly open hand: a relaxed hand rests half-closed and would
            # otherwise drift in and out of "closed" (5.8% of relaxed frames are closed).
            fresh = t - self._tap_last_open <= self.s.tap_open_before_s
            if d < self.s.tap_close and ok_sign and fresh:
                self._tap_t0, self._tap_origin, self._tap_frames, self._tap_move = t, palm, 1, 0.0
            return []
        self._tap_move = max(self._tap_move, float(np.linalg.norm(palm - self._tap_origin)))
        if d <= self.s.tap_open:                   # still closed (between the two thresholds counts as closed)
            self._tap_frames += 1
            return []
        held = t - self._tap_t0
        if self._tap_frames < self.s.tap_min_frames:
            why = f"no click: only {self._tap_frames} frame closed (a flicker)"
        elif self._tap_move > self.s.move_start:
            why = "no click: hand moved (that was a cursor move)"
        elif held > self.s.tap_max_s:
            why = f"no click: held {held:.2f}s, max {self.s.tap_max_s:.2f}s"
        else:
            why = "CLICK"
        self.last_pinch = f"last pinch {held:.2f}s, moved {self._tap_move:.3f} -> {why}"
        self._tap_t0 = None
        return [Event("click", t=t)] if why == "CLICK" else []

    # ------------------------------------------------------------------ main
    def update(self, t: float, label: str | None, pts: np.ndarray | None) -> list[Event]:
        """label/pts are None when no hand is in view."""
        if label is None:
            events = self._end_stable(self.stable, t, hand_lost=True) if self.stable else []
            if self._tap_t0 is not None:
                self.last_pinch = "no click: hand left the camera"
            self._tap_t0 = None
            self.stable = None
            self._run = _Run()
            self._wrist_hist.clear()
            return events if self.enabled else []

        # track consecutive frames of the same raw label
        if label == self._run.label:
            self._run.n += 1
            self._run.last = t
        else:
            self._run = _Run(label, t, t, 1)

        events: list[Event] = []
        if self._run.n >= self.s.hold_frames and label != self.stable:
            events += self._end_stable(self.stable, t, hand_lost=False)
            self.stable = label
            self._stable_since = self._run.start
        if self.stable == "pinch" and label == "pinch":
            self._pinch_last_t = t

        # on/off switch works even when off
        if self.stable == "fist" and label == "fist":
            if not self._fist_fired and t - self._stable_since >= self.s.fist_hold_s:
                self.enabled = not self.enabled
                self._fist_fired = True
                events.append(Event("toggle", enabled=self.enabled, t=t))
        if not self.enabled:
            self._tap_t0 = None
            return [e for e in events if e.kind == "toggle"]

        events += self._tap(t, pts)
        if label == self.stable:
            if label == "pinch":
                events += self._pinch(t, pts)
            elif label == "two_finger":
                events += self._scroll(t, pts)
            elif label == "open_palm":
                events += self._hold(t, pts, "open_palm", self.s.palm_hold_s)
            elif label not in LABELS:
                events += self._hold(t, pts, label, self.s.custom_hold_s)   # custom gesture: hold still, fires once

        if self.stable in (None, "open_palm", "none") and label in ("open_palm", "none"):
            events += self._swipe(t, pts)
        else:
            self._wrist_hist.clear()
        return events

    # ------------------------------------------------------------------ gestures
    def _pinch(self, t: float, pts: np.ndarray) -> list[Event]:
        p = self._cursor(pinch_point(pts), t)
        if self._pinch_t0 is None:
            self._pinch_t0 = self._stable_since
            self._pinch_origin = p.copy()
            self._pinch_last = p.copy()
            return []
        self._pinch_max_move = max(self._pinch_max_move, float(np.linalg.norm(p - self._pinch_origin)))
        if not self._pinch_moved and self._pinch_max_move > self.s.move_start:
            self._pinch_moved = True
        d = p - self._pinch_last
        self._pinch_last = p.copy()
        if not self._pinch_moved:
            return []
        speed = float(np.linalg.norm(d))
        gain = self.s.cursor_gain * (1 + self.s.cursor_accel * min(speed * 30, 1.0))
        return [Event("move", dx=float(d[0] * gain), dy=float(d[1] * gain), t=t)]

    def _scroll(self, t: float, pts: np.ndarray) -> list[Event]:
        y = float(self._scroll_f(pts[INDEX[3], 1:2], t)[0])
        if self._scroll_last is None:
            self._scroll_last = y
            return []
        dy = self._scroll_last - y          # hand up = positive
        self._scroll_last = y
        if self.s.scroll_invert:
            dy = -dy
        self._scroll_acc += dy * self.s.scroll_gain
        ticks = int(self._scroll_acc)
        if ticks == 0:
            return []
        self._scroll_acc -= ticks
        return [Event("scroll", ticks=ticks, t=t)]

    def _hold(self, t: float, pts: np.ndarray, kind: str, hold_s: float) -> list[Event]:
        """Fires `kind` once when the hand holds still this long (open palm, custom gestures)."""
        w = pts[WRIST, :2]
        if self._palm_t0 is None or np.linalg.norm(w - self._palm_origin) > self.s.palm_still:
            self._palm_t0, self._palm_origin = t, w.copy()   # moving hand: restart the hold
            return []
        if not self._palm_fired and t - self._palm_t0 >= hold_s:
            self._palm_fired = True
            return [Event(kind, t=t)]
        return []

    def _swipe(self, t: float, pts: np.ndarray) -> list[Event]:
        x, y = float(pts[WRIST, 0]), float(pts[WRIST, 1])
        h = self._wrist_hist
        h.append((t, x, y))
        while h and t - h[0][0] > self.s.swipe_window_s:
            h.popleft()
        if t - self._last_swipe < self.s.swipe_cooldown_s or len(h) < 3:
            return []
        dx, dy = x - h[0][1], y - h[0][2]
        if abs(dx) >= self.s.swipe_dist and abs(dy) < 0.6 * abs(dx):
            self._last_swipe = t
            h.clear()
            self._palm_t0, self._palm_fired = None, True     # a swipe must not also pause the video
            return [Event("swipe_right" if dx > 0 else "swipe_left", t=t)]
        return []
