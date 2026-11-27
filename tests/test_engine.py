"""State-machine tests: fake 30 fps sequences of labels + landmarks, check which events come out."""
import pytest

from gesture_control import synth
from gesture_control.config import Settings
from gesture_control.engine import Engine

FPS = 30
DT = 1 / FPS


def run(engine, frames, t0=0.0):
    """frames: list of (label, pts or None). Returns all events and the end time."""
    events, t = [], t0
    for label, pts in frames:
        events += engine.update(t, label, pts)
        t += DT
    return events, t


def same(label, pose, seconds, **kw):
    p = synth.hand(pose, **kw)
    return [(label, p)] * int(round(seconds * FPS))


def kinds(events):
    return [e.kind for e in events]


def test_short_still_pinch_is_one_click():
    e = Engine()
    ev, _ = run(e, same("open_palm", "open_palm", 0.2) + same("pinch", "pinch", 0.25) + same("open_palm", "open_palm", 0.3))
    assert kinds(ev).count("click") == 1
    assert "move" not in kinds(ev)


def test_fingertips_moving_during_quick_pinch_still_clicks():
    """Closing/opening the fingers moves the tips a lot; only palm movement may cancel a click."""
    e = Engine()
    frames = []
    for i in range(8):
        p = synth.hand("pinch")
        p[[4, 8], 0] += 0.012 * i          # thumb + index tips drift 8% of the frame, palm still
        frames.append(("pinch", p))
    ev, _ = run(e, same("open_palm", "open_palm", 0.2) + frames + same("open_palm", "open_palm", 0.3))
    assert kinds(ev).count("click") == 1
    assert "CLICK" in e.last_pinch


def test_hand_resting_half_closed_does_not_click():
    """No clearly open hand before the close (a relaxed hand) -> no click."""
    e = Engine()
    ev, _ = run(e, same("pinch", "pinch", 0.2) + same("open_palm", "open_palm", 0.3))
    assert "click" not in kinds(ev)


def test_long_pinch_is_not_a_click():
    e = Engine()
    ev, _ = run(e, same("pinch", "pinch", 1.0) + same("none", "point", 0.3))
    assert "click" not in kinds(ev)


def test_one_frame_glitch_does_not_click():
    e = Engine()
    frames = same("open_palm", "open_palm", 0.3) + same("pinch", "pinch", 1 / FPS) + same("open_palm", "open_palm", 0.3)
    ev, _ = run(e, frames)
    assert "click" not in kinds(ev)
    assert "flicker" in e.last_pinch


def test_very_quick_two_frame_pinch_clicks():
    """The click detector skips the 4-frame hold, so a fast pinch isn't missed."""
    e = Engine(Settings(hold_frames=4))
    frames = same("open_palm", "open_palm", 0.3) + same("pinch", "pinch", 2 / FPS) + same("open_palm", "open_palm", 0.3)
    ev, _ = run(e, frames)
    assert kinds(ev).count("click") == 1


def test_fist_never_clicks():
    e = Engine()
    ev, _ = run(e, same("none", "point", 0.2) + same("fist", "fist", 0.2) + same("none", "point", 0.3))
    assert "click" not in kinds(ev)


def test_moving_pinch_moves_cursor_right_and_no_click():
    e = Engine()
    frames = [("pinch", synth.hand("pinch", center=(0.3 + 0.01 * i, 0.6))) for i in range(25)]
    ev, _ = run(e, frames + same("none", "point", 0.3))
    moves = [x for x in ev if x.kind == "move"]
    assert moves and sum(m.dx for m in moves) > 100
    assert abs(sum(m.dy for m in moves)) < 0.2 * sum(m.dx for m in moves)
    assert "click" not in kinds(ev)


def test_hand_lost_mid_pinch_does_not_click():
    e = Engine()
    ev, _ = run(e, same("pinch", "pinch", 0.2) + [(None, None)] * 10)
    assert "click" not in kinds(ev)


def test_two_fingers_moving_up_scrolls_up():
    e = Engine()
    frames = [("two_finger", synth.hand("two_finger", center=(0.5, 0.7 - 0.01 * i))) for i in range(30)]
    ev, _ = run(e, frames)
    ticks = sum(x.ticks for x in ev if x.kind == "scroll")
    assert ticks > 5


def test_scroll_invert_flips_direction():
    e = Engine(Settings(scroll_invert=True))
    frames = [("two_finger", synth.hand("two_finger", center=(0.5, 0.7 - 0.01 * i))) for i in range(30)]
    ev, _ = run(e, frames)
    assert sum(x.ticks for x in ev if x.kind == "scroll") < -5


def test_still_open_palm_fires_once():
    e = Engine()
    ev, _ = run(e, same("open_palm", "open_palm", 2.0))
    assert kinds(ev).count("open_palm") == 1


def test_open_palm_shorter_than_hold_does_nothing():
    e = Engine(Settings(palm_hold_s=0.5))
    ev, _ = run(e, same("open_palm", "open_palm", 0.4) + same("none", "point", 0.3))
    assert "open_palm" not in kinds(ev)


@pytest.mark.parametrize("direction,expected", [(1, "swipe_right"), (-1, "swipe_left")])
def test_fast_sideways_palm_is_one_swipe_and_no_pause(direction, expected):
    e = Engine()
    start = 0.5 - 0.2 * direction
    frames = same("open_palm", "open_palm", 0.15, center=(start, 0.6))
    frames += [("open_palm", synth.hand("open_palm", center=(start + direction * 0.04 * i, 0.6))) for i in range(10)]
    frames += same("open_palm", "open_palm", 1.0, center=(start + direction * 0.4, 0.6))
    ev, _ = run(e, frames)
    assert kinds(ev).count(expected) == 1
    assert "open_palm" not in kinds(ev)


def test_slow_drift_is_not_a_swipe():
    e = Engine()
    frames = [("open_palm", synth.hand("open_palm", center=(0.3 + 0.004 * i, 0.6))) for i in range(90)]
    ev, _ = run(e, frames)
    assert not any(k.startswith("swipe") for k in kinds(ev))


def test_fist_toggles_off_then_on_and_blocks_actions_while_off():
    e = Engine()
    ev, t = run(e, same("fist", "fist", 1.3))
    assert [x.enabled for x in ev if x.kind == "toggle"] == [False]
    ev, t = run(e, same("open_palm", "open_palm", 1.5) + same("pinch", "pinch", 0.2) + same("none", "point", 0.3), t)
    assert ev == []
    ev, _ = run(e, same("fist", "fist", 1.3), t)
    assert [x.enabled for x in ev if x.kind == "toggle"] == [True]


def test_short_fist_does_not_toggle():
    e = Engine()
    ev, _ = run(e, same("fist", "fist", 0.6) + same("none", "point", 0.3))
    assert "toggle" not in kinds(ev)
