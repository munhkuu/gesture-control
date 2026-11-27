"""Oops corrections and background-service helpers."""
import os

import numpy as np

from gesture_control import corrections, oops, service


def test_mistake_frames_are_the_ones_just_before_the_action():
    r = corrections.Recent()
    for i in range(60):                      # 2 s at 30 fps
        r.add(i / 30, np.zeros(63), "pinch")
    r.action(1.0, "click")
    r.action(1.5, "move")                    # moves are not "actions" you'd correct
    kind, frames = r.mistake_frames(now=2.0)
    assert kind == "click"
    assert frames and all(0.0 - 1e-9 <= f.t <= 1.0 for f in frames)


def test_old_actions_are_not_corrected():
    r = corrections.Recent()
    r.add(0.0, np.zeros(63), "pinch")
    r.action(0.0, "click")
    assert r.mistake_frames(now=30.0) == (None, [])


def test_recent_forgets_old_frames():
    r = corrections.Recent(keep_s=1.0)
    for i in range(90):
        r.add(i / 30, np.zeros(63), "none")
    assert r.frames[0].t >= 2.9 - 1.0


def test_save_as_none_writes_none_rows(tmp_path, monkeypatch):
    path = tmp_path / "s.csv"
    monkeypatch.setattr(corrections, "append_rows", lambda rows: path.write_text(repr(rows)))
    r = corrections.Recent()
    r.add(0.0, np.ones(63), "pinch")
    n = corrections.save_as_none(list(r.frames))
    assert n == 1 and "'none'" in path.read_text()


def test_stale_pid_file_does_not_signal_other_programs(tmp_path):
    p = tmp_path / "run.pid"
    p.write_text(str(os.getpid()))           # pytest, not gesture_control.run
    assert oops.running_pid(p) is None
    p.write_text("not a number")
    assert oops.running_pid(p) is None


def test_unit_runs_headless_and_restarts():
    text = service.unit_text(python="/x/python", profile="slides")
    assert "ExecStart=/x/python -m gesture_control.run --no-preview --profile slides" in text
    assert "Restart=on-failure" in text and "WantedBy=graphical-session.target" in text


def test_shortcut_list_keeps_existing_shortcuts():
    assert service.add_to_list("@as []", "/g/") == "['/g/']"
    assert service.add_to_list("['/a/']", "/g/") == "['/a/', '/g/']"
    assert service.add_to_list("['/a/', '/g/']", "/g/") == "['/a/', '/g/']"


def test_cpp_unit_runs_the_cpp_program():
    text = service.unit_text(profile="music", cpp=True)
    assert f"ExecStart={service.CPP_BIN} --profile music" in text
