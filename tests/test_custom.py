"""Custom gestures: naming, actions, config editing, engine firing, classifier pass-through."""
import numpy as np
import pytest

from gesture_control import config, synth
from gesture_control.actions import DryRun, parse_command
from gesture_control.classifier import Classifier
from gesture_control.custom import check_action, set_action
from gesture_control.engine import Engine, Event
from gesture_control.landmarks import check_custom_name

FPS = 30


@pytest.mark.parametrize("bad", ["pinch", "click", "Thumbs", "1up", "a", "thumbs-up", "x" * 30])
def test_bad_custom_names_are_refused(bad):
    with pytest.raises(ValueError):
        check_custom_name(bad)


def test_good_custom_name():
    assert check_custom_name("thumbs_up") == "thumbs_up"


def test_run_actions_split_without_a_shell():
    assert parse_command('run: notify-send "hi there"') == ["notify-send", "hi there"]
    assert parse_command("ctrl+alt+t") is None
    with pytest.raises(ValueError):
        parse_command("run:   ")


def test_check_action_rejects_unknown_keys():
    check_action("super+l")
    check_action("run: gnome-screenshot -i")
    with pytest.raises(ValueError):
        check_action("ctrl+notakey")


def test_set_action_adds_then_replaces_inside_the_right_profile(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('[settings]\nhold_frames = 4\n\n[profiles.default]\nopen_palm = "playpause"\n\n'
                 '[profiles.slides]\nopen_palm = "b"\n')
    set_action("thumbs_up", "super+l", path=p)
    set_action("thumbs_up", "run: gnome-screenshot -i", path=p)
    cfg = config.load(p)
    assert cfg.actions["thumbs_up"] == "run: gnome-screenshot -i"
    assert p.read_text().count("thumbs_up") == 1
    assert config.load(p, "slides").actions["open_palm"] == "b"


def test_set_action_refuses_quotes(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('[profiles.default]\n')
    with pytest.raises(ValueError):
        set_action("x_y", 'run: echo "hi"', path=p)


def test_held_custom_gesture_fires_once():
    e = Engine()
    p = synth.hand("point")
    events = []
    for i in range(int(1.5 * FPS)):
        events += e.update(i / FPS, "thumbs_up", p)
    assert [x.kind for x in events].count("thumbs_up") == 1


def test_moving_custom_gesture_does_not_fire():
    e = Engine()
    events = []
    for i in range(int(1.5 * FPS)):
        events += e.update(i / FPS, "thumbs_up", synth.hand("point", center=(0.3 + 0.01 * i, 0.6)))
    assert "thumbs_up" not in [x.kind for x in events]


def test_classifier_passes_custom_labels_without_rules_agreement():
    class Fake:
        classes_ = np.array(["fist", "none", "open_palm", "pinch", "thumbs_up", "two_finger"])

        def predict_proba(self, X):
            out = np.zeros((len(X), 6))
            out[:, 4] = 1.0
            return out
    c = Classifier(force_rules=True, min_confidence=1.0)
    c.model = Fake()
    assert c.predict(synth.hand("point"))[0] == "thumbs_up"


def test_dry_run_prints_commands(capsys):
    DryRun({"thumbs_up": "run: gnome-screenshot -i"}).send(Event("thumbs_up"))
    assert "run gnome-screenshot -i" in capsys.readouterr().out
