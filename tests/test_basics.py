import numpy as np
import pytest

from gesture_control import config, rules, synth
from gesture_control.filters import OneEuro
from gesture_control.landmarks import features


def test_features_ignore_position_and_size():
    a = features(synth.hand("open_palm", center=(0.3, 0.5), size=0.1))
    b = features(synth.hand("open_palm", center=(0.7, 0.6), size=0.15))
    assert np.allclose(a, b, atol=1e-9)


def test_left_hand_mirrors_onto_right():
    right = synth.hand("two_finger")
    left = right.copy()
    left[:, 0] = 1 - left[:, 0]
    assert np.allclose(features(right, "Right"), features(left, "Left"))


@pytest.mark.parametrize("pose,label", list(synth.POSE_LABEL.items()))
def test_rules_on_clean_poses(pose, label):
    assert rules.classify(synth.hand(pose)) == label


def test_one_euro_smooths_jitter_but_follows_moves():
    f = OneEuro(min_cutoff=1.2, beta=8.0)
    rng = np.random.default_rng(0)
    still = [f(np.array([0.5]) + rng.normal(0, 0.005, 1), i / 30)[0] for i in range(60)]
    assert np.std(still[20:]) < 0.005 / 2
    moved = [f(np.array([0.5 + 0.02 * i]), (60 + i) / 30)[0] for i in range(30)]
    assert moved[-1] > 0.5 + 0.02 * 29 - 0.05


def test_config_profiles_override_actions(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('[settings]\nhold_frames = 6\n[profiles.default]\nopen_palm = "playpause"\n'
                 '[profiles.slides]\nopen_palm = "b"\n')
    cfg = config.load(p, "slides")
    assert cfg.settings.hold_frames == 6 and cfg.actions["open_palm"] == "b"
    with pytest.raises(ValueError):
        config.load(p, "nope")


def test_config_rejects_typos(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text("[settings]\nhold_frame = 6\n")
    with pytest.raises(ValueError):
        config.load(p)


def test_repo_config_keys_are_all_valid():
    from gesture_control.actions import parse_combo
    for profile in ("default", "slides", "music"):
        for combo in config.load(profile=profile).actions.values():
            parse_combo(combo)
