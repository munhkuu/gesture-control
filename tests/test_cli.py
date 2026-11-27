"""The gesture-control command, model downloads and doctor (no camera or network needed)."""
import hashlib

import pytest

from gesture_control import cli, doctor, models


def test_help_and_version(capsys):
    assert cli.main([]) == 0
    assert "download-models" in capsys.readouterr().out
    assert cli.main(["--version"]) == 0
    assert "0.1.0" in capsys.readouterr().out


def test_unknown_command():
    assert cli.main(["fly"]) == 2


def test_every_command_module_has_main():
    import importlib
    for mod in cli.COMMANDS.values():
        assert callable(importlib.import_module(f"gesture_control.{mod}").main)


def test_model_urls_are_pinned():
    for m in models.MODELS:
        assert "latest" not in m.url and m.url.startswith("https://")
        assert len(m.sha256) == 64


def _fake_model(tmp_path, data: bytes, sha: str | None = None):
    src = tmp_path / "src.bin"
    src.write_bytes(data)
    return models.Model(tmp_path / "out" / "m.bin", src.as_uri(), sha or hashlib.sha256(data).hexdigest(), 0.0, "Python")


def test_download_checks_sha(tmp_path):
    m = _fake_model(tmp_path, b"hello")
    assert models.download(m) == "downloaded"
    assert models.download(m) == "ok"           # already there and correct: no second download


def test_download_rejects_bad_checksum(tmp_path):
    m = _fake_model(tmp_path, b"hello", sha="0" * 64)
    with pytest.raises(RuntimeError, match="checksum"):
        models.download(m)
    assert not m.path.exists() and not list(m.path.parent.glob("*.part"))


def test_doctor_runs_without_camera(capsys):
    code = doctor.main(["--no-camera"])
    out = capsys.readouterr().out
    assert code in (0, 1)
    assert "/dev/uinput" in out and "model" in out
