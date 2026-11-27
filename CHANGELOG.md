# Changelog

## 0.1.0 (2026-11-27)

First public release.

- Webcam hand gestures for Linux: OK-sign pinch moves the cursor, a quick pinch clicks, two
  fingers scroll, swipes switch apps, an open palm pauses/plays, a held fist turns it off/on.
- Works on Wayland and X11 through a virtual mouse and keyboard (`/dev/uinput`); CPU only.
- Built-in hand-written rules work out of the box. `gesture-control collect` + `train` fit a
  kNN/MLP to your own hands, kept only if it beats the rules on recording sessions it never saw.
- Custom gestures bound to any key combo or program, "oops" corrections that retrain, action
  profiles (`default`, `slides`, `music`) in `config.toml`.
- Background running as a systemd user service, battery saver when no hand is in view.
- C++ live program (`cpp/`, ONNX Runtime): 29–30 fps, 49 MB peak memory, checked against the
  Python version with golden tests.
- `gesture-control doctor` and `gesture-control download-models` (pinned URLs, SHA-256 checked).
