"""gesture-control: control a Linux laptop with webcam hand gestures.

    gesture-control doctor             check camera, /dev/uinput, models and session
    gesture-control download-models    fetch the hand-tracking models (pinned, checksummed)
    gesture-control run [--dry-run]    start it (--dry-run only prints what it would do)
    gesture-control collect --user NAME    record your own hand samples
    gesture-control train              train a model on your samples (only kept if it beats the rules)
    gesture-control custom add NAME --action "super+l"    your own gesture
    gesture-control service install    run in the background at every login
    gesture-control oops               "that last action was a mistake" (learns from it)
    gesture-control export-cpp         export the trained model for the C++ live program

Each command has its own --help.
"""
from __future__ import annotations

import importlib
import sys

from . import __version__

COMMANDS = {
    "doctor": "doctor", "download-models": "models", "run": "run", "collect": "collect", "train": "train",
    "custom": "custom", "service": "service", "oops": "oops", "export-cpp": "export_cpp",
}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(__doc__)
        return 0
    if argv[0] in ("-V", "--version"):
        print(f"gesture-control {__version__}")
        return 0
    name, rest = argv[0], argv[1:]
    if name not in COMMANDS:
        print(f"unknown command '{name}'. Commands: {', '.join(COMMANDS)}", file=sys.stderr)
        return 2
    module = importlib.import_module(f".{COMMANDS[name]}", __package__)
    sys.argv = [f"gesture-control {name}", *rest]       # so each --help shows the right name
    return int(module.main(rest) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
