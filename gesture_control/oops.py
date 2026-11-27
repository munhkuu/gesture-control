"""Tell the running app its last action was a mistake.

    gesture-control oops

Bind it to a keyboard shortcut (gesture-control service shortcut sets Super+Z).
"""
from __future__ import annotations

import os
import signal
import sys
from pathlib import Path

from .config import ROOT

PID_FILE = ROOT / "logs" / "run.pid"


def running_pid(pid_file: Path = PID_FILE) -> int | None:
    """PID of the running app, or None. Checks the process really is gesture control,
    so a stale PID file can't make us signal some other program."""
    try:
        pid = int(pid_file.read_text().strip())
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ")
    except (OSError, ValueError):
        return None
    return pid if any(s in cmd for s in (b"gesture_control.run", b"gesture-control\x00run", b"gesture-live")) else None


def main(argv: list[str] | None = None) -> None:
    pid = running_pid()
    if pid is None:
        print("gesture control isn't running", file=sys.stderr)
        raise SystemExit(1)
    os.kill(pid, signal.SIGUSR1)
    print("sent oops to gesture control")


if __name__ == "__main__":
    main()
