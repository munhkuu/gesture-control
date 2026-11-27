"""Desktop notifications through notify-send. Silently does nothing if it isn't installed."""
from __future__ import annotations

import shutil
import subprocess

_BIN = shutil.which("notify-send")


def notify(title: str, body: str = "", enabled: bool = True) -> None:
    if not (enabled and _BIN):
        return
    try:
        subprocess.run([_BIN, "-a", "Gesture Control", "-i", "camera-web", "-t", "2500", title, body],
                       timeout=2, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        pass
