"""Run gesture control in the background, starting at login.

    gesture-control service install     # start now and at every login
    gesture-control service install --cpp   # same, with the faster C++ live program
    gesture-control service status
    gesture-control service logs
    gesture-control service stop        # until next login
    gesture-control service uninstall
    gesture-control service shortcut    # Super+Z = "oops, that was a mistake"

It runs as a systemd *user* service (no sudo), with no window. You get desktop notifications
when it turns on/off. A fist held 1 s still pauses it.
"""
from __future__ import annotations

import argparse
import ast
import subprocess
import sys
from pathlib import Path

from .config import ROOT

NAME = "gesture-control.service"
UNIT_PATH = Path.home() / ".config" / "systemd" / "user" / NAME
KB_SCHEMA = "org.gnome.settings-daemon.plugins.media-keys"
KB_PATH = "/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/gesture-control-oops/"
KB_ITEM = f"org.gnome.settings-daemon.plugins.media-keys.custom-keybinding:{KB_PATH}"


CPP_BIN = ROOT / "cpp" / "build" / "gesture-live"


def unit_text(python: str = sys.executable, root: Path = ROOT, profile: str = "default", cpp: bool = False) -> str:
    start = (f"{CPP_BIN} --profile {profile}" if cpp
             else f"{python} -m gesture_control.run --no-preview --profile {profile}")
    return f"""[Unit]
Description=Gesture control (webcam hand gestures)
After=graphical-session.target
PartOf=graphical-session.target

[Service]
WorkingDirectory={root}
ExecStart={start}
Restart=on-failure
RestartSec=5
# be a good neighbour: lower CPU priority than what you're actually doing
Nice=5

[Install]
WantedBy=graphical-session.target
"""


def systemctl(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["systemctl", "--user", *args], check=check, text=True)


def add_to_list(current: str, item: str) -> str:
    """GNOME stores the custom shortcut list as a GVariant string list, e.g. "['/a/', '/b/']" or "@as []"."""
    text = current.strip().removeprefix("@as").strip()
    items = list(ast.literal_eval(text)) if text else []
    if item not in items:
        items.append(item)
    return "[" + ", ".join(f"'{i}'" for i in items) + "]"


def set_shortcut(binding: str = "<Super>z") -> None:
    gs = lambda *a: subprocess.run(["gsettings", *a], check=True, text=True, capture_output=True).stdout
    current = gs("get", KB_SCHEMA, "custom-keybindings")
    gs("set", KB_SCHEMA, "custom-keybindings", add_to_list(current, KB_PATH))
    gs("set", KB_ITEM, "name", "Gesture control: oops")
    gs("set", KB_ITEM, "command", f"env -C {ROOT} {sys.executable} -m gesture_control.oops")
    gs("set", KB_ITEM, "binding", binding)
    print(f"{binding.replace('<Super>', 'Super+')} now tells gesture control its last action was a mistake.")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["install", "uninstall", "start", "stop", "status", "logs", "shortcut"])
    ap.add_argument("--profile", default="default")
    ap.add_argument("--cpp", action="store_true", help="run the C++ live program (cpp/build/gesture-live) instead")
    args = ap.parse_args(argv)

    if args.cmd == "install":
        UNIT_PATH.parent.mkdir(parents=True, exist_ok=True)
        if args.cpp and not CPP_BIN.exists():
            raise SystemExit(f"{CPP_BIN} isn't built yet: cd cpp && make")
        UNIT_PATH.write_text(unit_text(profile=args.profile, cpp=args.cpp))
        systemctl("daemon-reload")
        systemctl("enable", "--now", NAME)
        print(f"installed and started ({UNIT_PATH}). It starts at every login. Stop: gesture-control service stop")
    elif args.cmd == "uninstall":
        systemctl("disable", "--now", NAME, check=False)
        UNIT_PATH.unlink(missing_ok=True)
        systemctl("daemon-reload")
        print("removed")
    elif args.cmd in ("start", "stop"):
        systemctl(args.cmd, NAME)
    elif args.cmd == "status":
        systemctl("status", "--no-pager", "-n", "5", NAME, check=False)
    elif args.cmd == "logs":
        subprocess.run(["journalctl", "--user", "-u", NAME, "-n", "40", "--no-pager"])
    elif args.cmd == "shortcut":
        set_shortcut()


if __name__ == "__main__":
    main()
