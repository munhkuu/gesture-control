"""Sends events to the desktop through a virtual mouse + keyboard (uinput).

uinput works on Wayland, where xdotool can't. It needs write access to /dev/uinput
(see README: one udev rule). Without it, use --dry-run to only print what would happen.
"""
from __future__ import annotations

import shlex
import subprocess
import time

from .engine import Event

KEY_ALIASES = {
    "ctrl": "KEY_LEFTCTRL", "alt": "KEY_LEFTALT", "shift": "KEY_LEFTSHIFT", "super": "KEY_LEFTMETA",
    "esc": "KEY_ESC", "enter": "KEY_ENTER", "playpause": "KEY_PLAYPAUSE", "nextsong": "KEY_NEXTSONG",
    "previoussong": "KEY_PREVIOUSSONG",
}


def parse_command(action: str) -> list[str] | None:
    """'run: gnome-terminal --tab' -> ['gnome-terminal', '--tab']; None if it's a key combo.
    Runs without a shell, so nothing in the text is interpreted as shell syntax."""
    if not action.strip().lower().startswith("run:"):
        return None
    args = shlex.split(action.strip()[4:])
    if not args:
        raise ValueError(f"'{action}': nothing to run after 'run:'")
    return args


def run_command(args: list[str]) -> None:
    subprocess.Popen(args, start_new_session=True, stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def parse_combo(combo: str) -> list[str]:
    """'alt+shift+tab' -> ['KEY_LEFTALT', 'KEY_LEFTSHIFT', 'KEY_TAB']"""
    from evdev import ecodes
    names = []
    for part in combo.lower().split("+"):
        part = part.strip()
        name = KEY_ALIASES.get(part, "KEY_" + part.upper())
        if name not in ecodes.ecodes:
            raise ValueError(f"unknown key '{part}' in '{combo}'")
        names.append(name)
    return names


class DryRun:
    """Prints instead of acting. Used for testing and when /dev/uinput isn't writable."""
    def __init__(self, actions: dict[str, str], quiet_moves: bool = True):
        self.commands = {k: c for k, v in actions.items() if (c := parse_command(v))}
        self.actions = {k: parse_combo(v) for k, v in actions.items() if k not in self.commands}
        self.quiet_moves = quiet_moves

    def send(self, e: Event) -> None:
        if e.kind == "move" and self.quiet_moves:
            return
        what = {"move": f"move {e.dx:+.0f},{e.dy:+.0f}", "scroll": f"scroll {e.ticks:+d}",
                "toggle": f"gesture control {'ON' if e.enabled else 'OFF'}"}.get(e.kind)
        if what is None and e.kind in self.commands:
            what = f"{e.kind} -> run {shlex.join(self.commands[e.kind])}"
        if what is None:
            what = e.kind if e.kind == "click" else f"{e.kind} -> {'+'.join(self.actions.get(e.kind, ['(nothing)']))}"
        print(f"[dry-run] {what}", flush=True)

    def close(self) -> None:
        pass


class Uinput:
    def __init__(self, actions: dict[str, str]):
        from evdev import UInput
        from evdev import ecodes as ec
        self.ec = ec
        self.commands = {k: c for k, v in actions.items() if (c := parse_command(v))}
        self.actions = {k: [ec.ecodes[n] for n in parse_combo(v)] for k, v in actions.items() if k not in self.commands}
        keys = {ec.BTN_LEFT, ec.BTN_RIGHT} | {k for combo in self.actions.values() for k in combo}
        caps = {ec.EV_KEY: sorted(keys), ec.EV_REL: [ec.REL_X, ec.REL_Y, ec.REL_WHEEL]}
        try:
            self.ui = UInput(caps, name="gesture-control")
        except PermissionError as err:
            raise PermissionError("no write access to /dev/uinput. Run the udev setup in the README, "
                                  "or start with --dry-run") from err
        self._frac = [0.0, 0.0]
        time.sleep(0.2)     # give the desktop a moment to pick up the new device

    def send(self, e: Event) -> None:
        ec, ui = self.ec, self.ui
        if e.kind == "move":
            fx, fy = self._frac[0] + e.dx, self._frac[1] + e.dy
            ix, iy = int(fx), int(fy)
            self._frac = [fx - ix, fy - iy]
            if ix:
                ui.write(ec.EV_REL, ec.REL_X, ix)
            if iy:
                ui.write(ec.EV_REL, ec.REL_Y, iy)
        elif e.kind == "click":
            ui.write(ec.EV_KEY, ec.BTN_LEFT, 1); ui.syn()
            ui.write(ec.EV_KEY, ec.BTN_LEFT, 0)
        elif e.kind == "scroll":
            ui.write(ec.EV_REL, ec.REL_WHEEL, e.ticks)
        elif e.kind in self.commands:
            run_command(self.commands[e.kind])
            return
        elif e.kind in self.actions:
            combo = self.actions[e.kind]
            for k in combo:
                ui.write(ec.EV_KEY, k, 1)
            ui.syn()
            for k in reversed(combo):
                ui.write(ec.EV_KEY, k, 0)
        else:
            return
        ui.syn()

    def close(self) -> None:
        self.ui.close()
