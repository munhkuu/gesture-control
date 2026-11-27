"""Make your own gestures.

    gesture-control custom add thumbs_up --action "run: gnome-screenshot -i"
    gesture-control custom add rock --action "super+l"
    gesture-control custom list
    gesture-control custom remove thumbs_up

`add` opens the camera: press r three times and hold your gesture while it records (about 10 s
each, moving and turning your hand). Then it retrains and writes the action into config.toml.
In use, hold the gesture still for 0.6 s and the action fires once.

An action is a key combo ("ctrl+alt+t", "super+l", "volumeup") or "run: <program and arguments>".
Commands run without a shell, so pipes, ; and $VARS aren't interpreted.
"""
from __future__ import annotations

import argparse
import csv
import re
import shutil
from collections import Counter
from pathlib import Path

from . import collect, config, train
from .actions import parse_combo, parse_command
from .landmarks import LABELS, check_custom_name


def check_action(action: str) -> str:
    if parse_command(action) is None:
        parse_combo(action)          # raises ValueError with the bad key name
    return action


def set_action(name: str, action: str, profile: str = "default", path: Path = config.DEFAULT_PATH) -> None:
    """Write `name = "action"` into [profiles.<profile>] of config.toml, replacing an old line."""
    if '"' in action or "\\" in action:
        raise ValueError('actions can\'t contain " or \\ characters')
    lines = path.read_text().splitlines()
    header = f"[profiles.{profile}]"
    entry = f'{name} = "{action}"'
    try:
        start = next(i for i, l in enumerate(lines) if l.strip().startswith(header))
    except StopIteration:
        lines += ["", header, entry]
    else:
        end = next((i for i in range(start + 1, len(lines)) if lines[i].lstrip().startswith("[")), len(lines))
        key = re.compile(rf"^\s*{re.escape(name)}\s*=")
        for i in range(start + 1, end):
            if key.match(lines[i]):
                lines[i] = entry
                break
        else:
            insert = end
            while insert > start + 1 and not lines[insert - 1].strip():
                insert -= 1            # keep the blank line before the next section
            lines.insert(insert, entry)
    old = path.read_text()
    path.write_text("\n".join(lines) + "\n")
    try:
        config.load(path, profile)    # fail loudly, and undo, if the file is no longer valid
    except Exception:
        path.write_text(old)
        raise


def custom_counts() -> Counter:
    return Counter({k: v for k, v in collect.counts().items() if k not in LABELS})


def remove_samples(name: str, path: Path = collect.DATA) -> int:
    backup = path.with_name(path.stem + "-before-remove-" + name + ".csv")
    shutil.copy(path, backup)
    with path.open() as f:
        rows = list(csv.DictReader(f))
    keep = [r for r in rows if r["label"] != name]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=collect.HEADER)
        w.writeheader()
        w.writerows(keep)
    print(f"backup of the old data: {backup}")
    return len(rows) - len(keep)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add", help="record a new gesture and give it an action")
    a.add_argument("name")
    a.add_argument("--action", required=True, help='key combo or "run: program args"')
    a.add_argument("--user", default="me")
    a.add_argument("--rounds", type=int, default=3)
    a.add_argument("--profile", default="default")
    sub.add_parser("list", help="show custom gestures and their actions")
    r = sub.add_parser("remove", help="delete a custom gesture's samples and retrain")
    r.add_argument("name")
    args = ap.parse_args(argv)

    if args.cmd == "list":
        cfg = config.load()
        counts = custom_counts()
        if not counts:
            print("no custom gestures yet. Add one: gesture-control custom add NAME --action ...")
        for name, n in sorted(counts.items()):
            print(f"  {name:16s} {n:5d} samples   -> {cfg.actions.get(name, '(no action set)')}")
        return

    name = check_custom_name(args.name)
    if args.cmd == "add":
        check_action(args.action)
        print(f"Recording '{name}': press r, hold the gesture and move it around. {args.rounds} rounds, q to stop early.")
        total = collect.record(args.user, gesture=name, rounds=args.rounds)
        if total[name] < 100:
            raise SystemExit(f"only {total[name]} samples of '{name}'; record more before it can be trained")
        set_action(name, args.action, args.profile)
        print(f"'{name}' -> {args.action}  (written to config.toml [profiles.{args.profile}])")
        train.main([])
    elif args.cmd == "remove":
        n = remove_samples(name)
        print(f"removed {n} samples of '{name}'. Its line in config.toml stays until you delete it.")
        train.main([])


if __name__ == "__main__":
    main()
