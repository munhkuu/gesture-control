"""Run gesture control.

    gesture-control run                    # control the laptop, with a preview window
    gesture-control run --dry-run          # only print what it would do
    gesture-control run --profile slides   # swipes = next/previous slide
    gesture-control run --no-preview       # no window, runs in the background

Press q in the preview window (or Ctrl+C) to quit. A summary of speed and events is saved in logs/.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import signal
import time

import numpy as np

from . import config
from .actions import DryRun, Uinput
from .classifier import Classifier
from .config import ROOT
from .corrections import Recent, save_as_none
from .engine import Engine
from .landmarks import features
from .notify import notify
from .oops import PID_FILE
from .tracker import Camera, Tracker

LOGS = ROOT / "logs"


class Stats:
    """Per-frame timing. 'latency' = frame captured -> action sent, inside this program
    (the camera's own exposure and USB delay, roughly 30-60 ms, come on top)."""
    def __init__(self):
        self.t0 = time.perf_counter()
        self.cpu0 = sum(os.times()[:2])
        self.frames = 0
        self.hand_frames = 0
        self.idle_skipped = 0
        self.proc_ms: list[float] = []
        self.track_ms: list[float] = []
        self.event_latency_ms: list[float] = []
        self.events: dict[str, int] = {}

    def summary(self) -> dict:
        wall = time.perf_counter() - self.t0
        p = lambda xs, q: round(float(np.percentile(xs, q)), 1) if xs else None
        return {
            "seconds": round(wall, 1), "frames": self.frames, "fps": round(self.frames / wall, 1) if wall else 0,
            "hand_in_view": round(self.hand_frames / max(self.frames, 1), 3),
            "battery_saver_share": round(self.idle_skipped / max(self.frames, 1), 3),
            "tracker_ms_p50": p(self.track_ms, 50), "processing_ms_p50": p(self.proc_ms, 50),
            "processing_ms_p95": p(self.proc_ms, 95),
            "action_latency_ms_p50": p(self.event_latency_ms, 50), "action_latency_ms_p95": p(self.event_latency_ms, 95),
            "cpu_percent_one_core": round(100 * (sum(os.times()[:2]) - self.cpu0) / wall, 1) if wall else 0,
            "events": self.events,
            "non_move_events_per_hour": round(sum(v for k, v in self.events.items() if k != "move") / wall * 3600, 1)
            if wall else 0,
        }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print actions instead of doing them")
    ap.add_argument("--profile", default="default", help="action profile from config.toml")
    ap.add_argument("--no-preview", action="store_true", help="no window (how the background service runs it)")
    ap.add_argument("--small-preview", action="store_true", help="320x240 preview window (a camera inset for screen recordings)")
    ap.add_argument("--rules", action="store_true", help="use the hand-written rules even if a trained model exists")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=0, help="stop after this long (0 = run until q / Ctrl+C)")
    args = ap.parse_args(argv)

    cfg = config.load(profile=args.profile)
    st = cfg.settings
    clf = Classifier(min_confidence=st.min_confidence, force_rules=args.rules,
                     require_rules_agree=st.require_rules_agree)
    say = lambda title, body="": notify(title, body, enabled=st.notify)
    try:
        backend = DryRun(cfg.actions) if args.dry_run else Uinput(cfg.actions)
        cam, tracker = Camera(args.camera), Tracker()
    except Exception as err:
        say("Gesture control couldn't start", str(err).splitlines()[0])
        raise
    engine = Engine(st)
    recent = Recent()
    preview = not args.no_preview
    if preview:
        import cv2

        from . import draw
        cv2.namedWindow("gesture control", cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        if args.small_preview:
            cv2.resizeWindow("gesture control", 320, 240)
    stats = Stats()
    LOGS.mkdir(exist_ok=True)
    PID_FILE.write_text(str(os.getpid()))
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    event_log = (LOGS / f"events-{stamp}.jsonl").open("w")
    stop = False
    oops_requested = False
    corrections = 0

    def on_signal(*_):
        nonlocal stop
        stop = True

    def on_oops(*_):
        nonlocal oops_requested
        oops_requested = True
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGUSR1, on_oops)

    def log(event: str, **extra) -> None:
        event_log.write(json.dumps({"time": dt.datetime.now().astimezone().isoformat(timespec="milliseconds"),
                                    "event": event, **extra}) + "\n")
        event_log.flush()

    def handle_oops(now: float) -> None:
        nonlocal corrections
        kind, frames = recent.mistake_frames(now)
        if kind is None:
            say("Oops: nothing to correct", "No action in the last 10 seconds.")
            return
        n = save_as_none(frames)
        corrections += n
        recent.last_action = None
        log("oops", corrected=kind, frames=n)
        say(f"Got it: that {kind.replace('_', ' ')} was a mistake",
            f"Saved {n} frames as 'not a gesture'. It retrains when you quit.")

    custom = f" | custom gestures: {', '.join(clf.custom)}" if clf.custom else ""
    print(f"gesture control running | model: {clf.kind} | profile: {args.profile} | "
          f"{'dry run' if args.dry_run else 'live'}{custom} | q or Ctrl+C to quit", flush=True)
    say("Gesture control is on", "Hold a fist for 1 s to pause it.")
    label, conf = None, 0.0
    last_hand_t = time.perf_counter()
    skip = 0
    try:
        while not stop and not (args.seconds and time.perf_counter() - stats.t0 > args.seconds):
            frame, t = cam.read()
            stats.frames += 1
            if oops_requested:
                oops_requested = False
                handle_oops(t)
            idle = t - last_hand_t > st.idle_after_s
            skip = (skip + 1) % st.idle_every if idle else 0
            if idle and skip:
                stats.idle_skipped += 1          # battery saver: only every Nth frame is tracked
                hand = None
            else:
                s = time.perf_counter()
                hand = tracker.process(frame, t)
                stats.track_ms.append((time.perf_counter() - s) * 1000)
                if hand is None:
                    label, conf = None, 0.0
                    events = engine.update(t, None, None)
                else:
                    last_hand_t = t
                    stats.hand_frames += 1
                    label, conf = clf.predict(hand.pts, hand.handedness)
                    recent.add(t, features(hand.pts, hand.handedness), label)
                    events = engine.update(t, label, hand.pts)
                for e in events:
                    backend.send(e)
                    recent.action(e.t, e.kind)
                    lat = (time.perf_counter() - e.t) * 1000
                    stats.events[e.kind] = stats.events.get(e.kind, 0) + 1
                    if e.kind == "toggle":
                        say("Gesture control on" if e.enabled else "Gesture control paused",
                            "" if e.enabled else "Hold a fist for 1 s to turn it back on.")
                    if e.kind != "move":
                        stats.event_latency_ms.append(lat)
                        log(e.kind, label=label, latency_ms=round(lat, 1))
                stats.proc_ms.append((time.perf_counter() - t) * 1000)
            if preview:
                if hand is not None:
                    draw.hand(frame, hand.pts)
                fps = stats.frames / max(time.perf_counter() - stats.t0, 1e-6)
                if not engine.enabled:
                    head = "OFF (hold a fist 1 s to turn on)"
                elif idle:
                    head = "battery saver: no hand seen"
                else:
                    head = f"{label or 'no hand'}  {conf:.0%}"
                ms = f"{stats.proc_ms[-1]:.0f} ms" if stats.proc_ms else "-"
                lines = [head, f"{fps:.0f} fps  |  {ms}  |  model {clf.kind}  |  x = oops  |  q quits"]
                if engine.last_pinch:
                    lines.append(engine.last_pinch)
                draw.status(frame, lines, warn=not engine.enabled)
                cv2.imshow("gesture control", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("x"):
                    handle_oops(t)
    finally:
        cam.close()
        tracker.close()
        backend.close()
        event_log.close()
        PID_FILE.unlink(missing_ok=True)
        if preview:
            cv2.destroyAllWindows()
        summary = stats.summary() | {"model": clf.kind, "profile": args.profile, "dry_run": args.dry_run,
                                     "oops_frames_saved": corrections}
        (LOGS / f"session-{stamp}.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
    if corrections:
        print(f"retraining with {corrections} corrected frames...", flush=True)
        from . import train
        train.main([])
        say("Gesture control retrained", f"Learned from {corrections} corrected frames.")


if __name__ == "__main__":
    main()
