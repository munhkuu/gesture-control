"""Settings, loaded from config.toml. Every number here can be changed without touching code."""
from __future__ import annotations

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 (Ubuntu 22.04)
    import tomli as tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = ROOT / "config.toml"


@dataclass
class Settings:
    # stability
    hold_frames: int = 4            # same label this many frames in a row before it counts
    # pinch -> cursor / click
    tap_max_s: float = 0.5          # pinch shorter than this, without moving, is a click
    tap_close: float = 0.30         # thumb-index gap (palm sizes) that counts as closed
    tap_open: float = 0.50          # ...and as open again. The gap between the two stops flicker.
    tap_min_frames: int = 2         # closed for at least this many frames (1 frame = a tracking glitch)
    tap_open_before_s: float = 0.6  # fingers must have been clearly open this recently before closing
    move_start: float = 0.015       # pinch point must move this far (fraction of frame) to start moving the cursor
    cursor_gain: float = 2200.0     # pixels per full frame width of hand movement
    cursor_accel: float = 1.5       # extra speed for fast moves
    # two fingers -> scroll
    scroll_gain: float = 60.0       # wheel ticks per full frame height
    scroll_invert: bool = False
    # open palm -> pause/play
    palm_hold_s: float = 0.5
    palm_still: float = 0.03        # wrist may drift this much while holding
    # custom gestures
    custom_hold_s: float = 0.6      # hold a custom gesture still this long to fire it
    # background running
    idle_after_s: float = 8.0       # no hand for this long -> battery saver
    idle_every: int = 6             # in battery saver, track only every Nth frame (30 fps -> 5)
    notify: bool = True             # desktop notifications (on/off, oops saved, errors)
    # fist -> on/off
    fist_hold_s: float = 1.0
    # swipe
    swipe_dist: float = 0.18        # fraction of frame width
    swipe_window_s: float = 0.35
    swipe_cooldown_s: float = 0.6
    # classifier
    min_confidence: float = 1.0     # below this the trained model says "none" (kNN: 1.0 = all 5 neighbours agree)
    require_rules_agree: bool = True  # trained model must agree with the hand-written rules


@dataclass
class Config:
    settings: Settings = field(default_factory=Settings)
    actions: dict[str, str] = field(default_factory=lambda: {
        "swipe_right": "alt+tab", "swipe_left": "alt+shift+tab", "open_palm": "playpause"})
    profile: str = "default"


def load(path: Path | None = None, profile: str = "default") -> Config:
    path = path or DEFAULT_PATH
    cfg = Config(profile=profile)
    if not path.exists():
        return cfg
    data = tomllib.loads(path.read_text())
    known = {f.name for f in fields(Settings)}
    unknown = set(data.get("settings", {})) - known
    if unknown:
        raise ValueError(f"unknown settings in {path.name}: {sorted(unknown)}")
    for k, v in data.get("settings", {}).items():
        setattr(cfg.settings, k, type(getattr(cfg.settings, k))(v))
    profiles = data.get("profiles", {})
    if profile not in profiles and profile != "default":
        raise ValueError(f"profile '{profile}' not in {path.name}; have {sorted(profiles)}")
    cfg.actions.update(profiles.get("default", {}))
    if profile != "default":
        cfg.actions.update(profiles[profile])
    return cfg
