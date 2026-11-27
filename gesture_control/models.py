"""Download the hand-tracking models: `gesture-control download-models`.

Every URL is pinned to one version and every file is checked against its SHA-256, so a changed or
broken download is rejected instead of silently used.

- hand_landmarker.task (MediaPipe, Apache-2.0): used by the Python live program and `collect`.
- palm detection + hand landmark ONNX models (opencv_zoo conversions of MediaPipe's models,
  Apache-2.0): used by the C++ live program in cpp/.
"""
from __future__ import annotations

import hashlib
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .config import ROOT


@dataclass(frozen=True)
class Model:
    path: Path
    url: str
    sha256: str
    size_mb: float
    used_by: str


_HF = "https://huggingface.co/opencv"
MODELS = [
    Model(ROOT / "models" / "hand_landmarker.task",
          "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/"
          "hand_landmarker.task",
          "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1", 7.8, "Python"),
    Model(ROOT / "cpp" / "models" / "palm_detection_mediapipe_2023feb.onnx",
          f"{_HF}/palm_detection_mediapipe/resolve/233e619dcea1759bf6de707b9b904fe30881ea55/"
          "palm_detection_mediapipe_2023feb.onnx",
          "78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c", 3.9, "C++"),
    Model(ROOT / "cpp" / "models" / "handpose_estimation_mediapipe_2023feb.onnx",
          f"{_HF}/handpose_estimation_mediapipe/resolve/4b2a0b446e5cf2f11fb6b2c7251091c035d2c1f7/"
          "handpose_estimation_mediapipe_2023feb.onnx",
          "db0898ae717b76b075d9bf563af315b29562e11f8df5027a1ef07b02bef6d81c", 4.1, "C++"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_ok(m: Model) -> bool:
    return m.path.exists() and sha256(m.path) == m.sha256


def download(m: Model, force: bool = False) -> str:
    """Returns "ok" (already there) or "downloaded"; raises on a bad checksum or network error."""
    if not force and is_ok(m):
        return "ok"
    m.path.parent.mkdir(parents=True, exist_ok=True)
    tmp = m.path.with_name(m.path.name + ".part")
    req = urllib.request.Request(m.url, headers={"User-Agent": "gesture-control"})
    with urllib.request.urlopen(req, timeout=60) as r, tmp.open("wb") as f:
        shutil.copyfileobj(r, f)
    got = sha256(tmp)
    if got != m.sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"checksum mismatch for {m.path.name}: expected {m.sha256}, got {got}")
    tmp.replace(m.path)
    return "downloaded"


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="gesture-control download-models", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="download again even if the file is already there")
    ap.add_argument("--python-only", action="store_true", help="skip the C++ program's ONNX models")
    args = ap.parse_args(argv)
    failed = 0
    for m in MODELS:
        if args.python_only and m.used_by != "Python":
            continue
        print(f"{m.path.relative_to(ROOT)} ({m.size_mb} MB, {m.used_by}) ... ", end="", flush=True)
        try:
            print(download(m, force=args.force))
        except Exception as err:     # keep going so one bad mirror doesn't block the rest
            failed += 1
            print(f"FAILED: {err}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
