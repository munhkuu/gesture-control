"""Webcam + MediaPipe hand tracking."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

import cv2
import numpy as np

from .config import ROOT
from .landmarks import as_array

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

MODEL = ROOT / "models" / "hand_landmarker.task"


@dataclass
class Hand:
    pts: np.ndarray        # (21, 3) image coordinates, frame already mirrored
    handedness: str        # "Left" or "Right"


class Camera:
    def __init__(self, index: int = 0, width: int = 640, height: int = 480):
        self.cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        # No CAP_PROP_BUFFERSIZE=1: on this webcam it drops 30 -> 21 fps. Processing (~30 ms) is
        # faster than a frame (33 ms), so frames don't queue up anyway.
        if not self.cap.isOpened():
            raise RuntimeError(f"can't open camera {index}. Is another app using it?")

    def read(self) -> tuple[np.ndarray, float]:
        ok, frame = self.cap.read()
        t = time.perf_counter()
        if not ok:
            raise RuntimeError("camera stopped sending frames")
        return cv2.flip(frame, 1), t      # mirror, so moving right moves right

    def close(self) -> None:
        self.cap.release()


class Tracker:
    def __init__(self, model_path=MODEL):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"hand model missing: {model_path}\nRun: gesture-control download-models")
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self._mp = mp
        opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO, num_hands=1,
            min_hand_detection_confidence=0.6, min_hand_presence_confidence=0.6, min_tracking_confidence=0.5)
        self._lm = vision.HandLandmarker.create_from_options(opts)
        self._last_ms = -1

    def process(self, frame_bgr: np.ndarray, t: float) -> Hand | None:
        ms = max(int(t * 1000), self._last_ms + 1)    # MediaPipe needs strictly increasing timestamps
        self._last_ms = ms
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        r = self._lm.detect_for_video(img, ms)
        if not r.hand_landmarks:
            return None
        side = r.handedness[0][0].category_name if r.handedness else "Right"
        return Hand(as_array(r.hand_landmarks[0]), side)

    def close(self) -> None:
        if self._lm is not None:
            self._lm.close()
            self._lm = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
