"""Turns hand landmarks into a gesture label: the trained model if there is one, else the rules."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import rules
from .config import ROOT
from .landmarks import LABELS, features, model_input

MODEL_PATH = ROOT / "models" / "gesture_clf.joblib"


class Classifier:
    def __init__(self, path: Path = MODEL_PATH, min_confidence: float = 0.6, force_rules: bool = False,
                 require_rules_agree: bool = True):
        self.min_confidence = min_confidence
        self.require_rules_agree = require_rules_agree
        self.model = None
        self.kind = "rules"
        if not force_rules and path.exists():
            import joblib
            bundle = joblib.load(path)
            self.model = bundle["model"]
            self.kind = bundle.get("name", "trained")
        # custom gestures the loaded model knows about (empty when using the rules)
        self.custom = sorted(str(c) for c in getattr(self.model, "classes_", []) if str(c) not in LABELS)

    def predict(self, pts: np.ndarray, handedness: str = "Right") -> tuple[str, float]:
        if self.model is None:
            return rules.classify(pts), 1.0
        proba = self.model.predict_proba(model_input(features(pts, handedness)).reshape(1, -1))[0]
        i = int(np.argmax(proba))
        label = str(self.model.classes_[i])
        conf = float(proba[i])
        if conf < self.min_confidence:
            return "none", conf
        if label not in LABELS:
            # Custom gesture: the rules don't know it, so there is nothing to agree with. The engine
            # still makes it hold still before it fires.
            return label, conf
        # Act only when the model and the rules agree. On the 2026-11-20 data this cut a relaxed
        # hand triggering an action from 58% to 0.2% of frames, while still catching 88% of gestures.
        if self.require_rules_agree and label != "none" and rules.classify(pts) != label:
            return "none", conf
        return label, conf
