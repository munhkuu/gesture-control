import numpy as np

from gesture_control import synth
from gesture_control.classifier import Classifier


class FakeModel:
    """Always says `label` with probability `p`."""
    def __init__(self, label, p):
        self.classes_ = np.array(["fist", "none", "open_palm", "pinch", "two_finger"])
        self.label, self.p = label, p

    def predict_proba(self, X):
        out = np.full((len(X), 5), (1 - self.p) / 4)
        out[:, list(self.classes_).index(self.label)] = self.p
        return out


def clf_with(label, p, **kw):
    c = Classifier(force_rules=True, **kw)
    c.model, c.kind = FakeModel(label, p), "fake"
    return c


def test_agreeing_model_passes_through():
    c = clf_with("open_palm", 1.0, min_confidence=1.0)
    assert c.predict(synth.hand("open_palm"))[0] == "open_palm"


def test_model_disagreeing_with_rules_becomes_none():
    c = clf_with("two_finger", 1.0, min_confidence=1.0)
    assert c.predict(synth.hand("open_palm"))[0] == "none"


def test_disagreement_allowed_when_switched_off():
    c = clf_with("two_finger", 1.0, min_confidence=1.0, require_rules_agree=False)
    assert c.predict(synth.hand("open_palm"))[0] == "two_finger"


def test_low_confidence_becomes_none():
    c = clf_with("open_palm", 0.7, min_confidence=0.8)
    assert c.predict(synth.hand("open_palm"))[0] == "none"
