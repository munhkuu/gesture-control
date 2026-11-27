"""Export the trained gesture model for the C++ live program, and write golden test data.

    gesture-control export-cpp                  # models/gesture_clf.joblib -> models/gesture_clf.gcm
    gesture-control export-cpp --golden         # write cpp/tests/golden/ from synthetic hands (CI)
    gesture-control export-cpp --golden --real  # ...plus your own samples vs your model (local only)

train.py calls export() itself after saving a model, so you normally never run this by hand.

.gcm format (little-endian): b"GCM1", u32 kind (1 = kNN, 2 = MLP), u32 n_classes, each class as
u32 length + utf-8 bytes, u32 n_features, f64[n_features] scaler mean, f64[n_features] scaler scale,
then for kNN: u32 k, u32 n_samples, f64[n*n_features] scaled samples, u32[n] class index;
for MLP: u32 n_layers, then per layer u32 rows, u32 cols, f64[rows*cols] weights (row-major), f64[cols] bias.
"""
from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np

from .config import ROOT, Settings
from .landmarks import N_FEATURES, model_input

JOBLIB = ROOT / "models" / "gesture_clf.joblib"
GCM = ROOT / "models" / "gesture_clf.gcm"
GOLDEN = ROOT / "cpp" / "tests" / "golden"


def _u32(f, *v):
    f.write(struct.pack(f"<{len(v)}I", *v))


def _f64(f, arr):
    a = np.ascontiguousarray(np.asarray(arr, dtype="<f8"))
    f.write(a.tobytes())


def export(joblib_path: Path = JOBLIB, out: Path = GCM) -> Path | None:
    """Write the .gcm file, or delete a stale one when there is no trained model (C++ then uses the rules)."""
    if not joblib_path.exists():
        out.unlink(missing_ok=True)
        return None
    import joblib
    model = joblib.load(joblib_path)["model"]
    scaler, clf = model.steps[0][1], model.steps[-1][1]
    classes = [str(c) for c in clf.classes_]
    name = type(clf).__name__
    kind = {"KNeighborsClassifier": 1, "MLPClassifier": 2}.get(name)
    if kind is None:
        raise ValueError(f"can't export {name} to C++")
    if kind == 1 and clf.weights != "uniform":
        raise ValueError("only uniform-weight kNN is supported")
    if kind == 2 and clf.activation != "relu":
        raise ValueError("only relu MLPs are supported")
    tmp = out.with_suffix(".tmp")
    with tmp.open("wb") as f:
        f.write(b"GCM1")
        _u32(f, kind, len(classes))
        for c in classes:
            b = c.encode()
            _u32(f, len(b))
            f.write(b)
        _u32(f, len(scaler.mean_))
        _f64(f, scaler.mean_)
        _f64(f, scaler.scale_)
        if kind == 1:
            X = clf._fit_X
            _u32(f, clf.n_neighbors, X.shape[0])
            _f64(f, X)
            _u32(f, *[int(i) for i in clf._y])
        else:
            _u32(f, len(clf.coefs_))
            for W, b in zip(clf.coefs_, clf.intercepts_):
                _u32(f, *W.shape)
                _f64(f, W)
                _f64(f, b)
    tmp.replace(out)            # never leave a half-written model for the live program to load
    return out


# ----------------------------------------------------------------------------- golden data
def _num(x) -> str:
    return repr(float(x))


def synthetic_models(out_dir: Path) -> dict[str, Path]:
    """Train a kNN and an MLP on procedurally generated hands, so the golden tests need nobody's
    recordings. Returns {kind: joblib path}; each also gets a .gcm next to it."""
    import joblib
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from . import synth
    from .landmarks import features
    pts, y = synth.dataset(120, seed=1)
    X = np.array([model_input(features(p)) for p in pts])
    models = {
        "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "mlp": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=400,
                                                             random_state=0)),
    }
    paths = {}
    for kind, m in models.items():
        m.fit(X, y)
        jl = out_dir / f"{kind}.joblib"
        joblib.dump({"model": m, "name": kind}, jl)
        export(jl, out_dir / f"{kind}.gcm")
        paths[kind] = jl
    return paths


def golden_samples(n_per_pose: int = 100, seed: int = 7) -> list[np.ndarray]:
    """Synthetic hands with more noise, rotation and some in-between poses than the training set,
    so the classifiers are sometimes unsure (that's where C++/Python differences would show)."""
    from . import synth
    rng = np.random.default_rng(seed)
    out = []
    for pose in synth.POSE_LABEL:
        for _ in range(n_per_pose):
            out.append(synth.hand(pose, rng, center=(rng.uniform(0.2, 0.8), rng.uniform(0.3, 0.8)),
                                  size=rng.uniform(0.06, 0.2), noise=rng.uniform(0.0, 0.012),
                                  rotate_deg=rng.uniform(-45, 45)))
    return out


def golden_features(out: Path, model_path: Path, samples: list[np.ndarray],
                    min_confidence: float = Settings.min_confidence) -> int:
    """Each sample: its 63 features, and what Python's measurements, rules and classifier say."""
    from . import rules
    from .classifier import Classifier
    from .landmarks import features
    clf = Classifier(model_path, min_confidence=min_confidence, require_rules_agree=Settings.require_rules_agree)
    with out.open("w") as g:
        g.write(f"# model {clf.kind} min_confidence {_num(min_confidence)}; per line: rules_label classifier_label confidence f0..f62 m0..m14\n")
        for p in samples:
            feat = features(p)
            pts = feat.reshape(21, 3)
            mi = model_input(feat)
            label, conf = clf.predict(pts, "Right")
            g.write(" ".join([rules.classify(pts), label, _num(conf)] + [_num(v) for v in feat] +
                             [_num(v) for v in mi[N_FEATURES:]]) + "\n")
    return len(samples)


def golden_real_samples() -> list[np.ndarray]:
    """Your own recordings (data/samples.csv), for a local check against your trained model.
    Never committed: it's your hand data."""
    import csv

    from .collect import DATA
    with DATA.open() as f:
        return [np.array([float(r[f"f{i}"]) for i in range(N_FEATURES)]).reshape(21, 3) for r in csv.DictReader(f)]


def golden_engine(out: Path, seeds: int = 40) -> int:
    """Random gesture scripts through the Python engine; C++ must produce the same events."""
    from . import rules, synth
    from .engine import Engine
    n_frames = 0
    poses = ["pinch", "two_finger", "open_palm", "fist", "point"]
    with out.open("w") as g:
        g.write("# S seed scroll_invert move_start | F t label p0..p62 (label - = no hand) | E kind dx dy ticks enabled\n")
        for seed in range(seeds):
            rng = np.random.default_rng(seed)
            s = Settings()
            s.scroll_invert = seed % 5 == 4
            s.move_start = 0.025
            g.write(f"S {seed} {int(s.scroll_invert)} {_num(s.move_start)}\n")
            e = Engine(s)
            t, cx, cy = 0.0, 0.5, 0.6
            for _seg in range(30):
                kind = str(rng.choice(["pose", "pose", "pose", "tap", "gap", "custom"]))
                pose = str(rng.choice(poses))
                dur = float(rng.uniform(0.05, 1.6))
                vx = float(rng.choice([0, 0, 0.002, -0.002, 0.02, -0.02, 0.05, -0.05]))
                vy = float(rng.choice([0, 0, 0.003, -0.003, 0.01, -0.01]))
                close_len = int(rng.integers(0, 6))
                for i in range(max(1, int(dur * 30))):
                    t += 1 / 30
                    if kind == "gap":
                        pts, label = None, None
                    else:
                        cx = min(max(cx + vx, 0.1), 0.9)
                        cy = min(max(cy + vy, 0.15), 0.9)
                        p = pose
                        if kind == "tap":            # open hand, quick OK-sign pinch, open again
                            p = "pinch" if 3 <= i % 12 <= 3 + close_len else "open_palm"
                        pts = synth.hand(p, rng, center=(cx, cy), size=0.12, noise=0.003)
                        label = "thumbs_up" if kind == "custom" else rules.classify(pts)
                        if rng.random() < 0.05:
                            label = "none"        # classifier hiccup
                    ev = e.update(t, label, pts)
                    n_frames += 1
                    g.write("F " + _num(t) + " " + (label or "-") +
                            ("" if pts is None else " " + " ".join(_num(v) for v in pts.reshape(-1))) + "\n")
                    for x in ev:
                        g.write(f"E {x.kind} {_num(x.dx)} {_num(x.dy)} {x.ticks} {int(x.enabled)}\n")
    return n_frames


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="gesture-control export-cpp", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--golden", action="store_true",
                    help="write the C++ golden test files (synthetic hands; what CI runs)")
    ap.add_argument("--real", action="store_true",
                    help="with --golden: also check your own samples against your trained model (local only)")
    ap.add_argument("--seeds", type=int, default=40, help="engine scripts to generate (default 40)")
    args = ap.parse_args(argv)
    if not args.golden:
        path = export()
        print(f"exported {path}" if path else "no trained model: the C++ program will use the rules")
        return
    GOLDEN.mkdir(parents=True, exist_ok=True)
    samples = golden_samples()
    for kind, jl in synthetic_models(GOLDEN).items():
        # an MLP is never 100% sure, so at the default 1.0 it would only ever say "none"
        n = golden_features(GOLDEN / f"features-{kind}.txt", jl, samples, 0.6 if kind == "mlp" else 1.0)
        print(f"golden features ({kind}, synthetic):", n, "samples")
    if args.real:
        from .classifier import MODEL_PATH
        path = export()
        if path is None:
            raise SystemExit("--real needs a trained model: gesture-control train")
        n = golden_features(GOLDEN / "features-real.txt", MODEL_PATH, golden_real_samples())
        print("golden features (your samples, your model):", n, "samples")
    print("golden engine:", golden_engine(GOLDEN / "engine.txt", seeds=args.seeds), "frames")


if __name__ == "__main__":
    main()
