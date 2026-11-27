"""Train and compare gesture classifiers, save the best one.

    gesture-control train              # real data from data/samples.csv
    gesture-control train --synthetic  # pipeline check on fake hands (saves nothing)

Accuracy is measured on recording sessions the model never trained on (and on people it never saw,
when there are 2+ people). Random frame splits would look better but lie: neighbouring frames are
near-copies of each other.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import time

import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import rules, synth
from .classifier import MODEL_PATH
from .collect import DATA
from .config import ROOT
from .landmarks import LABELS, N_FEATURES, features, model_input


class Rules:
    """Wraps the hand-written rules so they're scored exactly like the models."""
    classes_ = np.array(LABELS)

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.array([rules.classify(x[:N_FEATURES].reshape(21, 3)) for x in X])


def candidates() -> dict:
    return {
        "rules": Rules(),
        "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "mlp": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=800,
                                                             early_stopping=True, random_state=0)),
    }


def load_real():
    with DATA.open() as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"{DATA} is empty. Record samples first: gesture-control collect --user NAME")
    X = np.array([[float(r[f"f{i}"]) for i in range(N_FEATURES)] for r in rows])
    y = np.array([r["label"] for r in rows])
    return X, y, np.array([r["session"] for r in rows]), np.array([r["user"] for r in rows])


def load_synthetic():
    pts, y = synth.dataset(200)
    X = np.array([features(p) for p in pts])
    sessions = np.array([f"s{i // 40}" for i in range(len(y))])     # blocks of 40 = fake sessions
    return X, np.array(y), sessions, np.array(["synthetic"] * len(y))


def grouped_eval(model, X, y, groups, folds):
    pred = np.empty(len(y), dtype=object)
    for tr, te in GroupKFold(n_splits=folds).split(X, y, groups):
        pred[te] = model.fit(X[tr], y[tr]).predict(X[te])
    return pred.astype(str)


def speed_ms(model, X) -> float:
    one = X[:1]
    model.predict(one)
    t = time.perf_counter()
    for _ in range(200):
        model.predict(one)
    return (time.perf_counter() - t) / 200 * 1000


def label_order(y) -> list[str]:
    """Built-in gestures first, then custom ones alphabetically."""
    present = set(y)
    return [l for l in LABELS if l in present] + sorted(present - set(LABELS))


def report_md(title, results, best, y, cm_pred, users, n_sessions) -> str:
    labels = label_order(y)
    lines = [f"# {title}", "", f"Made {dt.datetime.now().astimezone():%Y-%m-%d %H:%M %Z}. "
             f"{len(y)} samples, {n_sessions} recording sessions, "
             f"{len(set(users))} {'person' if len(set(users)) == 1 else 'people'}.", "",
             "Accuracy is on sessions each model never trained on.", "",
             "| Model | Accuracy (unseen sessions) | Accuracy (unseen people) | Time per prediction |",
             "|---|---|---|---|"]
    for name, r in results.items():
        person = f"{r['person']:.1%}" if r.get("person") is not None else "needs 2+ people"
        lines.append(f"| {name}{' (best)' if name == best else ''} | {r['session']:.1%} | {person} | {r['ms']:.2f} ms |")
    cm = confusion_matrix(y, cm_pred, labels=labels)
    lines += ["", f"## Confusion matrix: {best}", "", "Rows are the real gesture, columns what the model said.", "",
              "| real \\ said | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
    for lab, row in zip(labels, cm):
        lines.append(f"| {lab} | " + " | ".join(str(v) for v in row) + " |")
    lines += ["", "## Per gesture", "", "| Gesture | Samples | Correct |", "|---|---|---|"]
    for lab, row in zip(labels, cm):
        lines.append(f"| {lab} | {row.sum()} | {row[labels.index(lab)] / max(row.sum(), 1):.1%} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true", help="use fake hands to check the pipeline; saves no model")
    ap.add_argument("--allow-missing", action="store_true", help="save the model even if a gesture has no samples")
    args = ap.parse_args(argv)

    X, y, sessions, users = load_synthetic() if args.synthetic else load_real()
    X = np.array([model_input(x) for x in X])
    n_sessions = len(set(sessions))
    missing = [l for l in LABELS if l not in set(y)]
    if missing:
        print("warning: no samples yet for", ", ".join(missing))
    custom = [l for l in label_order(y) if l not in LABELS]
    if custom:
        print("custom gestures:", ", ".join(f"{c} ({int(np.sum(y == c))} samples)" for c in custom))
    if n_sessions < 3:
        raise SystemExit(f"only {n_sessions} recording sessions; record at least 3 (one per gesture is 5)")
    folds = min(5, n_sessions)

    results, preds = {}, {}
    for name, model in candidates().items():
        p = grouped_eval(model, X, y, sessions, folds)
        r = {"session": float(np.mean(p == y))}
        if len(set(users)) >= 2:
            r["person"] = float(np.mean(grouped_eval(model, X, y, users, min(len(set(users)), 5)) == y))
        model.fit(X, y)
        r["ms"] = speed_ms(model, X)
        results[name], preds[name] = r, p
        extra = f", unseen people {r['person']:.1%}" if "person" in r else ""
        print(f"{name:6s} unseen sessions {r['session']:.1%}{extra}, {r['ms']:.2f} ms/prediction")

    trained = {k: v for k, v in results.items() if k != "rules"}
    key = "person" if all("person" in v for v in trained.values()) else "session"
    best = max(trained, key=lambda k: trained[k][key])
    title = "Gesture model report (SYNTHETIC check, not real accuracy)" if args.synthetic else "Gesture model report"
    out = ROOT / "reports" / ("train_report_synthetic.md" if args.synthetic else "train_report.md")
    out.parent.mkdir(exist_ok=True)
    out.write_text(report_md(title, results, best, y, preds[best], users, n_sessions))
    print("report:", out)

    if args.synthetic:
        print("synthetic run: no model saved")
        return
    if missing and not args.allow_missing:
        print(f"not saving: no samples for {', '.join(missing)}. A model that has never seen 'none' turns every "
              "relaxed hand into a gesture. Record them, or pass --allow-missing.")
        return
    # Compare on built-in gestures only: the rules can't know custom ones, so counting those
    # would make any model "win". Custom gestures need a model, so with customs we keep the
    # model as long as it's within 2 points of the rules on the built-ins.
    builtin = np.isin(y, LABELS)
    model_acc = float(np.mean(preds[best][builtin] == y[builtin]))
    rules_acc = float(np.mean(preds["rules"][builtin] == y[builtin]))
    margin = 0.02 if custom else 0.0
    if model_acc + margin <= rules_acc:
        if MODEL_PATH.exists():
            MODEL_PATH.unlink()      # an older, worse-than-rules model must not stay live
        from .export_cpp import GCM
        GCM.unlink(missing_ok=True)  # ...in the C++ program either
        msg = (f"not saving: {best} ({model_acc:.1%} on built-in gestures) doesn't beat the rules ({rules_acc:.1%}). "
               "The app uses the rules. Record more varied samples.")
        if custom:
            msg += f" Custom gestures ({', '.join(custom)}) need a model, so they won't work until it does."
        print(msg)
        return
    import joblib
    final = candidates()[best].fit(X, y)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": final, "name": best, "trained": dt.datetime.now().astimezone().isoformat(),
                 "samples": len(y), "accuracy": results[best]}, MODEL_PATH)
    print(f"saved {best} to {MODEL_PATH}")
    from .export_cpp import export
    print(f"exported for the C++ program: {export()}")


if __name__ == "__main__":
    main()
