# Contributing

Thanks for helping. Small, focused pull requests are easiest to review.

## Set up

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
gesture-control download-models
```

## Before you open a pull request

```bash
ruff check .
pytest -q
make -C cpp deps all test     # if you touched cpp/ or anything the C++ port mirrors
```

- The engine, rules, classifier and settings exist twice: in Python (`gesture_control/`) and in
  C++ (`cpp/src/`). Change both, and `make -C cpp test` will tell you if they disagree.
- Engine changes need a test in `tests/test_engine.py` using the synthetic hands in `synth.py`.
- Accuracy claims need a real run: say how many people, sessions and samples. Results from one
  person's hands don't generalise, so say so.

## Privacy

Never commit `data/`, `models/`, `reports/` or `logs/`. They hold recordings of your hands and
models trained on them, and `.gitignore` keeps them out. Don't attach them to issues either.
