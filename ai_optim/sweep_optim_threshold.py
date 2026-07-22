"""
Scan P(win) gate thresholds on held-out data matching ``train_model_chanpy``.

Reads an optim_sim-style CSV + ``*_bundle.pkl``, rebuilds X/y with ``build_feature_matrix``,
replays ``train_test_split(..., random_state=42, stratify=y)`` like training, then on **test
set only** computes RF ``predict_proba`` and prints a table:

  t, pass_rate, n_pass, mean_label_if_pass, recall_label1, lift_vs_base

Use to pick a probability gate for research; live engines are not shipped in this repo.

Example:
  ./.venv/bin/python -m ai_optim.sweep_optim_threshold \\
      --data ai_optim/out/dataset_optim_aligned.csv \\
      --bundle ai_optim/out/models/rf_optim_aligned_bundle.pkl \\
      --t-min 0.45 --t-max 0.65 --t-step 0.02
"""

from __future__ import annotations

import argparse
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from ai_optim.train_model_chanpy import build_feature_matrix  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Sweep P(win) threshold on test split (same RF as bundle).")
    p.add_argument("--data", type=str, default="ai_optim/out/dataset_optim_aligned.csv")
    p.add_argument("--bundle", type=str, required=True, help="Path to *_bundle.pkl from train_model_chanpy")
    p.add_argument("--test-size", type=float, default=0.2, help="Must match training if you trained with default")
    p.add_argument("--random-state", type=int, default=42, help="Must match train_model_chanpy default")
    p.add_argument("--t-min", type=float, default=0.45)
    p.add_argument("--t-max", type=float, default=0.65)
    p.add_argument("--t-step", type=float, default=0.02)
    args = p.parse_args()

    if not os.path.isfile(args.data):
        raise SystemExit(f"CSV not found: {args.data}")
    if not os.path.isfile(args.bundle):
        raise SystemExit(f"Bundle not found: {args.bundle}")

    bundle = joblib.load(args.bundle)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise SystemExit("bundle must be dict with model, scaler, feature_cols (train_model_chanpy output)")

    model = bundle["model"]
    scaler = bundle["scaler"]
    bundle_cols: list[str] = list(bundle["feature_cols"])
    drop_signal = bool(bundle.get("drop_signal", False))

    df = pd.read_csv(args.data)
    if not ("rt_pnl" in df.columns or "exit_kind" in df.columns):
        print("Warning: CSV does not look like optim_sim (no rt_pnl/exit_kind); continuing anyway.", file=sys.stderr)

    X, y, feat_cols, _, _, _ = build_feature_matrix(df, drop_signal=drop_signal)
    if feat_cols != bundle_cols:
        raise SystemExit(
            f"feature_cols mismatch vs bundle.\n  csv/build: {feat_cols}\n  bundle:    {bundle_cols}\n"
            "Regenerate dataset + retrain with same code, or use the bundle that matches this CSV."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=float(args.test_size),
        random_state=int(args.random_state),
        stratify=y,
    )
    del X_train, y_train

    X_test = X_test[bundle_cols]
    Xs = scaler.transform(X_test)
    proba = model.predict_proba(Xs)[:, 1].astype(float)
    y_test = y_test.astype(int).values
    n = len(y_test)
    base_rate = float(y_test.mean())

    print(
        f"rows_test={n}  base_label_mean={base_rate:.4f}  (fraction label=1 on test)\n"
        f"split: test_size={args.test_size} random_state={args.random_state} (align with train_model_chanpy)\n"
    )
    print(f"{'t':>6} {'pass%':>8} {'n_pass':>7} {'mean_y|pass':>12} {'recall@1':>10} {'lift':>8}")
    print("-" * 62)

    t = float(args.t_min)
    t_max = float(args.t_max)
    step = float(args.t_step)
    pos_total = max(1, int((y_test == 1).sum()))

    while t <= t_max + 1e-9:
        mask = proba > t
        k = int(mask.sum())
        pass_pct = 100.0 * k / n if n else 0.0
        if k == 0:
            mean_pass = float("nan")
            recall1 = 0.0
            lift = float("nan")
        else:
            mean_pass = float(y_test[mask].mean())
            recall1 = float((y_test[mask] == 1).sum()) / pos_total
            lift = mean_pass / base_rate if base_rate > 1e-12 else float("nan")
        print(f"{t:6.3f} {pass_pct:7.2f}% {k:7d} {mean_pass:12.4f} {recall1:10.4f} {lift:8.3f}")
        t += step

    print(
        "\nInterpretation: mean_y|pass ≈ precision of taking trades when label=1 means profitable sim; "
        "recall@1 = share of all test positives captured. Higher t → fewer passes, usually higher mean_y|pass, lower recall.\n"
        "Pick research gate t from the table above (highest lift / acceptable pass_rate)."
    )


if __name__ == "__main__":
    main()
