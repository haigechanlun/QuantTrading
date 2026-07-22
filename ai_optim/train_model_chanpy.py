"""
Train a classifier on CSV from `ai_optim.generate_dataset`.

- **optim_sim**（如 `dataset_optim_aligned.csv`）：标签为整笔仿真 `label`（PnL>0），特征为行情因子
  + `signal` + 缠论侧 `bsp_*`，**排除** `rt_pnl` / `exit_kind` / `sim_last_bar` 等泄漏列。
- **legacy**（如 `dataset_chanpy_23.csv`）：原二三类 + 固定 horizon 标签逻辑。

用法示例:
  ./.venv/bin/python -m ai_optim.train_model_chanpy \\
      --data ai_optim/out/dataset_optim_aligned.csv \\
      --out-dir ai_optim/out/models --model-prefix rf_optim_aligned

推理与实盘使用 `ai_optim.predict_optim`（与 `optim_model_features` 对齐）。
阈值扫描：`python -m ai_optim.sweep_optim_threshold --data ... --bundle ...`。
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, List, Set, Tuple

import joblib
import numpy as np
import pandas as pd
from imblearn.combine import SMOTETomek
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from ai_optim.optim_model_features import (  # noqa: E402
    add_engineered_columns_df,
    add_optim_sim_columns,
    apply_winsor_bounds,
    sorted_bsp_type_categories,
    winsorize_bounds,
)


def _is_optim_sim_df(df: pd.DataFrame) -> bool:
    return "rt_pnl" in df.columns or "exit_kind" in df.columns


def build_feature_matrix(
    df: pd.DataFrame,
    *,
    drop_signal: bool,
) -> Tuple[pd.DataFrame, pd.Series, List[str], Dict[str, Tuple[float, float]], List[str], bool]:
    """
    Returns X, y, feature_cols, winsor_bounds, bsp_type_categories, optim_sim.
    """
    optim = _is_optim_sim_df(df)

    leak_drop: Set[str] = {
        "timestamp",
        "label",
        "entry_price",
        "future_close",
        "bsp_description",
    }
    if optim:
        leak_drop |= {
            "rt_pnl",
            "exit_kind",
            "sim_last_bar",
            "bsp_type",
            "bsp_family",
        }
    else:
        leak_drop |= {"bsp_type"}

    bsp_type_categories: List[str] = sorted_bsp_type_categories(df) if optim else []

    work = df.copy()
    if optim:
        work = add_optim_sim_columns(work, bsp_type_categories=bsp_type_categories)

    y = pd.to_numeric(work["label"], errors="coerce")
    work = work.drop(columns=[c for c in leak_drop if c in work.columns], errors="ignore")

    if drop_signal and "signal" in work.columns:
        work = work.drop(columns=["signal"])

    for col in list(work.columns):
        work[col] = pd.to_numeric(work[col], errors="coerce")

    work["label"] = y
    work = work.dropna(subset=["label"])
    work["label"] = work["label"].astype(int)

    work = add_engineered_columns_df(work)

    exclude: Set[str] = {"label", "entry_price", "future_close"}
    if drop_signal:
        exclude.add("signal")
    feature_cols = [c for c in work.columns if c not in exclude]
    X = work[feature_cols].copy()

    skip_win = {"label", "signal", "bsp_inferred", "bsp_family_code", "bsp_type_code"}
    bounds = winsorize_bounds(X, skip=skip_win)
    X = apply_winsor_bounds(X, bounds)

    X = X.replace([np.inf, -np.inf], np.nan).dropna()
    y = work.loc[X.index, "label"].astype(int)

    if len(y) < 50:
        raise SystemExit(f"Too few rows after cleaning: {len(y)}")
    if y.nunique() < 2:
        raise SystemExit("Need both classes in label; check CSV or relax dataset filters.")

    return X, y, list(X.columns), bounds, bsp_type_categories, optim


def main() -> None:
    p = argparse.ArgumentParser(description="Train RF on generate_dataset CSV (legacy or optim_sim).")
    p.add_argument(
        "--data",
        type=str,
        default="ai_optim/out/dataset_optim_aligned.csv",
        help="CSV from ai_optim.generate_dataset (legacy or --label-mode optim_sim)",
    )
    p.add_argument("--out-dir", type=str, default="ai_optim/out/models")
    p.add_argument(
        "--model-prefix",
        type=str,
        default=None,
        help="Output file prefix (default: stem of --data, e.g. dataset_optim_aligned)",
    )
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--no-smote", action="store_true", help="Disable SMOTETomek resampling on train set")
    p.add_argument(
        "--drop-signal",
        action="store_true",
        help="Exclude signal (+/-1) from features (default: keep for optim_sim)",
    )
    p.add_argument("--n-estimators", type=int, default=300)
    p.add_argument("--max-depth", type=int, default=12)
    args = p.parse_args()

    path = args.data
    if not os.path.isfile(path):
        raise SystemExit(f"Data file not found: {path}")

    df = pd.read_csv(path)
    prefix = args.model_prefix or os.path.splitext(os.path.basename(path))[0]

    drop_signal = bool(args.drop_signal)
    X, y, feature_cols, winsor_bounds, bsp_type_categories, optim = build_feature_matrix(
        df, drop_signal=drop_signal
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    if args.no_smote:
        X_tr, y_tr = X_train_s, y_train
    else:
        smote = SMOTETomek(random_state=args.random_state)
        X_tr, y_tr = smote.fit_resample(X_train_s, y_train)

    model = RandomForestClassifier(
        n_estimators=int(args.n_estimators),
        max_depth=int(args.max_depth),
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=args.random_state,
        n_jobs=-1,
    )
    model.fit(X_tr, y_tr)
    y_proba = model.predict_proba(X_test_s)[:, 1]
    y_pred = model.predict(X_test_s)
    print("Dataset:", path, "rows=", len(X), "optim_sim=", optim)
    print("Features (n=%d):" % len(feature_cols), feature_cols)
    print(classification_report(y_test, y_pred, digits=4))
    print("AUC:", roc_auc_score(y_test, y_proba))

    os.makedirs(args.out_dir, exist_ok=True)
    bundle: Dict[str, Any] = {
        "model": model,
        "scaler": scaler,
        "feature_cols": feature_cols,
        "data_path": os.path.abspath(path),
        "drop_signal": drop_signal,
        "optim_sim": optim,
        "winsor_bounds": winsor_bounds,
        "bsp_type_categories": bsp_type_categories,
    }
    joblib.dump(model, os.path.join(args.out_dir, f"{prefix}_rf.pkl"))
    joblib.dump(scaler, os.path.join(args.out_dir, f"{prefix}_scaler.pkl"))
    joblib.dump(feature_cols, os.path.join(args.out_dir, f"{prefix}_features.pkl"))
    joblib.dump(bundle, os.path.join(args.out_dir, f"{prefix}_bundle.pkl"))
    print("Saved:", args.out_dir, f"({prefix}_rf.pkl, {prefix}_scaler.pkl, {prefix}_features.pkl, {prefix}_bundle.pkl)")


if __name__ == "__main__":
    main()
