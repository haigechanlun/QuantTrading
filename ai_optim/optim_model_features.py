"""
Shared feature construction for `train_model_chanpy` and `predict_optim`.

Must stay in lockstep with `ai_optim.generate_dataset` optim_sim rows (no label leakage).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

FAM_MAP = {"first": 0, "second": 1, "third": 2}


def add_engineered_columns_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["rsi_trend"] = out["rsi"] * out["trend_strength"]
    out["volume_price"] = out["vol_ma"] * out["ema20"]
    out["atr_ratio"] = out["atr"] / out["ema20"].replace(0, np.nan)
    out["ema_ratio"] = out["ema20"] / out["ema60"].replace(0, np.nan)
    out["rsi_extreme"] = (out["rsi"] - 50).abs()
    out["trend_volume"] = out["trend_strength"] * out["vol_ma"]
    out["price_position"] = (out["ema20"] - out["ema60"]) / out["atr"].replace(0, np.nan)
    return out


def sorted_bsp_type_categories(df: pd.DataFrame) -> List[str]:
    if "bsp_type" not in df.columns:
        return []
    return sorted({str(x) for x in df["bsp_type"].dropna().tolist() if str(x)})


def bsp_type_to_code(bsp_type: Optional[str], categories: List[str]) -> int:
    if not categories:
        return -1
    s = str(bsp_type or "").strip()
    if not s:
        return -1
    try:
        return categories.index(s)
    except ValueError:
        return -1


def add_optim_sim_columns(
    df: pd.DataFrame,
    *,
    bsp_type_categories: List[str],
) -> pd.DataFrame:
    out = df.copy()
    if "bsp_family" in out.columns:
        out["bsp_family_code"] = (
            out["bsp_family"].astype(str).str.lower().map(FAM_MAP).fillna(-1).astype(int)
        )
    if bsp_type_categories and "bsp_type" in out.columns:
        out["bsp_type_code"] = out["bsp_type"].map(lambda x: bsp_type_to_code(str(x or ""), bsp_type_categories))
    elif "bsp_type" in out.columns:
        out["bsp_type_code"] = pd.Categorical(out["bsp_type"].fillna("")).codes.astype(int)
    if all(c in out.columns for c in ("entry_price", "stop_loss_init", "signal")):
        ep = out["entry_price"].astype(float)
        sl = out["stop_loss_init"].astype(float)
        sig = out["signal"].astype(float)
        long_risk = (ep - sl) / ep.replace(0, np.nan)
        short_risk = (sl - ep) / ep.replace(0, np.nan)
        out["risk_pct_init"] = np.where(sig > 0, long_risk, short_risk).astype(float)
    return out


def winsorize_bounds(X: pd.DataFrame, *, skip: Set[str]) -> Dict[str, Tuple[float, float]]:
    bounds: Dict[str, Tuple[float, float]] = {}
    for col in X.columns:
        if col in skip:
            continue
        s = X[col].astype(float)
        if s.dtype in (np.int64, np.int32) and s.nunique(dropna=True) <= 5:
            continue
        lo = float(s.quantile(0.01))
        hi = float(s.quantile(0.99))
        if lo < hi:
            bounds[col] = (lo, hi)
    return bounds


def apply_winsor_bounds(X: pd.DataFrame, bounds: Dict[str, Tuple[float, float]]) -> pd.DataFrame:
    out = X.copy()
    for col, (lo, hi) in bounds.items():
        if col in out.columns:
            out[col] = out[col].astype(float).clip(lo, hi)
    return out


def row_dict_from_latest(
    latest: pd.Series,
    *,
    signal: int,
    bsp_type: str,
    bsp_family: str,
    bsp_confidence: float,
    bsp_inferred: bool,
    entry_price: float,
    stop_loss_init: float,
    bsp_type_categories: List[str],
) -> Dict[str, Any]:
    """One-row feature dict before engineered columns (matches generate_dataset optim_sim)."""
    atr_val = float(latest.get("atr", 0.0) or 0.0)
    d = {
        "rsi": float(latest.get("rsi", 50.0) or 50.0),
        "ema20": float(latest.get("ema20", 0.0) or 0.0),
        "ema60": float(latest.get("ema60", 0.0) or 0.0),
        "atr": atr_val,
        "atr_bar": atr_val,
        "vol_ma": float(latest.get("vol_ma", 0.0) or 0.0),
        "trend_strength": float(latest.get("trend_strength", 0.0) or 0.0),
        "signal": int(signal),
        "bsp_confidence": float(bsp_confidence),
        "bsp_inferred": int(bool(bsp_inferred)),
        "bsp_type": str(bsp_type or ""),
        "bsp_family": str(bsp_family or ""),
        "entry_price": float(entry_price),
        "stop_loss_init": float(stop_loss_init),
    }
    one = pd.DataFrame([d])
    one = add_optim_sim_columns(one, bsp_type_categories=bsp_type_categories)
    one = one.drop(columns=["bsp_type", "bsp_family"], errors="ignore")
    one = add_engineered_columns_df(one)
    return one.iloc[0].to_dict()


def vector_for_features(
    row_dict: Dict[str, Any],
    feature_cols: List[str],
    *,
    drop_signal: bool,
) -> np.ndarray:
    exclude = {"label", "entry_price", "future_close"}
    if drop_signal:
        exclude.add("signal")
    vec = []
    for c in feature_cols:
        if c not in row_dict:
            raise KeyError(f"Missing feature column {c!r} in live row (train/export drift?)")
        v = row_dict[c]
        if v is None or (isinstance(v, float) and np.isnan(v)):
            v = 0.0
        vec.append(float(v))
    return np.array(vec, dtype=np.float64).reshape(1, -1)
