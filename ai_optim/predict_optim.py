"""
Load RF bundle (from `train_model_chanpy`) and predict P(label=1 | features).

Feature columns match `optim_model_features` / `train_model_chanpy`.
This portfolio's `generate_dataset` ships **legacy** labels only; optim_sim-style
bundles need an externally prepared CSV.

CLI:
  python -m ai_optim.predict_optim --bundle ai_optim/out/models/rf_bundle.pkl \\
      --csv path/to/ohlcv.csv --interval 15m --bar -1
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, List, Optional

import joblib
import pandas as pd

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from ai_optim.optim_model_features import (  # noqa: E402
    add_engineered_columns_df,
    add_optim_sim_columns,
    apply_winsor_bounds,
    row_dict_from_latest,
    vector_for_features,
)
from features.feature_engineering import build_features  # noqa: E402


def default_bundle_path() -> Optional[str]:
    return os.environ.get("AI_OPTIM_MODEL_BUNDLE") or None


class OptimPredictor:
    """Thread-safe after load; holds sklearn model + scaler + metadata."""

    __slots__ = ("_bundle", "model", "scaler", "feature_cols", "drop_signal", "winsor_bounds", "bsp_type_categories")

    def __init__(self, bundle_path: str) -> None:
        if not os.path.isfile(bundle_path):
            raise FileNotFoundError(f"Optim bundle not found: {bundle_path}")
        self._bundle = joblib.load(bundle_path)
        if not isinstance(self._bundle, dict):
            raise ValueError("Bundle must be a dict (run latest train_model_chanpy)")
        self.model = self._bundle["model"]
        self.scaler = self._bundle["scaler"]
        self.feature_cols: List[str] = list(self._bundle["feature_cols"])
        self.drop_signal = bool(self._bundle.get("drop_signal", False))
        self.winsor_bounds: Dict[str, Any] = dict(self._bundle.get("winsor_bounds") or {})
        self.bsp_type_categories: List[str] = list(self._bundle.get("bsp_type_categories") or [])

    @classmethod
    def from_env(cls) -> Optional["OptimPredictor"]:
        p = default_bundle_path()
        if not p:
            return None
        return cls(p)

    def predict_proba_positive(self, X_frame: pd.DataFrame) -> float:
        """Return P(class 1) for a single row (columns must match ``feature_cols``)."""
        Xs = self.scaler.transform(X_frame)
        if hasattr(self.model, "predict_proba"):
            pr = self.model.predict_proba(Xs)[0]
            if pr.shape[0] >= 2:
                return float(pr[1])
            return float(pr[0])
        pred = float(self.model.predict(Xs)[0])
        return float(pred)

    def predict_win_proba_from_context(
        self,
        df_ohlcv: pd.DataFrame,
        *,
        signal: int,
        bsp_type: str,
        bsp_family: str,
        bsp_confidence: float,
        bsp_inferred: bool,
        entry_price: float,
        stop_loss_init: float,
    ) -> float:
        """
        `df_ohlcv`: raw OHLCV up to current bar (same as live `self.df`).
        """
        if len(df_ohlcv) < 50:
            return 0.5
        df_feat = build_features(df_ohlcv.copy()).fillna(0)
        latest = df_feat.iloc[-1]
        rd = row_dict_from_latest(
            latest,
            signal=int(signal),
            bsp_type=str(bsp_type or ""),
            bsp_family=str(bsp_family or ""),
            bsp_confidence=float(bsp_confidence),
            bsp_inferred=bool(bsp_inferred),
            entry_price=float(entry_price),
            stop_loss_init=float(stop_loss_init),
            bsp_type_categories=self.bsp_type_categories,
        )
        row_df = pd.DataFrame([rd])
        row_df = apply_winsor_bounds(row_df, self.winsor_bounds)
        row_dict = row_df.iloc[0].to_dict()
        x_arr = vector_for_features(row_dict, self.feature_cols, drop_signal=self.drop_signal)
        X_frame = pd.DataFrame(x_arr, columns=self.feature_cols)
        return self.predict_proba_positive(X_frame)


def predict_optim_from_df(
    df_ohlcv: pd.DataFrame,
    *,
    bundle_path: Optional[str] = None,
    predictor: Optional[OptimPredictor] = None,
    signal: int,
    bsp_type: str,
    bsp_family: str,
    bsp_confidence: float,
    bsp_inferred: bool,
    entry_price: float,
    stop_loss_init: float,
) -> float:
    """Convenience: load bundle from path or use provided predictor."""
    pred = predictor or OptimPredictor(bundle_path or default_bundle_path() or "")
    return pred.predict_win_proba_from_context(
        df_ohlcv,
        signal=signal,
        bsp_type=bsp_type,
        bsp_family=bsp_family,
        bsp_confidence=bsp_confidence,
        bsp_inferred=bsp_inferred,
        entry_price=entry_price,
        stop_loss_init=stop_loss_init,
    )


def _load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def main() -> None:
    p = argparse.ArgumentParser(description="Smoke-test optim_sim RF on one bar.")
    p.add_argument("--bundle", type=str, required=True, help="Path to *_bundle.pkl")
    p.add_argument("--csv", type=str, required=True)
    p.add_argument("--interval", type=str, default="15m")
    p.add_argument("--bar", type=int, default=-1, help="Bar index (negative: from end, before features)")
    p.add_argument("--signal", type=int, default=1)
    p.add_argument("--bsp-type", type=str, default="third_buy_potential")
    p.add_argument("--bsp-family", type=str, default="third")
    p.add_argument("--bsp-confidence", type=float, default=0.4)
    p.add_argument("--bsp-inferred", type=int, default=1)
    args = p.parse_args()

    df = _load_csv(args.csv)
    if "time" not in df.columns and df.index.name:
        df = df.reset_index()
    for c in ("open", "high", "low", "close"):
        df[c] = df[c].astype(float)
    if "volume" not in df.columns:
        df["volume"] = 0.0

    bi = max(120, len(df) + args.bar if args.bar < 0 else args.bar + 1)
    sub = df.iloc[:bi].copy()
    price = float(sub["close"].iloc[-1])
    atr = float(build_features(sub.copy()).fillna(0)["atr"].iloc[-1] or price * 0.01)
    sl_long = price - 3.0 * atr
    sl_short = price + 3.0 * atr
    sl = sl_long if args.signal > 0 else sl_short

    pr = OptimPredictor(args.bundle).predict_win_proba_from_context(
        sub,
        signal=args.signal,
        bsp_type=args.bsp_type,
        bsp_family=args.bsp_family,
        bsp_confidence=args.bsp_confidence,
        bsp_inferred=bool(args.bsp_inferred),
        entry_price=price,
        stop_loss_init=float(sl),
    )
    print("P(win):", round(pr, 4), "bar_len=", len(sub), "entry=", price, "sl=", sl)


if __name__ == "__main__":
    main()
