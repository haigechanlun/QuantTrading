"""
Build a supervised dataset  via `core.chanpy_engine`.

**Label mode** (this portfolio ships ``legacy`` only):

- `legacy` (default): 二类/三类笔级 BSP + 固定未来收益阈值。

``optim_sim`` (live-aligned round-trip labels) depended on a private live backtest
script and is **disabled** here. Use ``legacy`` + ``train_model_chanpy`` for the
RF research path in this repo.

Legacy mode: samples only when the current bar has a 2nd/3rd BSP (`constants.SECOND_THIRD_*`).

Usage (from repo root):
  python -m ai_optim.generate_dataset --symbol ETHUSDT --out ai_optim/out/dataset_chanpy_23.csv
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

# Repo root on sys.path when run as `python -m ai_optim.generate_dataset`
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from core.chanpy_engine import ChanPyEngineConfig, analyze_chanpy  # noqa: E402
from features.feature_engineering import build_features  # noqa: E402

from ai_optim.constants import SECOND_THIRD_ALL, SECOND_THIRD_BUY_TYPES, SECOND_THIRD_SELL_TYPES  # noqa: E402


def _series_to_beijing_naive(ts: pd.Series) -> pd.Series:
    """Naive timestamps are treated as UTC (Binance default); CSV output uses Beijing wall time (naive)."""
    dt = pd.to_datetime(ts)
    if dt.dt.tz is None:
        dt = dt.dt.tz_localize("UTC")
    else:
        dt = dt.dt.tz_convert("UTC")
    return dt.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)


def _ensure_time_column(df: pd.DataFrame, *, naive_as: str = "utc") -> pd.DataFrame:
    """
    Normalize `time` column.

    naive_as ``utc``: naive instants treated as UTC (Binance default), exported as naive Beijing (+8).

    naive_as ``beijing``: naive values are already Beijing wall clock (typical CSV 导出)；no hour shift。
    """
    if naive_as not in ("utc", "beijing"):
        raise ValueError("naive_as must be 'utc' or 'beijing'")
    d = df.copy()
    if isinstance(d.index, pd.DatetimeIndex):
        name = d.index.name or "timestamp"
        d = d.reset_index()
        if name in d.columns and "time" not in d.columns:
            d.rename(columns={name: "time"}, inplace=True)
    if "time" not in d.columns:
        if "timestamp" in d.columns:
            d.rename(columns={"timestamp": "time"}, inplace=True)
        else:
            d["time"] = pd.date_range("2000-01-01", periods=len(d), freq="15min")
    d["time"] = pd.to_datetime(d["time"])
    if naive_as == "utc":
        d["time"] = _series_to_beijing_naive(d["time"])
    for col in ("open", "high", "low", "close", "volume"):
        if col not in d.columns:
            raise ValueError(f"Missing column: {col}")
        d[col] = d[col].astype(float)
    if "volume" not in d.columns:
        d["volume"] = 0.0
    return d


def _pick_bar_signal(
    buy_signals: List[Dict[str, Any]],
    sell_signals: List[Dict[str, Any]],
    bar_idx: int,
    *,
    bi_only: bool,
    only_confirmed: bool,
) -> Optional[Dict[str, Any]]:
    """
    If multiple signals land on the same bar, prefer third over second, then buy over sell
    (arbitrary but stable); only types in SECOND_THIRD_ALL.
    """
    candidates: List[Dict[str, Any]] = []
    for s in buy_signals + sell_signals:
        t = str(s.get("type") or "")
        if t not in SECOND_THIRD_ALL:
            continue
        if only_confirmed and t.endswith("_potential"):
            continue
        if bi_only and "[线段]" in str(s.get("description") or ""):
            continue
        if int(s.get("kline_index") or -1) != bar_idx:
            continue
        candidates.append(s)

    if not candidates:
        return None

    def rank(c: Dict[str, Any]) -> Tuple[int, int, str]:
        t = str(c.get("type") or "")
        tier = 0 if "third" in t else 1
        side = 0 if "buy" in t else 1
        return (tier, side, t)

    candidates.sort(key=rank)
    return candidates[0]


def generate_rows(
    df: pd.DataFrame,
    *,
    tf: str,
    warmup: int,
    future_period: int,
    take_profit: float,
    bi_only: bool,
    only_confirmed: bool,
    max_bars: Optional[int],
    naive_as: str = "utc",
) -> List[Dict[str, Any]]:
    df = _ensure_time_column(df, naive_as=naive_as)
    n = len(df)
    # chan.py needs 1/1p in bs_type chain; filtering to 2nd/3rd happens in _pick_bar_signal.
    conf = ChanPyEngineConfig(bs_type="1,1p,2,2s,3a,3b", trigger_step=False)
    dataset: List[Dict[str, Any]] = []

    end_i = n - 1 - future_period
    start_i = max(warmup, 0)
    last = min(end_i, n - 1)
    if last <= start_i:
        return []

    limit = last
    if max_bars is not None:
        limit = min(last, start_i + max_bars - 1)

    for i in range(start_i, limit + 1):
        if (i - start_i) % 200 == 0:
            print(f"progress: {i - start_i + 1}/{limit - start_i + 1} (bar {i}/{n})")

        window = df.iloc[: i + 1].copy()
        try:
            result = analyze_chanpy(window, tf=str(tf), conf=conf)
        except Exception as e:
            print(f"analyze_chanpy failed at i={i}: {e}")
            continue

        sig = _pick_bar_signal(
            result.get("buy_signals") or [],
            result.get("sell_signals") or [],
            i,
            bi_only=bi_only,
            only_confirmed=only_confirmed,
        )
        if sig is None:
            continue

        stype = str(sig.get("type") or "")
        # Features on full history up to i, same columns as generate_data_final.py
        feat_df = build_features(df.iloc[: i + 1].copy()).fillna(0)
        feats = feat_df.iloc[-1][
            ["rsi", "ema20", "ema60", "atr", "vol_ma", "trend_strength"]
        ].to_dict()

        price = float(df["close"].iloc[i])
        future_idx = min(i + future_period, n - 1)
        future_close = float(df["close"].iloc[future_idx])

        if stype in SECOND_THIRD_BUY_TYPES:
            signal = 1
            label = 1 if future_close >= price * (1 + take_profit) else 0
        elif stype in SECOND_THIRD_SELL_TYPES:
            signal = -1
            label = 1 if future_close <= price * (1 - take_profit) else 0
        else:
            continue

        feats["signal"] = signal
        feats["label"] = label
        feats["entry_price"] = price
        feats["future_close"] = future_close
        feats["timestamp"] = df["time"].iloc[i]
        feats["bsp_type"] = stype
        feats["bsp_confidence"] = float(sig.get("confidence") or 0.0)
        feats["bsp_inferred"] = int(bool(sig.get("inferred")))
        feats["bsp_description"] = str(sig.get("description") or "")
        dataset.append(feats)

    return dataset


def generate_rows_optim_sim(*_args, **_kwargs):
    """Disabled in this portfolio — private live-aligned signal module not shipped."""
    raise NotImplementedError(
        "optim_sim labeling is disabled in QuantTrading. Use --label-mode legacy."
    )


def _load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def _load_binance(symbol: str, interval: str, limit: int) -> pd.DataFrame:
    from data.binance_api import get_klines

    return get_klines(symbol, interval, total_limit=limit)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Generate supervised BSP dataset (legacy fixed-horizon labels)."
    )
    p.add_argument(
        "--label-mode",
        choices=("legacy",),
        default="legacy",
        help="Only legacy is supported in this portfolio build.",
    )
    p.add_argument("--csv", type=str, default=None, help="CSV with timestamp, OHLCV")
    p.add_argument("--symbol", type=str, default="ETHUSDT")
    p.add_argument("--interval", type=str, default="15m")
    p.add_argument("--limit", type=int, default=5000, help="Binance kline limit if --csv not set")
    p.add_argument("--tf", type=str, default="15", help="chanpy timeframe key, e.g. 15 for 15m")
    p.add_argument("--warmup", type=int, default=120)
    p.add_argument("--future-period", type=int, default=5)
    p.add_argument("--take-profit", type=float, default=0.005, help="legacy: e.g. 0.005 = 0.5%%")
    p.add_argument("--out", type=str, default="ai_optim/out/dataset_chanpy_23.csv")
    p.add_argument("--include-seg-bsp", action="store_true", help="legacy: segment-level BSP ([线段])")
    p.add_argument("--only-confirmed", action="store_true", help="Drop *_potential BSP types")
    p.add_argument("--max-bars", type=int, default=None, help="Debug: cap bars after warmup")
    p.add_argument(
        "--naive-as",
        type=str,
        choices=("utc", "beijing"),
        default=None,
        help="timezone-naive column: utc=Binance; beijing=CSV already Beijing. Default: csv→beijing, fetch→utc",
    )
    args = p.parse_args()

    naive_as = args.naive_as or ("beijing" if args.csv else "utc")
    print(f"Dataset time semantics: naive_as={naive_as!r}")

    if args.csv:
        raw = _load_csv(args.csv)
    else:
        raw = _load_binance(args.symbol, args.interval, args.limit)

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    rows = generate_rows(
        raw,
        tf=args.tf,
        warmup=args.warmup,
        future_period=args.future_period,
        take_profit=args.take_profit,
        bi_only=not args.include_seg_bsp,
        only_confirmed=args.only_confirmed,
        max_bars=args.max_bars,
        naive_as=naive_as,
    )

    if not rows:
        print("No samples generated (check data length, warmup, or BSP presence).")
        return

    out_df = pd.DataFrame(rows)
    out_df.to_csv(args.out, index=False)
    print(f"Wrote {len(out_df)} rows to {args.out}")
    print(out_df["signal"].value_counts(dropna=False).to_string())
    print("label counts:\n", out_df["label"].value_counts(dropna=False).to_string())
    print("bsp_type counts:\n", out_df["bsp_type"].value_counts().to_string())


if __name__ == "__main__":
    main()

# ./.venv/bin/python -m ai_optim.generate_dataset --csv ai_optim/eth.csv --out ai_optim/out/dataset_chanpy_23.csv
# ./.venv/bin/python -m ai_optim.generate_dataset --out ai_optim/out/dataset_chanpy_23.csv
