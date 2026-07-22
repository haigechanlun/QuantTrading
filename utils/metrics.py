# trade/equity_curve_metrics.py
"""Equity-series metrics: Sharpe / max drawdown from snapshot timestamps + equity (not fixed bar size)."""

from __future__ import annotations

import math
import statistics
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

SECONDS_PER_YEAR = 365.25 * 24 * 3600.0

ScalarTs = Union[datetime, int, float, str, None]


def _to_epoch_seconds(ts: ScalarTs) -> Optional[float]:
    if ts is None:
        return None
    if isinstance(ts, bool):
        return None
    if isinstance(ts, (int, float)):
        v = float(ts)
        if v > 1e12:
            return v / 1000.0
        return v
    if isinstance(ts, datetime):
        return ts.timestamp()
    if isinstance(ts, str):
        s = ts.strip()
        if not s:
            return None
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        try:
            return datetime.fromisoformat(s).timestamp()
        except ValueError:
            return None
    return None


def _sorted_equity_points(
    equities: Sequence[Any],
    timestamps: Sequence[Any],
) -> Tuple[List[float], List[float]]:
    pts: List[Tuple[float, float]] = []
    for e, t in zip(equities, timestamps):
        sec = _to_epoch_seconds(t)
        if sec is None:
            continue
        try:
            fe = float(e)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(fe) or fe <= 0:
            continue
        pts.append((sec, fe))

    pts.sort(key=lambda z: z[0])
    if not pts:
        return [], []

    out_secs: List[float] = []
    out_eq: List[float] = []
    for sec, fe in pts:
        if out_secs and abs(sec - out_secs[-1]) < 1e-9:
            out_secs[-1] = sec
            out_eq[-1] = fe
        else:
            out_secs.append(sec)
            out_eq.append(fe)
    return out_eq, out_secs


def max_drawdown_from_equities(equities: Sequence[float]) -> float:
    if not equities:
        return 0.0
    peak = float(equities[0])
    max_dd = 0.0
    for v in equities:
        fv = float(v)
        if fv > peak:
            peak = fv
        if peak > 0 and math.isfinite(fv):
            dd = (peak - fv) / peak
            if dd > max_dd:
                max_dd = dd
    return max_dd


def _annualization_periods(
    deltas: Sequence[float],
    *,
    min_interval_sec: float,
    max_periods_per_year: float,
) -> float:
    pos = [d for d in deltas if d > 0 and math.isfinite(d)]
    if not pos:
        return 0.0
    md = statistics.median(pos)
    dt = max(md, float(min_interval_sec))
    periods = SECONDS_PER_YEAR / dt
    return min(periods, float(max_periods_per_year))


def sharpe_from_equity_timestamps(
    equities: Sequence[Any],
    timestamps: Sequence[Any],
    *,
    annual_rf: float = 0.02,
    min_interval_sec: float = 60.0,
    max_periods_per_year: float = 10_000_000.0,
) -> float:
    """
    Sharpe from simple returns between consecutive equity points.
    Uses median spacing between snapshots for √(periods/year) scaling; rf annual → per-period compounded.
    """
    eqs, secs = _sorted_equity_points(equities, timestamps)
    if len(eqs) < 3:
        return 0.0

    returns: List[float] = []
    deltas: List[float] = []
    for i in range(1, len(eqs)):
        prev_e, curr_e = eqs[i - 1], eqs[i]
        dt = secs[i] - secs[i - 1]
        if dt <= 0 or prev_e <= 0:
            continue
        r = (curr_e - prev_e) / prev_e
        if not math.isfinite(r):
            continue
        returns.append(r)
        deltas.append(dt)

    if len(returns) < 2:
        return 0.0

    periods = _annualization_periods(
        deltas, min_interval_sec=min_interval_sec, max_periods_per_year=max_periods_per_year
    )
    if periods <= 0 or not math.isfinite(periods):
        return 0.0

    rf_p = (1.0 + float(annual_rf)) ** (1.0 / periods) - 1.0
    excess = [r - rf_p for r in returns]
    mu = statistics.fmean(excess)
    if len(excess) < 2:
        return 0.0
    sig = statistics.stdev(excess)
    if sig <= 1e-12 or not math.isfinite(sig):
        return 0.0
    return float((mu / sig) * math.sqrt(periods))


def total_return_ratio(base_equity: Any, current_equity: Any) -> Optional[float]:
    """Cumulative return since base: current/base - 1 (ratio, e.g. 0.18 = +18%)."""
    try:
        base = float(base_equity)
        curr = float(current_equity)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(base) or not math.isfinite(curr) or base <= 0:
        return None
    r = (curr / base) - 1.0
    return float(r) if math.isfinite(r) else None


def equity_window_metrics(
    equities: Sequence[Any],
    timestamps: Sequence[Any],
    *,
    base_equity: Optional[float] = None,
    annual_rf: float = 0.02,
    min_interval_sec: float = 60.0,
    max_periods_per_year: float = 10_000_000.0,
) -> Dict[str, Any]:
    """Metrics for one equity window (same series shown on the chart)."""
    eqs, secs = _sorted_equity_points(equities, timestamps)
    dts_all = [secs[i] - secs[i - 1] for i in range(1, len(secs)) if secs[i] > secs[i - 1]]
    med_dt: Optional[float] = float(statistics.median(dts_all)) if len(dts_all) else None
    periods_eff: Optional[float] = None
    if dts_all:
        p = _annualization_periods(
            dts_all, min_interval_sec=min_interval_sec, max_periods_per_year=max_periods_per_year
        )
        periods_eff = float(p) if p > 0 and math.isfinite(p) else None

    sharpe_val: Optional[float] = None
    if len(eqs) >= 3:
        s = sharpe_from_equity_timestamps(
            eqs,
            secs,
            annual_rf=annual_rf,
            min_interval_sec=min_interval_sec,
            max_periods_per_year=max_periods_per_year,
        )
        sharpe_val = float(s) if math.isfinite(s) else None

    mdd = max_drawdown_from_equities(eqs) if eqs else 0.0

    initial_eq: Optional[float] = None
    if base_equity is not None:
        try:
            be = float(base_equity)
            if math.isfinite(be) and be > 0:
                initial_eq = be
        except (TypeError, ValueError):
            initial_eq = None
    if initial_eq is None and eqs:
        initial_eq = float(eqs[0])

    total_ret: Optional[float] = None
    if initial_eq is not None and eqs:
        total_ret = total_return_ratio(initial_eq, eqs[-1])

    return {
        "sharpe": sharpe_val,
        "max_drawdown": float(mdd) if eqs and math.isfinite(mdd) else None,
        "total_return": total_ret,
        "initial_equity": initial_eq,
        "n_points": len(eqs),
        "median_interval_sec": med_dt,
        "periods_per_year": periods_eff,
    }
