"""
Pure helpers for Chan.py BSP（可选一/二/三类）+ combined ATR/structure stops.

No exchange / live-engine imports.
"""

from __future__ import annotations

from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Tuple

# Align with ai_optim.constants / chanpy_engine signal names
_FIRST_BUY = frozenset({"first_buy", "first_buy_potential"})
_FIRST_SELL = frozenset({"first_sell", "first_sell_potential"})
_SECOND_BUY = frozenset({"second_buy", "second_buy_potential"})
_SECOND_SELL = frozenset({"second_sell", "second_sell_potential"})
_THIRD_BUY = frozenset({"third_buy", "third_buy_potential"})
_THIRD_SELL = frozenset({"third_sell", "third_sell_potential"})
_FIRST_BSP_TYPES = _FIRST_BUY | _FIRST_SELL

DEFAULT_BSP_CLASSES: FrozenSet[str] = frozenset({"second", "third"})


def normalize_bsp_classes_from_csv(s: str) -> FrozenSet[str]:
    """
    Parse comma-separated class names: first, second, third (order-free).
    Empty string -> default second,third (same as live optim before first-class support).
    """
    allowed = frozenset({"first", "second", "third"})
    parts = [p.strip().lower() for p in str(s).split(",") if p.strip()]
    if not parts:
        return frozenset(DEFAULT_BSP_CLASSES)
    bad = set(parts) - set(allowed)
    if bad:
        raise ValueError(f"invalid bsp classes {bad!r}; use only: first, second, third")
    return frozenset(parts)


def _types_for_bsp_classes(classes: FrozenSet[str]) -> FrozenSet[str]:
    out: set[str] = set()
    if "first" in classes:
        out |= _FIRST_BUY | _FIRST_SELL
    if "second" in classes:
        out |= _SECOND_BUY | _SECOND_SELL
    if "third" in classes:
        out |= _THIRD_BUY | _THIRD_SELL
    if not out:
        out |= _SECOND_BUY | _SECOND_SELL | _THIRD_BUY | _THIRD_SELL
    return frozenset(out)


def interval_to_chan_tf(interval: str) -> str:
    s = str(interval).strip().lower()
    if s.endswith("m") and s[:-1].isdigit():
        return s[:-1]
    if s.endswith("h") and s[:-1].isdigit():
        return str(int(s[:-1]) * 60)
    if s in ("1d", "1w", "1m"):
        return s
    return "15"


def prepare_chanpy_df(df) -> "Any":
    """Ensure columns: time, open, high, low, close, volume (for core.chanpy_engine)."""
    import pandas as pd

    d = df.copy()
    if "time" not in d.columns:
        if isinstance(d.index, pd.DatetimeIndex):
            d = d.reset_index()
            if "timestamp" in d.columns and "time" not in d.columns:
                d.rename(columns={"timestamp": "time"}, inplace=True)
            elif d.columns[0] != "time" and d.index.name and str(d.index.name) in d.columns:
                pass
        if "timestamp" in d.columns and "time" not in d.columns:
            d.rename(columns={"timestamp": "time"}, inplace=True)
    if "time" not in d.columns:
        raise ValueError("DataFrame needs a time column or DatetimeIndex")
    d["time"] = pd.to_datetime(d["time"])
    for col in ("open", "high", "low", "close"):
        d[col] = d[col].astype(float)
    if "volume" not in d.columns:
        d["volume"] = 0.0
    else:
        d["volume"] = d["volume"].astype(float)
    return d


def _rank_bsp(sig: Dict[str, Any]) -> Tuple[int, int, str]:
    """Prefer third > second > first; buy before sell; stable tie-breaker."""
    t = str(sig.get("type") or "")
    if "third" in t:
        tier = 0
    elif "second" in t:
        tier = 1
    else:
        tier = 2
    side = 0 if "buy" in t else 1
    return (tier, side, t)


def pick_second_third_bsp_at_bar(
    buy_signals: List[Dict[str, Any]],
    sell_signals: List[Dict[str, Any]],
    bar_idx: int,
    *,
    bi_only: bool = True,
    only_confirmed: bool = False,
    only_confirmed_min_confidence: Optional[float] = None,
    bsp_classes: Optional[Iterable[str]] = None,
    allow_second_potential: bool = True,
    confirmed_lookback_bars: int = 0,
) -> Optional[Dict[str, Any]]:
    """
    Single best BSP at bar whose kline_index == bar_idx (笔级别 by default).

    bsp_classes: which families to allow — frozenset of "first", "second", "third".
      Default None -> second + third only (historical behavior).

    only_confirmed（仅作用于二、三类；一类含 first_*_potential 不受此条过滤）:
      - With only_confirmed_min_confidence is None: 对二/三类仅保留 inferred=False（笔已 sure）。
        在 chan.py 里 forming bar 上笔常未 sure → 样本里可能长时间无二三类单，属预期。
      - With only_confirmed_min_confidence set (e.g. 0.40): 二/三类允许潜在类，但 inferred 时需 confidence >= 阈值
        （用于“不要太噪但仍要有单”的折中）。

    allow_second_potential:
      chan.py 对二类潜在点**固定** confidence=0.30，无法用阈值在二类内部再分级。
      若为 False，则排除 second_*_potential，仅保留笔 sure 的二类（无 _potential 后缀）。

    confirmed_lookback_bars:
      当 only_confirmed=True 且当前 bar 无确认二/三类信号时，允许“补进场”：
      回看最近 N 根（含当前）里最新的 inferred=False 的二/三类信号，并在当前 bar 入场。
      仅作用于 second/third（不包含 first）。

    一类买卖点：止损侧与二/三类不同，combined_stop_loss_* 在 family==first 时主要为 ATR 止损。
    """
    classes = frozenset(bsp_classes) if bsp_classes is not None else DEFAULT_BSP_CLASSES
    allowed_types = _types_for_bsp_classes(classes)
    candidates: List[Dict[str, Any]] = []
    for s in buy_signals + sell_signals:
        t = str(s.get("type") or "")
        if t not in allowed_types:
            continue
        if not allow_second_potential and "second" in t and t.endswith("_potential"):
            continue
        if only_confirmed and t not in _FIRST_BSP_TYPES:
            inf = bool(s.get("inferred"))
            conf = float(s.get("confidence") or 0.0)
            if only_confirmed_min_confidence is None:
                if inf:
                    continue
            else:
                if inf and conf < only_confirmed_min_confidence:
                    continue
        if bi_only and "[线段]" in str(s.get("description") or ""):
            continue
        if int(s.get("kline_index") or -1) != int(bar_idx):
            continue
        candidates.append(s)
    if not candidates:
        # 补进场：仅二/三类“确认点”回看
        if only_confirmed and confirmed_lookback_bars and confirmed_lookback_bars > 0:
            # look back last N bars inclusive: [bar_idx-(N-1), bar_idx]
            n = int(confirmed_lookback_bars)
            start = int(bar_idx) - max(0, n - 1)
            confirmed_types = (_SECOND_BUY | _SECOND_SELL | _THIRD_BUY | _THIRD_SELL)
            lookback: List[Dict[str, Any]] = []
            for s in buy_signals + sell_signals:
                t = str(s.get("type") or "")
                if t not in allowed_types:
                    continue
                if t not in confirmed_types:
                    continue
                if t.endswith("_potential"):
                    continue
                if bool(s.get("inferred")):
                    continue
                if bi_only and "[线段]" in str(s.get("description") or ""):
                    continue
                k = int(s.get("kline_index") or -10**9)
                if k < start or k > int(bar_idx):
                    continue
                lookback.append(s)
            if lookback:
                # 选最近一根；同一根上按 third > second > ... 选择
                max_k = max(int(x.get("kline_index") or -10**9) for x in lookback)
                best = [x for x in lookback if int(x.get("kline_index") or -10**9) == max_k]
                best.sort(key=_rank_bsp)
                return best[0]
        return None
    candidates.sort(key=_rank_bsp)
    return candidates[0]


def bsp_family_from_type(bsp_type: str) -> str:
    t = str(bsp_type or "")
    if "third" in t:
        return "third"
    if "second" in t:
        return "second"
    if "first" in t:
        return "first"
    return "second"


def latest_first_buy_price(buy_signals: List[Dict[str, Any]], before_idx: int) -> Optional[float]:
    """Most recent 一买 price strictly before bar index."""
    best_idx = -1
    best_px: Optional[float] = None
    for s in buy_signals:
        t = str(s.get("type") or "")
        if t not in ("first_buy", "first_buy_potential"):
            continue
        k = int(s.get("kline_index") or -1)
        if k >= before_idx:
            continue
        if k >= best_idx:
            best_idx = k
            best_px = float(s.get("price") or 0)
    return best_px


def latest_first_sell_price(sell_signals: List[Dict[str, Any]], before_idx: int) -> Optional[float]:
    best_idx = -1
    best_px: Optional[float] = None
    for s in sell_signals:
        t = str(s.get("type") or "")
        if t not in ("first_sell", "first_sell_potential"):
            continue
        k = int(s.get("kline_index") or -1)
        if k >= before_idx:
            continue
        if k >= best_idx:
            best_idx = k
            best_px = float(s.get("price") or 0)
    return best_px


def latest_zhongshu_bounds(
    zhongshus: List[Dict[str, Any]], bar_idx: int
) -> Tuple[Optional[float], Optional[float]]:
    """
    Prefer中枢 whose [start_idx,end_idx] contains bar_idx (若多个取 end_idx 最大的一条，更接近“当前所在中枢”).
    否则取已结束中枢中 end_idx 最大且 <= bar_idx 的一条；若仍无则退回列表最后一条。
    """
    if not zhongshus:
        return None, None
    containing: List[Dict[str, Any]] = []
    for zs in zhongshus:
        try:
            s = int(zs.get("start_idx", -1))
            e = int(zs.get("end_idx", -1))
        except Exception:
            continue
        if s <= bar_idx <= e:
            containing.append(zs)
    if containing:
        best = max(containing, key=lambda z: int(z.get("end_idx", -1)))
        return float(best["zd"]), float(best["zg"])
    prev = []
    for z in zhongshus:
        try:
            e = int(z.get("end_idx", -1))
        except Exception:
            continue
        if e <= bar_idx:
            prev.append(z)
    if prev:
        z = max(prev, key=lambda x: int(x.get("end_idx", -1)))
        return float(z["zd"]), float(z["zg"])
    z = zhongshus[-1]
    return float(z["zd"]), float(z["zg"])


def wick_buffer(entry: float, atr: float) -> float:
    """Anti-wick buffer: min price distance vs ATR."""
    return max(0.0005 * entry, 0.25 * atr)


def combined_stop_loss_long(
    entry: float,
    atr: float,
    atr_mult: float,
    family: str,
    first_price: Optional[float],
    zd: Optional[float],
    zg: Optional[float],
) -> float:
    """
    Long: stop below entry. Combine ATR floor with:
    - 二买: near 一买低点下方 buffer
    - 三买: 中枢 zg / zd 下沿一侧留 buffer（取更贴近价格的保护，再与 ATR 合并取 max = 更紧的一侧）
    """
    buf = wick_buffer(entry, atr)
    atr_sl = entry - atr * atr_mult
    fam = (family or "second").lower()
    if fam == "second" and first_price is not None and first_price > 0:
        struct = first_price - buf
        if struct >= entry:
            struct = atr_sl
        out = max(atr_sl, struct)
        eps = max(1e-6 * entry, 1e-4)
        if out >= entry:
            out = min(atr_sl, entry - eps)
        return out
    if fam == "third":
        cands = [atr_sl]
        if zg is not None:
            cands.append(zg - buf)
        if zd is not None:
            cands.append(zd - buf)
        valid = [c for c in cands if c < entry]
        out = max(valid) if valid else atr_sl
    else:
        out = atr_sl
    # 数值安全：多单止损必须在 entry 下方
    eps = max(1e-6 * entry, 1e-4)
    if out >= entry:
        out = min(atr_sl, entry - eps)
    return out


def combined_stop_loss_short(
    entry: float,
    atr: float,
    atr_mult: float,
    family: str,
    first_price: Optional[float],
    zd: Optional[float],
    zg: Optional[float],
) -> float:
    """Short: stop above entry."""
    buf = wick_buffer(entry, atr)
    atr_sl = entry + atr * atr_mult
    fam = (family or "second").lower()
    if fam == "second" and first_price is not None and first_price > 0:
        struct = first_price + buf
        if struct <= entry:
            struct = atr_sl
        out = min(atr_sl, struct)
        eps = max(1e-6 * entry, 1e-4)
        if out <= entry:
            out = max(atr_sl, entry + eps)
        return out
    if fam == "third":
        cands = [atr_sl]
        if zd is not None:
            cands.append(zd + buf)
        if zg is not None:
            cands.append(zg + buf)
        valid = [c for c in cands if c > entry]
        out = min(valid) if valid else atr_sl
    else:
        out = atr_sl
    eps = max(1e-6 * entry, 1e-4)
    if out <= entry:
        out = max(atr_sl, entry + eps)
    return out


def open_take_profit_levels(
    side: str, price: float, atr: float, take_profit_atr: float
) -> Tuple[float, float]:
    """ATR-multiple take-profit levels (TP1 / TP2)."""
    if side == "long":
        tp1 = price + atr * take_profit_atr
        tp2 = price + atr * (take_profit_atr * 1.5)
        return tp1, tp2
    tp1 = price - atr * take_profit_atr
    tp2 = price - atr * (take_profit_atr * 1.5)
    return tp1, tp2
