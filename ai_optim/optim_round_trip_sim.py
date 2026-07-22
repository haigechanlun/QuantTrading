"""
Bar-forward simulation of one position after OPEN
(TP1 half / TP2 / stop / trailing / time exit).

Kept for feature helpers / historical optim_sim tooling; dataset generation
via optim_sim is disabled in this portfolio (see generate_dataset.py).
"""

from __future__ import annotations

from typing import Optional, Tuple

import pandas as pd


def apply_slippage(px: float, side: str, slip: float) -> float:
    if slip <= 0:
        return px
    if side == "buy":
        return px * (1 + slip)
    return px * (1 - slip)


def fee_cost(px: float, base_size: float, fee_rate: float) -> float:
    if fee_rate <= 0:
        return 0.0
    return abs(px * base_size) * fee_rate


def profit_pct_long(entry: float, price: float) -> float:
    return (price - entry) / entry if entry else 0.0


def profit_pct_short(entry: float, price: float) -> float:
    return (entry - price) / entry if entry else 0.0


def simulate_optim_round_trip(
    df: pd.DataFrame,
    *,
    entry_bar: int,
    typ: str,
    entry_px: float,
    tp1: float,
    tp2: float,
    initial_stop: float,
    trailing_stop_atr: float,
    min_profit_trailing: float,
    fee_rate: float,
    slippage: float,
    base_size: float = 1.0,
) -> Tuple[float, str, int]:
    """
    Simulate from bar entry_bar+1 onward (开仓当根不检查平仓，与回测一致).

    Returns
    -------
    total_pnl : float
        Round-trip PnL in quote (USDT) for `base_size` contracts at open,
        including open fee and all exit legs (same linear scaling as backtest).
    exit_kind : str
        STOP_LOSS | TP2 | TP1_then_STOP (半仓后剩余被止损) | TP1_then_open (仅半仓止盈后无第二腿时不会出现) |
        CLOSE_FINAL
    last_bar : int
        Bar index where position closed.
    """
    n = len(df)
    if entry_bar >= n - 1:
        last = float(df["close"].iloc[-1])
        if typ == "long":
            ex = apply_slippage(last, "sell", slippage)
            pnl = (ex - entry_px) * base_size - fee_cost(ex, base_size, fee_rate)
        else:
            ex = apply_slippage(last, "buy", slippage)
            pnl = (entry_px - ex) * base_size - fee_cost(ex, base_size, fee_rate)
        fee_open = fee_cost(entry_px, base_size, fee_rate)
        return pnl - fee_open, "CLOSE_FINAL", n - 1

    fee_open = fee_cost(entry_px, base_size, fee_rate)
    total = -fee_open

    p_stop = float(initial_stop)
    rem = float(base_size)
    entry = float(entry_px)
    tp1_hit = False
    tp2_hit = False
    highest_price = entry
    lowest_price = entry

    for i in range(entry_bar + 1, n):
        row = df.iloc[i]
        high = float(row["high"])
        low = float(row["low"])
        close = float(row["close"])
        atr = float(row["atr"]) if not pd.isna(row.get("atr")) else close * 0.01

        if typ == "long":
            if low <= p_stop:
                ex = apply_slippage(float(p_stop), "sell", slippage)
                leg = (ex - entry) * rem - fee_cost(ex, rem, fee_rate)
                total += leg
                return total, "STOP_LOSS" if not tp1_hit else "TP1_then_STOP", i

            if tp1_hit and not tp2_hit and high >= tp2:
                ex = apply_slippage(float(tp2), "sell", slippage)
                leg = (ex - entry) * rem - fee_cost(ex, rem, fee_rate)
                total += leg
                return total, "TP2", i

            if not tp1_hit and high >= tp1:
                ex = apply_slippage(float(tp1), "sell", slippage)
                half = rem * 0.5
                leg = (ex - entry) * half - fee_cost(ex, half, fee_rate)
                total += leg
                rem -= half
                tp1_hit = True
                p_stop = entry

            if rem > 0:
                if high > highest_price:
                    highest_price = high
                if profit_pct_long(entry, close) > min_profit_trailing:
                    ns = high - atr * trailing_stop_atr
                    if ns > p_stop:
                        p_stop = ns
        else:
            if high >= p_stop:
                ex = apply_slippage(float(p_stop), "buy", slippage)
                leg = (entry - ex) * rem - fee_cost(ex, rem, fee_rate)
                total += leg
                return total, "STOP_LOSS" if not tp1_hit else "TP1_then_STOP", i

            if tp1_hit and not tp2_hit and low <= tp2:
                ex = apply_slippage(float(tp2), "buy", slippage)
                leg = (entry - ex) * rem - fee_cost(ex, rem, fee_rate)
                total += leg
                return total, "TP2", i

            if not tp1_hit and low <= tp1:
                ex = apply_slippage(float(tp1), "buy", slippage)
                half = rem * 0.5
                leg = (entry - ex) * half - fee_cost(ex, half, fee_rate)
                total += leg
                rem -= half
                tp1_hit = True
                p_stop = entry

            if rem > 0:
                if low < lowest_price:
                    lowest_price = low
                if profit_pct_short(entry, close) > min_profit_trailing:
                    ns = low + atr * trailing_stop_atr
                    if ns < p_stop:
                        p_stop = ns

    last = float(df["close"].iloc[-1])
    if typ == "long":
        ex = apply_slippage(last, "sell", slippage)
        leg = (ex - entry) * rem - fee_cost(ex, rem, fee_rate)
    else:
        ex = apply_slippage(last, "buy", slippage)
        leg = (entry - ex) * rem - fee_cost(ex, rem, fee_rate)
    total += leg
    return total, "CLOSE_FINAL", n - 1
