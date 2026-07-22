#!/usr/bin/env python3
"""
backtest/gold_nomtf.py — 贵金属 & 外汇 B·NoMTF 缠论策略批量回测
=================================================================

策略逻辑（B·NoMTF，无上级周期趋势门控）：
  - 入场：缠论二/三类 BSP，延迟 lag_b 根 K 线确认
  - 止损：ATR×3.0
  - 出场：ATR 追踪止损（70% 激活）+ 反向 BSP 出场 + 超时平仓
  - ZD 棘轮止损（可选）

默认批量品种：
  XAUUSD=X  黄金现货 (Yahoo Finance)
  EURUSD=X  欧元/美元
  USDJPY=X  美元/日元
  GBPUSD=X  英镑/美元
  AUDUSD=X  澳元/美元

数据说明：
  15m：Yahoo Finance 约 60 天（4600 根有效 bar）
  1h：Yahoo Finance 约 2 年（12000 根）

用法：
  python backtest/gold_nomtf.py                          # 默认：全部品种 15m
  python backtest/gold_nomtf.py --interval 1h            # 全部品种 1h
  python backtest/gold_nomtf.py --symbol XAUUSD=X        # 单个品种
  python backtest/gold_nomtf.py --compare-btc            # 末尾附加 BTC 对照组
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from data.binance_api import get_klines as binance_klines  # noqa: E402
from data.yahoo_api import get_klines as yahoo_klines      # noqa: E402
from core.chanpy_engine import ChanPyEngineConfig, analyze_chanpy  # noqa: E402
from core.chan_logic import (  # noqa: E402
    normalize_bsp_classes_from_csv,
    pick_second_third_bsp_at_bar,
    prepare_chanpy_df,
    interval_to_chan_tf,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# 默认配置
# ─────────────────────────────────────────────────────────────────────────────

# 默认批量回测品种（Yahoo Finance）
# 注：Yahoo Finance 黄金用 GC=F（COMEX 期货），XAUUSD=X 在 Yahoo 无数据
DEFAULT_SYMBOLS: List[str] = [
    "GC=F",       # 黄金期货（COMEX，等价 XAUUSD）
    "EURUSD=X",   # 欧元/美元
    "USDJPY=X",   # 美元/日元
    "GBPUSD=X",   # 英镑/美元
    "AUDUSD=X",   # 澳元/美元
]

DEFAULT_CFG: Dict[str, Any] = {
    "symbol":           "XAUUSD=X",
    "interval":         "15m",
    "n_bars":           5000,            # Yahoo 15m 最多约 4600 根有效 bar（60天）
    "initial_balance":  10_000.0,
    "risk_per_trade":   0.05,            # 每笔最大风险（5%）
    "max_notional_ratio": 3.0,           # 最大杠杆（外汇/贵金属默认 3x）
    # B·NoMTF 参数
    "lag_b":             5,
    "entry_lookback":    2,
    "bsp_classes":       "first,second,third",
    "atr_mult":          3.0,
    "atr_period":        14,
    "profit_trail_trigger": 0.70,
    "atr_trail_mult":    1.0,
    "max_hold_bars":     300,
    "bsp_exit_lookback": 3,
    # ZD 棘轮止损
    "use_zd_stop":       True,
    "chan_stop_buffer":   0.95,
    # 外汇/贵金属禁用 Wyckoff（无成交量）
    "use_upthrust_trim": False,
    "use_spring_trim":   False,
    "use_zg_trim":       False,
    "use_zd_trim":       False,
    "fee_rate":          0.0002,         # 外汇/贵金属 spread + 手续费约 0.02%
}


# ─────────────────────────────────────────────────────────────────────────────
# 数据
# ─────────────────────────────────────────────────────────────────────────────

_YAHOO_SYMBOLS = {"GC=F", "SI=F", "CL=F", "NG=F", "GC=F", "XAUUSD=X", "EURUSD=X", "USDJPY=X", "GBPUSD=X", "AUDUSD=X"}

def load_data(symbol: str, interval: str, n_bars: int) -> pd.DataFrame:
    logger.info("[数据] 拉取 %s %s %d 根...", symbol, interval, n_bars)

    # 黄金期货走 Yahoo Finance，加密货币走 Binance
    if symbol in _YAHOO_SYMBOLS or symbol.endswith("=F") or symbol.endswith("=X"):
        df = yahoo_klines(symbol, interval, n_bars)
    else:
        df = binance_klines(symbol, interval, n_bars)

    if df is None or df.empty:
        raise RuntimeError(f"无法获取 {symbol}/{interval} K 线")

    # 统一格式：reset index 使 time 成为列
    if isinstance(df.index, pd.DatetimeIndex):
        df = df.reset_index()
    if "time" not in df.columns:
        raise RuntimeError(f"{symbol} K 线缺少 time 列，列名: {df.columns.tolist()}")

    logger.info("    %d 根  %s → %s",
                len(df),
                str(df["time"].iloc[0])[:19],
                str(df["time"].iloc[-1])[:19])
    return df


# ─────────────────────────────────────────────────────────────────────────────
# ATR
# ─────────────────────────────────────────────────────────────────────────────

def add_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    hi, lo, cl = df["high"].values, df["low"].values, df["close"].values
    prev_cl = np.roll(cl, 1)
    prev_cl[0] = cl[0]
    tr = np.maximum(hi - lo, np.maximum(np.abs(hi - prev_cl), np.abs(lo - prev_cl)))
    atr = np.full(len(tr), np.nan)
    atr[period - 1] = tr[:period].mean()
    for i in range(period, len(tr)):
        atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period
    df = df.copy()
    df["atr"] = atr
    return df


# ─────────────────────────────────────────────────────────────────────────────
# BSP 查找（与 engine_b_nomtf.py 保持一致）
# ─────────────────────────────────────────────────────────────────────────────

def _pick_bsp_at_range(
    buy_sigs: list,
    sell_sigs: list,
    bar: int,
    direction: str,
    lookback: int,
    bsp_classes: frozenset,
) -> Optional[Dict[str, Any]]:
    for k in range(bar, max(0, bar - lookback + 1) - 1, -1):
        sig = pick_second_third_bsp_at_bar(
            buy_sigs, sell_sigs, bar_idx=k,
            bi_only=True, only_confirmed=True,
            confirmed_lookback_bars=0,
            allow_second_potential=True,
            bsp_classes=bsp_classes,
        )
        if sig is None:
            continue
        bsp_type = str(sig.get("type", ""))
        if direction == "buy" and "buy" in bsp_type:
            return sig
        if direction == "sell" and "sell" in bsp_type:
            return sig
    return None


# ─────────────────────────────────────────────────────────────────────────────
# 回测核心
# ─────────────────────────────────────────────────────────────────────────────

class _Trade:
    __slots__ = (
        "direction", "entry_bar", "entry_price", "entry_atr",
        "entry_target_bar", "stop_loss", "peak_price",
        "trail_activated", "close_bar", "close_price", "close_reason",
        "pnl", "size_usdt", "remain_size",
    )

    def __init__(
        self,
        direction: str,
        entry_bar: int,
        entry_price: float,
        entry_atr: float,
        stop_loss: float,
        size_usdt: float,
        entry_target_bar: int,
    ) -> None:
        self.direction      = direction
        self.entry_bar      = entry_bar
        self.entry_price    = entry_price
        self.entry_atr      = entry_atr
        self.entry_target_bar = entry_target_bar
        self.stop_loss      = stop_loss
        self.peak_price     = entry_price
        self.trail_activated = False
        self.close_bar      = -1
        self.close_price    = 0.0
        self.close_reason   = ""
        self.pnl            = 0.0
        self.size_usdt      = size_usdt
        self.remain_size    = size_usdt / entry_price  # 基础资产数量（oz）


def run_backtest(cfg: Dict[str, Any]) -> Dict[str, Any]:
    sym      = cfg["symbol"]
    interval = cfg["interval"]
    n_bars   = cfg["n_bars"]

    df = load_data(sym, interval, n_bars)
    df = add_atr(df, cfg["atr_period"])

    bsp_classes = normalize_bsp_classes_from_csv(cfg["bsp_classes"])
    lag_b       = cfg["lag_b"]
    lb          = cfg["entry_lookback"]
    atr_mult    = cfg["atr_mult"]
    trail_trig  = cfg["profit_trail_trigger"]
    trail_mult  = cfg["atr_trail_mult"]
    max_hold    = cfg["max_hold_bars"]
    exit_lb     = cfg["bsp_exit_lookback"]
    use_zd_stop = cfg["use_zd_stop"]
    zd_buf      = cfg["chan_stop_buffer"]
    fee_rate    = cfg["fee_rate"]
    risk        = cfg["risk_per_trade"]
    max_notional = cfg["max_notional_ratio"]

    logger.info("[chanpy] 全量分析 %d 根 K 线...", len(df))
    dchan  = prepare_chanpy_df(df)
    tf     = interval_to_chan_tf(interval)
    conf   = ChanPyEngineConfig(bs_type="1,1p,2,2s,3a,3b", trigger_step=False)
    result = analyze_chanpy(dchan, tf=tf, conf=conf)
    buy_sigs  = result.get("buy_signals")  or []
    sell_sigs = result.get("sell_signals") or []
    zs_list   = result.get("zhongshus")    or []
    logger.info("    买点 %d  卖点 %d  中枢 %d", len(buy_sigs), len(sell_sigs), len(zs_list))

    balance   = cfg["initial_balance"]
    position: Optional[_Trade] = None
    trades: List[_Trade]       = []
    equity_curve                = [balance]
    n                           = len(df)

    close_arr = df["close"].values
    high_arr  = df["high"].values
    low_arr   = df["low"].values
    atr_arr   = df["atr"].values

    def _calc_pnl(t: _Trade, price: float) -> float:
        base_size = t.remain_size
        if t.direction == "long":
            return (price - t.entry_price) * base_size
        return (t.entry_price - price) * base_size

    for i in range(lag_b + lb + 20, n):
        price = close_arr[i]
        atr_v = atr_arr[i] if not np.isnan(atr_arr[i]) else price * 0.005
        bar_idx = i

        # ── 持仓检查 ──────────────────────────────────────────────────
        if position is not None:
            t = position

            # ZD 棘轮止损更新
            if use_zd_stop and zs_list:
                if t.direction == "long":
                    _best = t.stop_loss
                    for _z in zs_list:
                        try:
                            if int(_z.get("end_idx", bar_idx + 1)) > bar_idx:
                                continue
                            _cand = float(_z["zd"]) * zd_buf
                            if _cand < price:
                                _best = max(_best, _cand)
                        except Exception:
                            continue
                    t.stop_loss = _best
                else:
                    _best = t.stop_loss
                    for _z in zs_list:
                        try:
                            if int(_z.get("end_idx", bar_idx + 1)) > bar_idx:
                                continue
                            _cand = float(_z["zg"]) / zd_buf
                            if _cand > price:
                                _best = min(_best, _cand)
                        except Exception:
                            continue
                    t.stop_loss = _best

            # 更新 peak_price
            if t.direction == "long":
                if price > t.peak_price:
                    t.peak_price = price
            else:
                if price < t.peak_price:
                    t.peak_price = price

            # 追踪止损激活
            tp_dist = t.entry_atr * atr_mult * (5.0 / 3.0)
            peak_gain = (t.peak_price - t.entry_price) if t.direction == "long" \
                        else (t.entry_price - t.peak_price)
            if peak_gain > 0 and peak_gain >= trail_trig * tp_dist:
                if t.direction == "long":
                    trail_stop = t.peak_price - trail_mult * atr_v
                    if trail_stop > t.stop_loss:
                        t.stop_loss = trail_stop
                        t.trail_activated = True
                else:
                    trail_stop = t.peak_price + trail_mult * atr_v
                    if trail_stop < t.stop_loss:
                        t.stop_loss = trail_stop
                        t.trail_activated = True

            close_reason = None
            exit_price   = price   # 默认以收盘价平仓；各出场分支会按需覆盖

            # ① 止损检查（用 high/low 更真实）
            if t.direction == "long" and low_arr[i] <= t.stop_loss:
                exit_price  = min(price, t.stop_loss)
                close_reason = "追踪止损" if t.trail_activated else "止损"
            elif t.direction == "short" and high_arr[i] >= t.stop_loss:
                exit_price  = max(price, t.stop_loss)
                close_reason = "追踪止损" if t.trail_activated else "止损"

            # ② BSP 反向出场
            if not close_reason:
                exit_bar = bar_idx - lag_b
                if exit_bar >= 0:
                    if t.direction == "long":
                        exit_bsp = _pick_bsp_at_range(buy_sigs, sell_sigs, exit_bar, "sell", exit_lb, bsp_classes)
                        if exit_bsp and int(exit_bsp.get("bar_idx") or exit_bar) > t.entry_target_bar:
                            close_reason = f"BSP卖点出场({exit_bsp.get('type','')})"
                            exit_price = price
                    else:
                        exit_bsp = _pick_bsp_at_range(buy_sigs, sell_sigs, exit_bar, "buy", exit_lb, bsp_classes)
                        if exit_bsp and int(exit_bsp.get("bar_idx") or exit_bar) > t.entry_target_bar:
                            close_reason = f"BSP买点出场({exit_bsp.get('type','')})"
                            exit_price = price

            # ③ 超时平仓
            if not close_reason and (bar_idx - t.entry_bar) >= max_hold:
                close_reason = f"超时({max_hold}根)"
                exit_price   = price

            if close_reason:
                t.close_bar    = bar_idx
                t.close_price  = exit_price
                t.close_reason = close_reason
                raw_pnl        = _calc_pnl(t, exit_price)
                fee            = abs(t.size_usdt) * fee_rate
                t.pnl          = raw_pnl - fee
                balance        += t.pnl
                trades.append(t)
                position       = None
                equity_curve.append(balance)
                continue

        # ── 入场信号 ──────────────────────────────────────────────────
        if position is None:
            target_bar = bar_idx - lag_b
            if target_bar < 0:
                continue
            atr_entry = atr_arr[target_bar] if not np.isnan(atr_arr[target_bar]) else atr_v

            bsp_long  = _pick_bsp_at_range(buy_sigs,  sell_sigs, target_bar, "buy",  lb, bsp_classes)
            bsp_short = _pick_bsp_at_range(buy_sigs,  sell_sigs, target_bar, "sell", lb, bsp_classes)

            if bsp_long is None and bsp_short is None:
                continue

            if bsp_long is not None and bsp_short is not None:
                lb_idx = int(bsp_long.get("bar_idx"))  if bsp_long.get("bar_idx")  is not None else target_bar
                sb_idx = int(bsp_short.get("bar_idx")) if bsp_short.get("bar_idx") is not None else target_bar
                bsp = bsp_long if lb_idx >= sb_idx else bsp_short
            else:
                bsp = bsp_long if bsp_long is not None else bsp_short

            assert bsp is not None
            is_buy    = "buy" in str(bsp.get("type") or "")
            direction = "long" if is_buy else "short"

            # 以损定仓
            stop_dist = atr_entry * atr_mult
            if direction == "long":
                stop_loss = price - stop_dist
            else:
                stop_loss = price + stop_dist

            risk_usdt  = balance * risk
            size_usdt  = risk_usdt / (stop_dist / price) if price > 0 else 0.0
            size_usdt  = min(size_usdt, balance * max_notional)
            size_usdt  = max(size_usdt, 0.0)
            if size_usdt < 10:
                continue

            fee_open  = size_usdt * fee_rate
            balance   -= fee_open

            entry_target_bar = int(bsp.get("bar_idx") if bsp.get("bar_idx") is not None else target_bar)
            position = _Trade(
                direction=direction,
                entry_bar=bar_idx,
                entry_price=price,
                entry_atr=atr_entry,
                stop_loss=stop_loss,
                size_usdt=size_usdt,
                entry_target_bar=entry_target_bar,
            )

        equity_curve.append(balance)

    # ── 统计 ───────────────────────────────────────────────────────────
    ec = np.array(equity_curve)
    total_return = (balance - cfg["initial_balance"]) / cfg["initial_balance"]
    wins  = [t for t in trades if t.pnl > 0]
    losses= [t for t in trades if t.pnl <= 0]
    win_rate   = len(wins) / len(trades) if trades else 0
    avg_win    = np.mean([t.pnl for t in wins])   if wins   else 0
    avg_loss   = np.mean([t.pnl for t in losses]) if losses else 0
    pf         = abs(avg_win / avg_loss) if avg_loss != 0 else float("inf")
    max_dd     = 0.0
    peak       = ec[0]
    for v in ec:
        peak = max(peak, v)
        max_dd = min(max_dd, (v - peak) / peak)

    n_candles  = len(df)
    interval_h = {"1m": 1/60, "5m": 5/60, "15m": 0.25, "30m": 0.5,
                  "1h": 1, "4h": 4, "1d": 24}.get(interval, 0.25)
    total_h    = n_candles * interval_h
    years      = total_h / 8760
    # 数据覆盖不足 90 天时，年化数字失真（60天→年化指数爆炸），设为 nan
    ann_return = (1 + total_return) ** (1 / years) - 1 if years >= 90/365 else float("nan")

    returns = np.diff(ec) / ec[:-1]
    sharpe  = (returns.mean() / returns.std() * np.sqrt(len(returns) / years / 252)) \
              if returns.std() > 0 and years >= 90/365 else float("nan")

    close_reasons: Dict[str, int] = {}
    for t in trades:
        close_reasons[t.close_reason] = close_reasons.get(t.close_reason, 0) + 1

    long_trades  = [t for t in trades if t.direction == "long"]
    short_trades = [t for t in trades if t.direction == "short"]

    return {
        "symbol":        sym,
        "interval":      interval,
        "n_bars":        n_candles,
        "data_days":     round(total_h / 24, 1),   # 实际数据覆盖天数（含休市）
        "final_balance": balance,
        "total_return":  total_return,
        "ann_return":    ann_return,
        "max_dd":        max_dd,
        "sharpe":        sharpe,
        "n_trades":      len(trades),
        "win_rate":      win_rate,
        "avg_win_loss_ratio": pf,
        "close_reasons": close_reasons,
        "long_win_rate": len([t for t in long_trades  if t.pnl > 0]) / len(long_trades)  if long_trades  else 0,
        "short_win_rate":len([t for t in short_trades if t.pnl > 0]) / len(short_trades) if short_trades else 0,
        "n_long":        len(long_trades),
        "n_short":       len(short_trades),
    }


def _fmt_float(val: float, fmt: str = "+.1%", nan_str: str = "--") -> str:
    """格式化浮点数，nan 显示为 nan_str。"""
    import math
    return nan_str if math.isnan(val) else format(val, fmt)


def _print_result(r: Dict[str, Any], idx: int, total: int) -> None:
    """打印单个品种详细回测结果。"""
    import math
    sep = "─" * 68
    ann_str    = _fmt_float(r["ann_return"])
    sharpe_str = _fmt_float(r["sharpe"], ".2f")
    data_note  = f"数据覆盖 {r['data_days']:.0f} 天" + (
        "  ⚠ 不足90天，年化/Sharpe 不可信" if r["data_days"] < 90 else ""
    )
    print(f"\n{'='*70}")
    print(f"  [{idx}/{total}]  {r['symbol']}  {r['interval']}  "
          f"({r['n_bars']} 根 K 线  {data_note})")
    print(f"{'='*70}")
    print(f"  最终资金:  ${r['final_balance']:>12,.2f}   总收益  {r['total_return']:+.1%}   "
          f"年化  {ann_str}")
    print(f"  MaxDD:     {r['max_dd']:>8.1%}        Sharpe  {sharpe_str}")
    print(f"  交易次数:  {r['n_trades']}   胜率 {r['win_rate']:.0%}   盈亏比 {r['avg_win_loss_ratio']:.2f}")
    print(f"  多头: {r['n_long']} 笔 / 胜 {r['long_win_rate']:.0%}    "
          f"空头: {r['n_short']} 笔 / 胜 {r['short_win_rate']:.0%}")
    reasons = "  |  ".join(
        f"{k} {v}次" for k, v in sorted(r["close_reasons"].items(), key=lambda x: -x[1])
    )
    print(f"  出场原因: {reasons}")
    print(f"  {sep}")


def _print_summary(results: List[Dict[str, Any]]) -> None:
    """打印所有品种汇总对比表。"""
    print(f"\n{'='*70}")
    print("  汇总对比（B·NoMTF 缠论策略）")
    print(f"{'='*70}")
    hdr = f"  {'品种':<12} {'K线':>5}  {'收益率':>8}  {'年化':>7}  " \
          f"{'MaxDD':>7}  {'Sharpe':>7}  {'交易':>5}  {'胜率':>5}  {'盈亏比':>6}"
    print(hdr)
    print(f"  {'─'*66}")
    for r in results:
        pf_str     = f"{r['avg_win_loss_ratio']:.2f}" if r['avg_win_loss_ratio'] != float("inf") else "  inf"
        ann_str    = _fmt_float(r["ann_return"], "+7.1%", "     --")
        sharpe_str = _fmt_float(r["sharpe"], "7.2f", "     --")
        warn       = " ⚠" if r["data_days"] < 90 else ""
        print(
            f"  {r['symbol']:<12} {r['interval']:>5}  "
            f"{r['total_return']:>+8.1%}  {ann_str}  "
            f"{r['max_dd']:>7.1%}  {sharpe_str}  "
            f"{r['n_trades']:>5}  {r['win_rate']:>5.0%}  {pf_str:>6}{warn}"
        )
    print()


# ─────────────────────────────────────────────────────────────────────────────
# 入口
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(
        description="贵金属 & 外汇 B·NoMTF 缠论策略批量回测（Yahoo Finance）"
    )
    ap.add_argument("--symbol",      default=None,
                    help="单个品种（不填则跑默认 5 个品种）")
    ap.add_argument("--interval",    default="15m",
                    help="K 线周期：15m(约60天) / 1h(约2年)")
    ap.add_argument("--n-bars",      type=int, default=5000,
                    help="拉取 K 线数量（Yahoo 15m 约4600根；1h 约12000根）")
    ap.add_argument("--lag-b",       type=int,   default=5)
    ap.add_argument("--atr-mult",    type=float, default=3.0)
    ap.add_argument("--trail-trigger", type=float, default=0.70)
    ap.add_argument("--no-zd-stop",  action="store_true",
                    help="禁用 ZD 棘轮止损")
    ap.add_argument("--compare-btc", action="store_true",
                    help="末尾附加 BTCUSDT（Binance）对照组")
    args = ap.parse_args()

    symbols = [args.symbol] if args.symbol else list(DEFAULT_SYMBOLS)
    if args.compare_btc:
        symbols.append("BTCUSDT")

    base_cfg = dict(DEFAULT_CFG)
    base_cfg.update({
        "interval":             args.interval,
        "n_bars":               args.n_bars,
        "lag_b":                args.lag_b,
        "atr_mult":             args.atr_mult,
        "profit_trail_trigger": args.trail_trigger,
        "use_zd_stop":          not args.no_zd_stop,
    })

    print("=" * 70)
    print(f"  贵金属 & 外汇  B·NoMTF 缠论策略回测  [{args.interval}]")
    print(f"  品种列表: {', '.join(symbols)}")
    print("=" * 70)

    results: List[Dict[str, Any]] = []
    total = len(symbols)
    for idx, sym in enumerate(symbols, 1):
        cfg = dict(base_cfg)
        cfg["symbol"] = sym
        if sym == "BTCUSDT":
            cfg["n_bars"] = max(args.n_bars, 10000)
            cfg["max_notional_ratio"] = 5.0
            cfg["fee_rate"] = 0.0005
        print(f"\n[{idx}/{total}] 正在回测 {sym}...")
        try:
            r = run_backtest(cfg)
            results.append(r)
            _print_result(r, idx, total)
        except Exception as exc:
            print(f"  [错误] {sym} 回测失败: {exc}")

    if len(results) > 1:
        _print_summary(results)


if __name__ == "__main__":
    main()
