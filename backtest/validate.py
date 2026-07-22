"""
validate.py — 三项独立验证，检验 B(MTF) 策略的泛化性
==========================================================

任务 1：Walk-forward 验证（样本外）
    当前参数在 2025-10 ~ 2026-07 区间调参（in-sample）。
    本脚本额外运行同参数在"2024-10 ~ 2025-10"的历史数据（out-of-sample）。
    若策略不是过拟合，OOS 表现应与 IS 相近（不要求完全一致，接受 30-50% 衰减）。

任务 2：多品种测试（ETHUSDT、SOLUSDT、BNBUSDT）
    同参数、同策略直接跑其他品种。
    若胜率、收益方向大体一致，说明策略有普适性；若跌至随机水平，说明 BTC 专有。

任务 3：B 版本 EXIT 延迟对比
    在当前 BTC IS 数据上，对比 B 版本 "出场无延迟" vs "出场延迟 5 根"（已在
    chan_realtime.py 中实现为 bsp_exit_lag=lag_b），量化出场前视偏差。

运行:
    cd .
    python backtest/validate.py          # 约 5-10 分钟（多品种依次拉数据）
"""

from __future__ import annotations
import os, sys, warnings
warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

import time
import pandas as pd

# 导入 chan_realtime 的核心组件（不重新实现）
from backtest.chan_realtime import (
    run_comparison,
    CONFIG,
    _INTERVAL_MS,
    _load_klines,
)

# ════════════════════════════════════════════════════════════════════════════
# 工具：只跑版本 B（跳过 A/C/D，节省时间）
# ════════════════════════════════════════════════════════════════════════════

def run_B_only(
    cfg: dict,
    label_prefix: str,
    end_ts_ms: int | None = None,
    exit_lag: int | None = None,
) -> dict:
    """
    只跑版本 B(MTF) 和 B(NoMTF)，跳过 A/C/D（避免滚动 chanpy 耗时 70s）。
    exit_lag: BSP 出场延迟根数；None 时与入场确认延迟 la_conf_lag_b 相同。
    返回 (label, ret, mdd, sharpe, n, wr, rr) 的字典。
    """
    import numpy as np
    import talib
    from backtest.chan_realtime import (
        build_full_chanpy, _precompute_upper_ma,
        _run_strategy, _report,
        _UPPER_TF_MAP, build_wyckoff_arrays,
        _has_bsp_23,
    )

    print(f"\n{'='*70}")
    print(f" {label_prefix}")
    interval = cfg["interval"]
    n_bars   = cfg["n_bars"]
    symbol   = cfg["symbol"]
    period_tag = f"截止 {pd.Timestamp(end_ts_ms, unit='ms'):%Y-%m-%d}" if end_ts_ms else "最新数据"
    print(f" {symbol}  {interval}  {n_bars} 根  [{period_tag}]")
    print(f"{'='*70}\n")

    # 数据
    print("[1] 拉取 K 线数据...")
    df = _load_klines(symbol, interval, n_bars, end_ts_ms)
    print(f"    {len(df)} 根  {df.index[0]} → {df.index[-1]}")
    if len(df) < 1000:
        print("  ⚠ 数据不足，跳过")
        return {}

    close = df["close"].values.astype(float)
    high  = df["high"].values.astype(float)
    low   = df["low"].values.astype(float)
    atr   = talib.ATR(high, low, close, timeperiod=cfg["atr_period"])

    # MTF
    upper_idx = None; upper_reg = None
    if cfg.get("use_mtf", True):
        up_tf = cfg.get("upper_interval") or _UPPER_TF_MAP.get(interval, "1h")
        n_up  = max(cfg.get("n_upper_bars", 250), cfg["ma_long"] + 20)
        print(f"[2] 拉取上级周期 {up_tf}（{n_up} 根）...")
        df_up = _load_klines(symbol, up_tf, n_up, end_ts_ms)
        df_up = _precompute_upper_ma(df_up, cfg["ma_long"], cfg["ma_mid"], cfg["ma_short"])
        upper_idx = df_up.index
        upper_reg = df_up["regime"]
        print(f"    {len(df_up)} 根  {df_up.index[0]} → {df_up.index[-1]}")

    # 全量 chanpy（B 版本入场/出场共用）
    print("[3] 全量 chanpy 预计算...")
    la = build_full_chanpy(df, interval)
    buy_full, sell_full, zs_full = la["buy"], la["sell"], la["zhongshus"]
    print(f"    买点 {len(buy_full)}  卖点 {len(sell_full)}  中枢 {len(zs_full)}")

    lag_b = cfg.get("la_conf_lag_b", 5)
    exit_lag_val = lag_b if exit_lag is None else int(exit_lag)
    lb    = cfg.get("entry_lookback", 2)

    def full_chan_data(_t):
        return buy_full, sell_full, zs_full

    def entry_B(t):
        eff = t - lag_b
        if eff < 0: return False, False
        return (
            _has_bsp_23(buy_full, sell_full, eff, "buy",  lb),
            _has_bsp_23(buy_full, sell_full, eff, "sell", lb),
        )

    results = {}
    init_ = cfg["initial_balance"]
    for use_mtf in (True, False):
        tag = "MTF" if use_mtf else "NoMTF"
        label = f"B延迟{lag_b}/exit{exit_lag_val}({tag})  [{label_prefix}]"
        cfg_ = {**cfg, "use_mtf": use_mtf, "bsp_exit_lag": exit_lag_val}
        ui = upper_idx if use_mtf else None
        ur = upper_reg if use_mtf else None
        print(f"[运行] {label}...")
        trades, bal = _run_strategy(label, df, close, high, low, atr,
                                    ui, ur, full_chan_data, entry_B, cfg_)
        s = _report(label, trades, init_, bal)
        if s:
            results[tag] = (label, s["ret"], s["mdd"], s["sharpe"], s["n"], s["wr"], s["rr"])
    return results


# ════════════════════════════════════════════════════════════════════════════
# 对比汇总打印
# ════════════════════════════════════════════════════════════════════════════

def _summary_table(rows: list[tuple], title: str = "") -> None:
    """rows: [(label, ret, mdd, sharpe, n, wr, rr), ...]"""
    if title:
        print(f"\n{'═'*80}")
        print(f"  {title}")
    print(f"{'─'*80}")
    print(f"  {'标签':<32}  {'收益':>8}  {'MaxDD':>7}  {'Sharpe':>7}  {'笔数':>5}  {'胜率':>6}  {'盈亏比':>6}")
    print(f"  {'─'*76}")
    for r in rows:
        label, ret, mdd, sharpe, n, wr, rr = r
        status = "✓" if ret > 0 else "✗"
        print(f"  {status} {label:<30}  {ret:>+8.1f}%  {mdd:>6.1f}%  {sharpe:>7.2f}  {n:>5d}  {wr:>5.0f}%  {rr:>6.2f}")
    print(f"{'═'*80}")


# ════════════════════════════════════════════════════════════════════════════
# 任务 1：Walk-forward
# ════════════════════════════════════════════════════════════════════════════

def task1_walkforward() -> None:
    print("\n" + "█"*70)
    print("  任务 1：Walk-forward 样本外验证（BTC 15m）")
    print("  用「最近 n_bars」作 IS 对照窗口；OOS = 再往前推同等长度的历史窗口（按 bar 数，非固定日历）。")
    print("█"*70)

    ms = _INTERVAL_MS.get(CONFIG["interval"], 900_000)
    n  = CONFIG["n_bars"]

    # IS（in-sample）：已知，此处仅运行 B(MTF) 以对比，避免滚动 chanpy 的 70s 开销
    print("\n── IS（样本内，2025-10 ~ 2026-07）──")
    res_is = run_B_only(CONFIG, "BTC IS 2025-10~2026-07", end_ts_ms=None)

    # OOS（out-of-sample）：往前推 n 根 K 线的窗口，截止在 IS 起点
    # IS 起点 ≈ 当前时间 - n*ms（约 2025-10-10），OOS 截止于该时间点
    oos_end_ms = int(time.time() * 1000) - n * ms   # IS 的起始时刻
    print(f"\n── OOS（样本外，截止 {pd.Timestamp(oos_end_ms, unit='ms'):%Y-%m-%d}）──")
    res_oos = run_B_only(CONFIG, "BTC OOS 2024-10~2025-10", end_ts_ms=oos_end_ms)

    # 汇总
    rows = []
    for tag in ("MTF", "NoMTF"):
        if tag in res_is:  rows.append(res_is[tag])
        if tag in res_oos: rows.append(res_oos[tag])
    _summary_table(rows, "Walk-forward 对比：IS 样本内 vs OOS 样本外")

    # 衰减分析
    if "MTF" in res_is and "MTF" in res_oos:
        is_ret  = res_is["MTF"][1]
        oos_ret = res_oos["MTF"][1]
        decay   = (is_ret - oos_ret) / max(abs(is_ret), 1) * 100
        is_wr   = res_is["MTF"][5]; oos_wr = res_oos["MTF"][5]
        print(f"\n  Walk-forward 衰减分析（B(MTF)）:")
        print(f"    IS 收益  {is_ret:+.1f}%  →  OOS 收益  {oos_ret:+.1f}%"
              f"  （衰减 {decay:.0f}%）")
        print(f"    IS 胜率  {is_wr:.0f}%  →  OOS 胜率  {oos_wr:.0f}%")
        if oos_ret > 0 and decay < 60:
            print("  ✓ OOS 仍正收益且衰减 < 60%，策略有一定样本外泛化能力")
        elif oos_ret > 0:
            print("  ⚠ OOS 仍正收益但衰减较大，存在过拟合风险")
        else:
            print("  ✗ OOS 亏损，策略可能对 IS 数据过拟合")


# ════════════════════════════════════════════════════════════════════════════
# 任务 2：多品种
# ════════════════════════════════════════════════════════════════════════════

def task2_multi_symbol() -> None:
    print("\n" + "█"*70)
    print("  任务 2：多品种测试（ETH / SOL / BNB）")
    print("  相同参数、相同策略，观察是否在其他品种上仍有正期望")
    print("█"*70)

    # ETH 价格约为 BTC 的 1/30，ATR 相对更大；SOS/ZD 距离、止损倍数保持不变
    symbols = ["ETHUSDT", "SOLUSDT", "BNBUSDT"]
    all_rows = []

    # BTC 基准（同 IS 数据）
    res_btc = run_B_only(CONFIG, "BTC 基准", end_ts_ms=None)
    if "MTF" in res_btc: all_rows.append(res_btc["MTF"])

    for sym in symbols:
        cfg_sym = {**CONFIG, "symbol": sym}
        res = run_B_only(cfg_sym, sym, end_ts_ms=None)
        if "MTF" in res:  all_rows.append(res["MTF"])

    _summary_table(all_rows, "多品种 B(MTF) 对比（同参数）")

    # 分析
    winners = [r for r in all_rows if r[1] > 0]
    print(f"\n  {len(winners)}/{len(all_rows)} 个品种正收益")
    wrs = [r[5] for r in all_rows]
    if wrs:
        print(f"  胜率范围: {min(wrs):.0f}% ~ {max(wrs):.0f}%（BTC IS 基准 {res_btc.get('MTF', (None,None,None,None,None,0))[5]:.0f}%）")
    if len(winners) >= len(all_rows) * 0.75:
        print("  ✓ 75%+ 品种正收益，策略有跨品种普适性")
    elif len(winners) >= 2:
        print("  ⚠ 多数品种正收益，但不全——存在品种适配差异")
    else:
        print("  ✗ 多数品种亏损，BTC 结果可能是品种特有（过拟合）")


# ════════════════════════════════════════════════════════════════════════════
# 任务 3：EXIT 延迟前视量化（BTC IS 数据）
# ════════════════════════════════════════════════════════════════════════════

def task3_exit_bias() -> None:
    """Compare B(MTF) with exit_lag=0 vs exit_lag=la_conf_lag_b on the same live run."""
    lag_b = CONFIG.get("la_conf_lag_b", 5)
    print("\n" + "█"*70)
    print("  任务 3：EXIT 前视偏差量化（B 版本出场延迟）")
    print("  A：BSP 出场检查 bar t（exit_lag=0，全量 chanpy 仍有结构前视）")
    print(f"  B：BSP 出场检查 bar t - {lag_b}（与入场确认延迟对称）")
    print("█"*70)

    res0 = run_B_only(CONFIG, "出场无延迟", end_ts_ms=None, exit_lag=0)
    res1 = run_B_only(CONFIG, f"出场延迟{lag_b}根", end_ts_ms=None, exit_lag=lag_b)
    if "MTF" not in res0 or "MTF" not in res1:
        print("  ⚠ 未能完成对比（数据或回测失败）")
        return

    _, ret0, mdd0, sh0, n0, wr0, rr0 = res0["MTF"]
    _, ret1, mdd1, sh1, n1, wr1, rr1 = res1["MTF"]
    print(f"\n  exit_lag=0     : 收益 {ret0:+.1f}%  MaxDD {mdd0:.1f}%  "
          f"Sharpe {sh0:.2f}  笔数 {n0}  胜率 {wr0:.0f}%  盈亏比 {rr0:.2f}")
    print(f"  exit_lag={lag_b}   : 收益 {ret1:+.1f}%  MaxDD {mdd1:.1f}%  "
          f"Sharpe {sh1:.2f}  笔数 {n1}  胜率 {wr1:.0f}%  盈亏比 {rr1:.2f}")
    ret_diff = ret1 - ret0
    print(f"\n  EXIT 延迟影响: 收益变化 {ret_diff:+.1f}ppt")
    if abs(ret_diff) < 5:
        print("  ✓ EXIT 延迟影响较小（< 5ppt）")
    else:
        print("  ⚠ EXIT 延迟影响较大，说明 BSP 出场时点对结果敏感")


# ════════════════════════════════════════════════════════════════════════════
# 主入口
# ════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n" + "█"*70)
    print("  Chan BSP B(MTF) 策略：三项泛化性验证")
    print("█"*70)

    task3_exit_bias()    # 最快，不需要额外数据拉取
    task1_walkforward()  # 中等，需要拉一份额外的历史数据
    task2_multi_symbol() # 最慢，需要拉 3 份额外数据

    print("\n\n" + "█"*70)
    print("  验证完成")
    print("█"*70)
