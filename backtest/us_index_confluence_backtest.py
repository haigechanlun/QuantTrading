"""
us_index_confluence_backtest.py
================================
美股指数 × 日线动量共振 × 15m 缠论 BSP 回测

核心思路（与 4h_momentum_confluence_backtest.py 同构）
-------------------------------------------------------
现有系统：15m BSP 入场 + 1H MTF 趋势门控
本脚本：在入场时额外查询日线动量质量，根据共振信号数量调整仓位乘数

与加密版的关键差异
------------------
  - 数据源      : Yahoo Finance（美股无 Binance，使用 ^GSPC / ^NDX / ^RUT 等符号）
  - 动量周期    : 日线（Daily），而非加密版的 4H
                  美股每天约 26 根 15m bar；日线是"中期节奏"的自然上级
  - 年化因子    : √252（交易日），而非加密版的 √(252×6)（每天6根4H）
  - 数据深度    : 15m 约 60 个交易日（Yahoo 限制）；1H 约 3 年；日线 10 年+
  - Bear streak : 以 1H bar 计，美股每天约 6.5 根（vs 加密 24 根）

日线动量信号（窗口由 D1_CFG 控制，当前设置）：
    v11-like : momentum_window(20)交易日收益率 > 0  AND  收盘 > MA(60)
    v12-like : 收盘 > 过去 donchian_window(20) 交易日高点（Donchian 向上突破）
    v13-like : vol 调整动量得分 > v13_score_min_thr(0.0)（日收益率/日波动率，年化 √252）

多空仓位乘数设计
----------------
    多头 S3 信号 →  固定 2.0×
    多头 S2     →  固定 1.2×
    空头 S3 信号 →  自适应：连续 BEAR 1H bar < 26 根(≈4交易日) → 1.0×
                             连续 BEAR 1H bar ≥ 65 根(≈10交易日) → 1.5×
    空头 S2/S1/S0 →  1.0×
    多头 S1/S0    →  1.0×

支持品种（Yahoo Finance 符号）
-------------------------------
    ^GSPC  — S&P 500
    ^NDX   — NASDAQ 100
    ^RUT   — Russell 2000
    ^DJI   — Dow Jones 30
    (亦支持 ETF 如 SPY、QQQ，但流动性已在指数层面体现)

运行
----
    cd .
    python backtest/us_index_confluence_backtest.py               # 默认 ^GSPC
    python backtest/us_index_confluence_backtest.py --symbol ^NDX
    python backtest/us_index_confluence_backtest.py --all-symbols  # 批量跑多个指数
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import warnings
warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

import numpy as np
import pandas as pd

# ── 数据：Yahoo Finance（替代加密版的 Binance）─────────────────────────────
from data.yahoo_api import get_klines as _yahoo_get_klines   # noqa: E402

# ── 复用 run.py 的核心基础设施（与资产类型无关）────────────────────────────
from backtest.run import (          # noqa: E402
    build_features,
    precompute_upper_tf_ma,
    precompute_upper_tf_bsp,
    precompute_trading_tf_bsp,
    get_upper_bar_at,
    has_recent_bsp,
    ai_gate,
    try_load_ai,
    BacktestResult,
    _calc_size,
    _print_exit_breakdown,
    CONFIG as BASE_CONFIG,
)

# ═══════════════════════════════════════════════════════════════════════════════
# 配置
# ═══════════════════════════════════════════════════════════════════════════════

# 继承基线配置，针对美股指数覆盖
CONFIG = {**BASE_CONFIG}
CONFIG.update({
    "symbol":              "^GSPC",
    "trading_interval":    "15m",
    "upper_interval":      "1h",
    # Yahoo Finance 15m 约 60 交易日 ≈ 1500 根；1H 可到 ~3 年（5000 根）
    "n_trading_bars":      1500,
    "n_upper_bars":        3000,    # 1H 趋势，约 1.5 年历史
    # 上级趋势 MA（1H bar 基准）
    # 美股 6.5 1H/交易日：MA168≈26交易日(5周)  MA84≈13交易日  MA48≈7交易日
    "ma_long":             168,
    "ma_mid":              84,
    "ma_short":            48,
    # 多空均开放（指数下跌时也可做空 ETF/期货）
    "force_close_long_only_bear": False,
    # 仓位风险
    # 注意：美股指数 ATR 很小（S&P500 15m ATR ≈ 0.2-0.4%），远低于加密（1-3%）。
    # 若 risk_per_trade 过大，理论仓位会远超 max_notional_ratio，导致所有账户仓位
    # 都被截断到相同的最大值，使共振乘数失去区分效果。
    # 使用小 risk（0.2%）+ 小止损倍数（2×ATR）使理论仓位 ≤ 1.0× 余额，
    # 乘数 2.0× 才能有效地将共振版仓位提升到 ≤ 2.0×。
    "risk_per_trade":      0.002,   # 0.2%（小风险使仓位在 max_notional 截断以内）
    "stop_loss_atr":       2.0,     # 2×ATR 止损（比加密版 3× 稍紧，适配指数低波动率）
    "take_profit_atr":     5.0,     # 5×ATR 止盈（2.5:1 盈亏比）
    "max_notional_ratio":  5.0,     # 最大名义/余额 5×（极端保护上限，正常不触发）
    "initial_balance":     10_000.0,
    # 费率（指数 ETF/CFD spread + 手续费约 0.005-0.01%）
    "fee_rate":            0.0001,
    "slippage_pct":        0.0002,
    # 追踪止损参数（必须覆盖 BASE_CONFIG 的加密专用值）
    # BASE_CONFIG trail_trigger=0.12（12%），而 S&P500 15m TP 仅 5×ATR≈1.5%，
    # 追踪止损永远无法激活 → 覆盖为合理值：
    #   trail_trigger=0.01（1%盈利激活）适配低 ATR 的指数环境
    #   trail_pct=0.004（0.4% 峰值回撤触发），trail_min_lock=0.003（锁住0.3%）
    "trail_trigger":       0.010,
    "trail_pct":           0.004,
    "trail_min_lock":      0.003,
})

# 日线动量共振参数（D1_CFG，对应加密版的 H4_CFG）
D1_CFG = {
    "n_d1_bars":          500,     # 日线数据量：约 2 年历史，满足 MA60 预热 + 足够动量历史
    "momentum_window":    20,      # 20 交易日 ≈ 1 个月收益率
    "ma_window":          60,      # 60 日均线（标准中期趋势过滤）
    "donchian_window":    20,      # 20 日高低点（月度 Donchian 通道）
    "vol_window":         20,      # 20 日波动率（与 momentum_window 对齐）
    "v13_score_min_thr":  0.0,     # vol 调整动量 > 0 即可（与 Quantiacs v13 保持一致）
    # 多头乘数：固定（指数上升趋势长，S3 集中在趋势启动初期）
    "long_mult_3":        2.0,
    "long_mult_2":        1.2,
    "long_mult_1":        1.0,
    "long_mult_0":        1.0,
    # 空头乘数：S3 自适应（指数强上升偏差，做空须审慎）；S0/S1/S2 固定 1.0×
    "short_mult_3":       1.5,
    "short_mult_2":       1.0,
    "short_mult_1":       1.0,
    "short_mult_0":       1.0,
    # 空头 S3 自适应参数（以 1H bar 计，美股 6.5 根/交易日）
    #   bear_streak < 26  → S3 退回 1.0×（< 4 交易日，浅调整）
    #   bear_streak ≥ 65  → S3 满 short_mult_3×（≥ 10 交易日，深跌确认）
    "bear_streak_min":    26,
    "bear_streak_full":   65,
}

# ── 1H 模式配置（放在 D1_CFG 附近，便于统一查阅）─────────────────────────────
# 使用日线作为上级趋势门控，可以跑 ~3 年历史
# 美股日线 regime 用标准 MA200/MA50/MA20 代替 1H MA168/84/48
_CONFIG_1H = {
    **CONFIG,
    "trading_interval": "1h",
    "upper_interval":   "1d",
    "n_trading_bars":   5000,    # Yahoo 1H 约 3 年
    "n_upper_bars":     1500,    # 日线 1500 根 ≈ 6 年（MA200 预热充裕）
    # 日线 MA 趋势门控（标准美股技术分析节点）
    "ma_long":          200,     # 200日均线（BULL 阈值：price > MA200）
    "ma_mid":           50,      # 50日均线（SUB_BULL 阈值）
    "ma_short":         20,      # 20日均线（CAUTION/BEAR 分界）
    # BSP 冷静期：上级周期是日线，12根=12交易日≈2.5周，太长；改为3个交易日
    "bsp_cooldown":     3,
    # 追踪止损：1H 模式 ATR≈0.5%，TP=2.5%，trail_trigger 同样需要适配
    "trail_trigger":    0.015,
    "trail_pct":        0.005,
    "trail_min_lock":   0.004,
}

_D1_CFG_1H = {
    **D1_CFG,
    "n_d1_bars":    1000,    # 日线 1000 根 ≈ 4 年（动量共振信号计算历史充足）
    # 日线参数不变：momentum_window=20(1月), ma=60(3月), donchian=20(1月)
    #
    # ⚠️  bear_streak 单位修正：
    # 15m 模式 upper=1H → bear_streak_min=26 ≈ 4 交易日 (26/6.5)
    # 1H  模式 upper=1D → bear_streak 计数的是日线 bar，须换算：
    #   目标: min=4交易日 / full=10交易日 → 直接用日线 bar 数
    "bear_streak_min":  4,   # < 4 交易日 → S3退回1.0×（浅调整不加仓）
    "bear_streak_full": 10,  # ≥ 10 交易日 → S3满short_mult_3×（一周以上持续熊市）
}

# ═══════════════════════════════════════════════════════════════════════════════
# 数据加载（Yahoo Finance 替代 Binance）
# ═══════════════════════════════════════════════════════════════════════════════

def load_yahoo_klines(symbol: str, interval: str, limit: int) -> pd.DataFrame:
    """
    从 Yahoo Finance 获取 K 线，格式与 run.py load_klines 一致（DatetimeIndex）。

    支持美股指数符号（^GSPC / ^NDX / ^RUT / ^DJI）及 ETF 符号（SPY / QQQ 等）。
    注意：Yahoo 15m 数据最多约 60 交易日；1h 约 3 年；1d 10 年以上。
    """
    df = _yahoo_get_klines(symbol, interval, limit)
    if df is None or df.empty:
        raise RuntimeError(f"Yahoo Finance 无法获取 {symbol}/{interval} 数据")

    # Yahoo 返回 UTC naive DatetimeIndex，与 run.py 预期格式一致
    if not isinstance(df.index, pd.DatetimeIndex):
        df = df.set_index("time")

    print(f"    [Yahoo] {symbol}/{interval}: {len(df)} 根  "
          f"{df.index[0].strftime('%Y-%m-%d')} → {df.index[-1].strftime('%Y-%m-%d')}")
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# 日线动量共振信号计算（对应加密版 compute_4h_signals）
# ═══════════════════════════════════════════════════════════════════════════════

def compute_d1_signals(df_d1: pd.DataFrame, cfg_d1: dict) -> pd.DataFrame:
    """
    在日线 K 线上预计算多头 & 空头三层动量信号。

    无前视偏差：所有信号使用 shift(1)（前一个已收盘日）作为依据。

    多头信号（做多的日线质量加成）
    ────────────────────────────
    v11_long : momentum_window 日收益率 > 0  AND  收盘 > MA(ma_window)
    v12_long : 收盘 > 过去 donchian_window 日收盘高点（向上突破）
    v13_long : vol 调整动量得分 > +v13_score_min_thr（日收益率/年化日波动率）

    空头信号（完全镜像）
    ────────────────────
    v11_short: momentum_window 日收益率 < 0  AND  收盘 < MA(ma_window)
    v12_short: 收盘 < 过去 donchian_window 日收盘低点（向下跌破）
    v13_short: vol 调整动量得分 < -v13_score_min_thr

    年化因子：√252（日线，美股交易日数）
    与加密版 √(252×6) 的差异：加密 4H 每天 6 根，日线每天 1 根。
    """
    w_mom = cfg_d1["momentum_window"]
    w_ma  = cfg_d1["ma_window"]
    w_don = cfg_d1["donchian_window"]
    w_vol = cfg_d1["vol_window"]
    thr   = cfg_d1["v13_score_min_thr"]

    c  = df_d1["close"].copy()
    df = df_d1.copy()

    # ── 公共预算 ──────────────────────────────────────────────────────────
    # shift(2)：跳过最近1日，用 [t-2] 开始的窗口计算，避免微观反转噪声
    raw_ret = c.shift(2) / c.shift(2 + w_mom) - 1.0
    ma_w    = c.shift(1).rolling(w_ma, min_periods=w_ma).mean()
    log_ret = np.log(c).diff()
    # 年化因子：√252（日线），对应加密版的 √(252×6)
    vol_score = (
        log_ret.shift(1)
        .rolling(w_vol, min_periods=w_vol)
        .std() * np.sqrt(252)
    ).clip(lower=0.01)   # 指数波动率不如加密大，下限调低至 1%（加密版 5%）
    score = (raw_ret / vol_score).clip(-10, 10)

    donchian_high = c.shift(2).rolling(w_don, min_periods=w_don).max()
    donchian_low  = c.shift(2).rolling(w_don, min_periods=w_don).min()

    # ── 多头信号 ──────────────────────────────────────────────────────────
    df["v11_long"] = (raw_ret > 0)  & (c.shift(1) > ma_w)   # 动量向上 + 价格在MA上方
    df["v12_long"] = c.shift(1) > donchian_high              # 突破月度高点
    df["v13_long"] = score > thr                             # 平稳上涨（Sharpe-like 正值）

    # ── 空头信号（完全镜像） ──────────────────────────────────────────────
    df["v11_short"] = (raw_ret < 0)  & (c.shift(1) < ma_w)
    df["v12_short"] = c.shift(1) < donchian_low
    df["v13_short"] = score < -thr

    # ── 共振计数与乘数 ─────────────────────────────────────────────────────
    df["n_long_signals"]  = (
        df["v11_long"].astype(int) + df["v12_long"].astype(int) + df["v13_long"].astype(int)
    )
    df["n_short_signals"] = (
        df["v11_short"].astype(int) + df["v12_short"].astype(int) + df["v13_short"].astype(int)
    )

    long_mult_map  = {3: cfg_d1["long_mult_3"],  2: cfg_d1["long_mult_2"],
                      1: cfg_d1["long_mult_1"],  0: cfg_d1["long_mult_0"]}
    short_mult_map = {3: cfg_d1["short_mult_3"], 2: cfg_d1["short_mult_2"],
                      1: cfg_d1["short_mult_1"], 0: cfg_d1["short_mult_0"]}
    df["long_multiplier"]  = df["n_long_signals"].map(long_mult_map)
    df["short_multiplier"] = df["n_short_signals"].map(short_mult_map)

    n_valid = len(df)
    print("[D1] 多头信号共振分布:")
    for sig_n in range(4):
        cnt  = int((df["n_long_signals"] == sig_n).sum())
        mult = long_mult_map[sig_n]
        print(f"     {sig_n} 信号 ({mult:.1f}×): {cnt} 根日线 bar  ({cnt/n_valid:.1%})")
    print("[D1] 空头信号共振分布:")
    for sig_n in range(4):
        cnt  = int((df["n_short_signals"] == sig_n).sum())
        mult = short_mult_map[sig_n]
        print(f"     {sig_n} 信号 ({mult:.1f}×): {cnt} 根日线 bar  ({cnt/n_valid:.1%})")

    return df


def get_d1_bar_info(ts: pd.Timestamp,
                    df_d1_signals: pd.DataFrame) -> tuple[float, float, int, int]:
    """
    给定交易 bar 时间戳，查询最近已收盘日线 bar 的信号信息。
    O(log n) searchsorted；历史不足或 NaN 时返回默认值 (1.0, 1.0, 0, 0)。

    Returns
    -------
    (long_mult, short_mult, n_long_signals, n_short_signals)
    """
    pos = df_d1_signals.index.searchsorted(ts, side="left") - 1
    if pos < 0:
        return 1.0, 1.0, 0, 0
    row = df_d1_signals.iloc[pos]
    lm = row.get("long_multiplier",  1.0)
    sm = row.get("short_multiplier", 1.0)
    nl = row.get("n_long_signals",   0)
    ns = row.get("n_short_signals",  0)
    lm = float(lm) if not pd.isna(lm) else 1.0
    sm = float(sm) if not pd.isna(sm) else 1.0
    nl = int(nl)   if not pd.isna(nl) else 0
    ns = int(ns)   if not pd.isna(ns) else 0
    return lm, sm, nl, ns


# ═══════════════════════════════════════════════════════════════════════════════
# 自适应趋势深度（与加密版完全相同，复用逻辑）
# ═══════════════════════════════════════════════════════════════════════════════

def precompute_streak(df_upper: pd.DataFrame,
                      target_regimes) -> np.ndarray:
    """
    预计算每根上级周期 bar 截至当前的连续目标 regime 持续根数。
    无前视偏差：streak[i] 仅由 regime[0..i] 决定。
    适用于任意上级周期（1H/1D/...），df_upper 须已包含 'regime' 列。
    """
    if isinstance(target_regimes, str):
        target_regimes = {target_regimes}
    else:
        target_regimes = set(target_regimes)

    regime_arr = df_upper.get("regime", pd.Series(["UNKNOWN"] * len(df_upper))).values
    streak = np.zeros(len(regime_arr), dtype=int)
    for i in range(len(regime_arr)):
        if str(regime_arr[i]) in target_regimes:
            streak[i] = streak[i - 1] + 1 if i > 0 else 1
    return streak


def adaptive_mult_by_streak(raw_mult: float, n_sig: int, streak: int,
                             streak_min: int, streak_full: int,
                             max_mult: float) -> float:
    """S3 信号的自适应乘数，streak < min 返回 1.0×，>= full 返回 max_mult×，中间线性插值。"""
    if n_sig < 3:
        return raw_mult
    confidence = min(max(streak - streak_min, 0) / max(streak_full - streak_min, 1), 1.0)
    return 1.0 + (max_mult - 1.0) * confidence


# ═══════════════════════════════════════════════════════════════════════════════
# 主回测
# ═══════════════════════════════════════════════════════════════════════════════

def run_us_confluence_backtest(cfg: dict, cfg_d1: dict):
    sym = cfg["symbol"]
    ti  = cfg["trading_interval"]
    ui  = cfg["upper_interval"]
    print("\n" + "=" * 70)
    print(f"  美股指数 日线动量共振 × {ti} 缠论 BSP 回测  {sym}")
    print("=" * 70)

    # ── 1. 加载数据 ──────────────────────────────────────────────────────
    print(f"\n[1] 加载 {cfg['trading_interval']} K线 ({cfg['n_trading_bars']} 根)...")
    df_trade = load_yahoo_klines(sym, cfg["trading_interval"], cfg["n_trading_bars"])

    print(f"\n[2] 加载 {cfg['upper_interval']} K线 ({cfg['n_upper_bars']} 根)...")
    df_upper = load_yahoo_klines(sym, cfg["upper_interval"], cfg["n_upper_bars"])

    # 日线动量数据：15m 模式需独立拉取；1H 模式 upper 本身就是日线，直接复用尾部
    if ui == "1d":
        # 1H 模式：df_upper 已经是日线，取最近 n_d1_bars 根即可，避免重复 API 调用
        print(f"\n[3] 复用日线 K线 (取 df_upper 末 {cfg_d1['n_d1_bars']} 根，节省 API 请求)...")
        df_d1 = df_upper.tail(cfg_d1["n_d1_bars"]).copy()
        print(f"    [复用] {sym}/1d: {len(df_d1)} 根  "
              f"{df_d1.index[0].strftime('%Y-%m-%d')} → {df_d1.index[-1].strftime('%Y-%m-%d')}")
    else:
        print(f"\n[3] 加载日线 K线 ({cfg_d1['n_d1_bars']} 根)...")
        df_d1 = load_yahoo_klines(sym, "1d", cfg_d1["n_d1_bars"])

    # ── 2. 特征计算 ──────────────────────────────────────────────────────
    print(f"\n[4] 计算 {ti} 特征指标 (ATR / EMA / RSI)...")
    df_feat = build_features(df_trade)

    print(f"[5] 预计算 {ui} MA 趋势门控...")
    df_upper = precompute_upper_tf_ma(df_upper, cfg)

    print(f"[6] 预计算 {ui} chanpy BSP 信号（上级出场/冷静期）...")
    bsp_signals = precompute_upper_tf_bsp(df_upper, ui)

    print(f"[6b] 预计算 {ti} chanpy BSP 信号（入场主信号）...")
    bsp_15m = precompute_trading_tf_bsp(df_feat, ti)

    print("[7] 计算日线动量共振信号（多头 + 空头）...")
    df_d1_signals = compute_d1_signals(df_d1, cfg_d1)

    # 上级周期每天 bar 数：1H 模式 upper=日线→1根/天；15m 模式 upper=1H→6.5根/天
    upper_bars_per_day = 1.0 if ui == "1d" else 6.5
    streak_label = f"{ui} 连续 BEAR"
    print(f"[7b] 预计算 {streak_label} 持续根数（空头 S3 自适应乘数）...")
    bear_streak_arr = precompute_streak(df_upper, "BEAR")
    s_min  = cfg_d1["bear_streak_min"]
    s_full = cfg_d1["bear_streak_full"]
    total_ub = len(bear_streak_arr)
    n_no_bear = int((bear_streak_arr == 0).sum())
    n_shallow = int(((bear_streak_arr > 0) & (bear_streak_arr < s_min)).sum())
    n_partial = int(((bear_streak_arr >= s_min) & (bear_streak_arr < s_full)).sum())
    n_deep    = int((bear_streak_arr >= s_full).sum())
    print(f"     非BEAR                   : {n_no_bear:>5} 根 ({n_no_bear/total_ub:.1%})  → S3空头 1.0×")
    print(f"     浅BEAR(<{s_min}根≈{s_min/upper_bars_per_day:.0f}日): {n_shallow:>5} 根 ({n_shallow/total_ub:.1%})  → S3空头 1.0×")
    print(f"     过渡({s_min}-{s_full}根≈{s_min/upper_bars_per_day:.0f}-{s_full/upper_bars_per_day:.0f}日): {n_partial:>5} 根 ({n_partial/total_ub:.1%})  → S3空头线性插值")
    print(f"     深BEAR(≥{s_full}根≈{s_full/upper_bars_per_day:.0f}日) : {n_deep:>5} 根 ({n_deep/total_ub:.1%})  → S3空头 {cfg_d1['short_mult_3']:.1f}×")

    # ── Regime 分布（方便诊断信号频率）────────────────────────────────────
    rc = df_upper["regime"].value_counts()
    total_ub_bars = len(df_upper)
    _allow_caution = cfg.get("allow_caution_long", False)
    print(f"\n[7c] 上级周期 regime 分布（共 {total_ub_bars} 根 {ui} bar）:")
    for r in ("BULL", "SUB_BULL", "CAUTION", "BEAR", "UNKNOWN"):
        n = int(rc.get(r, 0))
        flag = ""
        if r in ("BULL", "SUB_BULL"):
            flag = "← 允许做多"
        elif r == "CAUTION":
            flag = "← 允许做多" if _allow_caution else "← 禁止（--allow-caution 开启）"
        elif r == "BEAR":
            flag = "← 允许做空"
        print(f"     {r:<10}: {n:5d} 根 ({n/total_ub_bars:.1%})  {flag}")
    allow_long_pct = sum(int(rc.get(r, 0)) for r in (
        ("BULL", "SUB_BULL", "CAUTION") if _allow_caution else ("BULL", "SUB_BULL")
    )) / total_ub_bars
    print(f"     → 允许做多比例: {allow_long_pct:.1%}，"
          f"最大可执行多头 BSP: {int(len(bsp_15m) * allow_long_pct)} 个（估算）")

    predict_fn = try_load_ai() if cfg.get("use_ai") else None

    # ── 3. 初始化三个对比账户 ─────────────────────────────────────────────
    baseline   = BacktestResult("基线(BSP+MTF+追踪)",          cfg["initial_balance"])
    confluence = BacktestResult("D1共振版(多空各自×乘数)",       cfg["initial_balance"])
    ls_only    = BacktestResult("D1方向筛选版(方向不一致跳过)",   cfg["initial_balance"])

    def _fresh_state():
        return dict(
            long_cooldown_until=-1, short_cooldown_until=-1,
            long_peak=0.0, short_peak=0.0,
            trail_long_active=False, trail_short_active=False,
        )
    st_base = _fresh_state()
    st_conf = _fresh_state()
    st_ls   = _fresh_state()

    n    = len(df_feat)
    skip = 70

    def _run_bar(acct: BacktestResult, st: dict,
                 lmult: float, smult: float,
                 long_in_cd: bool, short_in_cd: bool,
                 price_: float, high_: float, low_: float, atr_: float,
                 bar_time_, regime_: str,
                 allow_long_: bool, allow_short_: bool,
                 upper_idx_: int, bsp_signals_,
                 bsp_now_: dict | None, ai_ok_: bool,
                 n_long_sig_: int, n_short_sig_: int,
                 cfg_: dict,
                 skip_long: bool = False, skip_short: bool = False):

        # ① 强制平仓（趋势反转）
        if acct.position:
            pos_dir = acct.position["direction"]
            if pos_dir == "short" and allow_long_:
                acct.close_position(price_, bar_time_, f"MTF强制平空({regime_})",
                                    cfg_["fee_rate"], cfg_["slippage_pct"])
                st["trail_short_active"] = False; st["short_peak"] = 0.0
            elif pos_dir == "long" and cfg_.get("force_close_long_only_bear") and regime_ == "BEAR":
                acct.close_position(price_, bar_time_, "BEAR强制平多",
                                    cfg_["fee_rate"], cfg_["slippage_pct"])
                st["trail_long_active"] = False; st["long_peak"] = 0.0

        # ② 1H BSP 触发冷静期 & 顺势平仓
        if upper_idx_ >= 0:
            if has_recent_bsp("sell", upper_idx_, bsp_signals_, cfg_["bsp_lookback"]):
                st["long_cooldown_until"] = upper_idx_ + cfg_["bsp_cooldown"]
                if acct.position and acct.position["direction"] == "long":
                    acct.close_position(price_, bar_time_, "1H BSP卖出平多",
                                        cfg_["fee_rate"], cfg_["slippage_pct"])
                    st["trail_long_active"] = False; st["long_peak"] = 0.0
            if has_recent_bsp("buy", upper_idx_, bsp_signals_, cfg_["bsp_lookback"]):
                st["short_cooldown_until"] = upper_idx_ + cfg_["bsp_cooldown"]
                if acct.position and acct.position["direction"] == "short":
                    acct.close_position(price_, bar_time_, "1H BSP买入平空",
                                        cfg_["fee_rate"], cfg_["slippage_pct"])
                    st["trail_short_active"] = False; st["short_peak"] = 0.0

        # ③ 追踪止损（多头）
        if acct.position and acct.position["direction"] == "long":
            pos = acct.position
            if price_ > st["long_peak"]: st["long_peak"] = price_
            if not st["trail_long_active"] and st["long_peak"] > pos["entry_price"] * (1 + cfg_["trail_trigger"]):
                st["trail_long_active"] = True
            if st["trail_long_active"]:
                trail_s = max(st["long_peak"] * (1 - cfg_["trail_pct"]),
                              pos["entry_price"] * (1 + cfg_["trail_min_lock"]))
                if low_ <= trail_s:
                    acct.close_position(trail_s, bar_time_, "多头追踪止损",
                                        cfg_["fee_rate"], cfg_["slippage_pct"])
                    st["trail_long_active"] = False; st["long_peak"] = 0.0

        # ④ 追踪止损（空头，对称逻辑）
        if acct.position and acct.position["direction"] == "short":
            pos = acct.position
            if st["short_peak"] == 0.0 or price_ < st["short_peak"]:
                st["short_peak"] = price_
            if not st["trail_short_active"] and st["short_peak"] < pos["entry_price"] * (1 - cfg_["trail_trigger"]):
                st["trail_short_active"] = True
            if st["trail_short_active"]:
                trail_s = min(st["short_peak"] * (1 + cfg_["trail_pct"]),
                              pos["entry_price"] * (1 - cfg_["trail_min_lock"]))
                if high_ >= trail_s:
                    acct.close_position(trail_s, bar_time_, "空头追踪止损",
                                        cfg_["fee_rate"], cfg_["slippage_pct"])
                    st["trail_short_active"] = False; st["short_peak"] = 0.0

        # ⑤ 标准止盈止损
        if acct.position:
            pos = acct.position
            if pos["direction"] == "long":
                if low_ <= pos["stop"]:
                    acct.close_position(pos["stop"], bar_time_, "止损",
                                        cfg_["fee_rate"], cfg_["slippage_pct"])
                    st["trail_long_active"] = False; st["long_peak"] = 0.0
                elif high_ >= pos["tp"]:
                    acct.close_position(pos["tp"], bar_time_, "止盈",
                                        cfg_["fee_rate"], cfg_["slippage_pct"])
                    st["trail_long_active"] = False; st["long_peak"] = 0.0
            elif pos["direction"] == "short":
                if high_ >= pos["stop"]:
                    acct.close_position(pos["stop"], bar_time_, "止损",
                                        cfg_["fee_rate"], cfg_["slippage_pct"])
                    st["trail_short_active"] = False; st["short_peak"] = 0.0
                elif low_ <= pos["tp"]:
                    acct.close_position(pos["tp"], bar_time_, "止盈",
                                        cfg_["fee_rate"], cfg_["slippage_pct"])
                    st["trail_short_active"] = False; st["short_peak"] = 0.0

        # ⑥ 开仓（BSP 主信号 + AI + MTF + 冷静期 + D1 方向乘数）
        if not acct.position and bsp_now_ is not None and ai_ok_:
            bsp_dir = bsp_now_["direction"]
            mnr     = cfg_.get("max_notional_ratio", 1.0)
            if bsp_dir == "buy" and allow_long_ and not long_in_cd and not skip_long:
                eff_risk = min(cfg_["risk_per_trade"] * lmult, 0.15)
                stop = price_ - atr_ * cfg_["stop_loss_atr"]
                tp   = price_ + atr_ * cfg_["take_profit_atr"]
                size = _calc_size(acct.balance, eff_risk, price_, stop, mnr)
                acct.open_position("long", price_, size, stop, tp, bar_time_,
                                   f"BSP{bsp_now_['type']}做多 D1long×{lmult:.1f}(S{n_long_sig_})",
                                   cfg_["fee_rate"], cfg_["slippage_pct"])
                st["trail_long_active"] = False; st["long_peak"] = price_
            elif bsp_dir == "sell" and allow_short_ and not short_in_cd and not skip_short:
                eff_risk = min(cfg_["risk_per_trade"] * smult, 0.15)
                stop = price_ + atr_ * cfg_["stop_loss_atr"]
                tp   = price_ - atr_ * cfg_["take_profit_atr"]
                size = _calc_size(acct.balance, eff_risk, price_, stop, mnr)
                acct.open_position("short", price_, size, stop, tp, bar_time_,
                                   f"BSP{bsp_now_['type']}做空 D1short×{smult:.1f}(S{n_short_sig_})",
                                   cfg_["fee_rate"], cfg_["slippage_pct"])
                st["trail_short_active"] = False; st["short_peak"] = price_

    # ── 日线数据覆盖度检查 ───────────────────────────────────────────────────
    d1_bars_count   = len(df_d1)
    # 回测区间近似交易日数（日历天 × 5/7，仅用于覆盖度估算）
    trading_days_span = int((df_feat.index[-1] - df_feat.index[0]).days * 5 / 7)
    if d1_bars_count < trading_days_span * 0.95:
        print(f"\n  [警告] 日线数据仅 {d1_bars_count} 根，{ti} 回测区间约 {trading_days_span} 个交易日。"
              f"建议将 n_d1_bars 调高至 {int(trading_days_span * 1.1)} 以上。")

    print(f"\n[8] Bar-by-bar 回测（{n} 根 {cfg['trading_interval']} K线）...")

    # 预缓存 cfg_d1 常用值，避免热循环中重复 dict 查询
    _bear_s_min  = cfg_d1["bear_streak_min"]
    _bear_s_full = cfg_d1["bear_streak_full"]
    _short_max   = cfg_d1["short_mult_3"]

    for i in range(skip, n):
        row      = df_feat.iloc[i]
        bar_time = df_feat.index[i]
        price    = float(row["close"])
        high     = float(row["high"])
        low      = float(row["low"])
        atr      = float(row["atr"]) if not pd.isna(row["atr"]) else price * 0.003

        # ── 1H 趋势门控 ───────────────────────────────────────────────
        ub = get_upper_bar_at(bar_time, df_upper)
        if ub is None:
            regime     = "UNKNOWN"
            allow_long = allow_short = False
        else:
            regime      = str(ub.get("regime", "UNKNOWN"))
            # allow_caution=True：允许 CAUTION（MA20<price<MA50）区回调做多，提高信号频率
            # allow_caution=False（默认）：仅 BULL/SUB_BULL 做多，噪声更少
            allow_long  = regime in ("BULL", "SUB_BULL") or (_allow_caution and regime == "CAUTION")
            # 仅 BEAR 区间允许做空（美股指数强上升偏差，CAUTION 区不做空）
            allow_short = regime == "BEAR"

        upper_idx = df_upper.index.searchsorted(bar_time, side="right") - 1

        long_cd_base  = upper_idx < st_base["long_cooldown_until"]
        long_cd_conf  = upper_idx < st_conf["long_cooldown_until"]
        long_cd_ls    = upper_idx < st_ls["long_cooldown_until"]
        short_cd_base = upper_idx < st_base["short_cooldown_until"]
        short_cd_conf = upper_idx < st_conf["short_cooldown_until"]
        short_cd_ls   = upper_idx < st_ls["short_cooldown_until"]

        bsp_now = bsp_15m.get(i)
        ai_ok   = ai_gate(predict_fn, df_feat, i, cfg,
                          bsp_now["direction"] if bsp_now else "buy")

        # 查询日线动量信号
        long_mult_raw, short_mult_raw, n_long_sig, n_short_sig = get_d1_bar_info(
            bar_time, df_d1_signals
        )

        # 多头：固定乘数
        long_mult = long_mult_raw
        # 空头：S3 自适应（连续 BEAR 时间越长，乘数越高）
        bear_streak = int(bear_streak_arr[upper_idx]) if 0 <= upper_idx < len(bear_streak_arr) else 0
        short_mult  = adaptive_mult_by_streak(short_mult_raw, n_short_sig, bear_streak,
                                              _bear_s_min, _bear_s_full, _short_max)

        long_skip_ls  = (n_short_sig >= 3)   # 最强空头共振时跳过做多
        short_skip_ls = (n_long_sig  >= 3)   # 最强多头共振时跳过做空

        ctx = dict(price_=price, high_=high, low_=low, atr_=atr,
                   bar_time_=bar_time, regime_=regime,
                   allow_long_=allow_long, allow_short_=allow_short,
                   upper_idx_=upper_idx, bsp_signals_=bsp_signals,
                   bsp_now_=bsp_now, ai_ok_=ai_ok,
                   n_long_sig_=n_long_sig, n_short_sig_=n_short_sig,
                   cfg_=cfg)

        _run_bar(baseline,   st_base, 1.0,      1.0,         long_cd_base, short_cd_base, **ctx)
        _run_bar(confluence, st_conf, long_mult, short_mult,  long_cd_conf, short_cd_conf, **ctx)
        _run_bar(ls_only,    st_ls,   long_mult, short_mult,  long_cd_ls,   short_cd_ls,   **ctx,
                 skip_long=long_skip_ls, skip_short=short_skip_ls)

        baseline.mark_bar(price)
        confluence.mark_bar(price)
        ls_only.mark_bar(price)

    # ── 强制平仓末尾持仓 ──────────────────────────────────────────────────
    final_price = float(df_feat.iloc[-1]["close"])
    final_time  = df_feat.index[-1]
    for acct in (baseline, confluence, ls_only):
        if acct.position:
            acct.close_position(final_price, final_time, "回测结束强制平仓",
                                cfg["fee_rate"], cfg["slippage_pct"])

    # ── 结果汇报 ──────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print(f"回测结果对比（{sym}  日线动量共振验证）")
    print("=" * 70)
    print(f"  {'策略':<40} {'收益率':>8} {'最终资金':>12} {'交易数':>6} "
          f"{'胜率':>6} {'盈亏比':>6} {'MaxDD':>7} {'Sharpe':>7}")
    print("  " + "-" * 72)
    for acct in (baseline, confluence, ls_only):
        s = acct.summary()
        if "error" in s:
            print(f"  {s['name']:<40} {s['error']}")
        else:
            print(f"  {s['name']:<40} "
                  f"{s['total_return']:>+7.1f}%  "
                  f"${s['final_balance']:>10,.0f}  "
                  f"{s['n_trades']:>6}  "
                  f"{s['win_rate']:>5.0f}%  "
                  f"{s['avg_win_loss_ratio']:>5.2f}  "
                  f"{s['max_drawdown']:>6.1f}%  "
                  f"{s['sharpe_ratio']:>6.2f}")
    print("=" * 70)

    # ── 信号强度分层分析 ─────────────────────────────────────────────────
    print(f"\n── D1 信号强度分层分析（confluence 账户，多空 × S0-S3）──")
    _sig_re = re.compile(r'\(S(\d)\)')
    for direction, dir_key in [("多头", "long"), ("空头", "short")]:
        dir_trades = [t for t in confluence.trades if t.get("direction") == dir_key]
        if not dir_trades:
            print(f"  {direction}: 无交易")
            continue
        wins_all = [t for t in dir_trades if t["pnl"] > 0]
        pnl_all  = sum(t["pnl"] for t in dir_trades)
        wr_all   = len(wins_all) / len(dir_trades) * 100
        print(f"  [{direction}] 合计 {len(dir_trades)} 笔  胜率={wr_all:.0f}%  总PnL=${pnl_all:>+8.0f}")
        _parsed = []
        for t in dir_trades:
            m = _sig_re.search(t.get("entry_reason", ""))
            _parsed.append((t, int(m.group(1)) if m else -1))
        for n_sig in range(4):
            sig_trades = [t for t, sig in _parsed if sig == n_sig]
            if not sig_trades:
                continue
            wins = [t for t in sig_trades if t["pnl"] > 0]
            pnl  = sum(t["pnl"] for t in sig_trades)
            wr   = len(wins) / len(sig_trades) * 100
            avg  = pnl / len(sig_trades)
            print(f"    S{n_sig} ({len(sig_trades):>3}笔) 胜率={wr:>4.0f}%  "
                  f"总PnL=${pnl:>+8.0f}  均PnL=${avg:>+7.0f}")

    print("\n── 基线 出场分析 ──")
    _print_exit_breakdown(baseline)
    print("\n── D1共振版 出场分析 ──")
    _print_exit_breakdown(confluence)
    print("\n── D1方向筛选版 出场分析 ──")
    _print_exit_breakdown(ls_only)

    return baseline, confluence, ls_only


# ═══════════════════════════════════════════════════════════════════════════════
# 入口
# ═══════════════════════════════════════════════════════════════════════════════

_DEFAULT_SYMBOLS = ["^GSPC", "^NDX", "^RUT"]


def main():
    ap = argparse.ArgumentParser(description="美股指数 日线动量共振 × 15m/1H 缠论 BSP 回测")
    ap.add_argument("--symbol",      default="^GSPC",
                    help="Yahoo Finance 指数符号，如 ^GSPC / ^NDX / ^RUT / ^DJI")
    ap.add_argument("--all-symbols", action="store_true",
                    help=f"批量跑全部指数: {_DEFAULT_SYMBOLS}")
    ap.add_argument("--interval",    default="15m", choices=["15m", "1h"],
                    help="交易周期：15m（≈60交易日）或 1h（≈3年，推荐）")
    ap.add_argument("--n-bars",      type=int, default=None,
                    help="K线数量（默认随 interval 自动设置）")
    ap.add_argument("--risk",          type=float, default=0.002,
                    help="每笔风险敞口（默认 0.2%%）")
    ap.add_argument("--allow-caution", action="store_true",
                    help="允许 CAUTION（MA50<price<MA20）区回调做多，增加信号频率约 3-5%%")
    args = ap.parse_args()

    if args.interval == "1h":
        base_cfg = _CONFIG_1H
        base_d1  = _D1_CFG_1H
    else:
        base_cfg = CONFIG
        base_d1  = D1_CFG

    symbols = _DEFAULT_SYMBOLS if args.all_symbols else [args.symbol]
    for sym in symbols:
        cfg = {**base_cfg, "symbol": sym, "risk_per_trade": args.risk,
               "allow_caution_long": args.allow_caution}
        if args.n_bars is not None:
            cfg["n_trading_bars"] = args.n_bars
        try:
            run_us_confluence_backtest(cfg, base_d1)
        except Exception as e:
            print(f"\n[错误] {sym} 回测失败: {e}")
            import traceback; traceback.print_exc()
        print()


if __name__ == "__main__":
    main()
