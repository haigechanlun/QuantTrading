"""
4h_momentum_confluence_backtest.py
=====================================
验证 4H 动量共振信号对 15m 缠论 BSP 系统仓位乘数的效果。

核心思路
--------
现有系统：15m BSP 入场 + 1H MTF 趋势门控
本脚本：在入场时额外查询 4H 动量质量，根据共振信号数量调整仓位乘数
（多头/空头乘数独立配置，参见 H4_CFG）：
    多头 S3 信号 →  固定 2.0×（S3多头集中在牛市启动初期，自适应会惩罚最佳入场时机）
    多头 S2     →  固定 1.2×
    空头 S3 信号 →  自适应：连续 BEAR < 1天 → 1.0×；> 3天 → 1.5×（线性插值）
                   （空头 S3 在持续熊市中才可靠，浅调整不应加仓）
    空头 S2/S1/S0 →  1.0×
    多头 S1/S0    →  1.0×（基线仓位）

一类 BSP 折扣（CONFIG["first_bsp_mult"] = 0.5）
    一类买卖点结构尚未经价格验证，可靠性低于二/三类。
    入场时对一类 BSP 的有效乘数额外乘以 0.5，实现仓位减半。
    设为 1.0 可关闭此功能（用于对照回测）。

4H 信号定义（窗口由 H4_CFG 控制，当前设置）：
    v11-like : momentum_window(20)-bar 4H 收益率 > 0  AND  收盘 > 4H MA30
    v12-like : 收盘 > 过去 donchian_window(15) 根 4H 收盘高点（向上 Donchian 突破）
    v13-like : vol 调整动量得分 > v13_score_min_thr(0.0)  （ret/vol，年化因子 √(252×6)）

多空进场规则：
    做多：regime in (BULL, SUB_BULL) + 15m BSP买入信号
    做空：regime == BEAR only（CAUTION 牛市调整期不做空）
    强制平空：regime 变回 BULL/SUB_BULL 时立即平仓（与 run.py 对齐）

运行
----
    cd .
    python backtest/4h_momentum_confluence_backtest.py

可调参数在文件顶部 CONFIG / 4H_CFG 中修改。
"""

from __future__ import annotations

import os
import re
import sys
import warnings
warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

import numpy as np
import pandas as pd

# ── 复用 run.py 中的工具函数和类 ────────────────────────────────────────────
from backtest.run import (
    load_klines,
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

# ── 回测配置（覆盖/扩展 BASE_CONFIG）────────────────────────────────────────
CONFIG = {**BASE_CONFIG}  # 继承基线配置

# 多空 CTA 模式：开放空头，移除「BEAR强制平多」
# (原 BASE_CONFIG 是单向多头设计，force_close_long_only_bear=True 会锁死空头)
CONFIG["force_close_long_only_bear"] = False

# 扩大 1H K 线数量，确保 1H 趋势数据覆盖完整 15m 回测区间
# BASE_CONFIG n_upper_bars=4500（约 187 天），而 15m 回测约 270 天
# 需要：270天 × 24根/天 + MA168预热 ≈ 6650根；取 7000 留余量
CONFIG["n_upper_bars"] = 7000

# 一类买卖点仓位折扣系数：一类 BSP 结构不稳定（价格尚未验证），与二/三类相比可靠性偏低。
# 设为 0.5 → 一类 BSP 时 eff_risk = risk × lmult/smult × 0.5（减半），
# 设为 1.0 → 不做区分（等同于关闭此功能，用于对照回测）。
CONFIG["first_bsp_mult"] = 0.5

# 4H 动量信号参数
H4_CFG = {
    "n_4h_bars":          2000,    # 拉取 4H K线数量（2000 / 6 ≈ 333 天；覆盖 26000根15m≈270天 + 信号预热余量）
    "momentum_window":    20,      # 原30 → 20：20×4H = 80H ≈ 3.3 天，适配 4H 中期趋势节奏
    "ma_window":          30,      # MA30 趋势过滤（保持不变）
    "donchian_window":    15,      # 原20 → 15：窗口缩短，Donchian 突破条件更容易满足，提高 v12 触发频率
    "vol_window":         20,      # 原30 → 20：与 momentum_window 对齐，保持 score = ret/vol 时间窗口一致
    "v13_score_min_thr":  0.0,     # 原0.3 → 0.0：只要 vol 调整动量为正即可（参考 Quantiacs v13 设计）
    # 多头乘数：固定（S3多头集中在牛市启动早期，无需 streak 确认）
    "long_mult_3":        2.0,
    "long_mult_2":        1.2,
    "long_mult_1":        1.0,
    "long_mult_0":        1.0,
    # 空头乘数：S3 自适应（浅调整期不奖励，持续深熊才加仓）；S0/S1/S2 固定 1.0×
    "short_mult_3":       1.5,     # S3 空头乘数上限（仅在深熊中达到）
    "short_mult_2":       1.0,
    "short_mult_1":       1.0,
    "short_mult_0":       1.0,
    # 空头自适应参数：
    #   bear_streak < bear_streak_min  → S3 退回 1.0×（浅调整，不加仓）
    #   bear_streak >= bear_streak_full → S3 达到 short_mult_3×（深熊确认）
    #   中间段线性插值
    "bear_streak_min":    24,      # 连续 BEAR 1H bar 低于此值 → S3 仍 1.0×
    "bear_streak_full":   72,      # 高于此值 → S3 满 short_mult_3×
}

# ── 4H 信号计算 ──────────────────────────────────────────────────────────────

def compute_4h_signals(df4h: pd.DataFrame, cfg4h: dict) -> pd.DataFrame:
    """
    在 4H K 线上预计算多头 & 空头三层动量信号，返回带信号列的 DataFrame。

    无前视偏差设计：所有信号使用 shift(1)（上根已收盘 4H bar）作为依据。

    多头信号（做多的 4H 质量加成）
    ─────────────────────────────
    v11_long : momentum_window-bar 收益率 > 0  AND  收盘 > MA(ma_window)  （上升趋势）
    v12_long : 收盘 > Donchian donchian_window-bar 高点                   （向上突破）
    v13_long : vol 调整动量得分 > +v13_score_min_thr                      （平稳上升）

    空头信号（做空的 4H 质量加成，与多头完全对称）
    ─────────────────────────────────────────────
    v11_short: momentum_window-bar 收益率 < 0  AND  收盘 < MA(ma_window)  （下降趋势）
    v12_short: 收盘 < Donchian donchian_window-bar 低点                   （向下跌破）
    v13_short: vol 调整动量得分 < -v13_score_min_thr                      （平稳下跌）

    输出列
    ──────
    n_long_signals  : 0-3  当前多头信号数
    long_multiplier : 多头仓位乘数
    n_short_signals : 0-3  当前空头信号数
    short_multiplier: 空头仓位乘数
    """
    w_mom = cfg4h["momentum_window"]
    w_ma  = cfg4h["ma_window"]
    w_don = cfg4h["donchian_window"]
    w_vol = cfg4h["vol_window"]
    thr   = cfg4h["v13_score_min_thr"]

    c   = df4h["close"].copy()
    df  = df4h.copy()

    # ── 公共预算 ──────────────────────────────────────────────────────────
    raw_ret = c.shift(2) / c.shift(2 + w_mom) - 1.0         # 跳过最近1根避免微观反转
    ma_w    = c.shift(1).rolling(w_ma, min_periods=w_ma).mean()
    log_ret = np.log(c).diff()
    vol_score = (
        log_ret.shift(1)
        .rolling(w_vol, min_periods=w_vol)
        .std() * np.sqrt(252 * 6)                            # 年化：6根4H/天
    ).clip(lower=0.05)
    score = (raw_ret / vol_score).clip(-10, 10)

    donchian_high = c.shift(2).rolling(w_don, min_periods=w_don).max()
    donchian_low  = c.shift(2).rolling(w_don, min_periods=w_don).min()

    # ── 多头信号 ──────────────────────────────────────────────────────────
    df["v11_long"] = (raw_ret > 0)  & (c.shift(1) > ma_w)   # 动量向上 + 价格在MA上方
    df["v12_long"] = c.shift(1) > donchian_high              # 突破 N 日高点
    df["v13_long"] = score > thr                             # 平稳上涨（Sharpe-like 正值）

    # ── 空头信号（完全镜像） ──────────────────────────────────────────────
    df["v11_short"] = (raw_ret < 0)  & (c.shift(1) < ma_w)  # 动量向下 + 价格在MA下方
    df["v12_short"] = c.shift(1) < donchian_low              # 跌破 N 日低点
    df["v13_short"] = score < -thr                           # 平稳下跌（Sharpe-like 负值）

    # ── 共振计数与乘数 ─────────────────────────────────────────────────────
    df["n_long_signals"]  = (
        df["v11_long"].astype(int) + df["v12_long"].astype(int) + df["v13_long"].astype(int)
    )
    df["n_short_signals"] = (
        df["v11_short"].astype(int) + df["v12_short"].astype(int) + df["v13_short"].astype(int)
    )

    long_mult_map  = {3: cfg4h["long_mult_3"],  2: cfg4h["long_mult_2"],
                      1: cfg4h["long_mult_1"],  0: cfg4h["long_mult_0"]}
    short_mult_map = {3: cfg4h["short_mult_3"], 2: cfg4h["short_mult_2"],
                      1: cfg4h["short_mult_1"], 0: cfg4h["short_mult_0"]}
    df["long_multiplier"]  = df["n_long_signals"].map(long_mult_map)
    df["short_multiplier"] = df["n_short_signals"].map(short_mult_map)

    n_valid = len(df)
    print("[4H] 多头信号共振分布:")
    for sig_n in range(4):
        cnt  = int((df["n_long_signals"] == sig_n).sum())
        mult = long_mult_map[sig_n]
        print(f"     {sig_n} 信号 ({mult:.1f}×): {cnt} 根 4H bar  ({cnt/n_valid:.1%})")
    print("[4H] 空头信号共振分布:")
    for sig_n in range(4):
        cnt  = int((df["n_short_signals"] == sig_n).sum())
        mult = short_mult_map[sig_n]
        print(f"     {sig_n} 信号 ({mult:.1f}×): {cnt} 根 4H bar  ({cnt/n_valid:.1%})")

    return df


def get_4h_bar_info(ts: pd.Timestamp,
                    df4h_signals: pd.DataFrame) -> tuple[float, float, int, int]:
    """
    给定 15m bar 时间戳，查询最近已收盘 4H bar 的信号信息。
    使用 searchsorted（O(log n)）；历史不足或 NaN 时返回默认值。

    Returns
    -------
    (long_mult, short_mult, n_long_signals, n_short_signals)
    """
    pos = df4h_signals.index.searchsorted(ts, side="left") - 1
    if pos < 0:
        return 1.0, 1.0, 0, 0
    row = df4h_signals.iloc[pos]
    lm = row.get("long_multiplier",  1.0)
    sm = row.get("short_multiplier", 1.0)
    nl = row.get("n_long_signals",   0)
    ns = row.get("n_short_signals",  0)
    lm = float(lm) if not pd.isna(lm) else 1.0
    sm = float(sm) if not pd.isna(sm) else 1.0
    nl = int(nl)   if not pd.isna(nl) else 0
    ns = int(ns)   if not pd.isna(ns) else 0
    return lm, sm, nl, ns


# ── 自适应趋势深度（多头 & 空头通用）────────────────────────────────────────

def precompute_streak(df_upper: pd.DataFrame,
                      target_regimes) -> np.ndarray:
    """
    预计算每根 1H bar 截至当前的连续目标 regime 持续根数。

    target_regimes : str 或 iterable of str（如 "BEAR" 或 ("BULL","SUB_BULL")）
    无前视偏差：streak[i] 仅由 regime[0..i] 决定。
    返回 shape=(len(df_upper),) 的 int 数组，供主循环 O(1) 查询。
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
        # else: 不匹配 → 连续归零（默认 0）
    return streak


def adaptive_mult_by_streak(raw_mult: float, n_sig: int, streak: int,
                             streak_min: int, streak_full: int,
                             max_mult: float) -> float:
    """
    根据连续趋势持续根数，动态调整 S3 仓位乘数（多头/空头通用）。

    - n_sig < 3  : 直接返回 raw_mult（S0/S1/S2 不受影响）
    - streak < streak_min  : S3 退回 1.0×（趋势初期，信号不可靠）
    - streak >= streak_full: S3 达到 max_mult×（趋势确认，全力加仓）
    - 中间段线性插值（平滑过渡，避免硬切换）
    """
    if n_sig < 3:
        return raw_mult
    confidence = min(max(streak - streak_min, 0) / (streak_full - streak_min), 1.0)
    return 1.0 + (max_mult - 1.0) * confidence


# ── 主回测 ───────────────────────────────────────────────────────────────────

def run_confluence_backtest(cfg: dict, cfg4h: dict):
    print("\n" + "=" * 70)
    print(f"  4H 动量共振 × 15m 缠论 BSP 回测  {cfg['symbol']}  {cfg['trading_interval']}")
    print("=" * 70)

    # ── 1. 加载数据 ──────────────────────────────────────────────────────
    print(f"\n[1] 加载 {cfg['trading_interval']} K线 ({cfg['n_trading_bars']} 根)...")
    df_trade = load_klines(cfg["symbol"], cfg["trading_interval"], cfg["n_trading_bars"])
    print(f"    {len(df_trade)} 根  {df_trade.index[0]} → {df_trade.index[-1]}")

    print(f"\n[2] 加载 {cfg['upper_interval']} K线 ({cfg['n_upper_bars']} 根)...")
    df_upper = load_klines(cfg["symbol"], cfg["upper_interval"], cfg["n_upper_bars"])
    print(f"    {len(df_upper)} 根  {df_upper.index[0]} → {df_upper.index[-1]}")

    print(f"\n[3] 加载 4H K线 ({cfg4h['n_4h_bars']} 根)...")
    df4h = load_klines(cfg["symbol"], "4h", cfg4h["n_4h_bars"])
    print(f"    {len(df4h)} 根  {df4h.index[0]} → {df4h.index[-1]}")

    # ── 2. 特征计算 ──────────────────────────────────────────────────────
    print("\n[4] 计算 15m 特征指标...")
    df_feat = build_features(df_trade)

    print("[5] 预计算 1H MA 趋势...")
    df_upper = precompute_upper_tf_ma(df_upper, cfg)

    print("[6] 预计算 1H chanpy BSP 信号...")
    bsp_signals = precompute_upper_tf_bsp(df_upper, cfg["upper_interval"])

    print("[6b] 预计算 15m chanpy BSP 信号（入场主信号，含一类买卖点）...")
    bsp_15m = precompute_trading_tf_bsp(df_feat, cfg["trading_interval"],
                                        bsp_classes=("first", "second", "third"))

    print("[7] 计算 4H 动量共振信号（多头 + 空头）...")
    df4h_signals = compute_4h_signals(df4h, cfg4h)

    print("[7b] 预计算 1H 连续 BEAR 持续根数（空头 S3 自适应乘数）...")
    bear_streak_arr = precompute_streak(df_upper, "BEAR")
    s_min  = cfg4h["bear_streak_min"]
    s_full = cfg4h["bear_streak_full"]
    total_1h = len(bear_streak_arr)
    n_no_bear = int((bear_streak_arr == 0).sum())
    n_shallow = int(((bear_streak_arr > 0) & (bear_streak_arr < s_min)).sum())
    n_partial = int(((bear_streak_arr >= s_min) & (bear_streak_arr < s_full)).sum())
    n_deep    = int((bear_streak_arr >= s_full).sum())
    print(f"     非BEAR         : {n_no_bear:>5} 根 ({n_no_bear/total_1h:.1%})  → S3空头 1.0×")
    print(f"     浅BEAR(<{s_min}根) : {n_shallow:>5} 根 ({n_shallow/total_1h:.1%})  → S3空头 1.0×")
    print(f"     过渡({s_min}-{s_full}根) : {n_partial:>5} 根 ({n_partial/total_1h:.1%})  → S3空头线性插值")
    print(f"     深BEAR(≥{s_full}根) : {n_deep:>5} 根 ({n_deep/total_1h:.1%})  → S3空头 {cfg4h['short_mult_3']:.1f}×")

    predict_fn = try_load_ai() if cfg["use_ai"] else None

    # ── 3. 初始化三个对比账户 ─────────────────────────────────────────────
    # baseline   : 多空 CTA 基线（BEAR-only空头 + MTF强制平空 + 1.0×仓位）
    # confluence : 多头 4H 共振时加仓做多，空头 4H 共振时加仓做空
    # ls_only    : 纯方向筛选版：S3 反向共振时跳过该笔信号
    baseline   = BacktestResult("基线(BSP+MTF+追踪)",           cfg["initial_balance"])
    confluence = BacktestResult("4H共振版(多空各自×乘数)",         cfg["initial_balance"])
    ls_only    = BacktestResult("4H方向筛选版(方向不一致跳过)",     cfg["initial_balance"])

    # 追踪止损 & 冷静期状态（每个账户独立）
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

    # ── 状态机主函数（提取到循环外，所有依赖均显式传参，无隐式闭包） ────
    def _run_bar(acct: BacktestResult, st: dict,
                 lmult: float, smult: float,
                 long_in_cd: bool, short_in_cd: bool,
                 # 以下均为当前 bar 的共享上下文
                 price_: float, high_: float, low_: float, atr_: float,
                 bar_time_, regime_: str,
                 allow_long_: bool, allow_short_: bool,
                 upper_idx_: int, bsp_signals_,
                 bsp_now_: dict | None, ai_ok_: bool,
                 n_long_sig_: int, n_short_sig_: int,
                 cfg_: dict,
                 skip_long: bool = False, skip_short: bool = False):

        # ① 强制平仓（趋势反转）
        # 与 run.py 对齐：BULL/SUB_BULL 强制平空；BEAR 强制平多（此脚本多空均激活）
        if acct.position:
            pos_dir = acct.position["direction"]
            if pos_dir == "short" and allow_long_:
                # regime 变回 BULL/SUB_BULL → 空头强制平仓
                acct.close_position(price_, bar_time_, f"MTF强制平空({regime_})",
                                    cfg_["fee_rate"], cfg_["slippage_pct"])
                st["trail_short_active"] = False; st["short_peak"] = 0.0
            elif pos_dir == "long" and cfg_.get("force_close_long_only_bear") and regime_ == "BEAR":
                # 保留原有多头强制平仓逻辑（此脚本 force_close_long_only_bear=False，不激活）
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

        # ⑥ 开仓（BSP主信号 + AI + MTF + 冷静期 + 4H 方向乘数）
        if not acct.position and bsp_now_ is not None and ai_ok_:
            bsp_dir      = bsp_now_["direction"]
            bsp_type_str = str(bsp_now_.get("type", ""))
            mnr          = cfg_.get("max_notional_ratio", 1.0)
            # 一类买卖点可靠性低于二/三类，额外乘以折扣系数（配置 first_bsp_mult，默认 0.5）
            is_first_bsp   = "first" in bsp_type_str
            first_discount = cfg_.get("first_bsp_mult", 1.0) if is_first_bsp else 1.0
            first_tag      = f" 1类×{first_discount:.1f}" if is_first_bsp else ""

            if bsp_dir == "buy" and allow_long_ and not long_in_cd and not skip_long:
                eff_lmult = lmult * first_discount
                eff_risk  = min(cfg_["risk_per_trade"] * eff_lmult, 0.15)
                stop = price_ - atr_ * cfg_["stop_loss_atr"]
                tp   = price_ + atr_ * cfg_["take_profit_atr"]
                size = _calc_size(acct.balance, eff_risk, price_, stop, mnr)
                acct.open_position("long", price_, size, stop, tp, bar_time_,
                                   f"BSP{bsp_type_str}做多{first_tag} 4Hlong×{eff_lmult:.1f}(S{n_long_sig_})",
                                   cfg_["fee_rate"], cfg_["slippage_pct"])
                st["trail_long_active"] = False; st["long_peak"] = price_
            elif bsp_dir == "sell" and allow_short_ and not short_in_cd and not skip_short:
                eff_smult = smult * first_discount
                eff_risk  = min(cfg_["risk_per_trade"] * eff_smult, 0.15)
                stop = price_ + atr_ * cfg_["stop_loss_atr"]
                tp   = price_ - atr_ * cfg_["take_profit_atr"]
                size = _calc_size(acct.balance, eff_risk, price_, stop, mnr)
                acct.open_position("short", price_, size, stop, tp, bar_time_,
                                   f"BSP{bsp_type_str}做空{first_tag} 4Hshort×{eff_smult:.1f}(S{n_short_sig_})",
                                   cfg_["fee_rate"], cfg_["slippage_pct"])
                st["trail_short_active"] = False; st["short_peak"] = price_

    # ── 4H 数据覆盖度检查 ───────────────────────────────────────────────────
    bars_per_day_4h = 6   # 每天 6 根 4H bar
    days_4h   = cfg4h["n_4h_bars"] / bars_per_day_4h
    days_trade = (df_feat.index[-1] - df_feat.index[0]).days
    if days_4h < days_trade * 0.95:
        print(f"\n  [警告] 4H 数据仅覆盖 {days_4h:.0f} 天，15m 回测区间为 {days_trade} 天。"
              f"早期约 {max(0, days_trade - days_4h):.0f} 天内 4H 信号缺失（静默降级到 1.0×）。"
              f"建议将 n_4h_bars 调高至 {int(days_trade * bars_per_day_4h * 1.1)} 以上。")

    print(f"\n[8] Bar-by-bar 回测（{n} 根 {cfg['trading_interval']} K线）...")

    # 预缓存 cfg4h 常用值，避免热循环中重复 dict 查询
    _bear_s_min  = cfg4h["bear_streak_min"]
    _bear_s_full = cfg4h["bear_streak_full"]
    _short_max   = cfg4h["short_mult_3"]

    for i in range(skip, n):
        row      = df_feat.iloc[i]
        bar_time = df_feat.index[i]
        price    = float(row["close"])
        high     = float(row["high"])
        low      = float(row["low"])
        atr      = float(row["atr"]) if not pd.isna(row["atr"]) else price * 0.005

        # ── 1H 趋势门控 ───────────────────────────────────────────────
        ub = get_upper_bar_at(bar_time, df_upper)
        if ub is None:
            regime     = "UNKNOWN"
            allow_long = allow_short = False
        else:
            regime      = str(ub.get("regime", "UNKNOWN"))
            allow_long  = regime in ("BULL", "SUB_BULL")
            # 仅 BEAR 区间允许做空（CAUTION 是牛市调整区，做空胜率低，排除）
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

        # 单次 searchsorted 获取 4H 所有信号信息（消除重复计算）
        long_mult_raw, short_mult_raw, n_long_sig, n_short_sig = get_4h_bar_info(bar_time, df4h_signals)

        # 多头：固定乘数（S3多头集中在牛市启动初期，无需 streak 门控）
        long_mult = long_mult_raw
        # 空头：S3 自适应，随连续 BEAR 持续时间平滑升级
        bear_streak = int(bear_streak_arr[upper_idx]) if 0 <= upper_idx < len(bear_streak_arr) else 0
        short_mult  = adaptive_mult_by_streak(short_mult_raw, n_short_sig, bear_streak,
                                              _bear_s_min, _bear_s_full, _short_max)

        # 仅最强空头/多头共振（S3）才跳过反向入场（S2 预测力不足，过滤过激）
        long_skip_ls  = (n_short_sig >= 3)   # 空头 S3 才跳过做多
        short_skip_ls = (n_long_sig  >= 3)   # 多头 S3 才跳过做空

        # 公共上下文打包，传给 _run_bar（全部显式，无隐式闭包）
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
    print("回测结果对比（4H 多空共振验证）")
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

    # ── 多空方向 × 信号强度 分层交易分析（confluence）─────────────────────
    # reason 格式: "BSPsecond_buy做多 4Hlong×1.5(S3)"，从中解析 S0–S3 信号计数
    print("\n── 4H 信号强度分层分析（confluence 账户，多空 × S0-S3）──")
    _sig_re   = re.compile(r'\(S(\d)\)')
    _first_re = re.compile(r'BSPfirst_')
    for direction, dir_key in [("多头", "long"), ("空头", "short")]:
        dir_trades = [t for t in confluence.trades if t.get("direction") == dir_key]
        if not dir_trades:
            print(f"  {direction}: 无交易")
            continue
        wins_all = [t for t in dir_trades if t["pnl"] > 0]
        pnl_all  = sum(t["pnl"] for t in dir_trades)
        wr_all   = len(wins_all) / len(dir_trades) * 100
        print(f"  [{direction}] 合计 {len(dir_trades)} 笔  胜率={wr_all:.0f}%  总PnL=${pnl_all:>+8.0f}")
        # 预解析信号计数（从 entry_reason 字段提取，避免重复执行正则搜索）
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

    # ── 一类 vs 二三类 BSP 分层分析（验证 first_bsp_mult 减仓的收益影响）──
    first_mult_val = CONFIG.get("first_bsp_mult", 1.0)
    print(f"\n── 一类 vs 二三类 BSP 分层（confluence，first_bsp_mult={first_mult_val:.1f}×）──")
    for direction, dir_key in [("多头", "long"), ("空头", "short")]:
        dir_trades = [t for t in confluence.trades if t.get("direction") == dir_key]
        if not dir_trades:
            continue
        first_trades  = [t for t in dir_trades if _first_re.search(t.get("entry_reason", ""))]
        second3_trades = [t for t in dir_trades if not _first_re.search(t.get("entry_reason", ""))]
        print(f"  [{direction}]")
        for label, grp in [("一类", first_trades), ("二三类", second3_trades)]:
            if not grp:
                print(f"    {label}: 无交易")
                continue
            wins = [t for t in grp if t["pnl"] > 0]
            pnl  = sum(t["pnl"] for t in grp)
            wr   = len(wins) / len(grp) * 100
            avg  = pnl / len(grp)
            print(f"    {label} ({len(grp):>3}笔) 胜率={wr:>4.0f}%  "
                  f"总PnL=${pnl:>+8.0f}  均PnL=${avg:>+7.0f}")

    print("\n── 基线 出场分析 ──")
    _print_exit_breakdown(baseline)
    print("\n── 4H共振版 出场分析 ──")
    _print_exit_breakdown(confluence)
    print("\n── 4H方向筛选版 出场分析 ──")
    _print_exit_breakdown(ls_only)

    return baseline, confluence, ls_only


# ── 入口 ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_confluence_backtest(CONFIG, H4_CFG)
