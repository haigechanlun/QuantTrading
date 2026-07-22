"""
backtest_wyckoff_chan.py — 威科夫入场 + 缠论出场 15m 回测
============================================================

策略逻辑
---------
入场 (Wyckoff VSA):
  多头:
    SC+AR  — 卖出高潮 (Selling Climax) 后的自动反弹确认
    Spring — 价格跌破中枢 ZD 后低量反弹回到 ZD 上方
    SOS/ZD — 放量上涨 (Sign of Strength) 接近中枢 ZD 附近

  空头:
    Upthrust — 价格突破中枢 ZG 后高量回落到 ZG 下方

出场 (Chan Theory):
  多头平仓:
    - 缠论 BSP 卖点 (二卖/三卖)
    - 中枢 ZD 动态追踪止损
    - ATR 止损
    - 盈利追踪止损

  空头平仓:
    - 缠论 BSP 买点 (二买/三买)
    - 中枢 ZG 动态追踪止盈（天花板）
    - ATR 止损
    - 盈利追踪止损

仓位管理:
  以损定仓 — risk_per_trade × account / stop_dist

运行:
    cd .
    python backtest/wyckoff_chan.py
"""

from __future__ import annotations

import os
import sys
import warnings
warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)  # 确保 QuantTrading root 在 path 首位（core.* 可直接导入）

import numpy as np
import pandas as pd
import talib
from typing import List, Dict, Any, Optional, Tuple
from collections import Counter

# ── 回测配置 ─────────────────────────────────────────────────────────────────
CONFIG = {
    # 数据
    "symbol":           "BTCUSDT",
    "interval":         "15m",
    "n_bars":           26000,          # ≈ 6 个月 15m K线

    # 账户
    "initial_balance":  10_000,
    "risk_per_trade":   0.05,           # 以损定仓：每笔最多亏 5% 账户
    "max_notional_ratio": 5.0,          # 最大杠杆倍数上限（安全保护）
    "fee_rate":         0.0004,
    "slippage_pct":     0.0002,

    # 威科夫参数
    "wyk_vol_window":   20,             # 计算平均成交量的窗口
    "wyk_vol_ratio_high": 1.4,          # 高量阈值（放量 = vol_ratio > 此值）
    "wyk_vol_ratio_low":  0.7,          # 低量阈值（缩量 = vol_ratio < 此值）
    "wyk_spread_ratio":   0.8,          # 宽幅阈值

    # SC+AR 参数（15m 需比日线严格：避免每次小回调都触发）
    "sc_vol_ratio":     2.5,            # SC 最小成交量倍数（15m 需 2.5x+）
    "sc_spread_ratio":  2.0,            # SC 最小价幅倍数（15m 需 2.0x+）
    "sc_close_pos":     0.20,           # SC 收盘位置（必须收在很低位）
    "sc_zd_max_dist":   0.15,           # SC 收盘价距 ZD 最大偏差（需紧靠 ZD）
    "sc_min_drop_pct":  0.01,           # SC 当根最小下跌幅度（1%+，过滤微小波动）

    # Spring 参数
    "spring_zd_dip":    0.05,           # Spring 最大跌破 ZD 幅度
    "spring_vol_loose": 0.70,           # Spring 缩量阈值（宽松）
    "spring_fractal":   True,           # 是否需要 V 形分形确认

    # SOS/ZD 参数
    "sos_vol_ratio":    1.3,
    "sos_spread_ratio": 1.2,
    "sos_close_pos":    0.65,           # 收盘靠近高端
    "sos_max_dist":     1.04,           # 收盘价距 ZD 最大距离比例（ZD 附近 4% 以内，原 10% 太宽）

    # Upthrust 参数（空头入场）
    "upthrust_zg_spike": 0.05,          # 最大突破 ZG 幅度

    # 止损参数
    "stop_buffer":      0.98,
    "atr_period":       14,
    "atr_mult":         3.0,
    "use_atr_stop":     True,

    # 盈利追踪止损（ATR 倍数追踪）
    # 威科夫策略以缠论 BSP 作为主力出场；追踪止损仅保护"超额盈利"单（已超目标 50%）。
    # profit_trail_trigger=1.5 意味着只有当浮盈达 1.5 倍目标后才激活，不干扰 BSP 正常出场。
    "profit_trail_trigger": 1.5,     # 浮盈超目标 150% 后激活（保留 BSP 为主力出场）
    "atr_trail_mult":       2.0,     # 追踪止损设在峰值下方 2 倍 ATR

    # 缠论 ZD 追踪止损
    "use_chan_stop":     True,
    "chan_stop_buffer":  0.98,

    # 缠论 BSP 出场
    "use_bsp_exit":     True,

    # 缠论中枢最大使用年龄（bar 数）
    "max_zs_age":       200,

    # 最大持仓 K 线数
    "max_hold_bars":    300,

    # 做空开关
    "use_short":        True,

    # MTF 趋势过滤（上级周期 MA 门控）
    # upper_interval=None → 自动推导（15m→1h, 4h→1d）
    "use_mtf":          True,
    "upper_interval":   None,
    "n_upper_bars":     7000,           # 15m→1h 需覆盖 6 个月（≈4380根）+MA 预热
    "ma_long":          200,            # 上级周期长期 MA（默认 200）
    "ma_mid":           150,            # 中期 MA（150）
    "ma_short":         100,            # 短期 MA（100）
    # 多头允许进场：BULL / SUB_BULL
    # 空头允许进场：BEAR / CAUTION
    # 强制平多：BEAR（只有最强空头才强制平多，避免 CAUTION 误杀）
    # 强制平空：BULL（只有最强多头才强制平空）
    "mtf_force_close_long_regime":  "BEAR",        # 强制平多的 regime 下限
    "mtf_force_close_short_regime": "BULL",        # 强制平空的 regime 上限
    # Regime 稳定性过滤：连续 N 根上级周期 K 线同一 regime 才允许入场
    # 设为 1 = 关闭（单根确认即可）；3 = 至少连续 3 根 1h K 线同向
    "mtf_regime_confirm_bars":      1,   # 1=单根确认（推荐），3=连续3根（减少震荡期入场但会错过趋势初段）

    # SOS/ZD 入场冷静期（15m K 线数）
    # SOS/ZD 触发的交易平仓后，冷静 N 根 15m K 线内不允许新 SOS/ZD 入场
    # 目的：避免震荡行情中同一 ZD 附近反复触发 SOS/ZD，导致连续小亏
    # 48 bar = 12小时（1h 上级周期 MA 需要足够时间确认方向变化）
    "sos_zd_cooldown_bars":         48,
}


# ── MTF Regime 优先级顺序（熊→牛）────────────────────────────────────────────
_REGIME_ORDER = ["BEAR", "CAUTION", "SUB_BULL", "BULL"]


def _regime_le(a: str, b: str) -> bool:
    """a 的强度 ≤ b（用于判断是否需要强制平多：regime <= force_close_long_regime）。"""
    ia = _REGIME_ORDER.index(a) if a in _REGIME_ORDER else -1
    ib = _REGIME_ORDER.index(b) if b in _REGIME_ORDER else -1
    return ia <= ib


def _regime_ge(a: str, b: str) -> bool:
    """a 的强度 ≥ b（用于判断是否需要强制平空：regime >= force_close_short_regime）。"""
    ia = _REGIME_ORDER.index(a) if a in _REGIME_ORDER else 4
    ib = _REGIME_ORDER.index(b) if b in _REGIME_ORDER else 4
    return ia >= ib


# ── 缠论周期层级映射 ──────────────────────────────────────────────────────────
UPPER_TF_MAP: Dict[str, str] = {
    "1m": "5m",  "3m": "15m", "5m": "15m",
    "15m": "1h", "30m": "1h",
    "1h": "4h",  "2h": "4h",
    "4h": "1d",  "6h": "1d",  "8h": "1d", "12h": "1d",
    "1d": "1w",
}


# ── 上级周期 MA 预计算 ────────────────────────────────────────────────────────

def precompute_upper_tf_ma(df: pd.DataFrame, ma_long: int, ma_mid: int, ma_short: int) -> pd.DataFrame:
    """
    为上级周期 DataFrame 计算三层 MA 并打标 regime。

    regime 取值:
        BULL      — price > MA_long（强势多头）
        SUB_BULL  — price > MA_mid（次级多头）
        CAUTION   — price > MA_short（多空边界，谨慎）
        BEAR      — price < MA_short（熊市）
    """
    df = df.copy()
    close = df["close"].astype(float)
    df["ma_long"]  = close.rolling(ma_long,  min_periods=ma_long).mean()
    df["ma_mid"]   = close.rolling(ma_mid,   min_periods=ma_mid).mean()
    df["ma_short"] = close.rolling(ma_short, min_periods=ma_short).mean()

    def _regime(row) -> str:
        p, ml, mm, ms = row["close"], row["ma_long"], row["ma_mid"], row["ma_short"]
        if any(pd.isna(v) for v in (ml, mm, ms)):
            return "UNKNOWN"
        if p > ml:
            return "BULL"
        if p > mm:
            return "SUB_BULL"
        if p > ms:
            return "CAUTION"
        return "BEAR"

    df["regime"] = df.apply(_regime, axis=1)
    return df


# ── Wyckoff 数组预计算 ────────────────────────────────────────────────────────

def build_wyckoff_arrays(df: pd.DataFrame, cfg: dict) -> dict:
    """计算 Wyckoff VSA 所需的滚动指标数组。"""
    w = cfg["wyk_vol_window"]
    high   = df["high"].astype(float)
    low    = df["low"].astype(float)
    close  = df["close"].astype(float)
    vol    = df["volume"].astype(float)

    spread   = high - low
    avg_vol  = vol.rolling(w, min_periods=w).mean()
    avg_sp   = spread.rolling(w, min_periods=w).mean()

    close_pos  = ((close - low) / spread.replace(0, np.nan)).fillna(0.5)
    vol_ratio  = (vol / avg_vol.replace(0, np.nan)).fillna(1.0)
    sp_ratio   = (spread / avg_sp.replace(0, np.nan)).fillna(1.0)

    return {
        "close_pos":    close_pos.values,
        "vol_ratio":    vol_ratio.values,
        "spread_ratio": sp_ratio.values,
    }


# ── Chan Theory 预计算 ────────────────────────────────────────────────────────

def precompute_chan(df: pd.DataFrame, interval: str) -> Tuple[List[dict], List[dict], List[dict]]:
    """
    用 chanpy 分析全量 K 线，返回:
      zhongshus  — 中枢列表 [{zd, zg, start_idx, end_idx, sure}]
      sell_sigs  — BSP 卖点列表（chanpy 原始格式，kline_index 字段对应 df 整数位置）
      buy_sigs   — BSP 买点列表（同上）
    """
    from core.chanpy_engine import analyze_chanpy, ChanPyEngineConfig  # type: ignore
    from core.chan_logic import prepare_chanpy_df                      # type: ignore

    if interval.endswith("m"):
        tf_str = interval[:-1]                          # "15m" → "15"
    elif interval.endswith("h"):
        tf_str = str(int(interval[:-1]) * 60)           # "1h" → "60", "4h" → "240"
    else:
        tf_str = interval

    df_chan = prepare_chanpy_df(df.copy())
    result  = analyze_chanpy(df_chan, tf=tf_str, conf=ChanPyEngineConfig())

    def _map_idx(bar_idx_in_clean: int) -> int:
        return int(bar_idx_in_clean)

    # 中枢列表（带 end_idx）
    zhongshus = []
    for zs in result.get("zhongshus", []):
        zhongshus.append({
            "zd":        float(zs["zd"]),
            "zg":        float(zs["zg"]),
            "start_idx": _map_idx(zs.get("start_idx", 0)),
            "end_idx":   _map_idx(zs.get("end_idx", 0)),
            "sure":      bool(zs.get("sure", True)),
        })

    # BSP 卖点 — 注意 chanpy 用 kline_index，不是 bar_idx
    sell_sigs = result.get("sell_signals", [])
    buy_sigs  = result.get("buy_signals",  [])

    return zhongshus, sell_sigs, buy_sigs


def _get_recent_zs(zhongshus: List[dict], t: int, max_age: int) -> Optional[dict]:
    """获取 bar t 时可见的最近已确认中枢（sure=True，end_idx <= t，不超过 max_age）。
    过滤 sure=False（正在形成中）的中枢，避免前视偏差。
    """
    best = None
    for z in zhongshus:
        if not z.get("sure", True):        # 跳过未确认（forming）中枢
            continue
        if z["end_idx"] > t:
            continue
        if t - z["end_idx"] > max_age:
            continue
        if best is None or z["end_idx"] > best["end_idx"]:
            best = z
    return best


def _bsp_pick(buy_sigs, sell_sigs, bar):
    """懒加载 pick_second_third_bsp_at_bar，只在首次调用时导入。"""
    if not hasattr(_bsp_pick, "_fn"):
        from core.chan_logic import pick_second_third_bsp_at_bar  # type: ignore
        _bsp_pick._fn = pick_second_third_bsp_at_bar
    return _bsp_pick._fn(
        buy_sigs, sell_sigs, bar_idx=bar,
        only_confirmed=True,
        confirmed_lookback_bars=0,
        allow_second_potential=True,
    )


def _has_bsp_sell_near(sell_sigs: List[dict], buy_sigs: List[dict],
                        t: int, lookback: int = 3) -> bool:
    """bar t 附近（含 lookback 回看）是否有二/三类卖点（用于多头平仓）。"""
    for bar in range(max(0, t - lookback), t + 1):
        sig = _bsp_pick(buy_sigs, sell_sigs, bar)
        if sig is not None and "sell" in str(sig.get("type", "")):
            return True
    return False


def _has_bsp_buy_near(buy_sigs: List[dict], sell_sigs: List[dict],
                       t: int, lookback: int = 3) -> bool:
    """bar t 附近是否有二/三类买点（用于空头平仓）。"""
    for bar in range(max(0, t - lookback), t + 1):
        sig = _bsp_pick(buy_sigs, sell_sigs, bar)
        if sig is not None and "buy" in str(sig.get("type", "")):
            return True
    return False


# ── Wyckoff 入场函数 ──────────────────────────────────────────────────────────

def check_sc_ar(wyk: dict, t: int, close: np.ndarray, low: np.ndarray,
                zhongshus: List[dict], cfg: dict) -> Tuple[bool, float, str]:
    """SC+AR 卖出高潮+自动反弹。"""
    if t < 2:
        return False, 0.0, ""

    sc = t - 1  # SC 发生在上一根 K 线
    if (wyk["vol_ratio"][sc]    < cfg["sc_vol_ratio"]   or
            wyk["spread_ratio"][sc] < cfg["sc_spread_ratio"] or
            wyk["close_pos"][sc]    > cfg["sc_close_pos"]    or
            close[sc] >= close[sc - 1]):        # SC 必须下跌
        return False, 0.0, ""

    # SC 当根下跌幅度需达到最小值（过滤微小插针）
    drop_pct = (close[sc - 1] - close[sc]) / close[sc - 1] if close[sc - 1] > 0 else 0
    if drop_pct < cfg.get("sc_min_drop_pct", 0.005):
        return False, 0.0, ""

    # 当前 K 线必须收盘高于 SC 收盘
    if close[t] <= close[sc]:
        return False, 0.0, ""

    # 检查中枢：SC 收盘应在 ZD 附近（略低于 ZD）
    zs = _get_recent_zs(zhongshus, t, cfg["max_zs_age"])
    if zs is not None:
        zd = zs["zd"]
        sc_close = close[sc]
        if sc_close > zd:                       # SC 在 ZD 上方，不是真正跌破支撑
            return False, 0.0, ""
        if sc_close < zd * (1.0 - cfg["sc_zd_max_dist"]):
            return False, 0.0, ""               # 跌得太远，信号质量差

    stop = float(low[sc]) * cfg["stop_buffer"]
    return True, stop, "SC+AR"


def check_spring(wyk: dict, t: int, close: np.ndarray, low: np.ndarray,
                 zhongshus: List[dict], cfg: dict) -> Tuple[bool, float, str]:
    """Spring：跌破 ZD 低量后反弹。"""
    if t < 2:
        return False, 0.0, ""

    zs = _get_recent_zs(zhongshus, t, cfg["max_zs_age"])
    if zs is None:
        return False, 0.0, ""
    zd = zs["zd"]

    # 可选：V 形分形确认
    if cfg["spring_fractal"]:
        if not (low[t - 2] > low[t - 1] and low[t - 1] < low[t]):
            return False, 0.0, ""

    lo_prev = low[t - 1]
    cl_curr = close[t]
    vr_prev = wyk["vol_ratio"][t - 1]

    spring_ok = (
        lo_prev < zd                              # 跌破 ZD
        and lo_prev >= zd * (1.0 - cfg["spring_zd_dip"])  # 不超过 5% 跌幅
        and cl_curr >= zd                         # 当前收盘回到 ZD 上方
        and vr_prev < cfg["spring_vol_loose"]     # 缩量
    )
    if spring_ok:
        # 止损在 Spring 低点下方（不是 ZD 下方）：Spring 的结构止损是低点，而非 ZD
        # zd * stop_buffer 可能高于 Spring 低点，导致正常回踩即被止损
        return True, float(low[t - 1]) * cfg["stop_buffer"], "Spring"
    return False, 0.0, ""


def check_sos_zd(wyk: dict, t: int, close: np.ndarray,
                 zhongshus: List[dict], cfg: dict) -> Tuple[bool, float, str]:
    """SOS/ZD：放量上涨接近中枢 ZD（需求区入场）。"""
    if t < 1:
        return False, 0.0, ""

    if not (wyk["vol_ratio"][t]    > cfg["sos_vol_ratio"]   and
            wyk["spread_ratio"][t] > cfg["sos_spread_ratio"] and
            wyk["close_pos"][t]    > cfg["sos_close_pos"]    and
            close[t] > close[t - 1]):           # 必须收涨
        return False, 0.0, ""

    zs = _get_recent_zs(zhongshus, t, cfg["max_zs_age"])
    if zs is None:
        return False, 0.0, ""
    zd = zs["zd"]
    cl = close[t]

    # 收盘在 ZD 附近（ZD 到 ZD*max_dist 之间）
    if not (zd <= cl <= zd * cfg["sos_max_dist"]):
        return False, 0.0, ""

    return True, zd * cfg["stop_buffer"], "SOS/ZD"


def check_upthrust(wyk: dict, t: int, close: np.ndarray, high: np.ndarray,
                   zhongshus: List[dict], cfg: dict) -> Tuple[bool, float, str]:
    """Upthrust：突破 ZG 高量后回落（做空入场）。"""
    if t < 1:
        return False, 0.0, ""

    zs = _get_recent_zs(zhongshus, t, cfg["max_zs_age"])
    if zs is None:
        return False, 0.0, ""
    zg = zs["zg"]

    hi_prev = high[t - 1]
    cl_curr = close[t]
    vr_prev = wyk["vol_ratio"][t - 1]

    ut_ok = (
        hi_prev > zg                                          # 上一根突破 ZG
        and hi_prev <= zg * (1.0 + cfg["upthrust_zg_spike"]) # 没有突破太多
        and cl_curr < zg                                      # 当前收盘回到 ZG 下方
        and vr_prev > cfg["wyk_vol_ratio_high"]               # 高量
    )
    if ut_ok:
        # 止损在 Upthrust 高点上方，与其他信号统一使用 cfg["stop_buffer"]
        # 空头 stop_buffer 用于"止损在高点上方 buf 倍"：1/0.98 ≈ 1.020
        stop = float(high[t - 1]) / cfg["stop_buffer"]
        return True, stop, "Upthrust"
    return False, 0.0, ""


# ── 仓位计算 ──────────────────────────────────────────────────────────────────

def calc_size(balance: float, entry: float, stop: float, cfg: dict) -> float:
    """以损定仓：用止损距离反推手数，同时受 max_notional_ratio 限制。"""
    risk_usd  = balance * cfg["risk_per_trade"]
    stop_dist = abs(entry - stop)
    if stop_dist < entry * 0.001:
        return 0.0
    raw_size  = risk_usd / stop_dist
    max_size  = (balance * cfg["max_notional_ratio"]) / entry
    return min(raw_size, max_size)


# ── 回测核心 ─────────────────────────────────────────────────────────────────

def run_backtest(cfg: dict) -> None:
    print(f"\n{'=' * 60}")
    print(f"威科夫入场 + 缠论出场 回测")
    print(f"品种: {cfg['symbol']}  周期: {cfg['interval']}  K线数: {cfg['n_bars']}")
    print(f"{'=' * 60}\n")

    # ── 1. 加载数据 ────────────────────────────────────────────────────────────
    print("[1] 拉取 Binance K 线数据...")
    df = _load_klines(cfg["symbol"], cfg["interval"], cfg["n_bars"])
    print(f"    {len(df)} 根  {df.index[0]} → {df.index[-1]}")

    # ── 1b. 加载上级周期数据（MTF 趋势过滤）─────────────────────────────────
    upper_tf = (
        cfg.get("upper_interval")
        or UPPER_TF_MAP.get(cfg["interval"].lower(), "1h")
    )
    df_upper: Optional[pd.DataFrame] = None
    if cfg.get("use_mtf", True):
        n_upper = max(cfg.get("n_upper_bars", 250), cfg["ma_long"] + 20)
        print(f"[1b] 拉取上级周期 {upper_tf} K 线（{n_upper} 根）...")
        df_upper = _load_klines(cfg["symbol"], upper_tf, n_upper)
        df_upper = precompute_upper_tf_ma(
            df_upper, cfg["ma_long"], cfg["ma_mid"], cfg["ma_short"]
        )
        print(f"    {len(df_upper)} 根  {df_upper.index[0]} → {df_upper.index[-1]}")

    # ── 2. 计算威科夫数组 ──────────────────────────────────────────────────────
    print("[2] 计算 Wyckoff VSA 数组...")
    wyk = build_wyckoff_arrays(df, cfg)

    # ── 3. Chan Theory 预计算 ──────────────────────────────────────────────────
    print("[3] 缠论分析（中枢 + BSP）...")
    zhongshus, sell_sigs, buy_sigs = precompute_chan(df, cfg["interval"])
    sell_confirmed = sum(1 for s in sell_sigs if not s.get("inferred", False))
    buy_confirmed  = sum(1 for s in buy_sigs  if not s.get("inferred", False))
    print(f"    中枢: {len(zhongshus)} 个  卖点: {len(sell_sigs)}({sell_confirmed}确认) 买点: {len(buy_sigs)}({buy_confirmed}确认)")

    # ── 4. ATR ─────────────────────────────────────────────────────────────────
    atr = talib.ATR(
        df["high"].values.astype(float),
        df["low"].values.astype(float),
        df["close"].values.astype(float),
        timeperiod=cfg["atr_period"],
    )

    # ── 5. 价格数组 ────────────────────────────────────────────────────────────
    close = df["close"].values.astype(float)
    high  = df["high"].values.astype(float)
    low   = df["low"].values.astype(float)

    # ── 6. Bar-by-bar 回测 ─────────────────────────────────────────────────────
    print(f"[4] Bar-by-bar 回测（{len(df)} 根 K 线）...\n")

    balance       = float(cfg["initial_balance"])
    position      = 0          # +1 多仓 / -1 空仓 / 0 空仓
    entry_price   = 0.0
    stop_price    = 0.0        # 止损价（多: 低于入场 / 空: 高于入场）
    size          = 0.0        # 持仓手数（BTC）
    entry_bar     = -1
    peak_price    = 0.0        # 多仓: 最高价  空仓: 最低价（追踪止损用）
    worst_price   = 0.0        # 持仓期最大不利价格（多头: 最低价；空头: 最高价），用于真实 MaxDD
    entry_signal  = ""
    chan_trail_stop = 0.0      # 多仓 ZD 追踪止损
    entry_atr     = 0.0        # 入场时 ATR，用于 trail 触发阈值（防止 ATR 缩小导致误激活）

    trades: List[dict] = []
    exit_reasons: List[str] = []

    # SOS/ZD / Upthrust 冷静期（基于 15m bar 索引）
    _sos_cooldown_bars = cfg.get("sos_zd_cooldown_bars", 0)
    sos_zd_cooldown_until  = -1   # 冷静结束的 bar 索引（多头）
    upthrust_cooldown_until = -1  # 冷静结束的 bar 索引（空头）

    MIN_BAR = cfg["wyk_vol_window"] + 10

    # 上级周期 DatetimeIndex（用于 searchsorted 对齐）
    _upper_index = df_upper.index if df_upper is not None else None
    _confirm_n   = max(1, cfg.get("mtf_regime_confirm_bars", 1))

    def _get_regime(bar_time) -> str:
        """返回当前 bar 对应的上级周期 regime，默认 UNKNOWN（不过滤）。"""
        if _upper_index is None:
            return "UNKNOWN"
        # side="right"-2：跳过正在形成中的当前上级 bar，只取上一根已收盘 bar
        idx = _upper_index.searchsorted(bar_time, side="right") - 2
        if idx < 0:
            return "UNKNOWN"
        return df_upper.iloc[idx].get("regime", "UNKNOWN")

    def _get_stable_regime(bar_time) -> str:
        """
        连续 _confirm_n 根上级周期 K 线均为同一 regime，才返回该 regime；
        否则返回 'UNSTABLE'（视为不允许入场，但不强制平仓）。
        强制平仓逻辑仍使用单根 regime（_get_regime），只有入场门控用稳定 regime。
        """
        if _upper_index is None or _confirm_n <= 1:
            return _get_regime(bar_time)
        idx = _upper_index.searchsorted(bar_time, side="right") - 2
        if idx < _confirm_n - 1:
            return "UNKNOWN"
        regimes = [df_upper.iloc[i].get("regime", "UNKNOWN")
                   for i in range(idx - _confirm_n + 1, idx + 1)]
        if len(set(regimes)) == 1 and regimes[0] not in ("UNKNOWN",):
            return regimes[0]
        return "UNSTABLE"

    for t in range(MIN_BAR, len(df)):
        px    = close[t]
        atr_v = atr[t] if not np.isnan(atr[t]) else px * 0.01
        bar_time      = df.index[t]
        regime        = _get_regime(bar_time)         # 单根 regime（用于强制平仓）
        stable_regime = _get_stable_regime(bar_time)  # N根确认 regime（用于入场门控）

        # ── 持仓检查（出场逻辑）────────────────────────────────────────────────
        if position != 0:
            hold_bars   = t - entry_bar
            exit_now    = False
            exit_reason = ""
            exit_price  = None  # None → 收盘价；stop/trail 类型出场时赋值为触发价

            # MTF 趋势强制平仓（优先级最高）
            if cfg.get("use_mtf", True) and regime not in ("UNKNOWN",):
                force_close_long_regime  = cfg.get("mtf_force_close_long_regime",  "BEAR")
                force_close_short_regime = cfg.get("mtf_force_close_short_regime", "BULL")
                if position == 1 and _regime_le(regime, force_close_long_regime):
                    exit_now, exit_reason = True, f"MTF强制平多({regime})"
                if position == -1 and _regime_ge(regime, force_close_short_regime):
                    exit_now, exit_reason = True, f"MTF强制平空({regime})"

            if position == 1:  # ── 多仓出场 ──
                peak_price  = max(peak_price,  high[t])   # 峰值跟踪（追踪止损用）
                worst_price = min(worst_price, low[t])    # 最大不利价格（MaxDD 用）

                # (a) ATR / Wyckoff 止损：低价触及止损线时触发，以止损价成交
                if not exit_now and low[t] <= stop_price:
                    exit_now, exit_reason, exit_price = True, "止损", stop_price

                # (b) 缠论 ZD 追踪止损（动态上移止损）
                if not exit_now and cfg["use_chan_stop"]:
                    zs = _get_recent_zs(zhongshus, t, cfg["max_zs_age"])
                    if zs is not None:
                        new_trail = zs["zd"] * cfg["chan_stop_buffer"]
                        if new_trail > chan_trail_stop and new_trail < px:
                            chan_trail_stop = new_trail
                    if chan_trail_stop > stop_price and low[t] < chan_trail_stop:
                        exit_now, exit_reason, exit_price = True, "ZD追踪止损", chan_trail_stop

                # (c) 盈利追踪止损（ATR 倍数追踪，仅在锁住盈利时触发）
                if not exit_now:
                    # 用入场 ATR 计算目标距离（防止 ATR 缩小时 gain_ratio 虚高触发误激活）
                    base_atr = entry_atr if entry_atr > 0 else atr_v
                    tp_dist = base_atr * cfg["atr_mult"] * (5.0 / 3.0)
                    peak_gain_ratio = (peak_price - entry_price) / tp_dist if tp_dist > 0 else 0
                    if peak_gain_ratio >= cfg["profit_trail_trigger"]:
                        trail_stop_val = peak_price - cfg.get("atr_trail_mult", 2.0) * atr_v
                        if trail_stop_val > entry_price and low[t] < trail_stop_val:
                            exit_now, exit_reason, exit_price = True, "盈利追踪止损", trail_stop_val

                # (d) 缠论 BSP 卖点出场（跳过入场 bar，避免同根开平）
                if not exit_now and cfg["use_bsp_exit"] and t != entry_bar:
                    if _has_bsp_sell_near(sell_sigs, buy_sigs, t):
                        exit_now, exit_reason = True, "BSP卖点"

                # (e) 最大持仓时间
                if not exit_now and hold_bars >= cfg["max_hold_bars"]:
                    exit_now, exit_reason = True, "最大持仓时间"

            else:  # position == -1  ── 空仓出场 ──
                peak_price  = min(peak_price,  low[t])    # 谷值跟踪（追踪止损用）
                worst_price = max(worst_price, high[t])   # 最大不利价格（MaxDD 用）

                # (a) 止损：高价触及止损线时触发，以止损价成交
                if not exit_now and high[t] >= stop_price:
                    exit_now, exit_reason, exit_price = True, "止损", stop_price

                # (b) 缠论 ZG 追踪止损（空头：ZG 作为上方动态止损，只能下移）
                if not exit_now and cfg["use_chan_stop"]:
                    zs = _get_recent_zs(zhongshus, t, cfg["max_zs_age"])
                    if zs is not None:
                        zg_ceil = zs["zg"] / cfg["chan_stop_buffer"]
                        if zg_ceil > px and (chan_trail_stop == 0 or zg_ceil < chan_trail_stop):
                            chan_trail_stop = zg_ceil
                    if chan_trail_stop > 0 and high[t] >= chan_trail_stop:
                        exit_now, exit_reason, exit_price = True, "ZG追踪止损", chan_trail_stop

                # (c) 盈利追踪止损（ATR 倍数追踪，与 ZG 追踪并行）
                if not exit_now:
                    base_atr = entry_atr if entry_atr > 0 else atr_v
                    tp_dist = base_atr * cfg["atr_mult"] * (5.0 / 3.0)
                    peak_gain_ratio = (entry_price - peak_price) / tp_dist if tp_dist > 0 else 0
                    if peak_gain_ratio >= cfg["profit_trail_trigger"]:
                        trail_stop_val = peak_price + cfg.get("atr_trail_mult", 2.0) * atr_v
                        if trail_stop_val < entry_price and high[t] > trail_stop_val:
                            exit_now, exit_reason, exit_price = True, "盈利追踪止损", trail_stop_val

                # (d) 缠论 BSP 买点出场（跳过入场 bar，避免同根开平）
                if not exit_now and cfg["use_bsp_exit"] and t != entry_bar:
                    if _has_bsp_buy_near(buy_sigs, sell_sigs, t):
                        exit_now, exit_reason = True, "BSP买点"

                # (e) 最大持仓时间
                if not exit_now and hold_bars >= cfg["max_hold_bars"]:
                    exit_now, exit_reason = True, "最大持仓时间"

            # 执行出场
            if exit_now:
                raw_px  = exit_price if exit_price is not None else px
                exit_px = raw_px * (1.0 - cfg["slippage_pct"] * position)
                pnl       = position * size * (exit_px - entry_price)
                fee       = size * exit_px * cfg["fee_rate"]
                net_pnl   = pnl - fee
                balance  += net_pnl
                pct_ret   = net_pnl / (entry_price * size) * 100

                # worst_pnl：持仓期间最大浮亏（用于真实 MaxDD）
                worst_pnl = (position * size * (worst_price - entry_price)
                             if worst_price != 0 else net_pnl)
                trades.append({
                    "dir":       "long" if position == 1 else "short",
                    "entry_t":   df.index[entry_bar],
                    "exit_t":    df.index[t],
                    "entry_px":  entry_price,
                    "exit_px":   exit_px,
                    "size":      size,
                    "pnl":       net_pnl,
                    "pct":       pct_ret,
                    "reason":    exit_reason,
                    "signal":    entry_signal,
                    "worst_pnl": min(worst_pnl, net_pnl),   # 不超过实际平仓亏损
                })
                exit_reasons.append(exit_reason)

                # 冷静期：平仓后 N 根 15m K 线内禁止同类信号重复入场
                if _sos_cooldown_bars > 0:
                    if entry_signal == "SOS/ZD":
                        sos_zd_cooldown_until = t + _sos_cooldown_bars
                    elif entry_signal == "Upthrust":
                        upthrust_cooldown_until = t + _sos_cooldown_bars

                position       = 0
                entry_price    = 0.0
                stop_price     = 0.0
                chan_trail_stop = 0.0
                size           = 0.0
                entry_bar      = -1
                peak_price     = 0.0
                worst_price    = 0.0
                entry_signal   = ""
                entry_atr      = 0.0

        # ── 无仓位：寻找威科夫入场 ─────────────────────────────────────────────
        if position == 0 and not np.isnan(wyk["vol_ratio"][t]):

            # MTF 入场门控：使用稳定 regime（连续 N 根确认）
            # UNKNOWN = 数据不足（不过滤）；UNSTABLE = 震荡切换（禁止入场）
            mtf_allow_long  = stable_regime in ("BULL", "SUB_BULL", "UNKNOWN")
            mtf_allow_short = stable_regime in ("BEAR", "CAUTION", "UNKNOWN")
            if not cfg.get("use_mtf", True):
                mtf_allow_long = mtf_allow_short = True

            sig_long, stop_w, label = False, 0.0, ""

            # 优先级: SC+AR > Spring > SOS/ZD（仅在 MTF 允许时执行）
            _sos_in_cooldown = (t < sos_zd_cooldown_until)

            if mtf_allow_long and not sig_long:
                sig_long, stop_w, label = check_sc_ar(wyk, t, close, low, zhongshus, cfg)
            if mtf_allow_long and not sig_long:
                sig_long, stop_w, label = check_spring(wyk, t, close, low, zhongshus, cfg)
            if mtf_allow_long and not sig_long and not _sos_in_cooldown:
                sig_long, stop_w, label = check_sos_zd(wyk, t, close, zhongshus, cfg)

            if sig_long:
                # 合并 ATR 止损（取更高的止损位 = 更紧的保护）
                if cfg["use_atr_stop"]:
                    atr_floor = px - cfg["atr_mult"] * atr_v
                    stop_w    = max(stop_w, atr_floor)

                sz = calc_size(balance, px, stop_w, cfg)
                if sz > 0 and stop_w < px:
                    entry_price    = px * (1.0 + cfg["slippage_pct"])
                    stop_price     = stop_w
                    chan_trail_stop = stop_w
                    size           = sz
                    position       = 1
                    entry_bar      = t
                    peak_price     = px
                    worst_price    = px   # 初始化最大不利价格
                    entry_signal   = label
                    entry_atr      = atr_v   # 记录入场时 ATR
                    # 入场手续费
                    balance -= sz * entry_price * cfg["fee_rate"]

            # 空头入场（Upthrust，MTF 需 BEAR 或 CAUTION；冷静期内跳过）
            _ut_in_cooldown = (t < upthrust_cooldown_until)
            if position == 0 and cfg["use_short"] and mtf_allow_short and not _ut_in_cooldown:
                sig_short, stop_ut, label_s = check_upthrust(wyk, t, close, high, zhongshus, cfg)
                if sig_short:
                    if cfg["use_atr_stop"]:
                        atr_ceil  = px + cfg["atr_mult"] * atr_v
                        stop_ut   = max(stop_ut, atr_ceil)   # 空头取更高止损 = 给价格足够空间

                    sz = calc_size(balance, px, stop_ut, cfg)
                    if sz > 0 and stop_ut > px:
                        entry_price    = px * (1.0 - cfg["slippage_pct"])
                        stop_price     = stop_ut
                        chan_trail_stop = 0.0
                        size           = sz
                        position       = -1
                        entry_bar      = t
                        peak_price     = px
                        worst_price    = px   # 初始化最大不利价格
                        entry_signal   = label_s
                        entry_atr      = atr_v   # 记录入场时 ATR
                        balance -= sz * entry_price * cfg["fee_rate"]

    # ── 7. 回测结束：强制平仓未平仓位 ──────────────────────────────────────────
    if position != 0:
        t_end   = len(df) - 1
        raw_end = close[t_end] * (1.0 - cfg["slippage_pct"] * position)
        pnl_end = position * size * (raw_end - entry_price)
        fee_end = size * raw_end * cfg["fee_rate"]
        net_end = pnl_end - fee_end
        balance += net_end
        w_pnl_end = (position * size * (worst_price - entry_price)
                     if worst_price != 0 else net_end)
        trades.append({
            "dir":       "long" if position == 1 else "short",
            "entry_t":   df.index[entry_bar],
            "exit_t":    df.index[t_end],
            "entry_px":  entry_price,
            "exit_px":   raw_end,
            "size":      size,
            "pnl":       net_end,
            "pct":       net_end / (entry_price * size) * 100,
            "reason":    "回测结束强制平仓",
            "signal":    entry_signal,
            "worst_pnl": min(w_pnl_end, net_end),   # 与循环内记录保持一致
        })
        exit_reasons.append("回测结束强制平仓")
        position = 0

    # ── 8. 统计报告 ────────────────────────────────────────────────────────────
    _print_report(trades, exit_reasons, cfg["initial_balance"], balance, df, cfg)


def _print_report(
    trades: List[dict],
    exit_reasons: List[str],
    initial_balance: float,
    final_balance: float,
    df: pd.DataFrame,
    cfg: dict,
) -> None:
    n     = len(trades)
    if n == 0:
        print("⚠  无交易，请检查参数或数据范围。")
        return

    wins  = [t for t in trades if t["pnl"] > 0]
    loss  = [t for t in trades if t["pnl"] <= 0]
    wr    = len(wins) / n * 100
    avg_w = np.mean([t["pnl"] for t in wins])  if wins else 0
    avg_l = np.mean([t["pnl"] for t in loss])  if loss else 0
    rr    = abs(avg_w / avg_l) if avg_l != 0 else float("inf")
    ret   = (final_balance / initial_balance - 1) * 100

    # 最大回撤（含持仓期 worst_pnl 的真实 intra-trade MaxDD）
    eq_curve = [initial_balance]
    cur  = initial_balance
    peak = initial_balance
    mdd  = 0.0
    for tr in trades:
        worst_bal = cur + tr.get("worst_pnl", tr["pnl"])
        peak = max(peak, cur)
        mdd  = min(mdd, (worst_bal - peak) / peak * 100)   # 持仓期最大浮亏
        cur += tr["pnl"]
        peak = max(peak, cur)
        mdd  = min(mdd, (cur - peak) / peak * 100)          # 平仓后
        eq_curve.append(cur)

    # Sharpe：按资本收益率（pnl/equity_at_entry）+ 交易频率年化
    # 旧版 pnl/notional 按 5x 名义值，与资本回报无关，改为相对资本的盈亏
    total_days = max(1, (trades[-1]["exit_t"] - trades[0]["entry_t"]).days)
    trades_per_day = n / total_days
    trade_rets = np.diff(eq_curve) / np.maximum(np.array(eq_curve[:-1]), 1e-9)
    trades_per_year = trades_per_day * 252
    sharpe = (np.mean(trade_rets) / np.std(trade_rets) * np.sqrt(trades_per_year)
              if len(trade_rets) > 1 and np.std(trade_rets) > 1e-10 else 0)

    # 多空分析
    longs  = [t for t in trades if t["dir"] == "long"]
    shorts = [t for t in trades if t["dir"] == "short"]

    # 威科夫信号分布
    sig_counter = Counter(t["signal"] for t in trades)

    print(f"\n{'=' * 60}")
    print(f"威科夫入场 + 缠论出场 回测结果")
    print(f"{'=' * 60}")
    print(f"  数据范围:   {df.index[0]} → {df.index[-1]}")
    print(f"  初始资金:   ${initial_balance:>10,.0f}")
    print(f"  最终资金:   ${final_balance:>10,.0f}")
    print(f"  收益率:     {ret:>+.1f}%")
    print(f"  最大回撤:   {mdd:.1f}%")
    print(f"  Sharpe:     {sharpe:.2f}")
    print(f"")
    print(f"  交易次数:   {n}")
    print(f"  胜率:       {wr:.0f}%  ({len(wins)}胜 / {len(loss)}败)")
    print(f"  盈亏比:     {rr:.2f}  (均胜 ${avg_w:+.0f} / 均亏 ${avg_l:+.0f})")
    print(f"")
    print(f"  多头交易:   {len(longs)} 笔  胜率 {len([t for t in longs if t['pnl']>0])/len(longs)*100:.0f}%" if longs else "  多头交易:   0 笔")
    print(f"  空头交易:   {len(shorts)} 笔  胜率 {len([t for t in shorts if t['pnl']>0])/len(shorts)*100:.0f}%" if shorts else "  空头交易:   0 笔")
    print(f"")
    print(f"  威科夫入场信号分布:")
    for sig, cnt in sig_counter.most_common():
        sig_trades = [t for t in trades if t["signal"] == sig]
        sig_wins   = len([t for t in sig_trades if t["pnl"] > 0])
        sig_pnl    = sum(t["pnl"] for t in sig_trades)
        print(f"    {sig:<12}: {cnt:>3}笔  胜率{sig_wins/cnt*100:4.0f}%  总盈亏 ${sig_pnl:>+10,.0f}")

    print(f"")
    print(f"  出场原因分布:")
    for reason, cnt in Counter(exit_reasons).most_common():
        pct = cnt / n * 100
        print(f"    {reason:<20}: {cnt:>3}次  ({pct:.0f}%)")

    print(f"\n{'─' * 60}")
    print(f"  交易明细（共 {n} 笔）")
    print(f"  {'#':>3}  {'方向':<5}  {'信号':<8}  {'开仓时间':>19}  {'平仓时间':>19}  {'开仓价':>10}  {'平仓价':>10}  {'手数':>6}  {'盈亏(U)':>10}  {'原因'}")
    print(f"  {'─'*120}")
    for i, t in enumerate(trades, 1):
        icon = "✓" if t["pnl"] > 0 else "✗"
        print(
            f"  {i:>3}  {t['dir']:<5}  {t['signal']:<8}  "
            f"{str(t['entry_t']):>19}  {str(t['exit_t']):>19}  "
            f"{t['entry_px']:>10.2f}  {t['exit_px']:>10.2f}  "
            f"{t['size']:>6.4f}  {t['pnl']:>+10.2f}  "
            f"{icon} {t['reason']}"
        )


# ── K 线加载（复用 backtest_optimization.py 逻辑）────────────────────────────

def _load_klines(symbol: str, interval: str, limit: int) -> pd.DataFrame:
    """从 Binance 加载历史 K 线，支持分页获取超过 1000 根。"""
    from binance.client import Client
    try:
        from config import API_KEY, API_SECRET
        client = Client(API_KEY, API_SECRET)
    except Exception:
        client = Client("", "")

    import time as _time

    interval_ms = {
        "1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000,
        "30m": 1_800_000, "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000,
    }
    ms_per_bar = interval_ms.get(interval, 900_000)

    end_ts   = int(_time.time() * 1000)
    start_ts = end_ts - limit * ms_per_bar

    all_klines: list = []
    cur_start = start_ts
    while cur_start < end_ts and len(all_klines) < limit:
        batch = client.get_klines(
            symbol=symbol, interval=interval,
            startTime=cur_start, endTime=end_ts, limit=1000,
        )
        if not batch:
            break
        all_klines.extend(batch)
        cur_start = int(batch[-1][0]) + ms_per_bar
        if len(batch) < 1000:
            break

    all_klines = all_klines[-limit:]   # 取最新 limit 根，避免多拉到旧数据时截断新数据
    df = pd.DataFrame(all_klines, columns=[
        "time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades",
        "taker_buy_base", "taker_buy_quote", "ignore",
    ])
    df["time"]  = pd.to_datetime(df["time"], unit="ms")
    df["open"]  = df["open"].astype(float)
    df["high"]  = df["high"].astype(float)
    df["low"]   = df["low"].astype(float)
    df["close"] = df["close"].astype(float)
    df["volume"] = df["volume"].astype(float)
    df = df.set_index("time").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df


# ── 入口 ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_backtest(CONFIG)
