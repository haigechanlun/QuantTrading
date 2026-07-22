"""
backtest_chan_realtime.py — 缠论 BSP 入场：前视偏差量化对比
=============================================================

背景
----
run.py 的缠论入场（全量 chanpy）存在前视偏差（look-ahead bias）：
  chanpy 需要后续 3-10 根 K 线才能"确认"一个 BSP（下一笔开始时 bi 才结束），
  所以全量版在 bar t 就"知道" bar t 是 BSP——现实中这不可能。

本脚本通过对比四个版本量化偏差幅度：
  版本 A 全量版  (conf_lag=0) : 使用全量 chanpy，入场 bar 即是 BSP bar（纯前视）
  版本 B 确认延迟 (conf_lag=5) : 同一份 chanpy，但入场检查往前偏移 5 根 K 线
                                 ≈ 在 BSP 出现 5 根后才"发现"信号（1h15m for 15m）
                                 消除了入场 bar 处的直接前视，但全量 chanpy 结构仍有残余偏差
  版本 C 滚动版  (rolling)     : 每隔 RECHUNK_BARS 根 K 线重跑 chanpy（仅用已有数据），
                                 BSP 检测到后信号有效期 RECHUNK_BARS 根——真正无前视
  版本 D 缠+威科夫 (BSP B + Wyckoff) : 版本 B 的 BSP 触发后叠加威科夫双重校验（Spring/SOS/Upthrust），
                                 提高入场质量，但减少交易次数

四版本出场逻辑完全相同（ATR 止损 + 盈利追踪 + MTF 强制平仓），
使差异仅来自入场信号质量。A/B/C/D 均使用全量 chanpy 出场信号。

运行:
    cd .
    python backtest/chan_realtime.py          # 约 40-60 秒
"""

from __future__ import annotations

import os, sys, warnings
warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

import numpy as np
import pandas as pd
import talib
from typing import List, Dict, Optional, Tuple, Callable
from collections import Counter

# ── 配置 ──────────────────────────────────────────────────────────────────────
CONFIG = {
    # 数据
    "symbol":               "BTCUSDT",
    "interval":             "15m",
    "n_bars":               26000,

    # 账户
    "initial_balance":    10_000,
    "risk_per_trade":     0.05,
    "max_notional_ratio": 5.0,
    "fee_rate":           0.0004,
    "slippage_pct":       0.0002,

    # ATR 止损
    "atr_period":         14,
    "atr_mult":           3.0,

    # 盈利追踪：浮盈到目标盈利的 70% 后，追踪止损设在峰值下方 atr_trail_mult 倍 ATR
    # 原 profit_trail_pct=0.15（峰值绝对价格下跌 15%）对 15m 周期完全无效：
    #   BTC 在 100K 时 peak=100700 → trail=85595，远低于 ATR 止损 99400，永远不会触发。
    # 改为 ATR 倍数追踪后，trail = peak - atr_trail_mult * ATR，与波动率自动适配。
    "profit_trail_trigger": 0.70,    # 浮盈达目标的 70% 时激活追踪
    "atr_trail_mult":       1.0,     # 追踪止损设在峰值下方 1 倍 ATR（改善盈亏比：出场+2.5ATR vs 止损-3ATR）

    # MTF 趋势过滤（1H MA200/150/100）
    "use_mtf":            True,
    "upper_interval":     "1h",
    "n_upper_bars":       7000,
    "ma_long":            200,
    "ma_mid":             150,
    "ma_short":           100,
    "mtf_force_close_long_regime":  "BEAR",
    "mtf_force_close_short_regime": "BULL",

    # 最大持仓 K 线数
    "max_hold_bars":      300,

    # BSP 出场回看（附近 N 根内的 BSP 反向信号平仓）
    "bsp_exit_lookback":  3,           # 原 1 太严，BSP 实盘发现有 2-3 根窗口

    # 入场冷静期（平仓后 N 根内不重复入场同方向）
    "bsp_cooldown_bars":  48,

    # ── 版本 A / B 专用：全量 chanpy 入场 ─────────────────────────────
    # la_conf_lag = 0 → 全量版（前视）
    # la_conf_lag > 0 → 确认延迟版（部分消除前视）
    "la_conf_lag_a":      0,       # 版本 A: 无延迟（纯前视）
    "la_conf_lag_b":      5,       # 版本 B: 5 根 K 线确认延迟

    # 入场回看：检查当前 bar 及前 N-1 根内的 BSP
    "entry_lookback":     2,       # 给 A/B 版本 2 根宽度，避免 off-by-one

    # ── 版本 C 专用：滚动 chanpy ──────────────────────────────────────
    "rechunk_bars":       50,
    "window_bars":        5000,
    "warmup_bars":        500,
    "signal_valid_bars":  50,
    "edge_margin":        8,

    # ── 版本 D 专用：BSP B + 威科夫双重校验 ─────────────────────────
    # 使用和版本 B 一样的 BSP 触发（lag=5根），
    # 但同时要求 bar t 满足威科夫条件之一：
    #   多头 → Spring 或 SOS/ZD
    #   空头 → Upthrust
    # 威科夫参数
    "wyk_vol_window":     20,
    "wyk_vol_ratio_high": 1.4,
    "wyk_vol_ratio_low":  0.7,
    "wyk_spread_ratio":   0.8,
    # Spring
    "spring_zd_dip":      0.05,
    "spring_vol_loose":   0.70,
    # SOS/ZD
    "sos_vol_ratio":      1.3,
    "sos_spread_ratio":   1.2,
    "sos_close_pos":      0.65,
    "sos_max_dist":       1.04,   # 收紧：只允许 SOS 在 ZD 上方 4% 以内入场
    # Upthrust
    "upthrust_zg_spike":  0.05,
    # 中枢最大使用年龄（bar数）
    "max_zs_age":         200,
    # 威科夫止损基于结构（True）还是 ATR（False）
    "wyk_use_struct_stop": True,
    "stop_buffer":         0.98,

    # ── AI 模型过滤（可选）──────────────────────────────────────────────────────
    # ai_bundle: ai_optim bundle.pkl 路径；None = 关闭 AI 过滤
    # 仅对 B/B+AI 版本有效；其他版本（A/C/D/E）不受影响
    "ai_bundle":    None,
    "ai_threshold": 0.55,   # P(win) >= 此值才允许入场

    # ── V7 出场增强（版本 F = B延迟5 + V7出场）────────────────────────────────
    # 控制开关
    "use_v7_exits":     False,   # 为 True 时启用以下所有 V7 出场机制
    # ZD 棘轮止损（随完成枢纽向上/下棘轮，只升不降/降）
    "v7_chan_stop_buf":  0.98,
    # 子级别固定止盈（涨/跌超过此幅度直接平仓；15m 周期建议关闭，让追踪止损决定出场）
    "use_v7_sub_tp":    False,   # 默认关闭（15m 周期 +15% 太早）
    "v7_sub_tp_pct":    0.15,
    # Upthrust 减仓（多头：前 bar 高量突破 ZG + 当 bar 收盘回落 → 减仓 50%）
    "v7_ut_trim":       0.50,
    # ZG 再测减仓（多头：价格接近枢纽 ZG 0.5% 以内 → 减仓 30%，每 ZG 仅一次）
    "v7_zg_trim":       0.30,
    "v7_zg_prox":       0.005,
    # Spring 减仓（空头：前 bar 低量跌破 ZD 后收盘回 ZD 上方 → 减仓 50%）
    "v7_sp_trim":       0.50,
    # ZD 再测减仓（空头：价格接近枢纽 ZD 0.5% 以内 → 减仓 30%，每 ZD 仅一次）
    "v7_zd_trim":       0.30,
    "v7_zd_prox":       0.005,
}

_UPPER_TF_MAP = {
    "1m":"5m","3m":"15m","5m":"15m","15m":"1h","30m":"1h",
    "1h":"4h","2h":"4h","4h":"1d","6h":"1d","12h":"1d","1d":"1w",
}
_INTERVAL_MS = {
    "1m":60_000,"3m":180_000,"5m":300_000,"15m":900_000,
    "30m":1_800_000,"1h":3_600_000,"4h":14_400_000,"1d":86_400_000,
}
_REGIME_ORDER = ["BEAR","CAUTION","SUB_BULL","BULL"]


# ══════════════════════════════════════════════════════════════════════════════
# 数据加载
# ══════════════════════════════════════════════════════════════════════════════

def _load_klines(symbol: str, interval: str, limit: int,
                 end_ts_ms: int | None = None) -> pd.DataFrame:
    """拉取最近 limit 根 K 线。若提供 end_ts_ms 则拉取截止该时间戳的 limit 根。"""
    from binance.client import Client
    try:
        from config import API_KEY, API_SECRET
        client = Client(API_KEY, API_SECRET)
    except Exception:
        client = Client("","")
    import time as _t
    ms   = _INTERVAL_MS.get(interval, 900_000)
    end  = end_ts_ms if end_ts_ms else int(_t.time() * 1000)
    start = end - limit * ms
    rows: list = []
    cur = start
    while cur < end and len(rows) < limit:
        batch = client.get_klines(symbol=symbol, interval=interval,
                                  startTime=cur, endTime=end, limit=1000)
        if not batch: break
        rows.extend(batch)
        cur = int(batch[-1][0]) + ms
        if len(batch) < 1000: break
    rows = rows[-limit:]   # 取最新 limit 根
    df = pd.DataFrame(rows, columns=[
        "time","open","high","low","close","volume","close_time","quote_volume",
        "trades","taker_buy_base","taker_buy_quote","ignore",
    ])
    df["time"] = pd.to_datetime(df["time"], unit="ms")
    for c in ("open","high","low","close","volume"):
        df[c] = df[c].astype(float)
    df = df.set_index("time").sort_index()
    return df[~df.index.duplicated(keep="last")]


# ══════════════════════════════════════════════════════════════════════════════
# MTF 上级周期 MA
# ══════════════════════════════════════════════════════════════════════════════

def _precompute_upper_ma(df: pd.DataFrame, ml: int, mm: int, ms: int) -> pd.DataFrame:
    df = df.copy()
    c = df["close"].astype(float)
    df["ma_long"]  = c.rolling(ml, min_periods=ml).mean()
    df["ma_mid"]   = c.rolling(mm, min_periods=mm).mean()
    df["ma_short"] = c.rolling(ms, min_periods=ms).mean()
    def _r(row):
        p,l,m,s = row["close"],row["ma_long"],row["ma_mid"],row["ma_short"]
        if any(pd.isna(v) for v in (l,m,s)): return "UNKNOWN"
        if p > l: return "BULL"
        if p > m: return "SUB_BULL"
        if p > s: return "CAUTION"
        return "BEAR"
    df["regime"] = df.apply(_r, axis=1)
    return df


# ══════════════════════════════════════════════════════════════════════════════
# chanpy 核心调用
# ══════════════════════════════════════════════════════════════════════════════

def _run_chanpy_on_slice(df_slice: pd.DataFrame, interval: str,
                         abs_offset: int = 0):
    """在 df_slice 上运行 chanpy，kline_index 加 abs_offset 后对齐到全局位置。"""
    from core.chanpy_engine import analyze_chanpy, ChanPyEngineConfig
    from core.chan_logic import prepare_chanpy_df

    tf_str = (interval[:-1]               if interval.endswith("m")
              else str(int(interval[:-1])*60) if interval.endswith("h")
              else interval)

    df_chan = prepare_chanpy_df(df_slice.copy())
    result  = analyze_chanpy(df_chan, tf=tf_str, conf=ChanPyEngineConfig())

    zhongshus = [{
        "zd":        float(z["zd"]),
        "zg":        float(z["zg"]),
        "start_idx": int(z.get("start_idx",0)) + abs_offset,
        "end_idx":   int(z.get("end_idx",  0)) + abs_offset,
        "sure":      bool(z.get("sure", True)),
    } for z in result.get("zhongshus",[])]

    def _off(s):
        ki = s.get("kline_index")
        return {**s, "kline_index": int(ki)+abs_offset} if ki is not None else s

    sell_sigs = [_off(s) for s in result.get("sell_signals",[])]
    buy_sigs  = [_off(s) for s in result.get("buy_signals", [])]
    return zhongshus, sell_sigs, buy_sigs


# ══════════════════════════════════════════════════════════════════════════════
# 全量版 chanpy（A / B 共用）
# ══════════════════════════════════════════════════════════════════════════════

def build_full_chanpy(df: pd.DataFrame, interval: str) -> dict:
    zs, sell, buy = _run_chanpy_on_slice(df, interval)
    n2_b = sum(1 for s in buy  if "second" in str(s.get("type",""))
                                or "third"  in str(s.get("type","")))
    n2_s = sum(1 for s in sell if "second" in str(s.get("type",""))
                                or "third"  in str(s.get("type","")))
    print(f"    全量 chanpy: 中枢 {len(zs)}  买点 {len(buy)}(二/三类 {n2_b})  "
          f"卖点 {len(sell)}(二/三类 {n2_s})")
    return {"zhongshus": zs, "buy": buy, "sell": sell}


# ══════════════════════════════════════════════════════════════════════════════
# 滚动版 chanpy（版本 C）
# ══════════════════════════════════════════════════════════════════════════════

def build_rolling_cache(df: pd.DataFrame, interval: str,
                        rechunk: int, window: int, warmup: int) -> List[Tuple]:
    """
    每隔 rechunk 根 K 线重跑一次 chanpy（仅用截止到该 bar 的数据）。
    返回 list[(epoch_end, zhongshus, buy_sigs, sell_sigs)]，kline_index 已偏移到全局位置。
    """
    total = len(df)
    cache: List[Tuple] = []
    print(f"    滚动 chanpy（rechunk={rechunk}, window={window}）...")
    for i, epoch_end in enumerate(range(warmup, total + rechunk, rechunk)):
        epoch_end   = min(epoch_end, total)
        slice_start = max(0, epoch_end - window)
        try:
            zs, sell, buy = _run_chanpy_on_slice(
                df.iloc[slice_start:epoch_end], interval, abs_offset=slice_start
            )
        except Exception:
            zs, sell, buy = [], [], []
        cache.append((epoch_end, zs, buy, sell))
        if (i+1) % 20 == 0 or epoch_end == total:
            pct = epoch_end * 100 // total
            print(f"      {epoch_end}/{total} ({pct}%) — "
                  f"买点 {len(buy)}, 卖点 {len(sell)}", flush=True)
    print(f"    完成 {len(cache)} 个 epoch")
    return cache


def build_rolling_entry_sets(
    rt_cache: List[Tuple],
    signal_valid_bars: int,
    edge_margin: int,
    n_bars: int,
) -> Tuple[set, set]:
    """
    从滚动 chanpy 缓存中，构建「入场有效 bar」集合。

    规则：
      1. 相比上一个 epoch，本 epoch 新增的 BSP（kline_index > prev_epoch_end）
      2. 过滤掉靠近 epoch_end 边缘的不稳定信号（kline_index < epoch_end - edge_margin）
      3. 只保留二/三类 BSP（type 包含 "second" 或 "third"）
      4. 信号有效期：epoch_end 起的 signal_valid_bars 根 K 线内均可入场

    修复了原版「只在 epoch 边界触发」的 BUG。
    """
    buy_valid:  set = set()
    sell_valid: set = set()
    prev_end = 0

    for epoch_end, zs, buy, sell in rt_cache:
        # 新增 2/3 类买点（kline_index 在 (prev_end, epoch_end - edge_margin] 范围内）
        new_buy = [
            s for s in buy
            if (prev_end < s.get("kline_index", 0) <= epoch_end - edge_margin)
            and ("second" in str(s.get("type","")) or "third" in str(s.get("type","")))
        ]
        new_sell = [
            s for s in sell
            if (prev_end < s.get("kline_index", 0) <= epoch_end - edge_margin)
            and ("second" in str(s.get("type","")) or "third" in str(s.get("type","")))
        ]
        # 信号有效期：[epoch_end, epoch_end + signal_valid_bars)
        if new_buy:
            buy_valid.update(range(epoch_end, min(epoch_end + signal_valid_bars, n_bars)))
        if new_sell:
            sell_valid.update(range(epoch_end, min(epoch_end + signal_valid_bars, n_bars)))
        prev_end = epoch_end

    return buy_valid, sell_valid


def build_rolling_epoch_lookup(rt_cache: List[Tuple]) -> List[Tuple[int, tuple]]:
    """
    返回按 epoch_end 排序的列表，供二分查找用。
    格式：[(epoch_end, (zs, buy, sell)), ...]
    """
    return sorted(
        [(epoch_end, (zs, buy, sell)) for epoch_end, zs, buy, sell in rt_cache],
        key=lambda x: x[0]
    )


def latest_epoch_data(lookup: List[Tuple[int, tuple]], t: int):
    """用二分查找返回 bar t 时刻最新的 epoch 数据（epoch_end <= t）。O(log N)"""
    lo, hi = 0, len(lookup) - 1
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        if lookup[mid][0] <= t:
            best = lookup[mid][1]
            lo = mid + 1
        else:
            hi = mid - 1
    return best  # None if no epoch <= t


# ══════════════════════════════════════════════════════════════════════════════
# 通用辅助
# ══════════════════════════════════════════════════════════════════════════════

def _lazy_pick():
    if not hasattr(_lazy_pick, "_fn"):
        from core.chan_logic import pick_second_third_bsp_at_bar
        _lazy_pick._fn = pick_second_third_bsp_at_bar
    return _lazy_pick._fn


def _has_bsp_23(buy_sigs, sell_sigs, t: int, direction: str, lookback: int = 1) -> bool:
    """
    检查 bar [t-lookback+1, t] 范围内是否有指定方向的二/三类 BSP。
    使用 pick_second_third_bsp_at_bar 保证只考虑二/三类信号。
    """
    fn = _lazy_pick()
    for bar in range(max(0, t - lookback + 1), t + 1):
        sig = fn(buy_sigs, sell_sigs, bar_idx=bar,
                 only_confirmed=True, confirmed_lookback_bars=0,
                 allow_second_potential=True)
        if sig is None:
            continue
        tp = str(sig.get("type",""))
        if direction == "buy"  and "buy"  in tp: return True
        if direction == "sell" and "sell" in tp: return True
    return False


def _get_bsp_obj(
    buy_sigs: list, sell_sigs: list, bar: int, direction: str, lookback: int,
) -> Optional[dict]:
    """
    返回 [bar-lookback+1, bar] 窗口内找到的第一个符合方向的 2/3 类 BSP 对象。
    与 _has_bsp_23 逻辑完全对应，但返回完整 dict 供 AI 特征提取。
    """
    fn = _lazy_pick()
    for k in range(max(0, bar - lookback + 1), bar + 1):
        sig = fn(buy_sigs, sell_sigs, bar_idx=k,
                 only_confirmed=True, confirmed_lookback_bars=0,
                 allow_second_potential=True)
        if sig is None:
            continue
        tp = str(sig.get("type", ""))
        if direction == "buy"  and "buy"  in tp: return sig
        if direction == "sell" and "sell" in tp: return sig
    return None


# ── AI 过滤（ai_optim bundle） ─────────────────────────────────────────────────

def _try_load_predictor(bundle_path: Optional[str]):
    """加载 OptimPredictor；失败时打印警告并返回 None。"""
    if not bundle_path:
        return None
    try:
        from ai_optim.predict_optim import OptimPredictor
        pred = OptimPredictor(bundle_path)
        print(f"[AI] 模型加载成功: {bundle_path}  特征维度={len(pred.feature_cols)}")
        return pred
    except Exception as e:
        print(f"[AI] 模型加载失败 ({e})，AI 过滤已禁用")
        return None


def _precompute_feat_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    预计算特征 DataFrame（对应 ai_optim.predict_optim 内部的 build_features）。
    在回测开始前运行一次，避免每笔入场重复计算（约 100× 性能提升）。
    """
    try:
        from features.feature_engineering import build_features
        return build_features(df.copy()).fillna(0)
    except Exception as e:
        print(f"[AI] build_features 失败 ({e})，AI 过滤可能不准确")
        return pd.DataFrame()


def _make_ai_filter(
    df: pd.DataFrame,
    df_feat: pd.DataFrame,
    buy_full: list,
    sell_full: list,
    predictor,           # OptimPredictor instance
    threshold: float,
    lag: int,
    entry_lb: int,
    atr_mult: float,
) -> Callable[[int, str], bool]:
    """
    返回一个 AI 过滤函数 filter(t, direction) -> bool。
    - True  → 允许入场
    - False → AI 概率不足，拦截

    实现细节：
      1. 用 df_feat.iloc[t] 取当前 bar 预计算特征（无需重跑 build_features）
      2. 从 buy_full/sell_full 找 BSP 属性（bsp_type, confidence, inferred）
      3. 调用 OptimPredictor 内部向量化预测
    """
    from ai_optim.optim_model_features import (
        row_dict_from_latest, apply_winsor_bounds, vector_for_features,
    )
    from core.chan_logic import bsp_family_from_type

    close = df["close"].values.astype(float)
    atr_arr = talib.ATR(
        df["high"].values.astype(float),
        df["low"].values.astype(float),
        close, timeperiod=14,
    )

    def _filter(t: int, direction: str) -> bool:
        if df_feat.empty or t >= len(df_feat):
            return True   # 特征不可用时放行

        bsp_bar = t - lag
        if bsp_bar < 0:
            return True

        bsp_dir = "buy" if direction == "long" else "sell"
        bsp_obj = _get_bsp_obj(buy_full, sell_full, bsp_bar, bsp_dir, entry_lb)
        if bsp_obj is None:
            return True   # 找不到 BSP 时放行（不应发生）

        bsp_type       = str(bsp_obj.get("type", ""))
        bsp_confidence = float(bsp_obj.get("confidence") or 0.0)
        bsp_inferred   = bool(bsp_obj.get("inferred", False))
        bsp_family     = str(bsp_family_from_type(bsp_type) or "")

        price = float(close[t])
        atrv  = float(atr_arr[t]) if not np.isnan(atr_arr[t]) else price * 0.01
        stop  = price - atr_mult * atrv if direction == "long" else price + atr_mult * atrv

        try:
            latest  = df_feat.iloc[t]
            rd = row_dict_from_latest(
                latest,
                signal=1 if direction == "long" else -1,
                bsp_type=bsp_type,
                bsp_family=bsp_family,
                bsp_confidence=bsp_confidence,
                bsp_inferred=bsp_inferred,
                entry_price=price,
                stop_loss_init=stop,
                bsp_type_categories=predictor.bsp_type_categories,
            )
            row_df  = pd.DataFrame([rd])
            row_df  = apply_winsor_bounds(row_df, predictor.winsor_bounds)
            x_arr   = vector_for_features(
                row_df.iloc[0].to_dict(),
                predictor.feature_cols,
                drop_signal=predictor.drop_signal,
            )
            X_frame = pd.DataFrame(x_arr, columns=predictor.feature_cols)
            prob    = predictor.predict_proba_positive(X_frame)
            return prob >= threshold
        except Exception:
            # 单条预测失败时放行，不中断回测
            return True

    return _filter


def _calc_size(balance: float, entry: float, stop: float, cfg: dict) -> float:
    risk = balance * cfg["risk_per_trade"]
    dist = abs(entry - stop)
    if dist < entry * 0.001: return 0.0
    return min(risk / dist, (balance * cfg["max_notional_ratio"]) / entry)


# ══════════════════════════════════════════════════════════════════════════════
# 威科夫 VSA 辅助（版本 D 用）
# ══════════════════════════════════════════════════════════════════════════════

def build_wyckoff_arrays(df: pd.DataFrame, cfg: dict) -> dict:
    """计算 Wyckoff VSA 所需的滚动量价比例数组。"""
    w   = cfg.get("wyk_vol_window", 20)
    hi  = df["high"].astype(float)
    lo  = df["low"].astype(float)
    cl  = df["close"].astype(float)
    vol = df["volume"].astype(float)

    spread   = hi - lo
    avg_vol  = vol.rolling(w, min_periods=w).mean()
    avg_sp   = spread.rolling(w, min_periods=w).mean()

    close_pos  = ((cl - lo) / spread.replace(0, np.nan)).fillna(0.5)
    vol_ratio  = (vol / avg_vol.replace(0, np.nan)).fillna(1.0)
    sp_ratio   = (spread / avg_sp.replace(0, np.nan)).fillna(1.0)

    return {
        "close_pos":    close_pos.values,
        "vol_ratio":    vol_ratio.values,
        "spread_ratio": sp_ratio.values,
    }


def _get_recent_zs_sure(zhongshus: List[dict], t: int, max_age: int) -> Optional[dict]:
    """取 bar t 之前最近的已确认（sure=True）中枢。"""
    best = None
    for z in zhongshus:
        if not z.get("sure", True): continue
        if z["end_idx"] > t: continue
        if t - z["end_idx"] > max_age: continue
        if best is None or z["end_idx"] > best["end_idx"]:
            best = z
    return best


def _wyk_long_ok(
    wyk: dict, t: int,
    close: np.ndarray, low: np.ndarray,
    zhongshus: List[dict], cfg: dict,
) -> Tuple[bool, float]:
    """
    威科夫多头双重校验：Spring 或 SOS/ZD 任一满足即返回 (True, wyckoff_stop)。
    zhongshus 来自全量 chanpy（sure=True 已过滤）。
    """
    if t < 2:
        return False, 0.0

    zs = _get_recent_zs_sure(zhongshus, t, cfg.get("max_zs_age", 200))
    if zs is None:
        return False, 0.0
    zd = zs["zd"]

    # ── Spring：上根跌破 ZD 缩量，当根收回 ZD 上方 ──────────────────────
    lo_prev = low[t - 1]
    cl_curr = close[t]
    vr_prev = wyk["vol_ratio"][t - 1]

    spring = (
        lo_prev < zd
        and lo_prev >= zd * (1.0 - cfg.get("spring_zd_dip", 0.05))
        and cl_curr >= zd
        and vr_prev < cfg.get("spring_vol_loose", 0.70)
        and low[t - 2] > lo_prev < low[t]   # V 形分形
    )
    if spring:
        return True, zd * cfg.get("stop_buffer", 0.98)

    # ── SOS/ZD：放量上涨，收盘在 ZD 附近 ────────────────────────────────
    sos = (
        wyk["vol_ratio"][t]    > cfg.get("sos_vol_ratio", 1.3)
        and wyk["spread_ratio"][t] > cfg.get("sos_spread_ratio", 1.2)
        and wyk["close_pos"][t]    > cfg.get("sos_close_pos", 0.65)
        and cl_curr > close[t - 1]   # 必须收涨
        and zd <= cl_curr <= zd * cfg.get("sos_max_dist", 1.10)
    )
    if sos:
        return True, zd * cfg.get("stop_buffer", 0.98)

    return False, 0.0


def _wyk_short_ok(
    wyk: dict, t: int,
    close: np.ndarray, high: np.ndarray,
    zhongshus: List[dict], cfg: dict,
) -> Tuple[bool, float]:
    """
    威科夫空头双重校验：Upthrust 满足即返回 (True, wyckoff_stop)。
    """
    if t < 1:
        return False, 0.0

    zs = _get_recent_zs_sure(zhongshus, t, cfg.get("max_zs_age", 200))
    if zs is None:
        return False, 0.0
    zg = zs["zg"]

    hi_prev = high[t - 1]
    cl_curr = close[t]
    vr_prev = wyk["vol_ratio"][t - 1]

    ut = (
        hi_prev > zg
        and hi_prev <= zg * (1.0 + cfg.get("upthrust_zg_spike", 0.05))
        and cl_curr < zg
        and vr_prev > cfg.get("wyk_vol_ratio_high", 1.4)
    )
    if ut:
        return True, float(hi_prev) * 1.005
    return False, 0.0


# ══════════════════════════════════════════════════════════════════════════════
# 公共回测内核
# ══════════════════════════════════════════════════════════════════════════════

def _run_strategy(
    label:          str,
    df:             pd.DataFrame,
    close:          np.ndarray,
    high_arr:       np.ndarray,   # 每根 K 线最高价
    low_arr:        np.ndarray,   # 每根 K 线最低价
    atr:            np.ndarray,
    upper_index,
    upper_regimes,
    get_exit_data,  # Callable[t] → (buy_sigs, sell_sigs, zhongshus)  用于出场
    get_entry,      # Callable[t] → (try_buy: bool, try_sell: bool)    入场触发
    cfg:            dict,
    ai_filter_fn:   Optional[Callable[[int, str], bool]] = None,  # AI 概率过滤（可选）
    wyk_arrays:     Optional[dict] = None,   # Wyckoff VSA 数组（V7 Upthrust/Spring 减仓用）
) -> Tuple[List[dict], float]:
    """通用 bar-by-bar 回测内核。出场和入场逻辑分离，便于 A/B/C/D 共用。"""
    balance   = float(cfg["initial_balance"])
    position  = 0; entry_px = stop_px = size = peak_px = 0.0; entry_bar = -1
    entry_atr = 0.0    # 入场时的 ATR，用于 trail 触发阈值计算（防止当前 ATR 缩小导致误触发）
    worst_px  = 0.0    # 持仓期间最大不利方向价格（多头：最低价；空头：最高价），用于真实 MaxDD
    # 多空独立冷静期：避免一笔多头平仓后屏蔽同期有效的空头信号
    long_cooldown  = -1
    short_cooldown = -1
    trades:   List[dict] = []
    # V7 出场增强：每笔仓位的减仓状态（开仓时重置）
    upthrust_trimmed = False   # Upthrust 减仓已触发（多头，每笔仅一次）
    spring_trimmed   = False   # Spring 减仓已触发（空头，每笔仅一次）
    last_zg_trimmed  = 0.0     # 最后一次 ZG 减仓对应的 ZG 值（0 = 未触发）
    last_zd_trimmed  = 999999.0  # 最后一次 ZD 减仓对应的 ZD 值（大数 = 未触发）

    warmup   = cfg["warmup_bars"]
    exit_lb  = cfg.get("bsp_exit_lookback", 1)
    cool_n   = cfg.get("bsp_cooldown_bars", 48)
    fl_long  = cfg.get("mtf_force_close_long_regime",  "BEAR")
    fl_short = cfg.get("mtf_force_close_short_regime", "BULL")

    def _regime(ts) -> str:
        if upper_index is None: return "UNKNOWN"
        # side="right"-2：跳过正在形成中的当前上级 bar，只使用已收盘的上一根
        idx = upper_index.searchsorted(ts, side="right") - 2
        return upper_regimes.iloc[idx] if idx >= 0 else "UNKNOWN"

    for t in range(warmup, len(df)):
        px   = close[t]
        hi   = high_arr[t]
        lo   = low_arr[t]
        atrv = atr[t] if not np.isnan(atr[t]) else px * 0.01
        ts   = df.index[t]
        reg  = _regime(ts)

        buy_sigs, sell_sigs, zhongshus_t = get_exit_data(t)   # 出场信号源（含中枢）

        # ── 出场 ──────────────────────────────────────────────────────────
        if position != 0:
            hold       = t - entry_bar
            exit_now   = False
            reason     = ""
            exit_price = None   # None → 收盘价；stop 类型出场时赋值为触发价

            # ── V7 ZD 棘轮止损更新（出场检查前先将 stop 更新到最新结构位）──────
            # 只使用入场后（end_idx >= entry_bar）形成的枢纽，避免入场前老 ZD/ZG
            # 立刻把止损拉到入场价附近导致正常回调被止损。
            # 多头：取入场后已完成枢纽中低于当前价的最高 ZD×buf → stop 只升不降
            # 空头：取入场后已完成枢纽中高于当前价的最低 ZG÷buf → stop 只降不升
            if (cfg.get("use_v7_exits", False) and zhongshus_t
                    and t != entry_bar):   # 入场当 bar 不棘轮
                _buf = cfg.get("v7_chan_stop_buf", 0.98)
                if position == 1:
                    _best = stop_px
                    for _z in zhongshus_t:
                        if int(_z.get("end_idx", t+1)) > t: continue
                        if int(_z.get("end_idx", 0)) < entry_bar: continue  # 只用入场后枢纽
                        _cand = float(_z["zd"]) * _buf
                        if _cand < px: _best = max(_best, _cand)
                    if _best > stop_px: stop_px = _best
                else:
                    _best = stop_px
                    for _z in zhongshus_t:
                        if int(_z.get("end_idx", t+1)) > t: continue
                        if int(_z.get("end_idx", 0)) < entry_bar: continue  # 只用入场后枢纽
                        _cand = float(_z["zg"]) / _buf
                        if _cand > px: _best = min(_best, _cand)
                    if _best < stop_px: stop_px = _best

            if cfg.get("use_mtf", True):
                ri  = _REGIME_ORDER.index(reg)     if reg     in _REGIME_ORDER else 2
                rfl = _REGIME_ORDER.index(fl_long) if fl_long in _REGIME_ORDER else 0
                rfs = _REGIME_ORDER.index(fl_short)if fl_short in _REGIME_ORDER else 3
                if position ==  1 and ri <= rfl: exit_now, reason = True, f"MTF强制平多({reg})"
                if position == -1 and ri >= rfs: exit_now, reason = True, f"MTF强制平空({reg})"

            if position == 1 and not exit_now:
                peak_px  = max(peak_px, hi)              # 用最高价跟踪峰值
                worst_px = min(worst_px, lo)             # 用最低价跟踪最大不利价格
                if lo <= stop_px:                       # 低价触及止损 → 以止损价出场
                    exit_now, reason, exit_price = True, "止损", stop_px
                if not exit_now:
                    # 用入场 ATR 计算目标（避免市场平静时 atrv 缩小导致 gain_r 虚高、误触激活）
                    base_atr = entry_atr if entry_atr > 0 else atrv
                    target = entry_px + cfg["atr_mult"] * base_atr * (5/3)
                    gain_r = (peak_px - entry_px) / (target - entry_px + 1e-9)
                    if gain_r >= cfg["profit_trail_trigger"]:
                        # 追踪距离仍用当前 atrv，随实时波动率自适应
                        trail_val = peak_px - cfg.get("atr_trail_mult", 2.0) * atrv
                        if trail_val > entry_px and lo < trail_val:   # 仅在锁住盈利时触发
                            exit_now, reason, exit_price = True, "盈利追踪止损", trail_val
                if not exit_now and t != entry_bar:
                    # bsp_exit_lag：版本 B 出场也延迟 lag_b 根，与入场延迟对称
                    bsp_exit_t = t - cfg.get("bsp_exit_lag", 0)
                    if bsp_exit_t >= 0 and _has_bsp_23(buy_sigs, sell_sigs, bsp_exit_t, "sell", exit_lb):
                        exit_now, reason = True, "BSP卖点出场"
                if not exit_now and hold >= cfg["max_hold_bars"]:
                    exit_now, reason = True, "最大持仓"

            elif position == -1 and not exit_now:
                peak_px  = min(peak_px, lo)              # 用最低价跟踪谷值
                worst_px = max(worst_px, hi)             # 用最高价跟踪最大不利价格
                if hi >= stop_px:                       # 高价触及止损 → 以止损价出场
                    exit_now, reason, exit_price = True, "止损", stop_px
                if not exit_now:
                    base_atr = entry_atr if entry_atr > 0 else atrv
                    target = entry_px - cfg["atr_mult"] * base_atr * (5/3)
                    gain_r = (entry_px - peak_px) / (entry_px - target + 1e-9)
                    if gain_r >= cfg["profit_trail_trigger"]:
                        trail_val = peak_px + cfg.get("atr_trail_mult", 2.0) * atrv
                        if trail_val < entry_px and hi > trail_val:   # 仅在锁住盈利时触发
                            exit_now, reason, exit_price = True, "盈利追踪止损", trail_val
                if not exit_now and t != entry_bar:
                    bsp_exit_t = t - cfg.get("bsp_exit_lag", 0)
                    if bsp_exit_t >= 0 and _has_bsp_23(buy_sigs, sell_sigs, bsp_exit_t, "buy", exit_lb):
                        exit_now, reason = True, "BSP买点出场"
                if not exit_now and hold >= cfg["max_hold_bars"]:
                    exit_now, reason = True, "最大持仓"

            # V7 子级别固定止盈（±N%）；15m 周期默认关闭，日线可开启
            if (not exit_now and cfg.get("use_v7_exits", False)
                    and cfg.get("use_v7_sub_tp", False)):
                _sub = cfg.get("v7_sub_tp_pct", 0.15)
                if position == 1 and px >= entry_px * (1.0 + _sub):
                    exit_now, reason = True, f"子级别止盈(+{_sub*100:.0f}%)"
                elif position == -1 and px <= entry_px * (1.0 - _sub):
                    exit_now, reason = True, f"子级别止盈(-{_sub*100:.0f}%)"

            if exit_now:
                slp    = cfg["slippage_pct"]
                raw_px = exit_price if exit_price is not None else px
                ep     = raw_px * (1 - slp * position)
                pnl    = position * size * (ep - entry_px)
                net    = pnl - size * ep * cfg["fee_rate"]
                balance += net
                # worst_pnl：持仓期间最大浮亏（用于 MaxDD 修正，不含手续费近似）
                worst_pnl = position * size * (worst_px - entry_px) if worst_px != 0 else net
                trades.append({
                    "dir": "long" if position==1 else "short",
                    "entry_t": df.index[entry_bar], "exit_t": df.index[t],
                    "entry_px": entry_px, "exit_px": ep,
                    "size": size, "pnl": net, "reason": reason,
                    "worst_pnl": min(worst_pnl, net),   # 不超过实际亏损
                })
                if cool_n > 0:
                    if position == 1:   long_cooldown  = t + cool_n
                    else:               short_cooldown = t + cool_n
                position = 0; entry_px = stop_px = size = peak_px = worst_px = 0.0; entry_bar = -1
                entry_atr = 0.0
                # V7 状态重置
                upthrust_trimmed = False; spring_trimmed = False
                last_zg_trimmed = 0.0; last_zd_trimmed = 999999.0

            # ── V7 减仓逻辑（持仓期未出场时触发）────────────────────────────────
            elif cfg.get("use_v7_exits", False) and position != 0:
                _fee = cfg.get("fee_rate", 0.0004)

                # ⑨ Upthrust 减仓（多头，每笔仅一次）
                # 前 bar 高量突破 ZG，当 bar 收盘回 ZG 下方 → 分发 50%
                if (position == 1 and not upthrust_trimmed
                        and wyk_arrays is not None and t >= 1):
                    _zs = _get_recent_zs_sure(zhongshus_t, t, cfg.get("max_zs_age", 200))
                    if _zs is not None:
                        _zg = float(_zs["zg"])
                        _vr = cfg.get("wyk_vol_ratio_high", 1.4)
                        if (high_arr[t-1] > _zg
                                and high_arr[t-1] <= _zg * (1 + cfg.get("upthrust_zg_spike", 0.05))
                                and close[t] < _zg
                                and wyk_arrays["vol_ratio"][t-1] > _vr):
                            _tr = cfg.get("v7_ut_trim", 0.50)
                            _tsz = size * _tr
                            _tpnl = (_tsz * (px - entry_px)) - _tsz * px * _fee
                            balance += _tpnl
                            size    -= _tsz
                            upthrust_trimmed = True
                            trades.append({
                                "dir": "long", "entry_t": df.index[entry_bar], "exit_t": df.index[t],
                                "entry_px": entry_px, "exit_px": px, "size": _tsz,
                                "pnl": _tpnl, "reason": "Upthrust减仓", "is_trim": True,
                                "worst_pnl": min(_tpnl, 0),
                            })

                # ⑩ ZG 再测减仓（多头，ZG 仍在现价上方，每 ZG 仅一次）
                if position == 1:
                    _vis = [_z for _z in zhongshus_t
                            if int(_z.get("end_idx", t+1)) <= t and float(_z["zg"]) > px]
                    if _vis:
                        _lzg = float(max(_vis, key=lambda z: int(z["end_idx"]))["zg"])
                        _prox = cfg.get("v7_zg_prox", 0.005)
                        if _lzg > last_zg_trimmed and hi >= _lzg * (1.0 - _prox):
                            _tr = cfg.get("v7_zg_trim", 0.30)
                            _tsz = size * _tr
                            _tpnl = (_tsz * (px - entry_px)) - _tsz * px * _fee
                            balance += _tpnl
                            size    -= _tsz
                            last_zg_trimmed = _lzg
                            trades.append({
                                "dir": "long", "entry_t": df.index[entry_bar], "exit_t": df.index[t],
                                "entry_px": entry_px, "exit_px": px, "size": _tsz,
                                "pnl": _tpnl, "reason": f"ZG减仓({_lzg:.0f})", "is_trim": True,
                                "worst_pnl": min(_tpnl, 0),
                            })

                # ⑨b Spring 减仓（空头，每笔仅一次）
                # 前 bar 低量跌破 ZD，当 bar 收盘回 ZD 上方 → 空头兑现 50%
                if (position == -1 and not spring_trimmed
                        and wyk_arrays is not None and t >= 2):
                    _zs = _get_recent_zs_sure(zhongshus_t, t, cfg.get("max_zs_age", 200))
                    if _zs is not None:
                        _zd = float(_zs["zd"])
                        _vlo = cfg.get("spring_vol_loose", 0.70)
                        _dip = cfg.get("spring_zd_dip",   0.05)
                        _lop = low_arr[t-1]
                        if (_lop < _zd and _lop >= _zd * (1 - _dip)
                                and close[t] >= _zd
                                and wyk_arrays["vol_ratio"][t-1] < _vlo
                                and low_arr[t-2] > _lop < low_arr[t]):   # V 形分形
                            _tr = cfg.get("v7_sp_trim", 0.50)
                            _tsz = size * _tr
                            _tpnl = (_tsz * (entry_px - px)) - _tsz * px * _fee
                            balance += _tpnl
                            size    -= _tsz
                            spring_trimmed = True
                            trades.append({
                                "dir": "short", "entry_t": df.index[entry_bar], "exit_t": df.index[t],
                                "entry_px": entry_px, "exit_px": px, "size": _tsz,
                                "pnl": _tpnl, "reason": "Spring减仓", "is_trim": True,
                                "worst_pnl": min(_tpnl, 0),
                            })

                # ⑩b ZD 再测减仓（空头，ZD 仍在现价下方，每 ZD 仅一次）
                if position == -1:
                    _vis = [_z for _z in zhongshus_t
                            if int(_z.get("end_idx", t+1)) <= t and float(_z["zd"]) < px]
                    if _vis:
                        _lzd = float(max(_vis, key=lambda z: int(z["end_idx"]))["zd"])
                        _prox = cfg.get("v7_zd_prox", 0.005)
                        if _lzd < last_zd_trimmed and lo <= _lzd * (1.0 + _prox):
                            _tr = cfg.get("v7_zd_trim", 0.30)
                            _tsz = size * _tr
                            _tpnl = (_tsz * (entry_px - px)) - _tsz * px * _fee
                            balance += _tpnl
                            size    -= _tsz
                            last_zd_trimmed = _lzd
                            trades.append({
                                "dir": "short", "entry_t": df.index[entry_bar], "exit_t": df.index[t],
                                "entry_px": entry_px, "exit_px": px, "size": _tsz,
                                "pnl": _tpnl, "reason": f"ZD减仓({_lzd:.0f})", "is_trim": True,
                                "worst_pnl": min(_tpnl, 0),
                            })

        # ── 入场 ──────────────────────────────────────────────────────────
        if position == 0:
            al  = reg in ("BULL","SUB_BULL","UNKNOWN")
            ash = reg in ("BEAR","CAUTION","UNKNOWN")
            if not cfg.get("use_mtf", True): al = ash = True

            # get_entry 可返回 (bool, bool) 或 (bool, bool, long_stop, short_stop)
            # long_stop / short_stop = None 表示用默认 ATR 止损
            entry_ret    = get_entry(t)
            try_buy      = entry_ret[0]
            try_sell     = entry_ret[1]
            custom_long_stop  = entry_ret[2] if len(entry_ret) > 2 else None
            custom_short_stop = entry_ret[3] if len(entry_ret) > 3 else None

            # AI 概率过滤：仅当 P(win) >= threshold 时才允许入场
            ai_allow_long  = (not ai_filter_fn) or (try_buy  and ai_filter_fn(t, "long"))
            ai_allow_short = (not ai_filter_fn) or (try_sell and ai_filter_fn(t, "short"))

            if al and try_buy and t >= long_cooldown and ai_allow_long:
                stop = custom_long_stop if custom_long_stop else px - cfg["atr_mult"] * atrv
                sz   = _calc_size(balance, px, stop, cfg)
                if sz > 0 and stop < px:
                    ep = px * (1 + cfg["slippage_pct"])
                    balance -= sz * ep * cfg["fee_rate"]
                    position = 1; entry_px = ep; stop_px = stop
                    size = sz; entry_bar = t; peak_px = px; worst_px = px; entry_atr = atrv

            elif ash and try_sell and t >= short_cooldown and ai_allow_short:
                stop = custom_short_stop if custom_short_stop else px + cfg["atr_mult"] * atrv
                sz   = _calc_size(balance, px, stop, cfg)
                if sz > 0 and stop > px:
                    ep = px * (1 - cfg["slippage_pct"])
                    balance -= sz * ep * cfg["fee_rate"]
                    position = -1; entry_px = ep; stop_px = stop
                    size = sz; entry_bar = t; peak_px = px; worst_px = px; entry_atr = atrv

    # 回测结束：强制平仓未平仓位
    if position != 0:
        t_end  = len(df) - 1
        raw_px = close[t_end] * (1 - cfg["slippage_pct"] * position)
        pnl    = position * size * (raw_px - entry_px)
        net    = pnl - size * raw_px * cfg["fee_rate"]
        balance += net
        # worst_pnl：持仓期间最大浮亏，与循环内的 trade 记录保持一致
        w_pnl = position * size * (worst_px - entry_px) if worst_px != 0 else net
        trades.append({
            "dir": "long" if position==1 else "short",
            "entry_t": df.index[entry_bar], "exit_t": df.index[t_end],
            "entry_px": entry_px, "exit_px": raw_px,
            "size": size, "pnl": net, "reason": "回测结束强制平仓",
            "worst_pnl": min(w_pnl, net),
        })
        entry_atr = 0.0
        long_cooldown = short_cooldown = -1

    return trades, balance


# ══════════════════════════════════════════════════════════════════════════════
# 报告
# ══════════════════════════════════════════════════════════════════════════════

def _report(label: str, trades: List[dict], init: float, final: float):
    # 区分减仓记录（is_trim=True）和完整平仓记录
    full_trades = [t for t in trades if not t.get("is_trim", False)]
    trim_trades = [t for t in trades if t.get("is_trim", False)]

    n = len(full_trades)
    if n == 0:
        print(f"\n  [{label}] ⚠ 无交易"); return
    wins = [t for t in full_trades if t["pnl"] > 0]
    loss = [t for t in full_trades if t["pnl"] <= 0]
    wr   = len(wins) / n * 100
    avg_w = np.mean([t["pnl"] for t in wins]) if wins else 0
    avg_l = np.mean([t["pnl"] for t in loss]) if loss else 0
    rr    = abs(avg_w / avg_l) if avg_l else float("inf")
    ret   = (final / init - 1) * 100

    # MaxDD / Sharpe：按所有 trades（含减仓）顺序计算权益曲线
    eq = [init]; cur = init
    peak, mdd = init, 0.0
    for tr in trades:
        worst_bal = cur + tr.get("worst_pnl", tr["pnl"])
        peak = max(peak, cur)
        mdd  = min(mdd, (worst_bal - peak) / peak * 100)
        cur += tr["pnl"]
        peak = max(peak, cur)
        mdd  = min(mdd, (cur - peak) / peak * 100)
        eq.append(cur)
    trade_rets = np.diff(eq) / np.maximum(np.array(eq[:-1]), 1e-9)
    all_ts = [t for t in trades if not t.get("is_trim", False)]  # 用全平计算时间跨度
    days = max(1,(all_ts[-1]["exit_t"]-all_ts[0]["entry_t"]).days) if all_ts else 1
    tpd  = n / days
    trades_per_year = tpd * 252
    sharpe = (np.mean(trade_rets) / np.std(trade_rets) * np.sqrt(trades_per_year)
              if len(trade_rets) > 1 and np.std(trade_rets) > 1e-10 else 0)
    longs  = [t for t in full_trades if t["dir"]=="long"]
    shorts = [t for t in full_trades if t["dir"]=="short"]
    rc     = Counter(t["reason"] for t in full_trades)

    print(f"\n  ── [{label}] ──────────────────────────────────────────────")
    print(f"  最终资金:  ${final:>12,.0f}   收益率  {ret:>+.1f}%")
    print(f"  MaxDD:    {mdd:>7.1f}%        Sharpe  {sharpe:.2f}")
    print(f"  交易次数:  {n}   胜率 {wr:.0f}%   盈亏比 {rr:.2f}")
    print(f"  多头: {len(longs)} 笔 / 胜 {len([t for t in longs if t['pnl']>0])/max(len(longs),1)*100:.0f}%"
          if longs else "  多头: 0 笔", end="    ")
    print(f"空头: {len(shorts)} 笔 / 胜 {len([t for t in shorts if t['pnl']>0])/max(len(shorts),1)*100:.0f}%"
          if shorts else "空头: 0 笔")
    print("  出场原因: " + "  |  ".join(f"{r} {c}次" for r,c in rc.most_common(6)))
    if trim_trades:
        trim_rc = Counter(t["reason"] for t in trim_trades)
        trim_pnl = sum(t["pnl"] for t in trim_trades)
        print(f"  减仓次数:  {len(trim_trades)}  减仓总盈亏: {trim_pnl:+,.1f}  "
              + "  ".join(f"{r} {c}次" for r,c in trim_rc.most_common(4)))
    return dict(ret=ret,mdd=mdd,sharpe=sharpe,n=n,wr=wr,rr=rr)


def _comparison_table(results: List[Tuple[str, float]]):
    """results = [(label, ret, mdd, sharpe, n, wr, rr), ...]"""
    w = 22
    print(f"\n{'═'*80}")
    print(f"  对比汇总（{len(results)} 个版本）")
    print(f"{'─'*80}")
    hdr = f"  {'指标':<12}"
    for label,*_ in results:
        hdr += f" {label:>{w}}"
    print(hdr)
    print(f"  {'─'*76}")
    rows = [
        (0,"收益率",   "{:>+.1f}%"),
        (1,"MaxDD",    "{:.1f}%"),
        (2,"Sharpe",   "{:.2f}"),
        (3,"交易次数", "{:d}"),
        (4,"胜率",     "{:.0f}%"),
        (5,"盈亏比",   "{:.2f}"),
    ]
    for idx, name, fmt in rows:
        row = f"  {name:<12}"
        for _, *vals in results:
            row += f" {fmt.format(vals[idx]):>{w}}"
        print(row)
    print(f"{'═'*80}")


# ══════════════════════════════════════════════════════════════════════════════
# 主函数
# ══════════════════════════════════════════════════════════════════════════════

def run_comparison(cfg: dict, end_ts_ms: int | None = None) -> dict:
    """
    运行四版本对比回测。
    end_ts_ms: 可选，指定 K 线截止时间戳（毫秒），用于 Walk-forward 历史验证。
    返回 {"mtf": stats_mtf, "nomtf": stats_nomtf} 以供外部汇总。
    """
    print(f"\n{'='*70}")
    print(f" 缠论 BSP 入场：前视偏差量化（六版本对比，含 V7 出场增强）")
    period_tag = "" if end_ts_ms is None else f"  截止 {pd.Timestamp(end_ts_ms, unit='ms'):%Y-%m-%d}"
    print(f" {cfg['symbol']}  {cfg['interval']}  {cfg['n_bars']} 根 K 线{period_tag}")
    print(f"{'='*70}\n")

    # 1. 数据
    print("[1] 拉取 K 线数据...")
    df    = _load_klines(cfg["symbol"], cfg["interval"], cfg["n_bars"], end_ts_ms)
    print(f"    {len(df)} 根  {df.index[0]} → {df.index[-1]}")
    close = df["close"].values.astype(float)
    high  = df["high"].values.astype(float)
    low   = df["low"].values.astype(float)
    atr   = talib.ATR(high, low, close, timeperiod=cfg["atr_period"])

    # 2. MTF
    upper_idx = None; upper_reg = None
    if cfg.get("use_mtf", True):
        up_tf = cfg.get("upper_interval") or _UPPER_TF_MAP.get(cfg["interval"],"1h")
        n_up  = max(cfg.get("n_upper_bars",250), cfg["ma_long"]+20)
        print(f"[2] 拉取上级周期 {up_tf} ({n_up} 根)...")
        df_up = _load_klines(cfg["symbol"], up_tf, n_up, end_ts_ms)
        df_up = _precompute_upper_ma(df_up, cfg["ma_long"], cfg["ma_mid"], cfg["ma_short"])
        upper_idx = df_up.index; upper_reg = df_up["regime"]
        print(f"    {len(df_up)} 根")

    # 2b. AI 模型（可选）：预加载模型 + 预计算特征 DataFrame
    ai_predictor = _try_load_predictor(cfg.get("ai_bundle"))
    df_feat: pd.DataFrame = pd.DataFrame()   # 空 DataFrame 代表 AI 未启用
    if ai_predictor is not None:
        print("[2b] 预计算 AI 特征 DataFrame（节省单笔重复计算）...")
        df_feat = _precompute_feat_df(df)
        print(f"     特征 DataFrame shape: {df_feat.shape}")

    # 3. 全量 chanpy（A/B 版本共用）
    print("[3] 全量 chanpy 预计算...")
    la = build_full_chanpy(df, cfg["interval"])
    buy_full, sell_full, zs_full = la["buy"], la["sell"], la["zhongshus"]

    def full_chan_data(t):
        return buy_full, sell_full, zs_full

    # 版本 A：全量 chanpy，入场无延迟（纯前视）
    lag_a = cfg.get("la_conf_lag_a", 0)
    lb    = cfg.get("entry_lookback", 2)
    def entry_A(t):
        eff = t - lag_a
        if eff < 0: return False, False
        return (
            _has_bsp_23(buy_full, sell_full, eff, "buy",  lb),
            _has_bsp_23(buy_full, sell_full, eff, "sell", lb),
        )

    # 版本 B：全量 chanpy，入场检查往前偏移 conf_lag 根（确认延迟）
    lag_b = cfg.get("la_conf_lag_b", 5)
    def entry_B(t):
        eff = t - lag_b   # 检查 lag_b 根前的 BSP
        if eff < 0: return False, False
        return (
            _has_bsp_23(buy_full, sell_full, eff, "buy",  lb),
            _has_bsp_23(buy_full, sell_full, eff, "sell", lb),
        )

    # ── 版本 E：ATR速度 + Regime对齐 的「动态延迟」 ────────────────────────────
    # 设计逻辑：
    #   固定 lag=5 在牛市里空头入场太晚（correction 只持续 3-4 根就反弹）。
    #   动态 lag 根据 BSP 发生时刻的市场速度决定等多久才入场：
    #     - ATR 快速扩张 → 强趋势启动 → lag 短（2-3根），尽早入场
    #     - ATR 收缩/横盘 → 信号需更多确认 → lag 长（6-7根）
    #   叠加 Regime 对齐修正（仅在 use_regime=True 时启用）：
    #     - 顺势信号（多 × BULL / 空 × BEAR）→ lag 再缩短 1 根
    #     - 强逆势信号（多 × BEAR）           → lag 再延长 1 根
    #
    # 关键设计：discovery 集合按 MTF 开关分别建立，确保 E(NoMTF) 不泄漏 Regime 信息。
    # 实现：预计算每个 BSP 发生时的动态 lag，在 (signal_bar + lag) 处标记"可入场"，
    #       strategy loop 直接查 discovery_set O(1)。
    atr_slow = talib.EMA(atr, timeperiod=cfg.get("dyn_lag_atr_ema", 50))

    def _build_disc(use_regime: bool) -> tuple[dict, dict]:
        """
        构建 Version E 的 discovery 集合。
        use_regime=True  → Regime 对齐修正生效（用于 E(MTF)）
        use_regime=False → 仅 ATR 速度，无 Regime 信息（用于 E(NoMTF)）
        """
        ui = upper_idx if use_regime else None
        ur = upper_reg if use_regime else None

        def dyn_lag(bar: int, direction: str) -> int:
            av  = atr[bar]      if not np.isnan(atr[bar])      else 0.0
            as_ = atr_slow[bar] if not np.isnan(atr_slow[bar]) else av
            ratio = av / as_ if as_ > 0 else 1.0

            # ATR 扩张 → 趋势启动快 → 短 lag；ATR 收缩 → 需要更多确认 → 长 lag
            if   ratio >= 1.4:  base = 2
            elif ratio >= 1.1:  base = 3
            elif ratio >= 0.85: base = 5
            else:               base = 7

            # Regime 对齐修正（仅当 use_regime=True 且有上级数据时）
            if ui is not None:
                idx = ui.searchsorted(df.index[bar], side="right") - 2
                reg = ur.iloc[idx] if 0 <= idx < len(ur) else "UNKNOWN"
                aligned = (direction == "buy"  and reg in ("BULL", "SUB_BULL")) or \
                          (direction == "sell" and reg in ("BEAR", "CAUTION"))
                counter = (direction == "buy"  and reg in ("BEAR",)) or \
                          (direction == "sell" and reg in ("BULL",))
                if aligned: base -= 1
                if counter: base += 1

            return max(cfg.get("dyn_lag_min", 2), min(cfg.get("dyn_lag_max", 8), base))

        buy_disc:  dict[int, int] = {}   # discovery_bar → signal_bar
        sell_disc: dict[int, int] = {}
        warmup = cfg["warmup_bars"]
        for _bar in range(warmup, len(df)):
            # lookback=1 → 精确检查 _bar 本身有无 BSP（而非窗口扫描，避免重复触发）
            if _has_bsp_23(buy_full,  sell_full, _bar, "buy",  1):
                _d = _bar + dyn_lag(_bar, "buy")
                if _d < len(df) and _d not in buy_disc:
                    buy_disc[_d] = _bar
            if _has_bsp_23(buy_full, sell_full, _bar, "sell", 1):
                _d = _bar + dyn_lag(_bar, "sell")
                if _d < len(df) and _d not in sell_disc:
                    sell_disc[_d] = _bar
        return buy_disc, sell_disc

    # 版本 D：BSP B（5根延迟）+ 威科夫双重校验
    print("[3b] 构建威科夫数组（版本 D 用）...")
    wyk_arrays = build_wyckoff_arrays(df, cfg)
    high_arr = df["high"].values.astype(float)
    low_arr  = df["low"].values.astype(float)

    def entry_D(t):
        # 版本 D：缠论 BSP（5根延迟） + 威科夫双重校验
        #
        # 时间对齐逻辑：
        #   BSP 发生在 bar K（= eff_t 附近），检测延迟 lag_b 根后（bar t）才"知道"
        #   威科夫条件应检查 BSP 发生时刻附近（bars [K-1, K+lag_b] 的 window 内），
        #   而不是仅在 bar t 当根检查——否则价格已离 BSP 结构位太远。
        #
        # 实现：在 [eff_t, t] 这个窗口（BSP 发生到检测期间）内，
        #   任意一根 bar 满足威科夫条件即通过校验。
        eff = t - lag_b                      # BSP 发生位置（约在此 bar 附近）
        if eff < 0: return (False, False, None, None)
        has_b = _has_bsp_23(buy_full, sell_full, eff, "buy",  lb)
        has_s = _has_bsp_23(buy_full, sell_full, eff, "sell", lb)
        if not has_b and not has_s:
            return (False, False, None, None)

        long_stop = short_stop = None

        if has_b:
            # 在 [eff, t] 窗口内找威科夫多头信号（Spring / SOS/ZD）
            ok_any, best_ws = False, None
            for k in range(max(2, eff), t + 1):
                ok, ws = _wyk_long_ok(wyk_arrays, k, close, low_arr, zs_full, cfg)
                if ok:
                    ok_any, best_ws = True, ws
                    break       # 找到最早的满足点即可
            if not ok_any:
                has_b = False
            elif cfg.get("wyk_use_struct_stop", True):
                long_stop = best_ws

        if has_s:
            # 在 [eff, t] 窗口内找威科夫空头信号（Upthrust）
            ok_any, best_ws = False, None
            for k in range(max(1, eff), t + 1):
                ok, ws = _wyk_short_ok(wyk_arrays, k, close, high_arr, zs_full, cfg)
                if ok:
                    ok_any, best_ws = True, ws
                    break
            if not ok_any:
                has_s = False
            elif cfg.get("wyk_use_struct_stop", True):
                short_stop = best_ws

        return (has_b, has_s, long_stop, short_stop)

    # 4. 滚动 chanpy（版本 C）
    rechunk = cfg["rechunk_bars"]
    print(f"[4] 滚动 chanpy 预计算（版本 C，rechunk={rechunk}）...")
    rt_cache = build_rolling_cache(
        df, cfg["interval"],
        rechunk=rechunk,
        window=cfg["window_bars"],
        warmup=cfg["warmup_bars"],
    )
    rt_buy_valid, rt_sell_valid = build_rolling_entry_sets(
        rt_cache,
        signal_valid_bars=cfg["signal_valid_bars"],
        edge_margin=cfg["edge_margin"],
        n_bars=len(df),
    )
    print(f"    买入有效 bar: {len(rt_buy_valid)}  卖出有效 bar: {len(rt_sell_valid)}")

    rt_lookup = build_rolling_epoch_lookup(rt_cache)
    def rt_chan_data(t):
        ep = latest_epoch_data(rt_lookup, t)
        if ep is None: return [], [], []
        zs, buy, sell = ep
        return buy, sell, zs

    def entry_C(t):
        return (t in rt_buy_valid), (t in rt_sell_valid)

    # ── 内部辅助：跑一组版本，返回 stats list ─────────────────────────
    def _run_group(use_mtf_flag: bool) -> List[Tuple]:
        tag  = "MTF" if use_mtf_flag else "NoMTF"
        cfg_ = {**cfg, "use_mtf": use_mtf_flag}
        ui   = upper_idx if use_mtf_flag else None
        ur   = upper_reg if use_mtf_flag else None

        # 版本 B：入场/出场均延迟 lag_b 根，消除 BSP 出场前视偏差
        cfg_b = {**cfg_, "bsp_exit_lag": lag_b}

        # 版本 E：动态 lag discovery 集合（按 use_mtf_flag 决定是否使用 Regime 修正）
        # 重要：在每次 _run_group 里独立构建，确保 E(MTF) 与 E(NoMTF) 各自只用对应信息，
        #        避免 E(NoMTF) 泄漏 MTF Regime 数据。
        print(f"  [3c-{tag}] 构建 E 动态 lag discovery 集合（use_regime={use_mtf_flag}）...")
        _buy_disc, _sell_disc = _build_disc(use_regime=use_mtf_flag)
        print(f"         买入 discovery bars: {len(_buy_disc)}  卖出 discovery bars: {len(_sell_disc)}")

        def entry_E(t):
            return (t in _buy_disc), (t in _sell_disc)

        # E 版本出场也用固定延迟 lag_b=5，与 B 保持一致的前视消除方式
        cfg_e = {**cfg_, "bsp_exit_lag": lag_b}

        # 版本 F：B延迟5 + V7出场增强（ZD棘轮+子级别止盈+Upthrust/ZG/Spring/ZD减仓）
        cfg_bv7 = {**cfg_b, "use_v7_exits": True}

        # 格式：(label, exit_data_fn, entry_fn, cfg, ai_fn, wyk_arr)
        labels_entries = [
            (f"A全量({tag})",        full_chan_data, entry_A, cfg_,    None, None),
            (f"B延迟5({tag})",       full_chan_data, entry_B, cfg_b,   None, None),
            (f"C滚动({tag})",        full_chan_data, entry_C, cfg_,    None, None),
            (f"D缠+威科夫({tag})",   full_chan_data, entry_D, cfg_,    None, None),
            (f"E动态lag({tag})",     full_chan_data, entry_E, cfg_e,   None, None),
            (f"F B+V7出场({tag})",   full_chan_data, entry_B, cfg_bv7, None, wyk_arrays),  # V7
        ]

        # ── AI 过滤版本（B+AI）：仅当 ai_bundle 配置时才运行 ────────────────────
        if ai_predictor is not None and use_mtf_flag:
            ai_filter = _make_ai_filter(
                df, df_feat, buy_full, sell_full,
                ai_predictor, float(cfg.get("ai_threshold", 0.55)),
                lag_b, int(cfg.get("entry_lookback", 2)),
                float(cfg.get("atr_mult", 3.0)),
            )
            labels_entries.append(
                (f"B+AI({tag})", full_chan_data, entry_B, cfg_b, ai_filter, None)
            )

        init_ = cfg["initial_balance"]
        result = []
        for label, exit_fn, entry_fn, cfg_v, ai_fn, wyk_arr in labels_entries:
            print(f"[运行 {tag}] {label}...")
            trades, bal = _run_strategy(label, df, close, high, low, atr, ui, ur,
                                        exit_fn, entry_fn, cfg_v, ai_fn, wyk_arr)
            s = _report(label, trades, init_, bal)
            result.append((label, s["ret"], s["mdd"], s["sharpe"], s["n"], s["wr"], s["rr"])
                          if s else (label, 0.0, 0.0, 0.0, 0, 0.0, 0.0))
        return result

    # 5. 跑有 MTF / 无 MTF 两组，共 8 次
    print(f"\n{'─'*60}")
    print(f"[5] 有 MTF 过滤（1H MA200/150/100）")
    print(f"{'─'*60}")
    stats_mtf   = _run_group(use_mtf_flag=True)

    print(f"\n{'─'*60}")
    print(f"[6] 无 MTF 过滤")
    print(f"{'─'*60}")
    stats_nomtf = _run_group(use_mtf_flag=False)

    # 6. 对比报告（重点展示 B vs D 对比）
    print(f"\n{'═'*80}")
    print(f"  核心对比：有 MTF 各版本")
    _comparison_table(stats_mtf)

    print(f"\n{'═'*80}")
    print(f"  核心对比：无 MTF 各版本")
    _comparison_table(stats_nomtf)

    # 专项对比：B vs F(V7出场) vs D vs E
    b_mtf = stats_mtf[1];  d_mtf = stats_mtf[3];  e_mtf = stats_mtf[4];  f_mtf = stats_mtf[5]
    b_no  = stats_nomtf[1]; d_no  = stats_nomtf[3]; e_no  = stats_nomtf[4]; f_no  = stats_nomtf[5]
    rows = [
        (1,"收益率",   "{:>+.1f}%"),
        (2,"MaxDD",    "{:.1f}%"),
        (3,"Sharpe",   "{:.2f}"),
        (4,"交易次数", "{:d}"),
        (5,"胜率",     "{:.0f}%"),
        (6,"盈亏比",   "{:.2f}"),
    ]
    print(f"\n{'═'*90}")
    print(f"  核心对比：B 固定延迟5  vs  F B+V7出场  vs  D 缠+威科夫  vs  E 动态延迟")
    print(f"{'─'*90}")
    print(f"  {'指标':<12} {'B(有MTF)':>13} {'F V7(有MTF)':>13} {'D(有MTF)':>13} "
          f"{'B(无MTF)':>13} {'F V7(无MTF)':>13}")
    print(f"  {'─'*85}")
    for idx, name, fmt in rows:
        print(f"  {name:<12}"
              f" {fmt.format(b_mtf[idx]):>13}"
              f" {fmt.format(f_mtf[idx]):>13}"
              f" {fmt.format(d_mtf[idx]):>13}"
              f" {fmt.format(b_no[idx]):>13}"
              f" {fmt.format(f_no[idx]):>13}")
    print(f"{'═'*90}")

    # V7 出场贡献（F vs B）
    for tag, b, f_ in [("有MTF", b_mtf, f_mtf), ("无MTF", b_no, f_no)]:
        ret_d = f_[1] - b[1]; mdd_d = f_[2] - b[2]; n_d = f_[4] - b[4]
        sign  = "✓ 提升" if ret_d > 0 else "✗ 拖累"
        print(f"  [{tag}] V7出场(F) vs 固定5(B): 收益 {ret_d:+.1f} ppt  "
              f"MaxDD {mdd_d:+.1f}%  交易数 {n_d:+d}  → {sign}")

    # 动态 lag 贡献（E vs B）
    for tag, b, e in [("有MTF", b_mtf, e_mtf), ("无MTF", b_no, e_no)]:
        ret_d = e[1] - b[1]; mdd_d = e[2] - b[2]; n_d = e[4] - b[4]
        sign  = "✓ 提升" if ret_d > 0 else "✗ 拖累"
        print(f"  [{tag}] 动态lag(E) vs 固定5(B): 收益 {ret_d:+.1f} ppt  "
              f"MaxDD {mdd_d:+.1f}%  交易数 {n_d:+d}  → {sign}")

    # 威科夫校验贡献（D vs B）
    for tag, b, d in [("有MTF", b_mtf, d_mtf), ("无MTF", b_no, d_no)]:
        ret_d = d[1] - b[1]; mdd_d = d[2] - b[2]; n_d = d[4] - b[4]
        sign  = "✓ 提升" if ret_d > 0 else "✗ 拖累"
        print(f"  [{tag}] 威科夫(D)  vs 固定5(B): 收益 {ret_d:+.1f} ppt  "
              f"MaxDD {mdd_d:+.1f}%  交易数 {n_d:+d}  → {sign}")

    # AI 过滤贡献（B+AI vs B），仅当模型已加载时打印
    if ai_predictor is not None:
        # B+AI 追加在 stats_mtf 末尾（index 6，因 F 占了 5）
        if len(stats_mtf) > 6:
            bai_mtf = stats_mtf[6]
            print(f"\n{'═'*80}")
            print(f"  AI 过滤专项对比（B(MTF) vs B+AI(MTF)，阈值={cfg.get('ai_threshold',0.55):.2f}）")
            print(f"{'─'*80}")
            print(f"  {'指标':<12} {'B(MTF)':>15} {'B+AI(MTF)':>15} {'AI贡献':>12}")
            print(f"  {'─'*54}")
            for idx, name, fmt in rows:
                bv   = b_mtf[idx]
                baiv = bai_mtf[idx]
                diff = baiv - bv
                diff_s = (f"{diff:+.1f} ppt" if "%" in fmt else
                          f"{diff:+.2f}"      if "." in fmt else
                          f"{diff:+d}")
                print(f"  {name:<12} {fmt.format(bv):>15} {fmt.format(baiv):>15} {diff_s:>12}")
            print(f"{'═'*80}")
            sign = "✓ 提升" if bai_mtf[1] > b_mtf[1] else "✗ 拖累"
            ret_d = bai_mtf[1] - b_mtf[1]; n_d = bai_mtf[4] - b_mtf[4]
            print(f"  AI 过滤(B+AI) vs 固定5(B): 收益 {ret_d:+.1f} ppt  "
                  f"交易数 {n_d:+d}  阈值={cfg.get('ai_threshold',0.55):.2f}  → {sign}")

    return {"mtf": stats_mtf, "nomtf": stats_nomtf}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="缠论 BSP 五版本 + AI 对比回测")
    ap.add_argument("--symbol",       default=CONFIG["symbol"])
    ap.add_argument("--interval",     default=CONFIG["interval"])
    ap.add_argument("--n-bars",       type=int, default=CONFIG["n_bars"])
    ap.add_argument("--ai-bundle",    default=None,
                    help="ai_optim bundle .pkl 路径；提供后自动运行 B+AI 对比")
    ap.add_argument("--ai-threshold", type=float, default=0.55,
                    help="AI 概率过滤阈值 (default: 0.55)")
    args = ap.parse_args()

    cfg = {**CONFIG,
           "symbol":       args.symbol,
           "interval":     args.interval,
           "n_bars":       args.n_bars,
           "ai_bundle":    args.ai_bundle,
           "ai_threshold": args.ai_threshold}
    run_comparison(cfg)
