"""
core/wyckoff_utils.py — Wyckoff VSA 共享工具函数
=================================================

从 backtest/wyckoff_chan.py 提取的核心函数，供 live/signal_notify.py 等模块复用。
backtest/wyckoff_chan.py 保留自己的本地副本，两者独立演进。

公开 API:
  _get_recent_zs(zhongshus, t, max_age) -> Optional[dict]
  build_wyckoff_arrays(df, cfg)         -> dict
  check_upthrust(wyk, t, close, high, zhongshus, cfg) -> (bool, float, str)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import List, Optional, Tuple


def _get_recent_zs(zhongshus: List[dict], t: int, max_age: int) -> Optional[dict]:
    """
    获取 bar t 时可见的最近已确认中枢（sure=True，end_idx <= t，不超过 max_age bars）。
    过滤 sure=False（正在形成中）的中枢，避免前视偏差。
    """
    best = None
    for z in zhongshus:
        if not z.get("sure", True):      # 跳过未确认（forming）中枢
            continue
        if z["end_idx"] > t:
            continue
        if t - z["end_idx"] > max_age:
            continue
        if best is None or z["end_idx"] > best["end_idx"]:
            best = z
    return best


def build_wyckoff_arrays(df: pd.DataFrame, cfg: dict) -> dict:
    """
    计算 Wyckoff VSA 所需的滚动指标数组。

    返回 dict，包含:
      close_pos     — 收盘价在振幅中的相对位置 [0, 1]
      vol_ratio     — 当前成交量 / 滚动均量
      spread_ratio  — 当前振幅 / 滚动均振幅
    """
    w = cfg.get("wyk_vol_window", 20)
    high   = df["high"].astype(float)
    low    = df["low"].astype(float)
    close  = df["close"].astype(float)
    vol    = df["volume"].astype(float)

    spread   = high - low
    avg_vol  = vol.rolling(w, min_periods=w).mean()
    avg_sp   = spread.rolling(w, min_periods=w).mean()

    close_pos    = ((close - low) / spread.replace(0, np.nan)).fillna(0.5)
    vol_ratio    = (vol / avg_vol.replace(0, np.nan)).fillna(1.0)
    sp_ratio     = (spread / avg_sp.replace(0, np.nan)).fillna(1.0)

    return {
        "close_pos":    close_pos.values,
        "vol_ratio":    vol_ratio.values,
        "spread_ratio": sp_ratio.values,
    }


def check_spring(
    wyk: dict,
    t: int,
    close: "np.ndarray",
    low: "np.ndarray",
    zhongshus: List[dict],
    cfg: dict,
) -> Tuple[bool, float, str]:
    """
    Spring 检测：前一根 K 线低点跌破中枢 ZD（低量），当前收盘回到 ZD 上方。

    用途：空头持仓时发现 Spring 信号 → 减仓 50%（支撑确认，空头浮盈兑现）。

    参数:
      wyk        — build_wyckoff_arrays() 返回的 dict
      t          — 当前 bar 索引
      close      — 收盘价 numpy 数组
      low        — 最低价 numpy 数组
      zhongshus  — 中枢列表
      cfg        — 配置 dict，读取以下键:
                     max_zs_age         (default 200)
                     spring_zd_dip      (default 0.05)  最大跌破 ZD 幅度
                     spring_vol_loose   (default 0.70)  低量阈值（vol_ratio < 此值）
                     spring_fractal     (default True)  是否要求 V 形分形确认

    返回:
      (triggered: bool, stop_price: float, label: str)
    """
    if t < 2:
        return False, 0.0, ""

    zs = _get_recent_zs(zhongshus, t, cfg.get("max_zs_age", 200))
    if zs is None:
        return False, 0.0, ""
    zd = float(zs["zd"])

    # 可选：V 形分形确认（连续两根前低 > 当前最低 < 当前低）
    if cfg.get("spring_fractal", True):
        if not (float(low[t - 2]) > float(low[t - 1]) and float(low[t - 1]) < float(low[t])):
            return False, 0.0, ""

    lo_prev  = float(low[t - 1])
    cl_curr  = float(close[t])
    vr_prev  = float(wyk["vol_ratio"][t - 1])
    zd_dip   = cfg.get("spring_zd_dip", 0.05)
    vol_low  = cfg.get("spring_vol_loose", 0.70)

    spring_ok = (
        lo_prev < zd                              # 跌破 ZD
        and lo_prev >= zd * (1.0 - zd_dip)        # 未跌破太多
        and cl_curr >= zd                          # 收盘回到 ZD 上方
        and vr_prev < vol_low                      # 低量（缩量反弹）
    )
    if spring_ok:
        stop_buffer = cfg.get("stop_buffer", 0.98)
        stop = lo_prev * stop_buffer               # 止损在 Spring 低点下方
        return True, stop, "Spring"
    return False, 0.0, ""


def check_upthrust(
    wyk: dict,
    t: int,
    close: "np.ndarray",
    high: "np.ndarray",
    zhongshus: List[dict],
    cfg: dict,
) -> Tuple[bool, float, str]:
    """
    Upthrust 检测：价格在前一根突破中枢 ZG（高量），当前收盘回落到 ZG 下方。

    用途：多头持仓时发现 Upthrust 信号 → 减仓 50%，锁定部分利润。

    参数:
      wyk        — build_wyckoff_arrays() 返回的 dict
      t          — 当前 bar 索引（最新已完成 bar）
      close      — 收盘价 numpy 数组
      high       — 最高价 numpy 数组
      zhongshus  — 中枢列表（chanpy 返回格式，含 zd/zg/end_idx/sure）
      cfg        — 配置 dict，读取以下键:
                     max_zs_age         (default 200)
                     upthrust_zg_spike  (default 0.05)
                     wyk_vol_ratio_high (default 1.5)

    返回:
      (triggered: bool, stop_price: float, label: str)
    """
    if t < 1:
        return False, 0.0, ""

    zs = _get_recent_zs(zhongshus, t, cfg.get("max_zs_age", 200))
    if zs is None:
        return False, 0.0, ""
    zg = float(zs["zg"])

    hi_prev  = float(high[t - 1])
    cl_curr  = float(close[t])
    vr_prev  = float(wyk["vol_ratio"][t - 1])
    zg_spike = cfg.get("upthrust_zg_spike", 0.05)
    vr_high  = cfg.get("wyk_vol_ratio_high", 1.5)

    ut_ok = (
        hi_prev > zg                          # 前一根突破 ZG
        and hi_prev <= zg * (1.0 + zg_spike)  # 未过度突破
        and cl_curr < zg                       # 当前收盘回到 ZG 下方
        and vr_prev > vr_high                  # 高量确认
    )
    if ut_ok:
        stop_buffer = cfg.get("stop_buffer", 0.98)
        stop = hi_prev / stop_buffer           # 止损在 Upthrust 高点上方
        return True, stop, "Upthrust"
    return False, 0.0, ""
