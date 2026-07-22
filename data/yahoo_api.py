"""
data/yahoo_api.py — Yahoo Finance K 线获取（无需 API Key，供回测用）

支持品种（示例）：
  GC=F     — COMEX 黄金期货（与 Gate TradFi XAUUSD CFD 高度相关）
  SI=F     — 白银期货
  CL=F     — 原油期货

15m 数据：最多回溯 ~60 天（约 5000 根含休市空洞）
1h  数据：最多回溯 ~730 天（约 14000 根）
1d  数据：可回溯 10 年以上

市场休市期间（周末/节假日）返回 null，已在此函数中自动过滤。
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import pandas as pd
import requests

logger = logging.getLogger(__name__)

_BASE_URL  = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
_HEADERS   = {"User-Agent": "Mozilla/5.0 (compatible; QuantTrading/1.0)"}
_TIMEOUT   = (5.0, 20.0)

# interval → (yahoo_interval, max_range) 映射
# 注意：daily "range=max" 对部分 Yahoo 品种（如 ^GSPC）返回季度聚合数据而非逐日数据；
# 改用 "5y" 约 1260 根日线，适合回测使用（如需更长历史可手动传 "10y" / "max"）。
_INTERVAL_MAP = {
    "1m":  ("1m",  "7d"),
    "5m":  ("5m",  "60d"),
    "15m": ("15m", "60d"),
    "30m": ("30m", "60d"),
    "1h":  ("1h",  "730d"),
    "4h":  ("60m", "730d"),   # Yahoo 无原生 4h，使用 1h 代替
    "1d":  ("1d",  "5y"),     # "max" 对指数类品种返回季度聚合而非逐日，改用 5y
    "1D":  ("1d",  "5y"),
    "d":   ("1d",  "5y"),
}


def get_klines(
    symbol: str,
    interval: str = "15m",
    total_limit: int = 5000,
) -> Optional[pd.DataFrame]:
    """
    从 Yahoo Finance 拉取 K 线。

    返回 DataFrame（time 列为 UTC naive DatetimeIndex）：
      open / high / low / close / volume

    gold futures: symbol = "GC=F"
    """
    yahoo_interval, max_range = _INTERVAL_MAP.get(interval, ("1d", "max"))

    params = {
        "interval": yahoo_interval,
        "range":    max_range,
    }

    try:
        r = requests.get(
            _BASE_URL.format(symbol=symbol),
            params=params,
            headers=_HEADERS,
            timeout=_TIMEOUT,
        )
        r.raise_for_status()
        data = r.json()
    except Exception as _e:
        logger.error("Yahoo Finance 请求失败 %s/%s: %s", symbol, interval, _e)
        return None

    chart_result = (data.get("chart") or {}).get("result") or []
    if not chart_result:
        err = (data.get("chart") or {}).get("error") or "unknown error"
        logger.error("Yahoo Finance 无数据 %s/%s: %s", symbol, interval, err)
        return None

    result   = chart_result[0]
    timestamps = result.get("timestamp") or []
    quote    = (result.get("indicators") or {}).get("quote") or [{}]
    q        = quote[0]

    opens   = q.get("open")   or []
    highs   = q.get("high")   or []
    lows    = q.get("low")    or []
    closes  = q.get("close")  or []
    volumes = q.get("volume") or []

    rows = []
    for i, ts in enumerate(timestamps):
        c = closes[i] if i < len(closes) else None
        if c is None:
            continue
        rows.append({
            "time":   pd.Timestamp(ts, unit="s", tz="UTC"),
            "open":   float(opens[i])   if i < len(opens)   and opens[i]   is not None else float(c),
            "high":   float(highs[i])   if i < len(highs)   and highs[i]   is not None else float(c),
            "low":    float(lows[i])    if i < len(lows)    and lows[i]    is not None else float(c),
            "close":  float(c),
            "volume": float(volumes[i]) if i < len(volumes) and volumes[i] is not None else 0.0,
        })

    if not rows:
        logger.error("Yahoo Finance K 线解析为空: %s/%s", symbol, interval)
        return None

    df = pd.DataFrame(rows)
    df["time"] = df["time"].dt.tz_convert(None)   # UTC naive，与 chanpy 兼容
    df = df.set_index("time").sort_index()
    df = df.tail(total_limit).copy()

    logger.debug("Yahoo Finance %s/%s: 获取 %d 根（有效）", symbol, interval, len(df))
    return df
