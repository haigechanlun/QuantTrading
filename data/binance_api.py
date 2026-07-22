"""Binance public kline helper (optional API keys for higher rate limits)."""
from __future__ import annotations

import os
import sys
import time
from typing import Optional

import pandas as pd
from binance.client import Client

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

try:
    from config import API_KEY, API_SECRET  # type: ignore
except Exception:
    API_KEY, API_SECRET = None, None

client = Client(API_KEY, API_SECRET)

_INTERVAL_MS = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "6h": 21_600_000,
    "12h": 43_200_000,
    "1d": 86_400_000,
}


def get_klines(symbol: str, interval: str, total_limit: int = 5000) -> pd.DataFrame:
    """
    Paginate Binance klines backward from *now* until ``total_limit`` bars.

    Binance returns only the latest page when ``startTime`` is omitted, so we
    must start at ``now - limit * interval_ms`` and walk forward.
    """
    interval_ms = _INTERVAL_MS.get(interval.lower(), 900_000)
    now_ms = int(time.time() * 1000)
    start_ms = now_ms - total_limit * interval_ms - interval_ms

    all_klines = []
    per_page = 1000
    fetch_start = start_ms

    while len(all_klines) < total_limit:
        fetch_limit = min(per_page, total_limit - len(all_klines))
        batch = client.get_klines(
            symbol=symbol,
            interval=interval,
            limit=fetch_limit,
            startTime=fetch_start,
            endTime=now_ms,
        )
        if not batch:
            break
        all_klines.extend(batch)
        fetch_start = batch[-1][6] + 1  # close_time + 1ms
        if len(batch) < per_page:
            break
        time.sleep(0.1)

    all_klines = all_klines[-total_limit:]
    df = pd.DataFrame(
        all_klines,
        columns=[
            "time",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "qav",
            "trades",
            "tbbav",
            "tbqav",
            "ignore",
        ],
    )
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df["time"] = pd.to_datetime(df["time"], unit="ms")
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms")
    return df


if __name__ == "__main__":
    print(get_klines("ETHUSDT", "15m", 1000))
