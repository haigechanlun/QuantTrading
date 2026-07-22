"""
UpperTFBSPMonitor — 上级周期缠论宏观买卖点监控
================================================

从 Quantiacs V7/V9 移植。V9 在 BTC 日线上运行 chanpy，当出现确认的
二卖/三卖信号时：关闭所有多头仓位 + 设置冷静期。

这里改为"上级周期"框架：

    15m 策略 → 监控 BTC 1H 缠论买卖点
    1H  策略 → 监控 BTC 4H 缠论买卖点

双向逻辑：
    BSP 卖点（2/3卖）→ 宏观做空信号 → 关闭所有多头 + 多头冷静期
    BSP 买点（2/3买）→ 宏观做多信号 → 关闭所有空头 + 空头冷静期

用法（嵌入实盘主循环）
-----------------------
    monitor = UpperTFBSPMonitor(
        symbol="BTCUSDT",
        trading_interval="15m",
        klines_fn=get_klines,
    )
    signal = monitor.check()
    if signal.close_all_longs:
        # 关闭所有多头
        engine.close_long_position("BTC宏观顶")
        monitor.trigger_long_cooldown()
    if signal.close_all_shorts:
        engine.close_short_position("BTC宏观底")
        monitor.trigger_short_cooldown()
    if monitor.is_long_cooled_down():
        # 允许开新多
        ...
"""

from __future__ import annotations

import logging
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _BASE_DIR not in sys.path:
    sys.path.insert(0, _BASE_DIR)

try:
    from core.chanpy_engine import analyze_chanpy, ChanPyEngineConfig
    from core.chan_logic import (
        pick_second_third_bsp_at_bar,
        prepare_chanpy_df,
        normalize_bsp_classes_from_csv,
    )
    _CHANPY_AVAILABLE = True
except ImportError:
    _CHANPY_AVAILABLE = False
    logger.warning("UpperTFBSPMonitor: chanpy 模块未找到，BSP 检测功能不可用")

# 与现有实盘 MTF 映射一致
from .mtf_trend_gate import UPPER_TF_MAP


@dataclass
class BSPSignal:
    """UpperTFBSPMonitor.check() 的返回值。"""

    upper_interval: str = ""
    checked_at: datetime = field(default_factory=datetime.now)

    # ── 卖点（宏观顶部）→ 关闭多头 ──
    close_all_longs: bool = False     # 确认 BSP 卖点 → 应平多
    bsp_sell_type: str = ""           # "second_sell" / "third_sell" / ""
    bsp_sell_price: float = 0.0

    # ── 买点（宏观底部）→ 关闭空头 ──
    close_all_shorts: bool = False    # 确认 BSP 买点 → 应平空
    bsp_buy_type: str = ""
    bsp_buy_price: float = 0.0

    error: Optional[str] = None

    def __str__(self) -> str:
        parts = [f"BSPSignal [{self.upper_interval}]"]
        if self.error:
            parts.append(f"ERROR={self.error}")
        if self.close_all_longs:
            parts.append(f"SELL={self.bsp_sell_type}@{self.bsp_sell_price:.2f} → 平多")
        if self.close_all_shorts:
            parts.append(f"BUY={self.bsp_buy_type}@{self.bsp_buy_price:.2f} → 平空")
        if not self.close_all_longs and not self.close_all_shorts:
            parts.append("无信号")
        return "  ".join(parts)


class UpperTFBSPMonitor:
    """
    监控上级周期 BTC 缠论宏观买卖点。

    参数
    ----
    symbol : str
        BTC 交易对，例如 'BTCUSDT'。
    trading_interval : str
        当前策略交易周期，例如 '15m'。
    klines_fn : Callable
        K 线获取函数，签名 fn(symbol, interval, limit) -> pd.DataFrame。
    lookback_bars : int
        BSP 信号窗口——在最近 N 根上级周期 K 线内出现的买卖点视为"最新"。
        V9 默认 5 根（对应日线 5 天）。
    cooldown_bars : int
        BSP 卖/买点触发后，封锁新的多/空入场的上级 K 线数量。
        V9 默认 20 根日线（约 1 个月）。
    klines_limit : int
        拉取的上级周期 K 线数量（需足够 chanpy 建立结构）。
    bsp_classes : str
        参与检测的 BSP 类型，例如 "second,third"（不检测一类点）。
    upper_interval : str | None
        强制指定上级周期（不传则从 UPPER_TF_MAP 推导）。
    """

    def __init__(
        self,
        symbol: str,
        trading_interval: str,
        klines_fn: Callable,
        lookback_bars: int = 5,
        cooldown_bars: int = 20,
        klines_limit: int = 500,
        bsp_classes: str = "second,third",
        upper_interval: Optional[str] = None,
    ) -> None:
        self.symbol = symbol
        self.trading_interval = trading_interval.lower().strip()
        self.klines_fn = klines_fn
        self.lookback_bars = lookback_bars
        self.cooldown_bars = cooldown_bars
        self.klines_limit = klines_limit
        self.upper_interval = (
            upper_interval
            or UPPER_TF_MAP.get(self.trading_interval, "1h")
        )

        if _CHANPY_AVAILABLE:
            self._bsp_classes = normalize_bsp_classes_from_csv(bsp_classes)
            self._chan_cfg = ChanPyEngineConfig(bs_type="1,1p,2,2s,3a,3b")
        else:
            self._bsp_classes = None
            self._chan_cfg = None

        # 冷静期状态
        self._long_cooldown_until_bar: int = -1   # 已触发到第几根上级 K 线结束
        self._short_cooldown_until_bar: int = -1
        self._last_n_bars: int = 0                # 上次 check() 时的 K 线总数

        # chanpy 结果缓存：上级周期不收新 K 线时跳过重新分析
        # 缓存 TTL = 上级周期对应的秒数（例如 1H = 3600s）
        self._cache_ttl_sec: float = _interval_to_seconds(self.upper_interval)
        self._last_check_time: float = 0.0
        self._cached_signal: Optional[BSPSignal] = None

        logger.info(
            "UpperTFBSPMonitor: 交易周期=%s 上级周期=%s lookback=%d cooldown=%d",
            self.trading_interval,
            self.upper_interval,
            self.lookback_bars,
            self.cooldown_bars,
        )

    # ------------------------------------------------------------------ #
    # 公开方法
    # ------------------------------------------------------------------ #

    def check(self) -> BSPSignal:
        """
        拉取上级周期 K 线，检测最近 lookback_bars 内的 BSP 买卖点。

        返回 BSPSignal，由调用方决定是否平仓/触发冷静期。

        内置缓存：上级周期 K 线未收盘时（距上次检查 < 周期秒数）直接返回
        缓存结果，避免每根交易周期 K 线都重跑 chanpy（耗时 0.5-2s）。
        """
        now = time.time()
        if (self._cached_signal is not None
                and now - self._last_check_time < self._cache_ttl_sec):
            return self._cached_signal

        if not _CHANPY_AVAILABLE:
            return BSPSignal(
                upper_interval=self.upper_interval,
                error="chanpy 模块未加载",
            )

        try:
            df = self._fetch_klines()
        except Exception as exc:
            logger.warning("UpperTFBSPMonitor: K 线获取失败: %s", exc)
            return BSPSignal(upper_interval=self.upper_interval, error=str(exc))

        n = len(df)
        self._last_n_bars = n

        try:
            df_prep = prepare_chanpy_df(df)
            result = analyze_chanpy(df_prep, tf=self.upper_interval, conf=self._chan_cfg)
        except Exception as exc:
            logger.warning("UpperTFBSPMonitor: chanpy 分析失败: %s", exc)
            return BSPSignal(upper_interval=self.upper_interval, error=str(exc))

        sell_signals = result.get("sell_signals", [])
        buy_signals  = result.get("buy_signals",  [])

        # 检查最近 lookback_bars 内有无确认的二卖/三卖
        close_longs, sell_type, sell_px = self._find_recent_signal(
            sell_signals, n, self.lookback_bars
        )
        # 检查最近 lookback_bars 内有无确认的二买/三买
        close_shorts, buy_type, buy_px = self._find_recent_signal(
            buy_signals, n, self.lookback_bars
        )

        signal = BSPSignal(
            upper_interval=self.upper_interval,
            close_all_longs=close_longs,
            bsp_sell_type=sell_type,
            bsp_sell_price=sell_px,
            close_all_shorts=close_shorts,
            bsp_buy_type=buy_type,
            bsp_buy_price=buy_px,
        )

        if close_longs or close_shorts:
            logger.info("UpperTFBSPMonitor: %s", signal)

        self._cached_signal = signal
        self._last_check_time = now
        return signal

    def trigger_long_cooldown(self) -> None:
        """BSP 卖点触发后调用：封锁多头入场 cooldown_bars 根上级 K 线。"""
        self._long_cooldown_until_bar = self._last_n_bars + self.cooldown_bars
        logger.info(
            "UpperTFBSPMonitor: 多头冷静期触发，封锁到第 %d 根 %s K 线",
            self._long_cooldown_until_bar,
            self.upper_interval,
        )

    def trigger_short_cooldown(self) -> None:
        """BSP 买点触发后调用：封锁空头入场 cooldown_bars 根上级 K 线。"""
        self._short_cooldown_until_bar = self._last_n_bars + self.cooldown_bars
        logger.info(
            "UpperTFBSPMonitor: 空头冷静期触发，封锁到第 %d 根 %s K 线",
            self._short_cooldown_until_bar,
            self.upper_interval,
        )

    def is_long_cooled_down(self) -> bool:
        """多头冷静期是否已结束（允许开多）。"""
        if self._long_cooldown_until_bar < 0:
            return True
        return self._last_n_bars >= self._long_cooldown_until_bar

    def is_short_cooled_down(self) -> bool:
        """空头冷静期是否已结束（允许开空）。"""
        if self._short_cooldown_until_bar < 0:
            return True
        return self._last_n_bars >= self._short_cooldown_until_bar

    def cooldown_status(self) -> dict:
        """调试用：返回当前冷静期状态。"""
        return {
            "long_cooldown_active": not self.is_long_cooled_down(),
            "short_cooldown_active": not self.is_short_cooled_down(),
            "long_cooldown_bars_remaining": max(
                0, self._long_cooldown_until_bar - self._last_n_bars
            ),
            "short_cooldown_bars_remaining": max(
                0, self._short_cooldown_until_bar - self._last_n_bars
            ),
            "upper_interval": self.upper_interval,
            "last_n_bars": self._last_n_bars,
        }

    # ------------------------------------------------------------------ #
    # 内部方法
    # ------------------------------------------------------------------ #

    def _fetch_klines(self) -> pd.DataFrame:
        df = self.klines_fn(self.symbol, self.upper_interval, self.klines_limit)
        if df is None or len(df) == 0:
            raise ValueError(f"K 线数据为空 ({self.symbol}, {self.upper_interval})")
        df = df.reset_index(drop=True)

        # 统一时间列名：HTX 用 'time'，Binance 有时用 'timestamp' 或 datetime 索引
        if "time" not in df.columns:
            if "timestamp" in df.columns:
                df = df.rename(columns={"timestamp": "time"})
            elif "open_time" in df.columns:
                df = df.rename(columns={"open_time": "time"})
            else:
                # 尝试把 DatetimeIndex 转为列
                df = df.reset_index()
                if df.columns[0] != "time":
                    df = df.rename(columns={df.columns[0]: "time"})

        df["time"] = pd.to_datetime(df["time"])
        return df

    def _find_recent_signal(
        self,
        signals: list,
        n_bars: int,
        lookback: int,
    ) -> tuple[bool, str, float]:
        """
        在最近 lookback 根 K 线内寻找二类/三类 BSP 信号。

        返回 (found, signal_type, price)。

        注意：不假设 signals 已排序——chanpy 不保证输出顺序。
        先过滤窗口内的信号，再取 bar_idx 最大（最新）的那个。
        """
        if not signals:
            return False, "", 0.0

        threshold = n_bars - lookback
        candidates = []
        for sig in signals:
            bar_idx = sig.get("kline_index") or sig.get("bar_idx") or sig.get("idx") or -1
            bsp_type = str(sig.get("type", sig.get("bsp_type", ""))).lower()
            price = float(sig.get("price", 0) or 0)

            if bar_idx < threshold:
                continue  # 信号太旧，跳过（不是 break，避免漏掉乱序的有效信号）

            if not _is_second_or_third(bsp_type):
                continue  # 过滤一类点噪声

            candidates.append((bar_idx, bsp_type, price))

        if not candidates:
            return False, "", 0.0

        # 取最新的那个（bar_idx 最大）
        candidates.sort(key=lambda x: x[0], reverse=True)
        _, best_type, best_price = candidates[0]
        return True, best_type, best_price


def _is_second_or_third(bsp_type: str) -> bool:
    """判断是否为二类或三类买卖点。"""
    t = bsp_type.lower()
    # 接受: second_buy, second_sell, second_buy_peak, third_buy, third_sell, 2b, 2s, 3b, 3s 等
    return any(k in t for k in ("second", "third", "2b", "2s", "3b", "3s", "2nd", "3rd"))


# 周期字符串 → 秒数（用于 chanpy 缓存 TTL）
_INTERVAL_SECONDS: dict = {
    "1m": 60, "3m": 180, "5m": 300, "15m": 900, "30m": 1800,
    "1h": 3600, "2h": 7200, "4h": 14400, "6h": 21600, "8h": 28800,
    "12h": 43200, "1d": 86400, "1w": 604800,
    "60min": 3600, "4hour": 14400, "1day": 86400,
}

def _interval_to_seconds(interval: str) -> float:
    """将周期字符串转换为秒数，用于缓存 TTL。未知周期默认 3600s。"""
    return float(_INTERVAL_SECONDS.get(interval.lower(), 3600))
