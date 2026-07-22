"""
MTFTrendGate — 多周期 MA 趋势过滤器
=====================================

从 Quantiacs V7/V9 移植。V9 用的是 BTC 日线 MA200/MA150/MA100 三层过滤，
这里改为"当前交易周期的上级周期"，符合缠论级别关系：

    15m → 1H     （做 15m 策略，用 1H 判断趋势）
    1H  → 4H
    4H  → 1D
    1D  → 1W

多空双向逻辑（镜像对称）：

    多头方向                         空头方向
    ──────────────────────────────   ─────────────────────────────
    BTC > MA200 → 允许标准做多入场   BTC < MA200 → 允许标准做空入场
    BTC > MA150 → 允许次级做多入场   BTC < MA150 → 允许次级做空入场
    BTC < MA100 → 强制平多           BTC > MA100 → 强制平空

用法
----
    gate = MTFTrendGate(
        symbol="BTCUSDT",
        trading_interval="15m",
        klines_fn=get_klines,      # 传入你的 K 线获取函数
    )
    state = gate.check()
    if not state.allow_long_strict:
        # BTC 1H 趋势不支持做多，跳过入场
        ...
    if state.force_close_long:
        # BTC 1H 跌破 MA100，强制平多
        ...
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# 缠论周期层级映射（交易周期 → 上级参考周期）
UPPER_TF_MAP: Dict[str, str] = {
    "1m":  "5m",
    "3m":  "15m",
    "5m":  "15m",
    "15m": "1h",
    "30m": "1h",
    "1h":  "4h",
    "2h":  "4h",
    "4h":  "1d",
    "6h":  "1d",
    "8h":  "1d",
    "12h": "1d",
    "1d":  "1w",
}


@dataclass
class TrendState:
    """MTFTrendGate.check() 的返回值，包含多空两个方向的完整状态。"""

    # ── 原始数据 ──────────────────────────────────────────────────
    upper_interval: str = ""
    price: float = 0.0
    ma_long: float = 0.0    # MA200（上级周期）
    ma_mid: float = 0.0     # MA150
    ma_short: float = 0.0   # MA100
    bars_available: int = 0
    error: Optional[str] = None

    # ── 多头方向 ──────────────────────────────────────────────────
    allow_long_strict: bool = False   # price > MA200 → 允许标准做多
    allow_long_loose: bool = False    # price > MA150 → 允许次级做多（Spring/SOS）
    force_close_long: bool = False    # price < MA100 → 强制平多

    # ── 空头方向 ──────────────────────────────────────────────────
    allow_short_strict: bool = False  # price < MA200 → 允许标准做空
    allow_short_loose: bool = False   # price < MA150 → 允许次级做空
    force_close_short: bool = False   # price > MA100 → 强制平空

    # ── 便捷组合属性 ─────────────────────────────────────────────
    @property
    def regime(self) -> str:
        """人类可读的市场状态。"""
        if self.error:
            return f"ERROR({self.error})"
        if self.price > self.ma_long:
            return "BULL"        # 强势多头
        if self.price > self.ma_mid:
            return "SUB_BULL"    # 次级多头
        if self.price > self.ma_short:
            return "CAUTION"     # 多空边界，谨慎
        return "BEAR"            # 熊市，偏空

    def __str__(self) -> str:
        return (
            f"TrendState [{self.upper_interval}] {self.regime} "
            f"price={self.price:.2f} "
            f"MA{self.ma_long:.0f}/{self.ma_mid:.0f}/{self.ma_short:.0f} "
            f"long={'+strict' if self.allow_long_strict else ('+loose' if self.allow_long_loose else '-')}"
            f"/force_close={self.force_close_long} "
            f"short={'+strict' if self.allow_short_strict else ('+loose' if self.allow_short_loose else '-')}"
            f"/force_close={self.force_close_short}"
        )


class MTFTrendGate:
    """
    多周期趋势过滤器。

    参数
    ----
    symbol : str
        BTC 交易对，例如 'BTCUSDT'（Binance）或 'BTC-USDT'（HTX）。
    trading_interval : str
        当前策略的交易周期，例如 '15m'。
    klines_fn : Callable
        K 线获取函数，签名为 fn(symbol, interval, total_limit) -> pd.DataFrame
        DataFrame 必须有列: open, high, low, close, volume, time（或 datetime 索引）。
        同时兼容 Binance（data.binance_api.get_klines）和 HTX（trade_htx.htx_klines.get_klines）。
    ma_long : int
        长期 MA 周期（默认 200，对应 V9 日线 MA200）。
    ma_mid : int
        中期 MA 周期（默认 150）。
    ma_short : int
        短期 MA 周期（默认 100，跌破即触发强制平仓）。
    upper_interval : str | None
        强制指定上级周期（不传则自动从 UPPER_TF_MAP 推导）。
    klines_limit : int
        拉取的 K 线数量（需 >= ma_long + 10）。
    """

    def __init__(
        self,
        symbol: str,
        trading_interval: str,
        klines_fn: Callable,
        ma_long: int = 200,
        ma_mid: int = 150,
        ma_short: int = 100,
        upper_interval: Optional[str] = None,
        klines_limit: int = 250,
    ) -> None:
        self.symbol = symbol
        self.trading_interval = trading_interval.lower().strip()
        self.klines_fn = klines_fn
        self.ma_long = ma_long
        self.ma_mid = ma_mid
        self.ma_short = ma_short
        self.upper_interval = (
            upper_interval
            or UPPER_TF_MAP.get(self.trading_interval, "1h")
        )
        self.klines_limit = max(klines_limit, ma_long + 20)

        logger.info(
            "MTFTrendGate: 交易周期=%s 上级周期=%s MA=%d/%d/%d",
            self.trading_interval,
            self.upper_interval,
            self.ma_long,
            self.ma_mid,
            self.ma_short,
        )

    # ------------------------------------------------------------------ #
    # 公开方法
    # ------------------------------------------------------------------ #

    def check(self) -> TrendState:
        """拉取上级周期 K 线，计算三层 MA，返回 TrendState。"""
        try:
            df = self._fetch_upper_klines()
        except Exception as exc:
            logger.warning("MTFTrendGate: K 线获取失败: %s", exc)
            return TrendState(
                upper_interval=self.upper_interval,
                error=str(exc),
                allow_long_strict=True,   # 降级策略：不过滤（宁可放行而非阻断）
                allow_long_loose=True,
                force_close_long=False,
                allow_short_strict=True,
                allow_short_loose=True,
                force_close_short=False,
            )

        close = df["close"].astype(float)
        n = len(close)

        ma_l = close.rolling(self.ma_long,  min_periods=self.ma_long).mean().iloc[-1]
        ma_m = close.rolling(self.ma_mid,   min_periods=self.ma_mid).mean().iloc[-1]
        ma_s = close.rolling(self.ma_short, min_periods=self.ma_short).mean().iloc[-1]
        price = float(close.iloc[-1])

        # 任一 MA 为 NaN → 数据不足，不过滤
        if any(np.isnan(v) for v in (ma_l, ma_m, ma_s)):
            logger.warning(
                "MTFTrendGate: MA 数据不足（bars=%d, need=%d），跳过过滤",
                n,
                self.ma_long,
            )
            return TrendState(
                upper_interval=self.upper_interval,
                price=price,
                bars_available=n,
                allow_long_strict=True,
                allow_long_loose=True,
                force_close_long=False,
                allow_short_strict=True,
                allow_short_loose=True,
                force_close_short=False,
            )

        state = TrendState(
            upper_interval=self.upper_interval,
            price=price,
            ma_long=float(ma_l),
            ma_mid=float(ma_m),
            ma_short=float(ma_s),
            bars_available=n,
            # ── 多头 ──
            allow_long_strict=price > ma_l,
            allow_long_loose=price > ma_m,
            force_close_long=price < ma_s,
            # ── 空头（镜像对称）──
            allow_short_strict=price < ma_l,
            allow_short_loose=price < ma_m,
            force_close_short=price > ma_s,
        )
        logger.debug("MTFTrendGate: %s", state)
        return state

    def check_and_log(self) -> TrendState:
        """check() + 打印日志，方便调试。"""
        state = self.check()
        print(
            f"[MTFTrendGate] {state.upper_interval}  {state.regime}  "
            f"price={state.price:.2f}  "
            f"MA{self.ma_long}={state.ma_long:.2f}  "
            f"MA{self.ma_mid}={state.ma_mid:.2f}  "
            f"MA{self.ma_short}={state.ma_short:.2f}\n"
            f"  多头: strict={'✓' if state.allow_long_strict else '✗'}  "
            f"loose={'✓' if state.allow_long_loose else '✗'}  "
            f"force_close={'⚠' if state.force_close_long else '-'}\n"
            f"  空头: strict={'✓' if state.allow_short_strict else '✗'}  "
            f"loose={'✓' if state.allow_short_loose else '✗'}  "
            f"force_close={'⚠' if state.force_close_short else '-'}"
        )
        return state

    # ------------------------------------------------------------------ #
    # 内部方法
    # ------------------------------------------------------------------ #

    def _fetch_upper_klines(self) -> pd.DataFrame:
        """调用 klines_fn 获取上级周期 K 线。"""
        df = self.klines_fn(
            self.symbol,
            self.upper_interval,
            self.klines_limit,
        )
        if df is None or len(df) == 0:
            raise ValueError(f"klines_fn 返回空数据 ({self.symbol}, {self.upper_interval})")

        # 统一列名：确保有 close
        if "close" not in df.columns:
            raise ValueError(f"DataFrame 缺少 'close' 列，现有: {df.columns.tolist()}")

        return df.reset_index(drop=True)
