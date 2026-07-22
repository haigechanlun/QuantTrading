"""
ProfitTrailManager — 盈利保护追踪止损（多空双向）
==================================================

从 Quantiacs V7/V9 移植。V9 的逻辑是：

    持仓浮盈 > PROFIT_TRAIL_TRIGGER（70%） → 激活追踪止损
    追踪止损 = 最高/最低价 × (1 ± PROFIT_TRAIL_PCT)（15%）

两个核心改进点（相比普通 trailing_stop_atr）：
    1. "先等到高浮盈再激活"——避免在正常波动期被洗出局
    2. "从历史最高/低价往回追踪"——能抓住抛物线顶部的完整利润

实盘 15m 的合理参数（不同于 V9 日线 70%/15%）：
    - TRIGGER = 0.10 ~ 0.20（盈利 10-20% 后激活，比日线 70% 低很多）
    - TRAIL_PCT = 0.04 ~ 0.08（从最高价回落 4-8% 触发）

多空双向：
    多头: gain = (current_price / entry_price - 1)
         trail_stop = peak_price × (1 - trail_pct)
    空头: gain = (entry_price / current_price - 1)
         trail_stop = trough_price × (1 + trail_pct)

用法
----
    trail = ProfitTrailManager(trigger=0.12, trail_pct=0.05)

    # 每根 K 线收盘时调用 update()
    result = trail.update(
        entry_price=42000.0,
        current_price=47500.0,
        direction="long",
    )
    if result.should_exit:
        engine.close_long_position(f"盈利追踪止损 {result.reason}")
        trail.reset()
    else:
        print(f"当前浮盈={result.gain_pct:.1%}  追踪止损={result.trail_stop:.2f}  "
              f"激活={'✓' if result.activated else '─'}")
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal, Optional

logger = logging.getLogger(__name__)

Direction = Literal["long", "short"]


@dataclass
class TrailResult:
    """ProfitTrailManager.update() 返回值。"""

    # ── 当前状态 ──
    direction: str = ""
    entry_price: float = 0.0
    current_price: float = 0.0
    gain_pct: float = 0.0         # 当前浮盈百分比（正数=盈利）

    # ── 追踪止损状态 ──
    activated: bool = False       # 追踪止损是否已激活
    peak_price: float = 0.0       # 多头：历史最高价；空头：历史最低价
    trail_stop: float = 0.0       # 当前追踪止损价格
    trail_distance_pct: float = 0.0  # 离追踪止损还有多少空间（%）

    # ── 出场信号 ──
    should_exit: bool = False
    reason: str = ""

    def __str__(self) -> str:
        status = "激活" if self.activated else "等待"
        exit_str = f" → 出场({self.reason})" if self.should_exit else ""
        return (
            f"[{self.direction}] 浮盈={self.gain_pct:+.1%}  "
            f"追踪[{status}] stop={self.trail_stop:.2f}  "
            f"峰值={self.peak_price:.2f}{exit_str}"
        )


class ProfitTrailManager:
    """
    盈利保护追踪止损管理器。

    参数
    ----
    trigger : float
        激活追踪止损的最小浮盈阈值（如 0.12 = 12%）。
        V9 日线：0.70（因为日线持仓几个月才达到 70%）
        15m 实盘：0.10 ~ 0.20（短周期利润空间更小）
    trail_pct : float
        从最高/最低价回落多少触发出场（如 0.05 = 5%）。
        V9 日线：0.15（15% 适合日线的正常回调幅度）
        15m 实盘：0.04 ~ 0.08
    min_gain_to_exit : float
        出场时的最低保留盈利（如 0.05 = 至少锁住 5%）。
        防止因一根大阴线追踪止损打到亏损位。默认 0（不限制）。
    name : str
        标识符（用于日志区分多个实例）。
    """

    def __init__(
        self,
        trigger: float = 0.12,
        trail_pct: float = 0.05,
        min_gain_to_exit: float = 0.0,
        name: str = "default",
    ) -> None:
        self.trigger = trigger
        self.trail_pct = trail_pct
        self.min_gain_to_exit = min_gain_to_exit
        self.name = name

        # 内部状态（每笔交易独立维护）
        self._activated: bool = False
        self._peak_price: float = 0.0    # 多头：历史最高；空头：历史最低
        self._direction: str = ""

        logger.info(
            "ProfitTrailManager[%s]: trigger=%.1f%%  trail=%.1f%%  min_lock=%.1f%%",
            name, trigger * 100, trail_pct * 100, min_gain_to_exit * 100,
        )

    # ------------------------------------------------------------------ #
    # 公开方法
    # ------------------------------------------------------------------ #

    def update(
        self,
        entry_price: float,
        current_price: float,
        direction: Direction,
    ) -> TrailResult:
        """
        每根 K 线收盘时调用。

        参数
        ----
        entry_price : float
            开仓价格。
        current_price : float
            当前收盘价。
        direction : "long" | "short"
            持仓方向。

        返回
        ----
        TrailResult — 包含是否应该出场（should_exit=True）。
        """
        if entry_price <= 0 or current_price <= 0:
            return TrailResult(direction=direction)

        # 方向改变时重置（安全保护）
        if self._direction and self._direction != direction:
            self.reset()
        self._direction = direction

        # 计算浮盈
        if direction == "long":
            gain = current_price / entry_price - 1.0
        else:
            gain = entry_price / current_price - 1.0

        # 初始化 peak（第一次 update）
        if self._peak_price == 0.0:
            self._peak_price = current_price

        # 更新 peak（多头：历史最高；空头：历史最低）
        if direction == "long":
            self._peak_price = max(self._peak_price, current_price)
        else:
            self._peak_price = min(self._peak_price, current_price)

        # 检查是否激活追踪止损
        if not self._activated and gain >= self.trigger:
            self._activated = True
            logger.info(
                "ProfitTrailManager[%s]: %s 追踪止损激活  浮盈=%.1f%%  peak=%.2f",
                self.name, direction, gain * 100, self._peak_price,
            )

        # 计算追踪止损价
        if direction == "long":
            trail_stop = self._peak_price * (1.0 - self.trail_pct)
        else:
            trail_stop = self._peak_price * (1.0 + self.trail_pct)

        # 离追踪止损的距离（%）
        if direction == "long":
            trail_dist = (current_price - trail_stop) / current_price
        else:
            trail_dist = (trail_stop - current_price) / current_price

        # 检查是否触发出场
        should_exit = False
        reason = ""
        if self._activated:
            if direction == "long" and current_price <= trail_stop:
                should_exit = True
                reason = (
                    f"盈利追踪止损 "
                    f"(浮盈峰值={((self._peak_price/entry_price)-1)*100:.1f}%, "
                    f"当前={gain*100:.1f}%)"
                )
            elif direction == "short" and current_price >= trail_stop:
                should_exit = True
                reason = (
                    f"盈利追踪止损 "
                    f"(浮盈峰值={((entry_price/self._peak_price)-1)*100:.1f}%, "
                    f"当前={gain*100:.1f}%)"
                )

            # 安全保护：出场时保留最低盈利，若低于 min_gain_to_exit 则不触发
            if should_exit and gain < self.min_gain_to_exit:
                logger.debug(
                    "ProfitTrailManager[%s]: 追踪止损触发但低于最低锁利 %.1f%%，跳过",
                    self.name, self.min_gain_to_exit * 100,
                )
                should_exit = False
                reason = ""

        result = TrailResult(
            direction=direction,
            entry_price=entry_price,
            current_price=current_price,
            gain_pct=gain,
            activated=self._activated,
            peak_price=self._peak_price,
            trail_stop=trail_stop,
            trail_distance_pct=trail_dist,
            should_exit=should_exit,
            reason=reason,
        )

        if should_exit:
            logger.info("ProfitTrailManager[%s]: %s", self.name, result)

        return result

    def reset(self) -> None:
        """平仓后调用，重置追踪止损状态（准备下一笔交易）。"""
        self._activated = False
        self._peak_price = 0.0
        self._direction = ""
        logger.debug("ProfitTrailManager[%s]: 重置", self.name)

    @property
    def is_activated(self) -> bool:
        return self._activated

    @property
    def peak_price(self) -> float:
        return self._peak_price

    def status(self) -> dict:
        """调试用。"""
        return {
            "activated": self._activated,
            "direction": self._direction,
            "peak_price": self._peak_price,
            "trigger": self.trigger,
            "trail_pct": self.trail_pct,
        }
