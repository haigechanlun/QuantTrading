# ai_chan_strategy.py

import pandas as pd
from typing import Optional, Tuple, Dict

class BuySellPoint:
    """
    缠论二买二卖信号计算
    """

    @staticmethod
    def second_buy(bis, zs_list, tol=0.002):  # tol 允许 0.2% 偏差
        if len(bis) < 2 or len(zs_list) == 0:
            return None

        last_bi = bis[-1]
        last_zs = zs_list[-1]

        # 方向向上，且回踩中枢下沿附近即可
        if last_bi["direction"] == "up":
            if last_bi["end"]["price"] >= last_zs["low"] and last_bi["end"]["price"] <= last_zs["high"]*(1-tol):
                return {"type": "second_buy", "price": last_bi["end"]["price"]}

        return None

    @staticmethod
    def second_sell(bis, zs_list, tol=0.002):  # tol 允许 0.2% 偏差
        if len(bis) < 2 or len(zs_list) == 0:
            return None

        last_bi = bis[-1]
        last_zs = zs_list[-1]

        # 方向向下，且回踩中枢上沿附近即可
        if last_bi["direction"] == "down":
            if last_bi["end"]["price"] <= last_zs["high"] and last_bi["end"]["price"] >= last_zs["low"]*(1-tol):
                return {"type": "second_sell", "price": last_bi["end"]["price"]}

        return None


def fibonacci_retracement(df, idx):
    """
    计算上升或下降波段的0.5、0.618回撤（旧实现：仅用单根K的 high/low，不推荐用于实盘）
    返回 {'0.5': val1, '0.618': val2}
    """
    high = float(df["high"].iloc[idx])
    low = float(df["low"].iloc[idx])

    retracements = {
        "0.5": low + (high - low) * 0.5,
        "0.618": low + (high - low) * 0.618
    }
    return retracements


def _find_recent_pivot_pair(
    df: pd.DataFrame,
    idx: int,
    lookback: int = 200,
    left: int = 2,
    right: int = 2,
) -> Optional[Tuple[Tuple[int, str, float], Tuple[int, str, float]]]:
    """
    在 idx 之前寻找最近一对相反类型 pivot，用于定义一个 swing。
    pivot 定义（工程化、与分型接近）：
      - pivot high: 当前 high 严格大于左右窗口内所有 high
      - pivot low : 当前 low  严格小于左右窗口内所有 low

    返回 ((i1, type1, price1), (i2, type2, price2))，并保证 i1 < i2 且 type1 != type2。
    """
    if df is None or len(df) < (left + right + 3):
        return None
    if idx is None:
        return None
    end = min(int(idx), len(df) - 1)
    start = max(0, end - int(lookback))
    if end - start < (left + right + 2):
        return None

    highs = df["high"].astype(float).values
    lows = df["low"].astype(float).values

    pivots = []
    # 从近到远扫描，找到足够近的 pivots
    for i in range(end - right, start + left - 1, -1):
        h = float(highs[i])
        l = float(lows[i])
        # 窗口
        lh = highs[i - left:i]
        rh = highs[i + 1:i + 1 + right]
        ll = lows[i - left:i]
        rl = lows[i + 1:i + 1 + right]

        is_high = (h > float(max(lh))) and (h > float(max(rh)))
        is_low = (l < float(min(ll))) and (l < float(min(rl)))
        if is_high:
            pivots.append((i, "high", h))
        elif is_low:
            pivots.append((i, "low", l))

        # 为了效率，拿到足够多就可以停止
        if len(pivots) >= 12:
            break

    if len(pivots) < 2:
        return None

    # pivots 目前是从近到远，找最近的相反类型一对
    last = pivots[0]
    for j in range(1, len(pivots)):
        prev = pivots[j]
        if prev[1] != last[1]:
            # prev 更早，last 更近；返回时间正序
            a, b = prev, last
            if a[0] < b[0]:
                return a, b
            return b, a

    return None


def _fib_zone_from_swing(a_type: str, a_price: float, b_type: str, b_price: float) -> Optional[Dict[str, float]]:
    """
    根据 swing 两端点（pivot low/high）计算回撤带。
    - 上升 swing: low -> high，回撤带在 high 之下
    - 下降 swing: high -> low，回撤带在 low 之上
    """
    if a_type == b_type:
        return None
    if a_type == "low" and b_type == "high":
        lo = float(a_price)
        hi = float(b_price)
        if hi <= lo:
            return None
        rng = hi - lo
        return {"dir": 1, "0.5": hi - rng * 0.5, "0.618": hi - rng * 0.618, "hi": hi, "lo": lo}
    if a_type == "high" and b_type == "low":
        hi = float(a_price)
        lo = float(b_price)
        if hi <= lo:
            return None
        rng = hi - lo
        return {"dir": -1, "0.5": lo + rng * 0.5, "0.618": lo + rng * 0.618, "hi": hi, "lo": lo}
    return None


def check_fib_entry(df, idx, lookback: int = 200, left: int = 2, right: int = 2):
    """
    基于最近 swing 的 fib 回撤带过滤信号（并非严格“缠论二买二卖”）。
    返回：
        1  -> 回撤带内做多（上升 swing 回撤）
       -1  -> 回撤带内做空（下降 swing 反弹）
        0  -> 不操作
    """
    pair = _find_recent_pivot_pair(df, idx, lookback=lookback, left=left, right=right)
    if not pair:
        return 0
    (i1, t1, p1), (i2, t2, p2) = pair
    zone = _fib_zone_from_swing(t1, p1, t2, p2)
    if not zone:
        return 0

    price = float(df["close"].iloc[idx])

    low = min(zone["0.5"], zone["0.618"])
    high = max(zone["0.5"], zone["0.618"])

    if low <= price <= high:
        return int(zone["dir"])
    return 0