"""
backtest/chan_entry_compare.py — 入场机制参数对比回测
=====================================================

目的
----
基于缠论 BSP 入场规则，系统对比以下 4 个维度对
策略表现的影响：

  1. BSP 检查位置
       lag=0  → 当前最新 bar（与旧版实盘一致：实时发现）
       lag=5  → 往回 5 根 K 线（B 延迟确认版，消除前视偏差）

  2. only_confirmed（是否允许推测点）
       False  → 包含 inferred=True 的形成中买卖点（旧版实盘默认）
       True   → 仅 inferred=False 的已确认买卖点

  3. MTF 趋势过滤
       False  → 关闭（任何 regime 均可入场）
       True   → 开启（BULL/SUB_BULL 做多，BEAR 做空，CAUTION 全拦截）

  4. entry_lookback（入场窗口宽度）
       lb=1  → 仅精确当前 bar（旧版实盘：只看最新 K 线）
       lb=2  → 检查 [bsp_bar-1, bsp_bar] 共 2 根
       lb=5  → 检查 [bsp_bar-4, bsp_bar] 共 5 根

出场逻辑与 chan_realtime.py 完全相同，保证差异仅来自入场条件。
注意：所有版本均基于全量 chanpy（含前视偏差），目的是比较入场参数影响，
     不是消除偏差（滚动版 C 才是真正无偏的，见 chan_realtime.py）。

运行:
    cd .
    python backtest/chan_entry_compare.py
"""

from __future__ import annotations

import os, sys, warnings
warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

import talib
import argparse
from typing import List, Dict, Tuple, Callable

# ── 共用基础设施（沿用 chan_realtime.py 中已验证的代码）──────────────────────
from backtest.chan_realtime import (
    _load_klines,
    _precompute_upper_ma,
    build_full_chanpy,
    _run_strategy,
    _report,
    _UPPER_TF_MAP,
)


# ══════════════════════════════════════════════════════════════════════════════
# 配置
# ══════════════════════════════════════════════════════════════════════════════

CONFIG: Dict = {
    # 数据
    "symbol":             "BTCUSDT",
    "interval":           "15m",
    "n_bars":             26000,

    # 账户
    "initial_balance":    10_000,
    "risk_per_trade":     0.05,
    "max_notional_ratio": 5.0,
    "fee_rate":           0.0004,
    "slippage_pct":       0.0002,

    # ATR 止损
    "atr_period":         14,
    "atr_mult":           3.0,

    # 盈利追踪
    "profit_trail_trigger": 0.70,
    "atr_trail_mult":       1.0,

    # MTF 趋势过滤（1H MA200/150/100）
    "upper_interval":     "1h",
    "n_upper_bars":       7000,
    "ma_long":            200,
    "ma_mid":             150,
    "ma_short":           100,
    "mtf_force_close_long_regime":  "BEAR",
    "mtf_force_close_short_regime": "BULL",

    # 通用出场
    "max_hold_bars":      300,
    "bsp_exit_lookback":  3,
    "bsp_cooldown_bars":  48,

    # 预热
    "warmup_bars":        500,
}


# ══════════════════════════════════════════════════════════════════════════════
# 测试矩阵定义
# ══════════════════════════════════════════════════════════════════════════════

# (label, lag, only_confirmed, use_mtf, entry_lookback)
TEST_MATRIX: List[Tuple[str, int, bool, bool, int]] = [
    # ── 当前 bar（lag=0）× only_confirmed × MTF × lb ────────────────────────
    # 最接近旧版实盘：当前 bar + 包含推测点 + 无 MTF + 精确匹配
    ("实时/全量/noMTF/lb1",   0, False, False, 1),
    # 旧版 + 开 MTF：验证 MTF 过滤单独的影响
    ("实时/全量/MTF/lb1",     0, False, True,  1),
    # 当前 bar + 仅确认点 + 无 MTF：only_confirmed 效果
    ("实时/确认/noMTF/lb1",   0, True,  False, 1),
    # 当前 bar + 仅确认点 + 开 MTF
    ("实时/确认/MTF/lb1",     0, True,  True,  1),
    # entry_lookback=2（2根窗口，无 MTF）
    ("实时/确认/noMTF/lb2",   0, True,  False, 2),
    # entry_lookback=2（2根窗口，开 MTF）
    ("实时/确认/MTF/lb2",     0, True,  True,  2),
    # entry_lookback=5（5根窗口，无 MTF）
    ("实时/确认/noMTF/lb5",   0, True,  False, 5),
    # entry_lookback=5（5根窗口，开 MTF）
    ("实时/确认/MTF/lb5",     0, True,  True,  5),

    # ── B 延迟 5 根（lag=5）× only_confirmed × MTF × lb ─────────────────────
    # B-style + 推测点 + 无 MTF（信号最多的无偏差检测模式）
    ("B延5/全量/noMTF/lb2",   5, False, False, 2),
    # B-style + 推测点 + 开 MTF
    ("B延5/全量/MTF/lb2",     5, False, True,  2),
    # B-style + 仅确认点 + 无 MTF
    ("B延5/确认/noMTF/lb2",   5, True,  False, 2),
    # B-style + 仅确认点 + 开 MTF（与 chan_realtime.py 的 B(MTF) 基本等价）
    ("B延5/确认/MTF/lb2",     5, True,  True,  2),
    # B-style + 更宽入场窗口，无 MTF
    ("B延5/确认/noMTF/lb5",   5, True,  False, 5),
    # B-style + 更宽入场窗口，开 MTF
    ("B延5/确认/MTF/lb5",     5, True,  True,  5),
]


# ══════════════════════════════════════════════════════════════════════════════
# 快速 BSP 查找（预计算索引，避免逐 bar O(N_bsp) 扫描）
# ══════════════════════════════════════════════════════════════════════════════

def _build_bsp_index(buy_sigs: list, sell_sigs: list, n_bars: int
                     ) -> Tuple[List[list], List[list]]:
    """
    将 buy_sigs / sell_sigs 按 kline_index 索引到 list[bar_idx]。
    每个 buy_at[bar] / sell_at[bar] 是该 bar 上的所有 BSP 对象列表。
    """
    buy_at:  List[list] = [[] for _ in range(n_bars)]
    sell_at: List[list] = [[] for _ in range(n_bars)]
    for s in buy_sigs:
        ki = int(s.get("kline_index", -1))
        if 0 <= ki < n_bars:
            buy_at[ki].append(s)
    for s in sell_sigs:
        ki = int(s.get("kline_index", -1))
        if 0 <= ki < n_bars:
            sell_at[ki].append(s)
    return buy_at, sell_at


def _has_bsp_fast(
    bsp_at: List[list],   # buy_at 或 sell_at，按 bar 索引
    bar:    int,
    direction: str,       # "buy" or "sell"
    only_confirmed: bool,
    bsp_classes_set: frozenset,  # {"second", "third"}
) -> bool:
    """
    O(K) 快速检查 bsp_at[bar] 中是否有满足条件的 BSP。
    K = 该 bar 上 BSP 数量（通常 ≤ 3）。
    """
    if bar < 0 or bar >= len(bsp_at):
        return False
    for s in bsp_at[bar]:
        t = str(s.get("type", ""))
        # 方向过滤
        if direction not in t:
            continue
        # 类别过滤（second / third）
        if not any(c in t for c in bsp_classes_set):
            continue
        # only_confirmed 过滤：跳过 inferred（形成中）
        if only_confirmed and bool(s.get("inferred", False)):
            continue
        return True
    return False


def make_entry_fn(
    buy_at:          List[list],
    sell_at:         List[list],
    lag:             int,
    only_confirmed:  bool,
    entry_lookback:  int,
    bsp_classes_set: frozenset,
) -> Callable[[int], Tuple[bool, bool]]:
    """
    构造 get_entry(t) → (try_buy, try_sell) 函数。

    逻辑：
      check_bar = t - lag
      窗口 = [check_bar - entry_lookback + 1, check_bar]
      在窗口内任意一根 bar 存在满足条件的买点/卖点 → 尝试入场
    """
    def get_entry(t: int) -> Tuple[bool, bool]:
        check_bar = t - lag
        if check_bar < 0:
            return (False, False)

        window_start = max(0, check_bar - entry_lookback + 1)
        try_buy = try_sell = False

        for bar in range(window_start, check_bar + 1):
            if not try_buy:
                try_buy = _has_bsp_fast(buy_at, bar, "buy",
                                        only_confirmed, bsp_classes_set)
            if not try_sell:
                try_sell = _has_bsp_fast(sell_at, bar, "sell",
                                         only_confirmed, bsp_classes_set)
            if try_buy and try_sell:
                break

        return (try_buy, try_sell)

    return get_entry


# ══════════════════════════════════════════════════════════════════════════════
# 对比表
# ══════════════════════════════════════════════════════════════════════════════

def _print_table(group_label: str,
                 results: List[Tuple],
                 max_cols_per_row: int = 4) -> None:
    """
    results = [(label, ret, mdd, sharpe, n, wr, rr), ...]

    超过 max_cols_per_row 列时自动分页打印，避免超出终端宽度（每列 22 字符，
    4 列 ≈ 102 字符，兼容大多数终端）。
    """
    col_w = 22
    metric_rows = [
        (0, "收益率",   "{:>+.1f}%"),
        (1, "MaxDD",    "{:.1f}%"),
        (2, "Sharpe",   "{:.2f}"),
        (3, "交易次数", "{:d}"),
        (4, "胜率",     "{:.0f}%"),
        (5, "盈亏比",   "{:.2f}"),
    ]

    # 分批打印（每批 max_cols_per_row 列）
    for batch_start in range(0, len(results), max_cols_per_row):
        batch = results[batch_start: batch_start + max_cols_per_row]
        w = 14 + col_w * len(batch)

        if batch_start == 0:
            print(f"\n{'═' * w}")
            print(f"  {group_label}")
        else:
            print(f"\n{'─' * w}  (续)")

        print(f"{'─' * w}")
        hdr = f"  {'指标':<12}"
        for label, *_ in batch:
            hdr += f" {label:>{col_w}}"
        print(hdr)
        print(f"  {'─' * (12 + col_w * len(batch))}")

        for idx, name, fmt in metric_rows:
            row = f"  {name:<12}"
            for _, *vals in batch:
                row += f" {fmt.format(vals[idx]):>{col_w}}"
            print(row)
        print(f"{'═' * w}")


# ══════════════════════════════════════════════════════════════════════════════
# 主函数
# ══════════════════════════════════════════════════════════════════════════════

def run_compare(cfg: dict) -> Dict[str, dict]:
    print(f"\n{'=' * 70}")
    print(f" 入场机制参数对比回测")
    print(f" {cfg['symbol']}  {cfg['interval']}  {cfg['n_bars']} 根 K 线")
    print(f"{'=' * 70}\n")

    # ── 1. 数据加载 ─────────────────────────────────────────────────────────
    print("[1] 拉取 K 线数据...")
    df    = _load_klines(cfg["symbol"], cfg["interval"], cfg["n_bars"])
    print(f"    {len(df)} 根  {df.index[0]} → {df.index[-1]}")
    close = df["close"].values.astype(float)
    high  = df["high"].values.astype(float)
    low   = df["low"].values.astype(float)
    atr   = talib.ATR(high, low, close, timeperiod=cfg["atr_period"])

    # ── 2. MTF（预计算，供所有开 MTF 的版本共用）────────────────────────────
    print("[2] 拉取上级周期...")
    up_tf = cfg.get("upper_interval") or _UPPER_TF_MAP.get(cfg["interval"], "1h")
    n_up  = max(cfg.get("n_upper_bars", 250), cfg["ma_long"] + 20)
    df_up = _load_klines(cfg["symbol"], up_tf, n_up)
    df_up = _precompute_upper_ma(df_up, cfg["ma_long"], cfg["ma_mid"], cfg["ma_short"])
    upper_idx = df_up.index
    upper_reg = df_up["regime"]
    print(f"    {len(df_up)} 根  {df_up.index[0]} → {df_up.index[-1]}")

    # ── 3. 全量 chanpy ───────────────────────────────────────────────────────
    print("[3] 全量 chanpy 预计算...")
    la        = build_full_chanpy(df, cfg["interval"])
    buy_full  = la["buy"]
    sell_full = la["sell"]
    zs_full   = la["zhongshus"]

    # 出场数据源（全版本共用）
    def get_exit_data(_t):
        return buy_full, sell_full, zs_full

    # ── 4. 预计算 BSP bar 索引（加速入场查找）───────────────────────────────
    print("[4] 预计算 BSP bar 索引...")
    n_bars  = len(df)
    buy_at, sell_at = _build_bsp_index(buy_full, sell_full, n_bars)
    bsp_cls = frozenset(["second", "third"])

    inferred_buy  = sum(1 for s in buy_full  if bool(s.get("inferred", False)))
    confirmed_buy = len(buy_full) - inferred_buy
    inferred_sell = sum(1 for s in sell_full if bool(s.get("inferred", False)))
    confirmed_sell= len(sell_full) - inferred_sell
    print(f"    买点总计 {len(buy_full)} 个（确认 {confirmed_buy} / 推测 {inferred_buy}）")
    print(f"    卖点总计 {len(sell_full)} 个（确认 {confirmed_sell} / 推测 {inferred_sell}）")

    # ── 5. 逐版本运行 ────────────────────────────────────────────────────────
    all_results: Dict[str, dict] = {}

    for version_label, lag, only_conf, use_mtf, entry_lb in TEST_MATRIX:
        print(f"\n  [运行] {version_label} ...")

        # 构造入场函数
        entry_fn = make_entry_fn(
            buy_at, sell_at, lag, only_conf, entry_lb, bsp_cls
        )

        # 构造版本专用 cfg（只改 use_mtf）
        vcfg = {**cfg, "use_mtf": use_mtf}

        # 使用 chan_realtime 的通用内核
        trades, final = _run_strategy(
            label        = version_label,
            df           = df,
            close        = close,
            high_arr     = high,
            low_arr      = low,
            atr          = atr,
            upper_index  = upper_idx  if use_mtf else None,
            upper_regimes= upper_reg  if use_mtf else None,
            get_exit_data= get_exit_data,
            get_entry    = entry_fn,
            cfg          = vcfg,
        )
        stats = _report(version_label, trades, cfg["initial_balance"], final)
        if stats:
            all_results[version_label] = {
                "ret": stats["ret"], "mdd": stats["mdd"], "sharpe": stats["sharpe"],
                "n": stats["n"],     "wr":  stats["wr"],  "rr":    stats["rr"],
            }
        else:
            all_results[version_label] = {
                "ret": 0.0, "mdd": 0.0, "sharpe": 0.0,
                "n": 0,     "wr":  0.0, "rr":    0.0,
            }

    # ── 6. 汇总对比表 ────────────────────────────────────────────────────────

    def _row(label):
        s = all_results.get(label, {})
        return (label, s.get("ret",0), s.get("mdd",0), s.get("sharpe",0),
                s.get("n",0), s.get("wr",0), s.get("rr",0))

    # 分组一：当前 bar（实时）各配置（MTF关 / MTF开 各 4 列，分批打印）
    group_realtime_nomtf = [v for v, lag, _, use_mtf, _ in TEST_MATRIX
                            if v.startswith("实时/") and not use_mtf]
    group_realtime_mtf   = [v for v, lag, _, use_mtf, _ in TEST_MATRIX
                            if v.startswith("实时/") and use_mtf]
    # 分组二：B 延迟 5 根各配置
    group_b = [v for v, *_ in TEST_MATRIX if v.startswith("B延5/")]

    _print_table("── 当前 bar（lag=0）× MTF 关闭 ──",
                 [_row(v) for v in group_realtime_nomtf])
    _print_table("── 当前 bar（lag=0）× MTF 开启 ──",
                 [_row(v) for v in group_realtime_mtf])
    _print_table("── B延迟 5 根（lag=5）各配置对比 ──",
                 [_row(v) for v in group_b])

    # 分组三：仅关注 only_confirmed 影响（lag=0, MTF 关, lb=1 作基准）
    print(f"\n{'─'*70}")
    print("  only_confirmed 影响（lag=0, MTF关, lb=1 基准）：")
    print(f"  {'版本':<30}  {'收益':>8}  {'MaxDD':>7}  {'Sharpe':>7}  {'N':>5}  {'胜率':>6}")
    for v, lag, only_c, use_mtf, lb in TEST_MATRIX:
        if lag == 0 and not use_mtf and lb == 1:
            s = all_results.get(v, {})
            tag = "推测点" if not only_c else "确认点"
            print(f"  {v:<30}  {s.get('ret',0):>+7.1f}%  {s.get('mdd',0):>6.1f}%  "
                  f"{s.get('sharpe',0):>7.2f}  {s.get('n',0):>5d}  {s.get('wr',0):>5.0f}%  "
                  f"← {tag}")

    # 分组四：MTF 影响（lag=0, only_confirmed=False/True, lb=1）
    print(f"\n{'─'*70}")
    print("  MTF 过滤影响（lag=0, lb=1）：")
    print(f"  {'版本':<30}  {'收益':>8}  {'MaxDD':>7}  {'Sharpe':>7}  {'N':>5}  {'胜率':>6}")
    for v, lag, only_c, use_mtf, lb in TEST_MATRIX:
        if lag == 0 and lb == 1:
            s = all_results.get(v, {})
            mtf_tag = "MTF开" if use_mtf else "MTF关"
            conf_tag = "确认" if only_c else "全量"
            print(f"  {v:<30}  {s.get('ret',0):>+7.1f}%  {s.get('mdd',0):>6.1f}%  "
                  f"{s.get('sharpe',0):>7.2f}  {s.get('n',0):>5d}  {s.get('wr',0):>5.0f}%  "
                  f"← {conf_tag}/{mtf_tag}")

    # 分组五：entry_lookback 影响（lag=0, only_confirmed=True, MTF开）
    print(f"\n{'─'*70}")
    print("  entry_lookback 影响（lag=0, 确认点, MTF开）：")
    print(f"  {'版本':<30}  {'收益':>8}  {'MaxDD':>7}  {'Sharpe':>7}  {'N':>5}  {'胜率':>6}")
    for v, lag, only_c, use_mtf, lb in TEST_MATRIX:
        if lag == 0 and only_c and use_mtf:
            s = all_results.get(v, {})
            print(f"  {v:<30}  {s.get('ret',0):>+7.1f}%  {s.get('mdd',0):>6.1f}%  "
                  f"{s.get('sharpe',0):>7.2f}  {s.get('n',0):>5d}  {s.get('wr',0):>5.0f}%  "
                  f"← lb={lb}")

    # 分组六：实时 vs B延迟（相同参数对比）
    print(f"\n{'─'*70}")
    print("  实时（lag=0）vs B延迟（lag=5）对比（确认点, MTF开）：")
    print(f"  {'版本':<30}  {'收益':>8}  {'MaxDD':>7}  {'Sharpe':>7}  {'N':>5}  {'胜率':>6}")
    compare_pairs = [
        ("实时/确认/MTF/lb2",  "B延5/确认/MTF/lb2"),
        ("实时/确认/MTF/lb5",  "B延5/确认/MTF/lb5"),
    ]
    for v_realtime, v_b in compare_pairs:
        for v in (v_realtime, v_b):
            s = all_results.get(v, {})
            tag = "lag=0" if v.startswith("实时") else "lag=5"
            print(f"  {v:<30}  {s.get('ret',0):>+7.1f}%  {s.get('mdd',0):>6.1f}%  "
                  f"{s.get('sharpe',0):>7.2f}  {s.get('n',0):>5d}  {s.get('wr',0):>5.0f}%  "
                  f"← {tag}")
        print()

    return all_results


def main() -> None:
    ap = argparse.ArgumentParser(description="入场机制参数对比回测")
    ap.add_argument("--symbol",   default=CONFIG["symbol"])
    ap.add_argument("--interval", default=CONFIG["interval"])
    ap.add_argument("--n-bars",   type=int, default=CONFIG["n_bars"])
    args = ap.parse_args()

    cfg = dict(CONFIG)
    cfg["symbol"]   = args.symbol
    cfg["interval"] = args.interval
    cfg["n_bars"]   = args.n_bars

    run_compare(cfg)


if __name__ == "__main__":
    main()
