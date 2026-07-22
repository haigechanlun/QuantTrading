"""
backtest_optimization.py — trade_optimization 模块离线回测
=============================================================

用 Binance K 线数据对三个优化模块做 bar-by-bar 回测，
并与不加优化的基线结果对比。

运行：
    cd .
    python backtest/run.py

可调参数在 CONFIG 字典中设置。
"""

from __future__ import annotations

import os
import sys
import warnings
warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

import numpy as np
import pandas as pd
import talib

# ── 回测配置 ────────────────────────────────────────────────────────────────
CONFIG = {
    "symbol":           "BTCUSDT",
    "trading_interval": "15m",
    "upper_interval":   "1h",          # 缠论上级周期
    # "n_trading_bars":   5000,          # 15m K线总量（约 52 天）
    # "n_upper_bars":     1000,          # 1H K线总量（约 42 天）；需 >= ma_long*2
    # 方法：把 n_trading_bars 加大，让数据往前覆盖到包含回调的区间
    "n_trading_bars": 26000,   # ≈ 6 个月
    "n_upper_bars":   7000,   # cover full 15m window (~270d) + MA warmup
    "initial_balance":  10_000,        # 初始资金（USDT）
    "risk_per_trade":   0.05,          # 单笔风险 5%
    "stop_loss_atr":    3.0,           # 止损 ATR 倍数
    "take_profit_atr":  5.0,           # 止盈 ATR 倍数
    # MTFTrendGate 参数（上级周期 1H K线根数）
    # 减少噪音：用更长 MA 避免日内震荡触发假信号
    "ma_long":          168,           # 1H MA168 = 7 天（一周）
    "ma_mid":            84,           # 1H MA84  = 3.5 天
    "ma_short":          48,           # 1H MA48  = 2 天
    # CAUTION 不强制平多，只有真 BEAR（收盘价低于所有三条 MA）才强制平多
    # 通过 force_close_long_only_bear=True 控制（见主循环 ① 处）
    "force_close_long_only_bear": True,
    # BSP 参数
    "bsp_lookback":     3,             # 最近几根1H K线内的BSP算新鲜
    "bsp_cooldown":     12,            # BSP后冷静12根1H K线（约半天）
    # 盈利追踪止损
    "trail_trigger":    0.12,          # 浮盈12%激活
    "trail_pct":        0.05,          # 峰值回落5%触发
    "trail_min_lock":   0.03,          # 至少锁住3%
    # AI 过滤器（可选，需要 ai/fix_predict.py）
    # use_ai_filter=True：BSP + AI 双重门控（需要 ai/model 特征与 build_features 对齐）
    # use_ai_filter=False：仅 BSP 驱动（推荐先用此模式验证 BSP 信号质量）
    "use_ai":           False,   # 改为 False：use_ai_filter=False 时无需加载模型
    "use_ai_filter":    False,
    "ai_long_threshold":  0.58,      # long_prob >= 此值允许做多
    # 做空阈值对称：long_prob <= (1 - ai_long_threshold)
    # 手续费 & 滑点
    "fee_rate":         0.0004,
    "slippage_pct":     0.0002,
    # 以损定仓：risk_per_trade 决定每笔最大亏损金额，手数由此推算
    # max_notional_ratio 仅作为极端保护上限（ATR极小时防止仓位失控）
    # 实盘合约常见：3-5× 杠杆；此处 5× 保证绝大多数情况不触碰上限
    "max_notional_ratio": 5.0,
}

# ── 数据加载 ────────────────────────────────────────────────────────────────

_INTERVAL_MS = {
    "1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000,
    "30m": 1_800_000, "1h": 3_600_000, "2h": 7_200_000,
    "4h": 14_400_000, "6h": 21_600_000, "12h": 43_200_000,
    "1d": 86_400_000,
}


def load_klines(symbol: str, interval: str, limit: int) -> pd.DataFrame:
    """
    从 Binance 获取历史 K 线（正确分页）。

    Binance 不传 startTime 时只返回最近 N 根，无法分页拉取历史。
    这里从 now - limit*interval_ms 开始，逐页向后拉取。
    """
    from binance.client import Client as BinanceClient
    try:
        from config import API_KEY, API_SECRET
    except ImportError:
        API_KEY, API_SECRET = None, None

    client = BinanceClient(API_KEY, API_SECRET)

    import time as _time
    interval_ms = _INTERVAL_MS.get(interval.lower(), 900_000)
    now_ms = int(_time.time() * 1000)
    start_ms = now_ms - limit * interval_ms - interval_ms  # 多拿一根作为余量

    all_klines = []
    per_page = 1000
    fetch_start = start_ms

    while len(all_klines) < limit:
        batch = client.get_klines(
            symbol=symbol,
            interval=interval,
            limit=per_page,
            startTime=fetch_start,
            endTime=now_ms,
        )
        if not batch:
            break
        all_klines.extend(batch)
        fetch_start = batch[-1][6] + 1   # close_time + 1ms → 继续往后
        if len(batch) < per_page:        # 已到最新
            break

    all_klines = all_klines[-limit:]     # 只取最后 limit 根
    df = pd.DataFrame(all_klines, columns=[
        "time", "open", "high", "low", "close", "volume",
        "close_time", "qav", "trades", "tbbav", "tbqav", "ignore",
    ])
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df["time"] = pd.to_datetime(df["time"], unit="ms")
    df = df.set_index("time")
    return df


# ── 技术指标特征（与实盘一致）────────────────────────────────────────────────

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["rsi"]           = talib.RSI(df["close"], timeperiod=14)
    df["ema20"]         = talib.EMA(df["close"], timeperiod=20)
    df["ema60"]         = talib.EMA(df["close"], timeperiod=60)
    df["atr"]           = talib.ATR(df["high"], df["low"], df["close"], timeperiod=14)
    df["vol_ma"]        = df["volume"].rolling(20).mean()
    df["trend_strength"]= df["ema20"] - df["ema60"]
    df["bi_count"]      = 0
    df["zs_count"]      = 0
    return df.ffill()


# ── AI 预测（可选）──────────────────────────────────────────────────────────

def try_load_ai():
    try:
        from ai.predict import predict_from_df
        print("[回测] AI 模型加载成功")
        return predict_from_df
    except Exception as e:
        print(f"[回测] AI 模型未加载 ({e})，使用 EMA 趋势代替")
        return None


def ai_gate(predict_fn, df_feat: pd.DataFrame, idx: int, cfg: dict,
            bsp_direction: str) -> bool:
    """
    返回 True 表示 AI 允许此方向入场，False 表示拦截。

    - use_ai_filter=False：直接放行（方向由 BSP 决定）
    - use_ai_filter=True：调用 AI；失败时降级到 EMA 趋势判断
      long_prob >= threshold → 允许做多
      long_prob <= 1-threshold → 允许做空
    """
    if not cfg.get("use_ai_filter", True):
        return True    # BSP-only 模式：不拦截任何方向

    # 尝试调用 AI 模型
    long_prob: float | None = None
    if predict_fn is not None:
        try:
            probs = predict_fn(df_feat.iloc[: idx + 1])
            if isinstance(probs, (list, tuple)) and len(probs) >= 2:
                long_prob = float(probs[0])
            else:
                long_prob = float(probs)
        except Exception:
            pass

    # 降级：EMA 趋势代理
    if long_prob is None:
        ema20 = df_feat["ema20"].iloc[idx]
        ema60 = df_feat["ema60"].iloc[idx]
        rsi   = df_feat["rsi"].iloc[idx]
        if pd.isna(ema20) or pd.isna(ema60):
            long_prob = 0.5
        elif ema20 > ema60 and rsi > 50:
            long_prob = 0.62
        elif ema20 < ema60 and rsi < 50:
            long_prob = 0.38
        else:
            long_prob = 0.5

    thr = cfg["ai_long_threshold"]
    if bsp_direction == "buy":
        return long_prob >= thr
    else:
        return long_prob <= 1.0 - thr


# ── 上级周期（1H）预计算：MA 趋势 ────────────────────────────────────────────

def precompute_upper_tf_ma(df_upper: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    在 1H K 线上预计算三层 MA，并为每根 15m K 线标注趋势状态。
    返回 df_upper，新增列: ma_long, ma_mid, ma_short, regime
    """
    close = df_upper["close"]
    df_upper = df_upper.copy()
    df_upper["ma_long"]  = close.rolling(cfg["ma_long"],  min_periods=cfg["ma_long"]).mean()
    df_upper["ma_mid"]   = close.rolling(cfg["ma_mid"],   min_periods=cfg["ma_mid"]).mean()
    df_upper["ma_short"] = close.rolling(cfg["ma_short"], min_periods=cfg["ma_short"]).mean()

    def _regime(row):
        p, l, m, s = row["close"], row["ma_long"], row["ma_mid"], row["ma_short"]
        if any(pd.isna(v) for v in [l, m, s]):
            return "UNKNOWN"
        if p > l:   return "BULL"
        if p > m:   return "SUB_BULL"
        if p > s:   return "CAUTION"
        return "BEAR"

    df_upper["regime"] = df_upper.apply(_regime, axis=1)
    return df_upper


def get_upper_bar_at(ts: pd.Timestamp, df_upper: pd.DataFrame) -> pd.Series | None:
    """找到 ts 时刻对应的上级周期已收盘 K 线（最近已完整收盘的一根）。O(log n)。"""
    pos = df_upper.index.searchsorted(ts, side="right") - 2  # -2 跳过当前未收盘 bar
    if pos >= 0:
        return df_upper.iloc[pos]
    return None


# ── 缠论 BSP 预计算（通用）───────────────────────────────────────────────────

def _precompute_bsp(df: pd.DataFrame, interval: str, label: str,
                    bsp_classes: tuple = ("second", "third")) -> list:
    """
    在整段 K 线上跑一次 chanpy，返回买卖点信号列表。
    每条信号: {bar_idx, type, price, direction, inferred, confidence}
    direction: 'buy' | 'sell'

    bsp_classes : 过滤保留的 BSP 类别，默认 ("second", "third")。
                  传入 ("first", "second", "third") 可包含一类买卖点。

    注意：chanpy 在整段数据上跑是"未来已知"近似（look-ahead），适合对照研究；
    可交易性请用 backtest/chan_realtime.py 的确认延迟 / 滚动版本衡量。
    """
    try:
        from core.chanpy_engine import analyze_chanpy, ChanPyEngineConfig
        from core.chan_logic import prepare_chanpy_df, pick_second_third_bsp_at_bar

        df_prep = df.copy().reset_index()
        if "time" not in df_prep.columns:
            df_prep = df_prep.rename(columns={df_prep.columns[0]: "time"})
        df_prep = prepare_chanpy_df(df_prep)

        conf = ChanPyEngineConfig(bs_type="1,1p,2,2s,3a,3b", trigger_step=False)
        result = analyze_chanpy(df_prep, tf=interval, conf=conf)

        buy_sigs  = result.get("buy_signals",  []) or []
        sell_sigs = result.get("sell_signals", []) or []
        n_bars = len(df)

        signals = []
        for bar_idx in range(n_bars):
            bsp = pick_second_third_bsp_at_bar(
                buy_sigs, sell_sigs, bar_idx,
                bi_only=True,
                only_confirmed=True,
                bsp_classes=bsp_classes,
            )
            if bsp is None:
                continue
            bsp_type = str(bsp.get("type") or "").lower()
            direction = "buy" if "buy" in bsp_type else "sell"
            signals.append({
                "bar_idx":    bar_idx,
                "type":       bsp_type,
                "price":      float(bsp.get("price") or 0),
                "direction":  direction,
                "inferred":   bool(bsp.get("inferred")),
                "confidence": float(bsp.get("confidence") or 0.0),
            })

        buy_cnt  = sum(1 for s in signals if s["direction"] == "buy")
        sell_cnt = sum(1 for s in signals if s["direction"] == "sell")
        print(f"[回测] chanpy {label} BSP 总数: {len(signals)} (buy={buy_cnt}, sell={sell_cnt})")
        return signals

    except Exception as e:
        print(f"[回测] chanpy {label} 分析失败 ({e})，BSP 禁用")
        return []


def precompute_upper_tf_bsp(df_upper: pd.DataFrame, upper_interval: str) -> list:
    """预计算 1H（上级周期）BSP，用于平仓 / 冷静期门控。"""
    return _precompute_bsp(df_upper, upper_interval, "1H")


def precompute_trading_tf_bsp(df_trade: pd.DataFrame, trading_interval: str,
                              bsp_classes: tuple = ("second", "third")) -> dict:
    """
    预计算交易周期 BSP（默认 15m，也可以是 1h 等），作为入场主信号。
    返回以 bar_idx 为键的 dict，方便 O(1) 查找。

    bsp_classes : 传入 ("first", "second", "third") 可包含一类买卖点用于回测对比。
    """
    raw = _precompute_bsp(df_trade, trading_interval, trading_interval,
                          bsp_classes=bsp_classes)
    # 按 bar_idx 建索引（同一 bar 只取一个最优 BSP，pick 已经做了排序）
    by_idx: dict[int, dict] = {}
    for sig in raw:
        by_idx[sig["bar_idx"]] = sig
    return by_idx


def has_recent_bsp(direction: str, current_upper_idx: int,
                   bsp_signals: list, lookback: int) -> bool:
    """检查在 (current_upper_idx - lookback, current_upper_idx] 范围内是否有 direction 方向的 BSP。"""
    threshold = current_upper_idx - lookback
    for sig in bsp_signals:
        if sig["direction"] == direction and threshold < sig["bar_idx"] <= current_upper_idx:
            return True
    return False


# ── 主回测逻辑 ───────────────────────────────────────────────────────────────

class BacktestResult:
    def __init__(self, name: str, initial_balance: float):
        self.name = name
        self.trades: list = []
        self.equity_curve: list = [initial_balance]   # per-bar equity（含浮盈）
        self.balance: float = initial_balance
        self.initial_balance = initial_balance
        self.peak_balance = initial_balance
        self.max_drawdown = 0.0
        self.position: dict | None = None

    def mark_bar(self, price: float):
        """每根 K 线结束时记录当前权益（balance + 持仓浮盈浮亏）。"""
        equity = self.balance
        if self.position:
            pos = self.position
            if pos["direction"] == "long":
                equity += (price - pos["entry_price"]) * pos["size"]
            else:
                equity += (pos["entry_price"] - price) * pos["size"]
        self.equity_curve.append(equity)
        # 更新最大回撤（用浮盈权益）
        if equity > self.peak_balance:
            self.peak_balance = equity
        dd = (self.peak_balance - equity) / max(self.peak_balance, 1e-9)
        if dd > self.max_drawdown:
            self.max_drawdown = dd

    def open_position(self, direction: str, price: float, size: float, stop: float, tp: float, bar_time, reason: str, fee_rate: float, slippage: float):
        if direction == "long":
            exec_price = price * (1 + slippage)
        else:
            exec_price = price * (1 - slippage)
        fee = exec_price * size * fee_rate
        self.balance -= fee
        self.position = {
            "direction": direction,
            "entry_price": exec_price,
            "size": size,
            "stop": stop,
            "tp": tp,
            "entry_time": bar_time,
            "reason": reason,
            "peak_price": exec_price,
            "trail_active": False,
        }

    def close_position(self, price: float, bar_time, reason: str, fee_rate: float, slippage: float):
        if self.position is None:
            return
        pos = self.position
        if pos["direction"] == "long":
            exec_price = price * (1 - slippage)
            pnl = (exec_price - pos["entry_price"]) * pos["size"]
        else:
            exec_price = price * (1 + slippage)
            pnl = (pos["entry_price"] - exec_price) * pos["size"]
        fee = exec_price * pos["size"] * fee_rate
        pnl -= fee
        self.balance += pnl

        self.trades.append({
            "entry_price":  pos["entry_price"],
            "exit_price":   exec_price,
            "direction":    pos["direction"],
            "size":         pos["size"],
            "pnl":          pnl,
            "return_pct":   pnl / (pos["entry_price"] * pos["size"]) * 100,
            "entry_time":   pos["entry_time"],
            "exit_time":    bar_time,
            "exit_reason":  reason,
            "entry_reason": pos.get("reason", ""),
        })
        self.position = None

    def summary(self) -> dict:
        trades = self.trades
        if not trades:
            return {"name": self.name, "error": "无交易"}
        n = len(trades)
        wins = [t for t in trades if t["pnl"] > 0]
        losses = [t for t in trades if t["pnl"] <= 0]
        avg_win  = np.mean([t["pnl"] for t in wins])  if wins   else 0
        avg_loss = np.mean([t["pnl"] for t in losses]) if losses else 1
        total_ret = (self.balance - self.initial_balance) / self.initial_balance * 100

        rets = np.diff(self.equity_curve) / np.maximum(np.array(self.equity_curve[:-1]), 1e-9)
        std_r = np.std(rets)
        # 15m 周期：每年 252*96=24192 根
        sharpe = (np.mean(rets) / std_r * np.sqrt(24192)) if len(rets) > 1 and std_r > 1e-10 else 0

        return {
            "name":         self.name,
            "total_return": total_ret,
            "final_balance":self.balance,
            "n_trades":     n,
            "win_rate":     len(wins) / n * 100,
            # avg win / |avg loss| (not Σwins/Σlosses profit factor)
            "avg_win_loss_ratio": avg_win / abs(avg_loss) if avg_loss != 0 else 0,
            "max_drawdown": self.max_drawdown * 100,
            "sharpe_ratio": sharpe,
        }

    def print_summary(self):
        s = self.summary()
        if "error" in s:
            print(f"  {s['name']}: {s['error']}")
            return
        print(f"  {s['name']:<30} "
              f"收益率={s['total_return']:+.1f}%  "
              f"最终资金=${s['final_balance']:,.0f}  "
              f"交易次数={s['n_trades']}  "
              f"胜率={s['win_rate']:.0f}%  "
              f"盈亏比={s['avg_win_loss_ratio']:.2f}  "
              f"MaxDD={s['max_drawdown']:.1f}%  "
              f"Sharpe={s['sharpe_ratio']:.2f}")


def run_backtest(cfg: dict):
    print("\n" + "=" * 70)
    print(f"  trade_optimization 回测  {cfg['symbol']}  {cfg['trading_interval']}")
    print("=" * 70)

    # ── 1. 加载数据 ──────────────────────────────────────────────────────
    print(f"\n[1] 加载 {cfg['trading_interval']} K线 ({cfg['n_trading_bars']} 根)...")
    df_trade = load_klines(cfg["symbol"], cfg["trading_interval"], cfg["n_trading_bars"])
    print(f"    {len(df_trade)} 根  {df_trade.index[0]} → {df_trade.index[-1]}")

    print(f"\n[2] 加载 {cfg['upper_interval']} K线 ({cfg['n_upper_bars']} 根)...")
    df_upper = load_klines(cfg["symbol"], cfg["upper_interval"], cfg["n_upper_bars"])
    print(f"    {len(df_upper)} 根  {df_upper.index[0]} → {df_upper.index[-1]}")

    # ── 2. 计算特征（15m）────────────────────────────────────────────────
    print("\n[3] 计算特征指标...")
    df_feat = build_features(df_trade)

    # ── 3. 上级周期 MA 预计算 ────────────────────────────────────────────
    print("[4] 预计算 1H MA 趋势...")
    df_upper = precompute_upper_tf_ma(df_upper, cfg)

    # ── 4. 上级周期 BSP 预计算（用于平仓 / 冷静期）─────────────────────
    print("[5] 预计算 1H chanpy BSP 信号...")
    bsp_signals = precompute_upper_tf_bsp(df_upper, cfg["upper_interval"])

    # ── 4b. 交易周期 BSP 预计算（15m，作为入场主信号）───────────────────
    print("[5b] 预计算 15m chanpy BSP 信号（入场主信号）...")
    bsp_15m = precompute_trading_tf_bsp(df_feat, cfg["trading_interval"])

    # ── 5. 加载 AI 模型 ───────────────────────────────────────────────────
    predict_fn = try_load_ai() if cfg["use_ai"] else None

    # ── 6. 初始化两个回测结果对象（基线 vs 优化）─────────────────────────
    # MTF / cool-down / trail logic is inlined below for a self-contained demo.
    # Parallel reference modules live under strategy/ (not imported here).
    if cfg.get("use_ai_filter", False):
        baseline_name = "基线(BSP+AI过滤+ATR止盈止损)"
    else:
        baseline_name = "基线(BSP+ATR止盈止损)"
    baseline = BacktestResult(baseline_name, cfg["initial_balance"])
    optimized = BacktestResult("优化(+MTF趋势+BSP冷静+盈利追踪)", cfg["initial_balance"])

    # 冷静期状态（仅用于优化版）
    long_cooldown_until  = -1   # 1H bar index
    short_cooldown_until = -1

    # 追踪止损状态
    long_peak  = 0.0
    short_peak = 0.0
    trail_long_active  = False
    trail_short_active = False

    n = len(df_trade)
    skip = 70  # 等待 ATR/EMA 预热

    print(f"\n[6] Bar-by-bar 回测（共 {n} 根 {cfg['trading_interval']} K线）...")

    for i in range(skip, n):
        row       = df_feat.iloc[i]
        bar_time  = df_feat.index[i]
        price     = float(row["close"])
        atr       = float(row["atr"]) if not pd.isna(row["atr"]) else price * 0.005
        high      = float(row["high"])
        low       = float(row["low"])

        # ── 15m 缠论 BSP（入场主信号）──────────────────────────────────
        bsp_now = bsp_15m.get(i)          # None 表示当前 bar 无 BSP

        # ── 获取当前对应的 1H K 线 ──────────────────────────────────────
        # side="right"-2 跳过当前未收盘的上级周期 bar，只取已完整收盘的上一根
        upper_idx = df_upper.index.searchsorted(bar_time, side="right") - 2
        if upper_idx >= 0:
            upper_row = df_upper.iloc[upper_idx]
            regime    = upper_row.get("regime", "UNKNOWN")
        else:
            regime = "UNKNOWN"   # 上级数据不足，不过滤

        # ─────────────────────────────────────────────────────────────
        # 基线回测：缠论 BSP 主信号 + AI 概率过滤（与实盘逻辑对齐）
        # ─────────────────────────────────────────────────────────────
        base_ai_ok = (
            ai_gate(predict_fn, df_feat, i, cfg, bsp_now["direction"])
            if bsp_now is not None else False
        )
        _run_base_bar(baseline, bar_time, price, high, low, atr, bsp_now,
                      base_ai_ok, cfg)

        # ─────────────────────────────────────────────────────────────
        # 优化回测：加入三层保护
        # ─────────────────────────────────────────────────────────────

        # ① MTF MA 强制平仓检查
        allow_long  = regime in ("BULL", "SUB_BULL")
        allow_short = regime in ("BEAR", "CAUTION")
        # force_close_long_only_bear=True：只有 BEAR 才强制平多，CAUTION 保留持仓
        # force_close_long_only_bear=False（旧行为）：BEAR+CAUTION 都强制平多
        if cfg.get("force_close_long_only_bear", False):
            force_close_long  = (regime == "BEAR")
        else:
            force_close_long  = regime in ("BEAR", "CAUTION")
        force_close_short = regime in ("BULL", "SUB_BULL")

        if force_close_long and optimized.position and optimized.position["direction"] == "long":
            optimized.close_position(price, bar_time, f"MTF强制平多({regime})",
                                     cfg["fee_rate"], cfg["slippage_pct"])
            trail_long_active = False; long_peak = 0.0

        if force_close_short and optimized.position and optimized.position["direction"] == "short":
            optimized.close_position(price, bar_time, f"MTF强制平空({regime})",
                                     cfg["fee_rate"], cfg["slippage_pct"])
            trail_short_active = False; short_peak = 0.0

        # ② 上级周期 BSP 信号检查（平仓 + 冷静期）
        if bsp_signals:
            if has_recent_bsp("sell", upper_idx, bsp_signals, cfg["bsp_lookback"]):
                if optimized.position and optimized.position["direction"] == "long":
                    optimized.close_position(price, bar_time, "BSP卖点平多",
                                             cfg["fee_rate"], cfg["slippage_pct"])
                    trail_long_active = False; long_peak = 0.0
                long_cooldown_until = upper_idx + cfg["bsp_cooldown"]

            if has_recent_bsp("buy", upper_idx, bsp_signals, cfg["bsp_lookback"]):
                if optimized.position and optimized.position["direction"] == "short":
                    optimized.close_position(price, bar_time, "BSP买点平空",
                                             cfg["fee_rate"], cfg["slippage_pct"])
                    trail_short_active = False; short_peak = 0.0
                short_cooldown_until = upper_idx + cfg["bsp_cooldown"]

        long_in_cooldown  = (upper_idx < long_cooldown_until)
        short_in_cooldown = (upper_idx < short_cooldown_until)

        # ③ 持仓中：盈利追踪止损检查
        if optimized.position:
            pos = optimized.position
            entry = pos["entry_price"]
            if pos["direction"] == "long":
                long_peak = max(long_peak, high)        # 用最高价跟踪峰值（先更新，再判断激活）
                # 激活改用最高价：若 high 触达触发线但收盘未到，close-based 会漏激活
                if high / entry - 1.0 >= cfg["trail_trigger"]:
                    trail_long_active = True
                if trail_long_active:
                    trail_stop = long_peak * (1 - cfg["trail_pct"])
                    # trail_min_lock 用触发价位的浮盈，避免收盘回落后误拦截止损
                    gain_at_trail = trail_stop / entry - 1.0
                    if low <= trail_stop and gain_at_trail >= cfg["trail_min_lock"]:
                        optimized.close_position(trail_stop, bar_time,
                                                 f"盈利追踪止损(峰值={long_peak:.0f})",
                                                 cfg["fee_rate"], cfg["slippage_pct"])
                        trail_long_active = False; long_peak = 0.0

            elif pos["direction"] == "short":
                short_peak = min(short_peak if short_peak > 0 else low, low)  # 用最低价跟踪谷值（先更新）
                # 激活改用最低价：若 low 触达触发线但收盘未到，close-based 会漏激活
                if entry / low - 1.0 >= cfg["trail_trigger"]:
                    trail_short_active = True
                if trail_short_active:
                    trail_stop = short_peak * (1 + cfg["trail_pct"])
                    gain_at_trail = entry / trail_stop - 1.0
                    if high >= trail_stop and gain_at_trail >= cfg["trail_min_lock"]:
                        optimized.close_position(trail_stop, bar_time,
                                                 f"空头盈利追踪止损(峰值={short_peak:.0f})",
                                                 cfg["fee_rate"], cfg["slippage_pct"])
                        trail_short_active = False; short_peak = 0.0

        # ④ 标准止盈止损（与基线一致）
        if optimized.position:
            pos = optimized.position
            if pos["direction"] == "long":
                if low <= pos["stop"]:
                    optimized.close_position(pos["stop"], bar_time, "止损",
                                             cfg["fee_rate"], cfg["slippage_pct"])
                    trail_long_active = False; long_peak = 0.0
                elif high >= pos["tp"]:
                    optimized.close_position(pos["tp"], bar_time, "止盈",
                                             cfg["fee_rate"], cfg["slippage_pct"])
                    trail_long_active = False; long_peak = 0.0
            elif pos["direction"] == "short":
                if high >= pos["stop"]:
                    optimized.close_position(pos["stop"], bar_time, "止损",
                                             cfg["fee_rate"], cfg["slippage_pct"])
                    trail_short_active = False; short_peak = 0.0
                elif low <= pos["tp"]:
                    optimized.close_position(pos["tp"], bar_time, "止盈",
                                             cfg["fee_rate"], cfg["slippage_pct"])
                    trail_short_active = False; short_peak = 0.0

        # ⑤ 开仓信号：缠论 BSP 主信号 + AI 过滤 + 趋势门控 + 冷静期
        if not optimized.position and bsp_now is not None:
            bsp_dir = bsp_now["direction"]
            bsp_label = bsp_now["type"]
            ai_ok = ai_gate(predict_fn, df_feat, i, cfg, bsp_dir)
            mnr = cfg.get("max_notional_ratio", 1.0)
            if (bsp_dir == "buy" and ai_ok and allow_long and not long_in_cooldown):
                stop = price - atr * cfg["stop_loss_atr"]
                tp   = price + atr * cfg["take_profit_atr"]
                size = _calc_size(optimized.balance, cfg["risk_per_trade"], price, stop, mnr)
                optimized.open_position("long", price, size, stop, tp, bar_time,
                                        f"缠论{bsp_label}做多 regime={regime}",
                                        cfg["fee_rate"], cfg["slippage_pct"])
                trail_long_active = False; long_peak = price

            elif (bsp_dir == "sell" and ai_ok and allow_short and not short_in_cooldown):
                stop = price + atr * cfg["stop_loss_atr"]
                tp   = price - atr * cfg["take_profit_atr"]
                size = _calc_size(optimized.balance, cfg["risk_per_trade"], price, stop, mnr)
                optimized.open_position("short", price, size, stop, tp, bar_time,
                                        f"缠论{bsp_label}做空 regime={regime}",
                                        cfg["fee_rate"], cfg["slippage_pct"])
                trail_short_active = False; short_peak = price

        # 每根 K 线结束：记录权益用于 Sharpe 计算
        baseline.mark_bar(price)
        optimized.mark_bar(price)

    # ── 7. 回测结束：强制平仓未平仓位（避免遗漏末尾持仓影响统计）──────────────
    final_price = float(df_feat.iloc[-1]["close"])
    final_time  = df_feat.index[-1]
    if baseline.position:
        baseline.close_position(final_price, final_time, "回测结束强制平仓",
                                cfg["fee_rate"], cfg["slippage_pct"])
    if optimized.position:
        optimized.close_position(final_price, final_time, "回测结束强制平仓",
                                 cfg["fee_rate"], cfg["slippage_pct"])

    # ── 8. 结果汇报 ───────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("回测结果对比")
    print("=" * 70)
    baseline.print_summary()
    optimized.print_summary()
    print("=" * 70)

    _print_exit_breakdown(optimized)
    return baseline, optimized


# ── 基线逻辑（缠论 BSP 主信号 + AI 过滤，不附加 MTF/BSP冷静/追踪）──────────

def _run_base_bar(result: BacktestResult, bar_time, price: float,
                  high: float, low: float, atr: float,
                  bsp_now: dict | None, ai_allowed: bool, cfg: dict):
    """
    基线策略：与实盘逻辑对齐。
      1. 必须有 15m 缠论 BSP 信号（bsp_now 不为 None）
      2. AI 门控（ai_allowed 由调用方通过 ai_gate() 计算后传入）
      3. ATR 止盈止损
    """
    # 检查止盈止损
    if result.position:
        pos = result.position
        if pos["direction"] == "long":
            if low <= pos["stop"]:
                result.close_position(pos["stop"], bar_time, "止损",
                                      cfg["fee_rate"], cfg["slippage_pct"]); return
            if high >= pos["tp"]:
                result.close_position(pos["tp"], bar_time, "止盈",
                                      cfg["fee_rate"], cfg["slippage_pct"]); return
        else:
            if high >= pos["stop"]:
                result.close_position(pos["stop"], bar_time, "止损",
                                      cfg["fee_rate"], cfg["slippage_pct"]); return
            if low <= pos["tp"]:
                result.close_position(pos["tp"], bar_time, "止盈",
                                      cfg["fee_rate"], cfg["slippage_pct"]); return

    if result.position or bsp_now is None or not ai_allowed:
        return

    bsp_dir = bsp_now["direction"]
    mnr = cfg.get("max_notional_ratio", 1.0)
    if bsp_dir == "buy":
        stop = price - atr * cfg["stop_loss_atr"]
        tp   = price + atr * cfg["take_profit_atr"]
        size = _calc_size(result.balance, cfg["risk_per_trade"], price, stop, mnr)
        result.open_position("long", price, size, stop, tp, bar_time,
                             f"缠论{bsp_now['type']}做多",
                             cfg["fee_rate"], cfg["slippage_pct"])
    else:
        stop = price + atr * cfg["stop_loss_atr"]
        tp   = price - atr * cfg["take_profit_atr"]
        size = _calc_size(result.balance, cfg["risk_per_trade"], price, stop, mnr)
        result.open_position("short", price, size, stop, tp, bar_time,
                             f"缠论{bsp_now['type']}做空",
                             cfg["fee_rate"], cfg["slippage_pct"])


def _calc_size(balance: float, risk: float, price: float, stop: float,
               max_notional_ratio: float = 1.0) -> float:
    """
    按固定风险比例计算仓位手数，同时限制名义价值上限。

    max_notional_ratio=1.0 表示最大仓位名义价值 = 账户余额（无杠杆）。
    防止复利后仓位失控（回测常见的虚高收益陷阱）。
    """
    risk_amount = balance * risk
    stop_dist = abs(price - stop)
    if stop_dist <= 0 or price <= 0:
        return 0.001
    size = risk_amount / stop_dist
    # 名义价值上限
    max_size = (balance * max_notional_ratio) / price
    size = min(size, max_size)
    return max(0.001, round(size, 4))


def _print_exit_breakdown(result: BacktestResult):
    if not result.trades:
        return
    from collections import Counter
    reasons = Counter(t["exit_reason"] for t in result.trades)
    print("\n  优化版平仓原因分布:")
    for reason, cnt in reasons.most_common():
        pct = cnt / len(result.trades) * 100
        print(f"    {reason:<30} {cnt:>4}次  ({pct:.0f}%)")


def print_trade_log(result: BacktestResult, max_trades: int = 200):
    """打印详细交易记录，方便核对。"""
    trades = result.trades
    if not trades:
        print(f"\n  [{result.name}] 无交易记录")
        return

    print(f"\n{'='*100}")
    print(f"  交易明细  [{result.name}]  共 {len(trades)} 笔")
    print(f"{'='*100}")
    print(f"  {'#':>3}  {'方向':^4}  {'开仓时间':^19}  {'平仓时间':^19}  "
          f"{'开仓价':>10}  {'平仓价':>10}  {'手数':>8}  "
          f"{'盈亏(U)':>10}  {'收益%':>7}  {'平仓原因'}")
    print(f"  {'-'*95}")

    running_balance = result.initial_balance
    for idx, t in enumerate(trades[:max_trades], 1):
        running_balance += t["pnl"]
        mark = "✓" if t["pnl"] > 0 else "✗"
        print(f"  {idx:>3}  {t['direction']:^4}  "
              f"{str(t['entry_time'])[:19]:^19}  "
              f"{str(t['exit_time'])[:19]:^19}  "
              f"{t['entry_price']:>10.2f}  {t['exit_price']:>10.2f}  "
              f"{t['size']:>8.4f}  "
              f"{t['pnl']:>+10.2f}  "
              f"{t['return_pct']:>+6.1f}%  "
              f"{mark} {t['exit_reason']}")

    if len(trades) > max_trades:
        print(f"  ... 仅显示前 {max_trades} 笔，共 {len(trades)} 笔")

    print(f"  {'-'*95}")
    total_pnl = sum(t["pnl"] for t in trades)
    total_ret = (result.balance - result.initial_balance) / result.initial_balance * 100
    print(f"  累计盈亏: {total_pnl:+.2f} U   总收益率: {total_ret:+.1f}%   "
          f"最终余额: {result.balance:,.2f} U")


# ── 入口 ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    baseline, optimized = run_backtest(CONFIG)
    print_trade_log(baseline,   max_trades=200)
    print_trade_log(optimized,  max_trades=200)
