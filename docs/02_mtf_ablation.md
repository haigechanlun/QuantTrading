# MTF / risk overlay ablation

## Problem

Raw Chan BSP entries can be frequent and noisy. The research question is whether higher-timeframe trend gating and exit overlays improve risk metrics without relying on in-sample curve fitting alone.

## Method

**Primary demo:** `backtest/run.py` inlines MTF / cool-down / profit-trail logic so the script is self-contained.

**Reference modules** (same ideas, injectable for live-shaped wiring; not imported by `run.py`):

- `strategy/mtf_trend_gate.py`
- `strategy/upper_tf_bsp.py`
- `strategy/profit_trail.py`
- `strategy/fib_entry.py` (optional)

Compare trade count, win rate, avg win/loss ratio, max drawdown, and Sharpe — not only total return.

## How to read results

- Sample dump in `results/` is **full-sample BSP** (look-ahead). Use it only for *relative* overlay effect.
- Lower return with better drawdown / payoff can still be a successful overlay.
- Ask whether improvements survive OOS (`docs/03_walkforward.md`).
- Treat very high in-sample cumulative returns as a red flag until costs and look-ahead are controlled.

## How to run

```bash
python backtest/run.py
```
