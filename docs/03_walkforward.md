# Walk-forward, multi-asset, exit-lag checks

## Problem

A single-window BTC backtest can look strong for wrong reasons: regime luck, symbol-specific noise, or exit look-ahead.

## Method (`backtest/validate.py`)

Three checks built on the `chan_realtime` machinery:

1. **Walk-forward / OOS**: same parameters on an earlier window of equal bar length (calendar labels in comments are approximate; the code uses `now - n*bar_ms`).
2. **Multi-symbol**: ETH / SOL / BNB (see script) with unchanged parameters.
3. **Exit lag**: in-process compare `bsp_exit_lag=0` vs `bsp_exit_lag=la_conf_lag_b` on the same data pull.

## Interview talking points

- Acceptable OOS decay vs collapse-to-noise.
- Which symbols transfer; which fail (and why that is informative).
- Separate entry bias from exit bias.

## How to run

```bash
python backtest/validate.py
```

Expect several minutes (multi-symbol downloads + Chan passes; task3 runs B twice).
