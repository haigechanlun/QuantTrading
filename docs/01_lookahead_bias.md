# Look-ahead bias in Chan BSP backtests

## Problem

A full-sample Chan.py pass can place buy/sell points (BSP) using structure that is only confirmed after later bars. Using that timestamp as a same-bar entry overstates realizable edge.

## Method (`backtest/chan_realtime.py`)

Compare several entry conventions on the same data / cost / exit skeleton:

| Version | Idea |
|---------|------|
| A | Full-sample BSP at BSP bar (pure look-ahead) |
| B | Same BSP stream, entry delayed by confirmation lag |
| C | Rolling Chan.py on expanding history (no future bars in structure) |
| D+ | Additional practical variants (see script header) |

Exit lag can be ablated separately (also reused in `validate.py`).

## What to discuss in interviews

1. Which part of PnL collapses once confirmation lag is enforced?
2. Residual bias even in “delayed” variants if structure still came from a full-sample pass.
3. Trade-off: fewer / later entries vs cleaner causality.

## How to run

```bash
bash scripts/setup_chanpy.sh
python backtest/chan_realtime.py
```
