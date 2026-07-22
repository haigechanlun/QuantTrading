# QuantTrading

Research portfolio for Chan Theory (缠论) CTA-style signal research: multi-timeframe filters, look-ahead bias measurement, walk-forward / multi-asset checks, and optional ML overlays.

This repo is intentionally **research-focused**. Live exchange engines, secrets, and third-party `chan.py` sources are **not** included.

---

## What this showcases

| Case | Script | Research question |
|------|--------|-------------------|
| Look-ahead bias | `backtest/chan_realtime.py` | How much of a Chan BSP backtest is confirmation lag / future structure? |
| Risk overlays | `backtest/run.py` | Do MTF trend gate + cool-down + profit trail improve risk-adjusted outcomes vs baseline? |
| Robustness | `backtest/validate.py` | Walk-forward OOS + multi-symbol transfer + exit-lag ablation |
| Structural variants | `backtest/wyckoff_chan.py`, `gold_nomtf.py`, confluence scripts | Alternative entry/exit hypotheses across crypto / gold / index context |

Read the short notes in [`docs/`](docs/) before diving into code.

---

## Layout

```text
QuantTrading/
├── core/                 # thin Chan.py wrapper + BSP helpers
├── strategy/             # MTF gate, trail stop, fib filter, upper-TF BSP
├── backtest/             # research entrypoints
├── data/                 # public market data helpers (Binance / Yahoo)
├── features/             # feature engineering helpers
├── ai_optim/             # optional RF train / threshold sweep (no model blobs)
├── utils/metrics.py      # equity / risk metrics
├── docs/                 # research write-ups
├── results/              # caveated sample summaries (see disclaimer inside)
└── vendor/               # local-only chan.py checkout (gitignored)
```

---

## Setup

```bash
cd QuantTrading
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Install TA-Lib system library first if needed, then the Python wheel.
# macOS: brew install ta-lib


# export CHANPY_PATH=/path/to/chan.py  private project

cp config.example.py config.py   # optional Binance keys for higher rate limits
```

`config.py` is gitignored. Backtests that need keys fall back / fail gracefully depending on the script.

Optional legacy `ai.predict` is **not** shipped; `backtest/run.py` falls back to an EMA trend proxy when absent.
RF path in this repo: `python -m ai_optim.generate_dataset` (**legacy** labels only) → `train_model_chanpy`.
Live-aligned `optim_sim` labeling is disabled (private signal script not included).

---

## Run key studies

```bash
# 1) Baseline vs MTF / trail overlays (~tens of seconds)
python backtest/run.py

# 2) Look-ahead / confirmation-lag comparison (~1–2 min)
python backtest/chan_realtime.py

# 3) Walk-forward + multi-symbol + exit lag (~5–10 min)
python backtest/validate.py

# 4) Wyckoff entry + Chan exit
python backtest/wyckoff_chan.py

# 5) Gold NoMTF (Yahoo GC=F)
python backtest/gold_nomtf.py
```

Sample text/JSON under `results/` are **look-ahead caveated** — do not cite the +2700% dump as alpha.
Discuss methodology (`docs/01_*`) and OOS / multi-asset checks first.

---

## Disclaimer

For research / interview demonstration only. Not investment advice. Past backtests are not predictive of live performance; costs, latency, and confirmation delay matter.
