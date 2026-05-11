# AGENTS.md

## What this repo is

Historical stock market OHLCV data from Interactive Brokers, with [backtrader](https://github.com/backtrader2/backtrader) strategies and technical indicators for backtesting. All research and scripts live here.

## Setup

- **Python 3.8 venv** at `./venv/` — activate before running anything: `. venv/bin/activate`
- Dependencies: `pip install -r requirements.txt` (pandas, numpy, backtrader, ta-lib, ta, scipy, matplotlib, requests)
- Frozen snapshot: `requirements_freeze.txt`

## Repository structure

- `data/ibkr/STK/` — stock data by asset class and aggregation:
  - `15_mins/SPY_YYYY/` — S&P 500 constituent 15-min candles per year (`SYMBOL_15mins_YYYY.csv`)
  - `1_min/AAPL/` — AAPL 1-min candles
- `utils/ohlc_reader.py` — `DefaultOhlcReader` class loads CSV data; `get_df(symbol, start, end)` and `resample(df, freq)` helpers for interactive use
- `scripts/indicators/` — ~20 standalone indicator modules (e.g. `ttm_squeeze.py`, `vwap_dev.py`, `volume_profile.py`)
- `scripts/strategy/` — ~12 backtrader strategy modules (e.g. `ma_cross.py`, `vcp_strategy1.py`, `ema_pullback_strategy1.py`)

CSV format: `date,open,high,low,close,volume,barCount,wap` with ISO timestamps.

## How to work

- Activate `venv/` first
- Python scripts go in `scripts/`; `utils/` is for shared modules
- No build system, tests, or linters
- IPython startup setup: `utils/ohlc_reader` functions (`get_df`, `resample`) are pre-imported at `~/.ipython/profile_default/startup/init.py`
- Quick interactive workflow: `get_df(symbol='AAPL')` then `resample(df, '1H')`
