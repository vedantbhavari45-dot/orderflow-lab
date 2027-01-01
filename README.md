# OrderFlow Lab

An orderflow / footprint backtesting workbench built with **Streamlit + pandas + Plotly**.
Replay tick data as footprint bars, combine delta, cumulative delta (CVD),
footprint imbalance stacks, absorption/exhaustion, volume profile and VWAP
signals, then backtest rule-based strategies with explicit fees, slippage,
position sizing and conservative intrabar fill assumptions.

> Research and education tool only. Backtests are simulations with stated
> assumptions; results on the built-in synthetic data are **not** evidence of
> real-market profitability. Nothing here is investment advice.

---

## Quick start

```bash
cd orderflow_lab
pip install -r requirements.txt
streamlit run app.py
```

On Windows you can also double-click **`run.bat`** — it opens the app in your
browser and starts the server only if it is not already running. Double-click
**`stop.bat`** to stop it.

The app opens with a synthetic orderflow dataset already loaded, so every
chart and the backtest work immediately.

### Always-on / remote access

- **On this Windows PC**: a Task Scheduler task named *OrderFlow Lab* starts
  the server hidden at every logon, so `http://127.0.0.1:8501` is ready
  whenever the PC is on. (It cannot serve while the PC is shut down.)
- **While the PC is off**: deploy to Streamlit Community Cloud (free) or run
  the included `Dockerfile` on any VM / PaaS. Step-by-step instructions,
  privacy notes and limits are in **[DEPLOY.md](DEPLOY.md)**.

### Run the tests

```bash
python tests/test_core.py     # 23 engine/indicator/data/robustness tests
python tests/test_app.py      # 8 headless Streamlit UI tests
```

or with pytest (after `pip install pytest`):

```bash
pytest tests/ -v
```

---

## What is inside

### Data

* **Synthetic generator** (`oflow/dataio.py`) — trending/ranging regimes with
  pullbacks, climax volume, absorption walls at turns and range edges, and
  occasional whale prints. Seedable for reproducible demos.
* **Binance public trades** — choose the **Binance** source in the sidebar,
  enter a spot pair (e.g. `SOLUSDT`, `BTCUSDT`) and a UTC end day, and pull
  1–7 consecutive days of daily `aggTrades` from `data.binance.vision`
  (public archive, no API key). Microsecond and millisecond timestamps and
  `is_buyer_maker` are handled, tick size is inferred, and downloads are
  cached for the session. Needs internet; large pairs can be memory-heavy.
* **CSV import** with auto-detection of common column names and manual
  mapping. Accepted side formats:
  * `buy` / `sell` text (also `B`/`S`, `up`/`down`, …)
  * `+1` / `-1` numeric
  * `is_buyer_maker` boolean (`True` means the aggressor **sold**)
  * no side column → side inferred with the **tick rule**
* Bad timestamps/prices/volumes are counted and dropped with a report.
* Tick size is auto-inferred from traded prices (and can be overridden).

Expected CSV shape (only timestamp + price are required):

```csv
timestamp,price,volume,side
2026-12-07 09:30:00,5000.25,12,buy
2026-12-07 09:30:01,5000.50,4,sell
```

A ready-to-upload file is provided at `examples/sample_ticks.csv`.

### Bar aggregation (`oflow/aggregate.py`)

* **Time bars** (1m … 4h), **tick bars** (N prints) or **volume bars**
  (N traded volume).
* Each bar stores OHLC, total/buy/sell volume, delta, delta %, tick counts,
  POC, plus a long-format **footprint** table: buy and sell aggressor volume
  at every traded price.

### Orderflow indicators (`oflow/indicators.py`)

* Bar **delta**, cumulative delta (**CVD**), delta moving average and z-score.
* **Diagonal footprint imbalance** (buy volume at price vs sell volume one
  level below; mirror for sells), imbalance counts and **consecutive stacks**.
* **Absorption** bars (high volume + stalled body/wick + delta into the
  close) at highs and lows.
* **Climax / exhaustion** bars (extreme delta z-score + volume + price extreme
  + rejection close).
* **CVD/price divergence** at confirmed fractal pivots — the signal is placed
  on the *confirmation* bar, so pivots never look ahead.
* Daily **VWAP** with volume-weighted standard-deviation bands.
* **Volume profile** with POC and the 70% value area (VAH/VAL).
* EMA 20/50 trend filter.

### Strategies (`oflow/strategy.py`)

Conditions are boolean bar columns; long and short entry masks are built with
AND/OR. Five presets plus a fully custom mode:

1. **Delta divergence reversal** — CVD divergence at swing pivots.
2. **Stacked imbalance momentum** — imbalance stacks with the EMA trend.
3. **Absorption reversal** — fade absorbed high-volume stalls.
4. **Exhaustion climax fade** — fade delta-climax rejection bars.
5. **VWAP delta trend** — VWAP + delta + CVD trend following (can reverse).
6. **Custom** — pick any combination of conditions.

### Execution model (`oflow/engine.py`)

Deliberately simple and conservative:

* Signals come from **closed bars**; entries and signal exits fill at the
  **next bar open** plus slippage.
* Stop/target orders are resting and fill **intrabar**; when both could be hit
  in one bar the **stop is assumed first**. Gaps through a stop fill at the
  open.
* Time exits and end-of-data exits fill at the bar close.
* Fees are charged per side on notional (bps); slippage in ticks.
* Sizing: fixed quantity or **risk % of equity** divided by stop distance.
* One position at a time; opposite signals can optionally reverse it.
* Every trade records entry/exit times and prices, quantity, gross P&L, fees,
  net P&L, return on notional, bars held, MFE/MAE in price and ticks, and the
  exit reason.

### Analytics & export (`oflow/metrics.py`, `oflow/charts.py`, `oflow/report.py`)

* Net profit/return, CAGR, max drawdown, daily-return Sharpe/Sortino,
  win rate, profit factor, expectancy, payoff, average win/loss, exposure,
  fees, buy-and-hold benchmark and alpha.
* Interactive Plotly charts: candles + delta + CVD with trade markers,
  per-bar footprint ladder and bars, footprint heatmap, volume profile,
  equity vs buy-and-hold with drawdown, and per-trade P&L.
* Download **trades CSV**, **equity CSV**, and a self-contained **HTML report**.

### Robustness tests (`oflow/robustness.py`, **Robustness** tab)

One backtest is a single draw. Three complementary checks show how fragile or
robust the result is:

* **In-sample / out-of-sample split** — pick the in-sample share (50–90% of
  bars). Indicators are computed once on the full history **causally** and
  sliced, so the out-of-sample segment has warm indicators and no look-ahead;
  each segment is then traded independently from flat with the same initial
  capital. Reports IS, OOS and full-period metrics side by side, **walk-forward
  efficiency** (OOS return ÷ IS return) and a heuristic verdict (held up /
  weaker / failed / not enough trades).
* **Walk-forward analysis** — the tail of the data is cut into 2–6 contiguous
  test windows, each preceded by its own training segment (rolling fixed
  length or anchored/expanding). On every training segment one exit parameter
  (stop, target, trailing stop or time exit) is grid-searched for the chosen
  objective (net profit, profit factor, Sharpe, expectancy or
  return/drawdown); only the winner is applied to the following untouched
  test window. Test windows compound into a single stitched out-of-sample
  equity curve, with per-window table, profitable-window share, parameter
  stability and walk-forward efficiency. Results are cached, and a banner
  warns when settings changed after a run.
* **Monte Carlo simulation** — resample or reorder the realised trades
  (bootstrap with replacement = sampling + sequence risk; shuffle order =
  sequence risk only) and compound each trade's return on equity at entry:
  * 200–5,000 simulated paths with a 5/25/50/75/95 percentile fan chart,
    median path and observed backtest overlaid;
  * histograms of total return and max drawdown with the observed values
    marked;
  * probability of profit, 5th/95th percentile return, median and worst-5%
    drawdown, probability of a drawdown deeper than observed, and **risk of
    ruin** for a configurable threshold (% of starting capital);
  * scope selector: all trades, in-sample trades, or out-of-sample trades
    (the split set in the IS/OOS sub-tab);
  * percentile equity path table, trade-level model notes and CSV download.

All three are **heuristics, not proof**: they use the trades that happened,
so they cannot reveal an edge that is not in the sample, and walk-forward
optimisation still fits settings to historical data. Check results across
nearby grid values, presets and data sources before trusting a strategy.

---

## Project layout

```
orderflow_lab/
├── app.py                 # Streamlit entry point (state, sidebar, tabs)
├── run.bat                # Windows launcher (starts server if needed, opens browser)
├── stop.bat               # Stops the local server on port 8501
├── DEPLOY.md              # Cloud / Docker / always-on deployment guide
├── Dockerfile             # Container image for cloud or VM hosting
├── requirements.txt
├── .streamlit/config.toml # dark theme
├── examples/
│   └── sample_ticks.csv   # uploadable example dataset
├── oflow/
│   ├── config.py          # dataclasses, constants, defaults
│   ├── dataio.py          # CSV mapping/parsing, Binance archive, synthetic generator
│   ├── aggregate.py       # bar + footprint construction
│   ├── indicators.py      # delta/CVD/imbalance/absorption/profile/VWAP
│   ├── strategy.py        # condition registry, presets, signal combination
│   ├── engine.py          # bar-replay backtester
│   ├── metrics.py         # performance statistics
│   ├── robustness.py      # IS/OOS split, walk-forward, Monte Carlo
│   ├── charts.py          # Plotly figures
│   ├── dashboard.py       # Streamlit tab renderers
│   └── report.py          # standalone HTML report
└── tests/
    ├── test_core.py       # engine/indicator/data unit + invariant tests
    └── test_app.py        # AppTest UI tests
```

---

## Bringing your own data

Best results need **tick/trade prints with aggressor side** (often called
"tick data", "time & sales", or "footprint data"). Common sources include
broker/data-vendor exports and crypto trade history. Map the columns in the
sidebar after upload. If your vendor provides bid/ask **levels** rather than
aggressor-labelled prints, note that this version derives the footprint from
aggressor side; level-2 quote data is not yet ingested.

## Limitations / roadmap ideas

* Bar-replay fills are an approximation; intrabar tick sequencing of stops
  and targets is unknown, hence the conservative stop-first rule.
* One position at a time; no pyramiding, options/futures margin modelling, or
  multi-instrument portfolios.
* No level-2 / DOM / quote-book replay yet.
* The built-in downloader covers Binance *spot* daily aggTrades only — no
  futures/options archives or other venues yet.

## Disclaimer

For education and research only. Do not risk capital based solely on this
software. Verify every result against your own data and independent analysis.
