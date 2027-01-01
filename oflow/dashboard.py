"""Streamlit tab renderers for OrderFlow Lab.

All functions here are called from ``app.py`` after the market data and the
backtest result have been computed, so every tab reads the same state.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict

import numpy as np
import pandas as pd
import streamlit as st

from . import charts
from .config import BacktestConfig, EXIT_NONE
from .indicators import volume_profile
from .metrics import compact_number, format_metric
from .report import build_html_report
from .robustness import (
    MC_BOOTSTRAP, MC_METHODS, MC_SCOPE_ALL, MC_SCOPE_IS, MC_SCOPE_OOS,
    MC_SCOPES, MC_SHUFFLE, MIN_SPLIT_BARS, WF_OBJECTIVES, WF_PARAMS,
    WalkForwardResult, monte_carlo_trades, run_split, walk_forward,
)
from .balance import BalanceParams, balance_walk_forward, BALANCE_WF_PARAMS, BALANCE_WF_GRIDS
from .strategy import CONDITIONS


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------

def _metric_grid(items: list[tuple[str, str, str | None, str]],
                 per_row: int = 4) -> None:
    """Render metrics in rows of ``per_row`` cards.

    Each item: (label, value, delta, help_text). Robustness tabs use two
    cards per row so long labels and values stay readable on narrow screens.
    """
    per_row = max(1, int(per_row))
    for start in range(0, len(items), per_row):
        cols = st.columns(per_row)
        for col, (label, value, delta, help_text) in zip(
            cols, items[start:start + per_row]
        ):
            col.metric(
                label, value, delta=delta, border=True, help=help_text,
            )


def _condition_labels(keys: list[str]) -> str:
    if not keys:
        return "—"
    return ", ".join(CONDITIONS[k].label for k in keys if k in CONDITIONS)


# ---------------------------------------------------------------------------
# Tab 1: price / delta / CVD
# ---------------------------------------------------------------------------

def render_charts_tab(bars: pd.DataFrame, trades: pd.DataFrame) -> None:
    with st.container(horizontal=True, vertical_alignment="bottom"):
        show_ema = st.toggle("EMA 20/50", value=True, key="chart_ema")
        show_vwap = st.toggle("VWAP + bands", value=True, key="chart_vwap")
        show_poc = st.toggle("Bar POC", value=False, key="chart_poc")
        show_trades = st.toggle("Trade markers", value=True, key="chart_trades")

    st.caption(
        "Candles with per-bar delta (middle) and cumulative delta (bottom). "
        "Triangles mark entries, crosses mark exits coloured by net P&L."
    )
    fig = charts.price_delta_cvd_figure(
        bars,
        trades if show_trades else None,
        show_ema=show_ema,
        show_vwap=show_vwap,
        show_poc=show_poc,
    )
    st.plotly_chart(
        fig, key="main_price_chart", width="stretch",
        alt="Candlestick chart with delta bars, cumulative delta line and trade markers",
    )


# ---------------------------------------------------------------------------
# Tab 2: footprint lab
# ---------------------------------------------------------------------------

def render_footprint_tab(bars: pd.DataFrame, footprint: pd.DataFrame) -> None:
    if bars.empty or footprint.empty:
        st.info("No footprint data for the current bar settings.")
        return

    n = len(bars)
    if "fp_bar_idx" not in st.session_state:
        st.session_state.fp_bar_idx = int(bars["volume"].idxmax())
    if st.session_state.fp_bar_idx >= n:
        st.session_state.fp_bar_idx = n - 1

    if n <= 1:
        idx = 0
        st.caption("Only one bar produced by the current aggregation settings.")
    else:
        idx = st.slider(
            "Inspect bar (index)", min_value=0, max_value=n - 1,
            key="fp_bar_idx",
            help="Drag to scrub through bars. Defaults to the highest-volume bar.",
        )
    row = bars.iloc[idx]
    bar_fp = footprint[footprint["bar_id"] == row["bar_id"]]

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Bar time", pd.to_datetime(row["start_time"]).strftime("%m-%d %H:%M"), border=True)
    c2.metric("Open", f"{row['open']:g}", border=True)
    c3.metric("High / Low", f"{row['high']:g} / {row['low']:g}", border=True)
    c4.metric("Close", f"{row['close']:g}", border=True)
    c5.metric("Delta", f"{row['delta']:+,.0f}",
              delta=f"{row['delta_pct'] * 100:+.0f}% of vol", border=True)
    c6.metric("Volume", f"{row['volume']:,.0f}", border=True)

    c7, c8, c9, c10 = st.columns(4)
    c7.metric("POC price", f"{row['poc_price']:g}", border=True)
    c8.metric("Buy imbalance levels", int(row["buy_imb_count"]), border=True)
    c9.metric("Sell imbalance levels", int(row["sell_imb_count"]), border=True)
    c10.metric("Max buy/sell stack",
               f"{int(row['buy_stack_len'])} / {int(row['sell_stack_len'])}",
               help="Longest run of consecutive imbalanced price levels",
               border=True)

    left, right = st.columns([3, 2])
    with left:
        fig = charts.footprint_bar_figure(bar_fp)
        st.plotly_chart(
            fig, key="footprint_bar_chart", width="stretch",
            alt="Horizontal footprint bars showing buy and sell volume at each price",
        )
    with right:
        st.markdown("**Footprint ladder** (highest price on top)")
        table = charts.footprint_table(bar_fp)
        st.dataframe(
            table, hide_index=True, height=560, width="stretch",
            alt="Footprint ladder table with bid, ask, delta and imbalance flags",
        )

    st.divider()
    st.subheader("Footprint heatmap")
    hc1, hc2 = st.columns([1, 2])
    with hc1:
        metric_choice = st.segmented_control(
            "Colour by",
            options=["delta", "total_vol", "buy_vol", "sell_vol"],
            format_func=lambda x: {
                "delta": "Delta", "total_vol": "Total volume",
                "buy_vol": "Buy volume", "sell_vol": "Sell volume",
            }[x],
            default="delta", key="heat_metric",
        )
    with hc2:
        last_n = st.slider("Number of recent bars", 30, 400, 120, step=10,
                           key="heat_last_n")
    heat = charts.footprint_heatmap_figure(
        footprint, bars, last_n=int(last_n), metric=metric_choice or "delta"
    )
    st.plotly_chart(
        heat, key="footprint_heatmap", width="stretch",
        alt="Heatmap of footprint delta or volume across price and recent bars",
    )


# ---------------------------------------------------------------------------
# Tab 3: volume profile
# ---------------------------------------------------------------------------

def render_profile_tab(footprint: pd.DataFrame, bars: pd.DataFrame) -> None:
    if footprint.empty:
        st.info("No footprint data for the current settings.")
        return

    c1, c2 = st.columns([1, 1])
    with c1:
        scope = st.segmented_control(
            "Profile range",
            options=["all", "last100", "last250"],
            format_func=lambda x: {
                "all": "All bars", "last100": "Last 100 bars",
                "last250": "Last 250 bars",
            }[x],
            default="all", key="profile_scope",
        )
    with c2:
        va = st.slider("Value area %", 0.5, 0.85, 0.70, 0.05,
                       key="profile_va", format="%.2f")

    if scope == "last100":
        ids = bars["bar_id"].tail(100).tolist()
    elif scope == "last250":
        ids = bars["bar_id"].tail(250).tolist()
    else:
        ids = None

    vp = volume_profile(footprint, bar_ids=ids, value_area=float(va))
    if vp is None:
        st.warning("Not enough data for a profile in this range.")
        return

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("POC", f"{vp.poc:g}", help="Price with the highest traded volume", border=True)
    m2.metric("Value area high", f"{vp.vah:g}", border=True)
    m3.metric("Value area low", f"{vp.val:g}", border=True)
    m4.metric("Total volume", f"{vp.total_volume:,.0f}", border=True)
    m5.metric("VA volume", f"{vp.value_area_volume:,.0f}",
              delta=f"{vp.value_area_pct * 100:.0f}% target", border=True)

    fig = charts.volume_profile_figure(vp)
    st.plotly_chart(
        fig, key="profile_chart", width="stretch",
        alt="Horizontal volume profile with POC, value area high and low lines",
    )

    with st.expander("Volume-by-price table"):
        prof = vp.profile.sort_values("price", ascending=False).copy()
        prof["delta"] = prof["delta"].map(lambda v: f"{v:+,.0f}")
        for col in ("buy_vol", "sell_vol", "total_vol"):
            prof[col] = prof[col].map(lambda v: f"{v:,.0f}")
        st.dataframe(
            prof.rename(columns={
                "price": "Price", "buy_vol": "Buy vol", "sell_vol": "Sell vol",
                "total_vol": "Total vol", "delta": "Delta",
            }),
            hide_index=True, height=360, width="stretch",
            alt="Volume profile table by price level",
        )


# ---------------------------------------------------------------------------
# Tab 4: backtest results
# ---------------------------------------------------------------------------

def render_backtest_tab(result, metrics: dict, preset_name: str,
                        preset_desc: str, long_keys: list[str],
                        short_keys: list[str], combine: str) -> None:
    st.markdown(f"**Strategy:** {preset_name}")
    st.caption(preset_desc)
    with st.container(border=True):
        cc1, cc2 = st.columns(2)
        cc1.markdown(f"**Long conditions** ({'ALL' if combine == 'all' else 'ANY'})")
        cc1.write(_condition_labels(long_keys))
        cc2.markdown(f"**Short conditions** ({'ALL' if combine == 'all' else 'ANY'})")
        cc2.write(_condition_labels(short_keys))

    if result.warnings:
        for w in result.warnings:
            st.warning(w)

    if not result.has_trades:
        st.warning(
            "No trades were generated with the current conditions and data. "
            "Try a preset with more signals (e.g. Stacked imbalance momentum), "
            "loosen conditions, increase the bar count, or reduce the stop distance."
        )

    items = [
        ("Net profit", compact_number(metrics["net_profit"]),
         format_metric(metrics["total_return_pct"], "pct"),
         f"Realised net profit after fees and slippage: "
         f"{format_metric(metrics['net_profit'], 'money')}."),
        ("Final equity", compact_number(metrics["final_equity"]),
         None,
         f"Mark-to-market equity at the last bar: "
         f"{format_metric(metrics['final_equity'], 'money')}."),
        ("Win rate", format_metric(metrics["win_rate_pct"], "pct_plain"),
         f"{metrics['n_trades']} trades", "Share of trades with positive net P&L."),
        ("Profit factor", format_metric(metrics["profit_factor"], "num2"),
         None, "Gross profit / gross loss. Above 1 is profitable."),
        ("Max drawdown", format_metric(metrics["max_drawdown_pct"], "pct"),
         None, "Largest peak-to-trough decline in equity."),
        ("Sharpe (daily, ann.)", format_metric(metrics["sharpe"], "num2"),
         None, "Annualised Sharpe from daily equity returns."),
        ("Expectancy / trade", format_metric(metrics["expectancy"], "money2"),
         None, "Average net P&L per trade."),
        ("Buy & hold", format_metric(metrics["benchmark_return_pct"], "pct"),
         f"Alpha {format_metric(metrics['alpha_vs_bh_pct'], 'pct')}",
         "Same-capital buy-and-hold over the period."),
    ]
    _metric_grid(items)

    st.plotly_chart(
        charts.equity_figure(result.equity, result.trades),
        key="equity_chart", width="stretch",
        alt="Strategy equity curve versus buy and hold with drawdown panel",
    )

    if result.has_trades:
        left, right = st.columns([3, 2])
        with left:
            st.plotly_chart(
                charts.trade_pnl_figure(result.trades),
                key="pnl_chart", width="stretch",
                alt="Bar chart of net profit and loss for every trade",
            )
        with right:
            st.markdown("**Exit reason summary**")
            summary = (
                result.trades.groupby("exit_reason")
                .agg(trades=("trade_id", "count"),
                     net_pnl=("net_pnl", "sum"),
                     avg_bars=("bars_held", "mean"))
                .reset_index()
                .sort_values("net_pnl", ascending=False)
            )
            summary["net_pnl"] = summary["net_pnl"].map(lambda v: f"{v:,.2f}")
            summary["avg_bars"] = summary["avg_bars"].map(lambda v: f"{v:.1f}")
            st.dataframe(
                summary.rename(columns={
                    "exit_reason": "Exit reason", "trades": "Trades",
                    "net_pnl": "Net P&L", "avg_bars": "Avg bars",
                }),
                hide_index=True, width="stretch",
                alt="Summary of trades grouped by exit reason",
            )

    with st.expander("Execution model and assumptions"):
        st.markdown(
            "- Signals are computed on **closed bars**; entries and "
            "signal-based exits fill at the **next bar open** plus slippage.\n"
            "- Stop and target orders are resting and fill **intrabar**. "
            "When both could be hit in one bar, the **stop is assumed first** "
            "(conservative). Gaps through a stop fill at the open.\n"
            "- Time and end-of-data exits fill at the bar close.\n"
            "- Fees are charged per side on notional; slippage is charged on "
            "market orders. Position size is fixed units or risk-based "
            "(risk % of equity divided by stop distance).\n"
            "- One position at a time; opposite signals can optionally "
            "reverse it.\n"
            "- This is a research/backtesting tool. Synthetic sample data is "
            "designed to exhibit orderflow patterns and results on it are "
            "**not** evidence of real-market profitability."
        )


# ---------------------------------------------------------------------------
# Tab 5: trades + exports
# ---------------------------------------------------------------------------

def render_trades_tab(result, metrics: dict, bars: pd.DataFrame,
                      footprint: pd.DataFrame, cfg,
                      param_rows: list[tuple[str, str]]) -> None:
    trades = result.trades
    if trades.empty:
        st.info("No trades yet. Run a strategy that produces signals.")
        return

    st.markdown(f"**{len(trades)} trades** · total fees "
                f"{format_metric(metrics['total_fees'], 'money2')} · "
                f"avg holding {metrics['avg_bars_held']:.1f} bars · "
                f"exposure {metrics['exposure_pct']:.0f}% of bars")

    display = trades.copy()
    st.dataframe(
        display, hide_index=True, height=430, width="stretch",
        column_config={
            "entry_time": st.column_config.DatetimeColumn("Entry time", format="MM-DD HH:mm"),
            "exit_time": st.column_config.DatetimeColumn("Exit time", format="MM-DD HH:mm"),
            "entry_price": st.column_config.NumberColumn(format="%.2f"),
            "exit_price": st.column_config.NumberColumn(format="%.2f"),
            "gross_pnl": st.column_config.NumberColumn(format="%.2f"),
            "fees": st.column_config.NumberColumn(format="%.2f"),
            "net_pnl": st.column_config.NumberColumn(format="%.2f"),
            "return_pct": st.column_config.NumberColumn(format="%.2f%%"),
            "mfe_ticks": st.column_config.NumberColumn(format="%.1f"),
            "mae_ticks": st.column_config.NumberColumn(format="%.1f"),
        },
        alt="Complete trade log with entries, exits, P&L, fees and excursions",
    )

    st.divider()
    with st.container(horizontal=True):
        st.download_button(
            "Download trades CSV",
            data=trades.to_csv(index=False).encode("utf-8"),
            file_name="orderflow_trades.csv", mime="text/csv",
            icon=":material/download:",
        )
        st.download_button(
            "Download equity CSV",
            data=result.equity.to_csv(index=False).encode("utf-8"),
            file_name="orderflow_equity.csv", mime="text/csv",
            icon=":material/download:",
        )

    if st.button("Generate HTML report", icon=":material/description:"):
        with st.spinner("Building self-contained report…"):
            main_fig = charts.price_delta_cvd_figure(bars, trades)
            equity_fig = charts.equity_figure(result.equity, trades)
            vp = volume_profile(footprint)
            profile_fig = charts.volume_profile_figure(vp) if vp else None
            figures = [
                ("Price, delta and CVD with trades", main_fig),
                ("Equity curve and drawdown", equity_fig),
            ]
            if profile_fig is not None:
                figures.append(("Volume profile", profile_fig))
            html_text = build_html_report(
                title="OrderFlow Lab backtest report",
                subtitle=f"{len(trades)} trades · "
                         f"net {metrics['net_profit']:,.2f} · "
                         f"return {metrics['total_return_pct']:.2f}%",
                metrics=metrics,
                param_rows=param_rows,
                figures=figures,
                trades=trades,
            )
            st.session_state["report_html"] = html_text

    if st.session_state.get("report_html"):
        st.download_button(
            "Download HTML report",
            data=st.session_state["report_html"].encode("utf-8"),
            file_name="orderflow_report.html", mime="text/html",
            type="primary", icon=":material/language:",
        )


# ---------------------------------------------------------------------------
# Tab 6: data
# ---------------------------------------------------------------------------

def render_data_tab(ticks: pd.DataFrame, bars: pd.DataFrame,
                     footprint: pd.DataFrame, source_name: str,
                     load_report: dict | None) -> None:
    st.markdown(f"**Data source:** {source_name}")
    if load_report:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Raw rows", load_report["rows_raw"], border=True)
        c2.metric("Valid ticks", load_report["rows_final"], border=True)
        c3.metric("Buy / sell ticks",
                  f"{load_report['buy_ticks']:,} / {load_report['sell_ticks']:,}",
                  border=True)
        c4.metric("Dropped rows",
                  load_report["dropped_bad_time"]
                  + load_report["dropped_bad_price"]
                  + load_report["dropped_bad_volume"],
                  border=True)
        if load_report.get("used_tick_rule"):
            st.info("No usable aggressor side was found, so the tick rule "
                    "(price uptick = buy, downtick = sell) was applied.")

    st.subheader("Canonical ticks")
    st.dataframe(
        ticks.head(1000), hide_index=True, height=320, width="stretch",
        alt="First 1000 normalised ticks with timestamp, price, volume and side",
    )
    st.subheader("Aggregated bars")
    st.dataframe(
        bars.head(500), hide_index=True, height=320, width="stretch",
        alt="First 500 aggregated bars with OHLC, delta and footprint statistics",
    )
    with st.expander("Footprint long table (first 1,000 rows)"):
        st.dataframe(
            footprint.head(1000), hide_index=True, height=320, width="stretch",
            alt="Long-format footprint table with buy and sell volume per bar and price",
        )

    with st.expander("CSV format guide"):
        st.markdown(
            "Any CSV with one row per traded print works. Columns are mapped "
            "manually after upload, and common names are auto-detected.\n\n"
            "**Required:** a timestamp column, a price column.\n\n"
            "**Optional:** volume (defaults to 1) and aggressor side. Side "
            "can be `buy`/`sell`, `+1`/`-1`, or an `is_buyer_maker` boolean "
            "(true means the aggressor sold). Without a side column the tick "
            "rule infers it from price changes.\n\n"
            "Example:\n\n"
            "```csv\n"
            "timestamp,price,volume,side\n"
            "2026-12-07 09:30:00,5000.25,12,buy\n"
            "2026-12-07 09:30:01,5000.50,4,sell\n"
            "```\n\n"
            "Timestamps are parsed with pandas; use ISO format "
            "(`YYYY-MM-DD HH:MM:SS`) for best results."
        )


# ---------------------------------------------------------------------------
# Tab 6: robustness (IS/OOS split, walk-forward, Monte Carlo)
# ---------------------------------------------------------------------------

_PARAM_SHORT = {
    "sl_value": "SL",
    "tp_value": "TP",
    "trailing_ticks": "Trail",
    "max_bars": "Time exit",
}

_COMPARE_SPECS = [
    ("Trades", "n_trades", "int"),
    ("Net profit", "net_profit", "money2"),
    ("Total return", "total_return_pct", "pct"),
    ("Buy & hold return", "benchmark_return_pct", "pct"),
    ("Alpha vs buy & hold", "alpha_vs_bh_pct", "pct"),
    ("CAGR", "cagr_pct", "pct"),
    ("Win rate", "win_rate_pct", "pct_plain"),
    ("Profit factor", "profit_factor", "num2"),
    ("Expectancy / trade", "expectancy", "money2"),
    ("Avg win", "avg_win", "money2"),
    ("Avg loss", "avg_loss", "money2"),
    ("Payoff ratio", "payoff_ratio", "num2"),
    ("Largest win", "largest_win", "money2"),
    ("Largest loss", "largest_loss", "money2"),
    ("Max drawdown", "max_drawdown_pct", "pct"),
    ("Sharpe (daily, ann.)", "sharpe", "num2"),
    ("Sortino (daily, ann.)", "sortino", "num2"),
    ("Exposure", "exposure_pct", "pct_plain"),
    ("Total fees", "total_fees", "money2"),
    ("Avg bars held", "avg_bars_held", "num2"),
]


@st.cache_data(show_spinner=False, max_entries=64)
def _cached_monte_carlo(trades, initial_capital, n_sims, method, seed,
                        ruin_pct):
    return monte_carlo_trades(
        trades,
        initial_capital=float(initial_capital),
        n_sims=int(n_sims),
        method=method,
        seed=int(seed),
        ruin_pct=float(ruin_pct),
    )


@st.cache_data(show_spinner=False, max_entries=24)
def _cached_walk_forward(bars, long_arr, short_arr, cfg_dict, n_windows,
                         test_pct, anchored, param, grid, objective):
    cfg = BacktestConfig(**cfg_dict)
    return walk_forward(
        bars, long_arr, short_arr, cfg,
        n_windows=int(n_windows),
        test_pct=float(test_pct),
        anchored=bool(anchored),
        param=param,
        grid=tuple(grid),
        objective=objective,
    )


def _param_value_text(param: str, value) -> str:
    if param == "max_bars":
        v = int(round(float(value)))
        return "off" if v == 0 else f"{v} bars"
    return f"{float(value):g}"


def _fmt_delta(value: float, kind: str) -> str:
    if not np.isfinite(value):
        return "—"
    if kind == "int":
        return f"{value:+,.0f}"
    if kind in ("pct", "pct_plain"):
        return f"{value:+.2f} pp"
    if kind in ("money", "money2"):
        return f"{value:+,.2f}"
    return f"{value:+.2f}"


def _comparison_table(full_m: dict, is_m: dict, oos_m: dict) -> pd.DataFrame:
    rows = []
    for label, key, kind in _COMPARE_SPECS:
        f_v = float(full_m.get(key, 0.0))
        i_v = float(is_m.get(key, 0.0))
        o_v = float(oos_m.get(key, 0.0))
        rows.append({
            "Metric": label,
            "Full period": format_metric(f_v, kind),
            "In-sample": format_metric(i_v, kind),
            "Out-of-sample": format_metric(o_v, kind),
            "OOS − IS": _fmt_delta(o_v - i_v, kind),
        })
    return pd.DataFrame(rows)


def _render_is_oos(result, metrics: dict, bars: pd.DataFrame,
                   long_sig, short_sig, config):
    """Render the IS / OOS split sub-tab; return the SplitResult (or None)."""
    if len(bars) < MIN_SPLIT_BARS:
        st.info(
            f"An in-sample / out-of-sample split needs at least "
            f"{MIN_SPLIT_BARS} bars (currently {len(bars)}). Increase the "
            "data range or use a smaller bar size."
        )
        return None

    split_pct = st.slider(
        "In-sample share (% of bars)", min_value=50, max_value=90, step=5,
        key="rob_split_pct",
        help="The first N% of bars form the in-sample period; the remaining "
             "bars are held back as untouched out-of-sample data.",
    )
    split = run_split(
        bars, long_sig, short_sig, config, is_pct=float(split_pct) / 100.0
    )
    s = split.summary

    split_time = pd.to_datetime(s["split_time"])
    st.caption(
        f"Split at bar {s['split_index']:,} of {s['n_bars']:,} · "
        f"**{split_time:%Y-%m-%d %H:%M}** · {s['is_bars']:,} in-sample bars "
        f"→ {s['oos_bars']:,} out-of-sample bars. Each segment starts flat "
        "with the same initial capital and is force-closed at its last bar."
    )

    verdict = s["verdict"]
    message = f"**{s['verdict_label']}.** {s['verdict_detail']}"
    if verdict == "good":
        st.success(message)
    elif verdict == "mixed":
        st.warning(message)
    elif verdict == "poor":
        st.error(message)
    else:
        st.info(message)

    wfe = s["wfe_pct"]
    _metric_grid([
        ("In-sample net profit", compact_number(s["is_net_profit"]),
         format_metric(s["is_return_pct"], "pct"),
         f"First {s['is_pct'] * 100:.0f}% of bars ({s['is_bars']:,} bars, "
         f"{s['is_trades']} trades)."),
        ("Out-of-sample net profit", compact_number(s["oos_net_profit"]),
         format_metric(s["oos_return_pct"], "pct"),
         f"Last {(1 - s['is_pct']) * 100:.0f}% of bars ({s['oos_bars']:,} "
         f"bars, {s['oos_trades']} trades)."),
        ("Walk-forward efficiency",
         "n/a" if not np.isfinite(wfe) else format_metric(wfe, "pct_plain"),
         None,
         "OOS return ÷ IS return × 100. Above roughly 50–60% is generally "
         "considered healthy; undefined when the IS return is not positive."),
        ("OOS profit factor", format_metric(s["oos_profit_factor"], "num2"),
         f"{s['oos_trades']} trades",
         "Gross profit / gross loss on the out-of-sample segment."),
    ], per_row=2)

    st.plotly_chart(
        charts.is_oos_figure(bars, split, result.equity),
        key="is_oos_chart", width="stretch",
        alt="Price line with shaded in-sample and out-of-sample regions above "
            "rebased equity curves for the full period, in-sample and "
            "out-of-sample segments",
    )

    table = _comparison_table(metrics, split.is_metrics, split.oos_metrics)
    st.dataframe(
        table, hide_index=True, width="stretch",
        alt="Table comparing full-period, in-sample and out-of-sample "
            "performance metrics with the out-of-sample minus in-sample "
            "difference",
    )
    st.download_button(
        "Download IS/OOS metrics CSV",
        data=table.to_csv(index=False).encode("utf-8"),
        file_name="orderflow_is_oos_metrics.csv", mime="text/csv",
        icon=":material/download:", key="dl_is_oos",
    )

    with st.expander("How the IS / OOS test works"):
        st.markdown(
            "- Indicators are computed once on the full history **causally** "
            "and then sliced, so the out-of-sample segment starts with warm "
            "indicators and no look-ahead.\n"
            "- Trading is simulated **separately** on each segment: both "
            "start flat with the configured initial capital and any open "
            "position is closed at the last bar of its segment.\n"
            "- **Walk-forward efficiency (WFE)** = OOS total return ÷ IS "
            "total return × 100.\n"
            "- The verdict is a heuristic: *held up* requires both segments "
            "profitable, OOS profit factor ≥ 1.2 and WFE ≥ 50%, with at "
            "least 3 trades in each segment. Few trades make any verdict "
            "unreliable.\n"
            "- For a stricter test with repeated train/test windows, use the "
            "**Walk-forward** sub-tab."
        )
    return split

def _wf_defaults(param: str, config) -> tuple[float, float, float]:
    """Default (from, to, step) for the parameter grid inputs."""
    if param == "sl_value":
        cur = float(config.sl_value) if float(config.sl_value) > 0 else 20.0
        lo = max(round(cur * 0.5, 4), 0.01)
        hi = max(round(cur * 1.5, 4), lo + 0.01)
        return lo, hi, (1.0 if cur >= 5 else 0.05)
    if param == "tp_value":
        cur = float(config.tp_value) if float(config.tp_value) > 0 else 40.0
        lo = max(round(cur * 0.5, 4), 0.01)
        hi = max(round(cur * 1.5, 4), lo + 0.01)
        return lo, hi, (1.0 if cur >= 5 else 0.05)
    if param == "trailing_ticks":
        cur = float(config.trailing_ticks)
        if cur > 0:
            lo = round(cur * 0.5, 2)
            hi = max(round(cur * 1.5, 2), lo + 5.0)
        else:
            lo, hi = 0.0, 40.0
        return lo, hi, 1.0
    # max_bars
    cur = int(config.max_bars)
    if cur > 0:
        lo = max(5, int(round(cur * 0.5)))
        hi = max(lo + 10, int(round(cur * 1.5)))
    else:
        lo, hi = 10, 80
    return float(lo), float(hi), 5.0


def _wf_grid(param: str, lo: float, hi: float, n_values: int) -> tuple:
    """Build a clean, sorted, de-duplicated grid between lo and hi."""
    n = int(max(2, min(9, int(n_values))))
    if not (np.isfinite(lo) and np.isfinite(hi)):
        raise ValueError("Grid bounds must be finite numbers.")
    if hi < lo:
        lo, hi = hi, lo
    raw = [lo] if np.isclose(hi, lo) else np.linspace(lo, hi, n).tolist()
    vals = []
    for v in raw:
        if param == "max_bars":
            vals.append(int(round(max(float(v), 0.0))))
        else:
            vals.append(round(max(float(v), 0.0), 4))
    vals = sorted(set(vals))
    if param in ("sl_value", "tp_value"):
        vals = [v for v in vals if v > 0]
        if not vals:
            raise ValueError("The stop / target grid needs at least one value greater than 0.")
    elif not vals:
        raise ValueError("The grid needs at least one value.")
    if len(vals) > 12:
        raise ValueError("The grid has too many unique values (maximum 12).")
    return tuple(vals)


def _wf_signature(bars, long_sig, short_sig, config, n_windows, test_pct,
                  anchored, param, grid, objective, preset_name) -> str:
    if len(bars):
        bars_hash = int(pd.util.hash_pandas_object(
            bars[["open", "high", "low", "close"]], index=False
        ).sum())
        time_hash = (
            str(bars["start_time"].iloc[0]), str(bars["start_time"].iloc[-1])
        )
    else:
        bars_hash, time_hash = 0, ("", "")
    signal_hash = int(pd.util.hash_pandas_object(pd.DataFrame({
        "long": np.asarray(long_sig, dtype=bool),
        "short": np.asarray(short_sig, dtype=bool),
    }), index=False).sum())
    payload = repr((
        len(bars), bars_hash, time_hash, signal_hash, preset_name,
        asdict(config), int(n_windows), round(float(test_pct), 6),
        bool(anchored), param, tuple(float(g) for g in grid), objective,
    ))
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


def _wf_table(wf: WalkForwardResult) -> pd.DataFrame:
    """Compact per-window table for on-screen display."""
    w = wf.windows
    short = _PARAM_SHORT.get(wf.param, wf.param)
    rows = []
    for _, r in w.iterrows():
        wfe = float(r["wfe_pct"])
        rows.append({
            "Window": int(r["window"]),
            "Test period": (
                f"{pd.to_datetime(r['test_start']):%m-%d %H:%M} → "
                f"{pd.to_datetime(r['test_end']):%m-%d %H:%M}"
            ),
            f"Best {short}": _param_value_text(wf.param, r["param_value"]),
            "IS return": f"{float(r['is_return_pct']):+.2f}%",
            "OOS return": f"{float(r['oos_return_pct']):+.2f}%",
            "OOS trades": int(r["oos_trades"]),
            "OOS PF": f"{float(r['oos_profit_factor']):.2f}",
            "OOS max DD": f"{float(r['oos_max_dd_pct']):.2f}%",
            "WFE": "n/a" if not np.isfinite(wfe) else f"{wfe:.0f}%",
        })
    return pd.DataFrame(rows)


def _wf_detail_table(wf: WalkForwardResult) -> pd.DataFrame:
    """Full per-window table (training and test ranges, P&L, counts) for CSV."""
    w = wf.windows
    short = _PARAM_SHORT.get(wf.param, wf.param)
    rows = []
    for _, r in w.iterrows():
        wfe = float(r["wfe_pct"])
        rows.append({
            "Window": int(r["window"]),
            "Train from": pd.to_datetime(r["train_start"]).strftime("%m-%d %H:%M"),
            "Train to": pd.to_datetime(r["train_end"]).strftime("%m-%d %H:%M"),
            "Test from": pd.to_datetime(r["test_start"]).strftime("%m-%d %H:%M"),
            "Test to": pd.to_datetime(r["test_end"]).strftime("%m-%d %H:%M"),
            "Train bars": int(r["train_bars"]),
            "Test bars": int(r["test_bars"]),
            f"Best {short}": _param_value_text(wf.param, r["param_value"]),
            "IS return": f"{float(r['is_return_pct']):+.2f}%",
            "IS net P&L": f"{float(r['is_net_profit']):,.2f}",
            "IS trades": int(r["is_trades"]),
            "IS PF": f"{float(r['is_profit_factor']):.2f}",
            "IS max DD": f"{float(r['is_max_dd_pct']):.2f}%",
            "OOS return": f"{float(r['oos_return_pct']):+.2f}%",
            "OOS net P&L": f"{float(r['oos_net_profit']):,.2f}",
            "OOS trades": int(r["oos_trades"]),
            "OOS PF": f"{float(r['oos_profit_factor']):.2f}",
            "OOS max DD": f"{float(r['oos_max_dd_pct']):.2f}%",
            "WFE": "n/a" if not np.isfinite(wfe) else f"{wfe:.0f}%",
        })
    return pd.DataFrame(rows)


def _render_wf_result(wf: WalkForwardResult) -> None:
    if wf.warnings:
        for w in wf.warnings:
            st.warning(w)

    short = _PARAM_SHORT.get(wf.param, wf.param)
    grid_text = ", ".join(_param_value_text(wf.param, g) for g in wf.grid)
    _metric_grid([
        ("Walk-forward OOS return",
         format_metric(wf.metrics["total_return_pct"], "pct"),
         compact_number(wf.metrics["net_profit"]),
         "Stitched out-of-sample return after compounding the test windows; "
         f"net P&L {format_metric(wf.metrics['net_profit'], 'money2')}."),
        ("OOS profit factor", format_metric(wf.metrics["profit_factor"], "num2"),
         f"{wf.metrics['n_trades']} trades",
         "Profit factor of the stitched out-of-sample trades."),
        ("OOS max drawdown", format_metric(wf.metrics["max_drawdown_pct"], "pct"),
         None, "Largest peak-to-trough decline of the stitched equity curve."),
        ("Walk-forward efficiency",
         "n/a" if not np.isfinite(wf.wfe_pct) else format_metric(wf.wfe_pct, "pct_plain"),
         None,
         "Mean OOS test return ÷ mean IS training return × 100 for the chosen "
         "parameter. Undefined when the mean training return is not positive."),
        ("Profitable windows", f"{wf.profitable_windows_pct:.0f}%", None,
         "Share of test windows with positive net P&L."),
        ("Parameter stability", f"{wf.param_stability_pct:.0f}%", None,
         "Share of windows that selected the most frequently chosen value — "
         "higher means the optimisation is more consistent."),
        ("Train / test bars", f"{wf.train_bars} / {wf.test_bars}",
         f"{wf.test_pct * 100:.0f}% test",
         f"{'Anchored (expanding)' if wf.anchored else 'Rolling'} training "
         "window; the first window's sizes are shown."),
        (f"Optimised {short}", f"{len(wf.grid)} values", None,
         f"Grid for {WF_PARAMS.get(wf.param, wf.param)}: {grid_text}. "
         f"Objective: {WF_OBJECTIVES.get(wf.objective, wf.objective)}."),
    ], per_row=2)

    st.plotly_chart(
        charts.walk_forward_figure(wf.equity, wf.windows, short),
        key="wf_equity_chart", width="stretch",
        alt="Stitched walk-forward out-of-sample equity curve and drawdown "
            "with shaded bands for each test window and the parameter value "
            "chosen for it",
    )

    table = _wf_table(wf)
    st.dataframe(
        table, hide_index=True, width="stretch",
        alt="Walk-forward window table with test period, chosen parameter "
            "value, in-sample and out-of-sample returns, trades, profit "
            "factor, drawdown and efficiency",
    )
    st.download_button(
        "Download walk-forward windows CSV",
        data=_wf_detail_table(wf).to_csv(index=False).encode("utf-8"),
        file_name="orderflow_walk_forward.csv", mime="text/csv",
        icon=":material/download:", key="dl_wf",
    )

    with st.expander("How the walk-forward test works"):
        st.markdown(
            "- The data tail is divided into **contiguous test windows**. Each "
            "window is preceded by its own training segment (fixed length for "
            "*rolling*, expanding from bar 0 for *anchored*).\n"
            f"- On every training segment the selected parameter "
            f"(**{WF_PARAMS.get(wf.param, wf.param)}**) is scanned over the "
            f"grid and the best value by **{WF_OBJECTIVES.get(wf.objective, wf.objective)}** "
            "is kept. Only that value is then applied to the following test "
            "window.\n"
            "- Test windows are traded with the equity left by the previous "
            "window, so the chain compounds into one out-of-sample equity "
            "curve. All other strategy, cost and sizing settings stay fixed.\n"
            "- **WFE** = mean OOS window return ÷ mean IS window return × "
            "100. **Parameter stability** is the share of windows selecting "
            "the modal value.\n"
            "- Walk-forward reduces — but does not eliminate — overfitting: "
            "you are still choosing settings on historical data. Check that "
            "results hold across nearby grid values and data sources."
        )


def _render_walk_forward(bars: pd.DataFrame, long_sig, short_sig, config,
                         preset_name: str, balance_mode: bool = False,
                         balance_params=None) -> None:
    if balance_mode:
        st.caption(
            "Balance walk-forward: regenerate level-based signals for each candidate "
            "strategy parameter on the training segment, pick the best, then trade the "
            "next untouched test segment. Test windows compound into one OOS equity curve."
        )
        param_options = list(BALANCE_WF_PARAMS.keys())
        if st.session_state.get("bwf_param") not in param_options:
            st.session_state["bwf_param"] = "stop_buf_atr"
        with st.form("bwf_form"):
            c1,c2,c3 = st.columns(3)
            n_windows = c1.slider("Test windows", 2, 8, 6, 1, key="bwf_windows")
            test_pct = c2.slider("Test share per window (%)", 20, 50, 33, 1, key="bwf_test_pct")
            anchored_label = c3.selectbox("Training window", options=["rolling","anchored"],
                format_func=lambda x: "Rolling" if x=="rolling" else "Anchored", key="bwf_mode")
            c4,c5 = st.columns(2)
            param = c4.selectbox("Parameter to optimise", options=param_options,
                format_func=lambda k: BALANCE_WF_PARAMS.get(k,k), key="bwf_param")
            objective = c5.selectbox("Objective", options=list(WF_OBJECTIVES.keys()),
                format_func=lambda k: WF_OBJECTIVES[k], key="bwf_objective")
            grid_default = BALANCE_WF_GRIDS.get(param, (0.15,0.25,0.5))
            grid_txt = st.text_input("Grid values (comma-separated)", value=", ".join(str(g) for g in grid_default), key="bwf_grid")
            submitted = st.form_submit_button("Run walk-forward", type="primary", icon=":material/fast_forward:")
        if submitted:
            try:
                grid = tuple(float(x.strip()) for x in grid_txt.split(",") if x.strip())
                with st.spinner("Running balance walk-forward..."):
                    wf = balance_walk_forward(
                        bars, config, base_params=balance_params or BalanceParams(),
                        param=param, grid=grid, n_windows=int(n_windows),
                        test_pct=float(test_pct)/100.0, anchored=(anchored_label=="anchored"),
                        objective=objective)
                st.session_state["bwf_result"] = wf
            except Exception as exc:
                st.session_state["bwf_error"] = str(exc)
        if st.session_state.get("bwf_error"):
            st.error(st.session_state["bwf_error"])
        wf = st.session_state.get("bwf_result")
        if wf is not None:
            _render_wf_result(wf)
        else:
            st.caption("Set windows/grid and press **Run walk-forward**.")
        return
    st.caption(
        "Optimise one exit parameter on each training segment, then trade the "
        "next untouched test segment with the chosen value. Test windows are "
        "contiguous and compound into a single out-of-sample equity curve."
    )
    if len(bars) < 40:
        st.info(
            "Walk-forward analysis needs more bars (roughly 60+ at the "
            f"default settings; currently {len(bars)}). Increase the data "
            "range, use a smaller bar size, or use fewer windows."
        )
        return

    param_options = []
    if config.sl_mode != EXIT_NONE:
        param_options.append("sl_value")
    if config.tp_mode != EXIT_NONE:
        param_options.append("tp_value")
    param_options += ["trailing_ticks", "max_bars"]
    if (st.session_state.get("wf_param") not in param_options):
        st.session_state["wf_param"] = param_options[0]
    if st.session_state.get("wf_objective") not in WF_OBJECTIVES:
        st.session_state["wf_objective"] = "net_profit"

    with st.form("wf_form"):
        c1, c2, c3 = st.columns(3)
        n_windows = c1.slider("Test windows", 2, 6, 3, 1, key="wf_windows")
        test_pct = c2.slider("Test share per window (%)", 20, 50, 30, 5,
                             key="wf_test_pct")
        anchored_label = c3.selectbox(
            "Training window", options=["rolling", "anchored"],
            format_func=lambda x: "Rolling" if x == "rolling" else "Anchored",
            key="wf_mode",
            help="Rolling: a fixed-length training window slides forward. "
                 "Anchored: the training window expands from the first bar.",
        )
        c4, c5 = st.columns(2)
        param = c4.selectbox(
            "Parameter to optimise", options=param_options,
            format_func=lambda k: WF_PARAMS.get(k, k), key="wf_param",
        )
        objective = c5.selectbox(
            "Objective on training window", options=list(WF_OBJECTIVES.keys()),
            format_func=lambda k: WF_OBJECTIVES[k], key="wf_objective",
        )
        lo_def, hi_def, step_def = _wf_defaults(param, config)
        g1, g2, g3 = st.columns(3)
        grid_lo = g1.number_input(
            "Grid from", value=float(lo_def), min_value=0.0,
            step=float(step_def), key="wf_min",
            help="Candidates are spaced evenly from this value to the next.",
        )
        grid_hi = g2.number_input(
            "Grid to", value=float(hi_def), min_value=0.0,
            step=float(step_def), key="wf_max",
        )
        grid_n = g3.number_input(
            "Values in grid", value=5, min_value=2, max_value=9, step=1,
            key="wf_values",
            help="Fewer values keep the optimisation fast and reduce the "
                 "risk of curve-fitting.",
        )
        st.caption(
            "For stop / target distances the units are the same as in the "
            "sidebar (ticks or percent). Every candidate is tested on each "
            "training window and scored by the chosen objective."
        )
        submitted = st.form_submit_button(
            "Run walk-forward", type="primary", icon=":material/fast_forward:"
        )

    if submitted:
        try:
            grid = _wf_grid(param, float(grid_lo), float(grid_hi), int(grid_n))
        except ValueError as exc:
            st.session_state["wf_error"] = str(exc)
        else:
            st.session_state.pop("wf_error", None)
            try:
                with st.spinner("Running walk-forward optimisation…"):
                    wf = _cached_walk_forward(
                        bars,
                        np.asarray(long_sig, dtype=bool),
                        np.asarray(short_sig, dtype=bool),
                        asdict(config),
                        int(n_windows),
                        float(test_pct) / 100.0,
                        anchored_label == "anchored",
                        param,
                        tuple(grid),
                        objective,
                    )
                st.session_state["wf_result"] = wf
                st.session_state["wf_sig"] = _wf_signature(
                    bars, long_sig, short_sig, config, int(n_windows),
                    float(test_pct) / 100.0, anchored_label == "anchored",
                    param, grid, objective, preset_name,
                )
            except Exception as exc:  # noqa: BLE001 - surfaced inline
                st.session_state["wf_error"] = str(exc)

    if st.session_state.get("wf_error"):
        st.error(st.session_state["wf_error"])

    try:
        cur_grid = _wf_grid(
            st.session_state.get("wf_param", param_options[0]),
            float(st.session_state.get("wf_min", lo_def)),
            float(st.session_state.get("wf_max", hi_def)),
            int(st.session_state.get("wf_values", 5)),
        )
    except Exception:  # noqa: BLE001 - signature only
        cur_grid = ()
    current_sig = _wf_signature(
        bars, long_sig, short_sig, config,
        int(st.session_state.get("wf_windows", 3)),
        float(st.session_state.get("wf_test_pct", 30)) / 100.0,
        st.session_state.get("wf_mode", "rolling") == "anchored",
        st.session_state.get("wf_param", param_options[0]),
        cur_grid,
        st.session_state.get("wf_objective", "net_profit"),
        preset_name,
    )

    wf = st.session_state.get("wf_result")
    if wf is not None:
        if st.session_state.get("wf_sig") != current_sig:
            st.info(
                "Settings or strategy changed since this walk-forward run — "
                "press **Run walk-forward** to refresh it."
            )
        _render_wf_result(wf)
    else:
        st.caption(
            "Choose the windows, parameter grid and objective, then press "
            "**Run walk-forward**. Results are cached, so returning to the "
            "same settings is instant."
        )

def _render_monte_carlo(result, split, config, bars: pd.DataFrame) -> None:
    scope_options = [MC_SCOPE_ALL]
    if split is not None:
        scope_options += [MC_SCOPE_IS, MC_SCOPE_OOS]
    if st.session_state.get("mc_scope") not in scope_options:
        st.session_state["mc_scope"] = MC_SCOPE_ALL
    if st.session_state.get("mc_method") not in MC_METHODS:
        st.session_state["mc_method"] = MC_BOOTSTRAP

    st.caption(
        "Resample or reorder the realised trades to see how much the result "
        "depends on which trades happened to occur and in what order."
    )
    r1c1, r1c2 = st.columns(2)
    scope = r1c1.selectbox(
        "Trades to resample", options=scope_options,
        format_func=lambda k: MC_SCOPES[k], key="mc_scope",
    )
    method = r1c2.segmented_control(
        "Method", options=[MC_BOOTSTRAP, MC_SHUFFLE],
        format_func=lambda k: "Bootstrap" if k == MC_BOOTSTRAP else "Shuffle order",
        key="mc_method",
        help="Bootstrap resamples trades with replacement; shuffle order "
             "keeps every trade but visits them in a random order.",
    )
    r2c1, r2c2 = st.columns(2)
    n_sims = r2c1.selectbox(
        "Simulations", options=[200, 500, 1000, 2000, 5000], key="mc_sims",
    )
    seed = r2c2.number_input(
        "Random seed", min_value=1, max_value=999_999, step=1, key="mc_seed",
        help="Same seed and method reproduce identical simulations.",
    )
    ruin_pct = st.slider(
        "Ruin threshold (% of starting capital)", min_value=10, max_value=90,
        step=5, key="mc_ruin",
        help="Risk of ruin is the share of simulated paths whose equity ever "
             "fell to or below this percentage of starting capital.",
    )
    method = method or MC_BOOTSTRAP
    scope = scope or MC_SCOPE_ALL

    if scope == MC_SCOPE_IS and split is not None:
        trades = split.is_result.trades
        scope_label = "in-sample segment"
        split_note = (
            f" In-sample = first {split.summary['is_pct'] * 100:.0f}% of bars "
            f"({split.summary['is_bars']:,} bars)."
        )
    elif scope == MC_SCOPE_OOS and split is not None:
        trades = split.oos_result.trades
        scope_label = "out-of-sample segment"
        split_note = (
            f" Out-of-sample = last {(1 - split.summary['is_pct']) * 100:.0f}% "
            f"of bars ({split.summary['oos_bars']:,} bars); the split is set "
            "in the IS/OOS sub-tab."
        )
    else:
        trades = result.trades
        scope_label = "full backtest"
        split_note = ""

    if trades is None or trades.empty:
        st.info(
            f"No closed trades in the {scope_label} to resample. Try another "
            "scope, loosen the entry conditions, or increase the bar count."
        )
        return

    mc = _cached_monte_carlo(
        trades, float(config.initial_capital), int(n_sims), method,
        int(seed), float(ruin_pct),
    )
    st_stats = mc.stats

    _metric_grid([
        ("Probability of profit", f"{st_stats['prob_profit_pct']:.1f}%",
         f"{mc.n_sims:,} paths",
         "Share of simulated paths finishing above the starting capital."),
        ("Median final equity", compact_number(st_stats["median_final_equity"]),
         format_metric(st_stats["median_return_pct"], "pct"),
         "Median terminal equity and total return across simulations."),
        ("5th percentile return", format_metric(st_stats["p5_return_pct"], "pct"),
         None, "Bad tail: 95% of simulated paths ended with a higher return."),
        ("95th percentile return", format_metric(st_stats["p95_return_pct"], "pct"),
         None, "Good tail: only 5% of simulated paths ended higher."),
        ("Median max drawdown", format_metric(st_stats["median_max_dd_pct"], "pct"),
         None, "Median peak-to-trough decline of simulated closed-trade equity."),
        ("Worst 5% max drawdown", format_metric(st_stats["p5_max_dd_pct"], "pct"),
         None, "Only 5% of simulated paths had a deeper drawdown than this."),
        ("P(DD deeper than observed)",
         f"{st_stats['prob_dd_worse_than_observed_pct']:.1f}%", None,
         f"Share of simulated paths whose drawdown was deeper than the "
         f"observed {st_stats['observed_max_dd_pct']:.2f}%."),
        ("Risk of ruin", f"{st_stats['ruin_prob_pct']:.1f}%", None,
         f"Share of paths whose equity ever fell to or below "
         f"{format_metric(st_stats['ruin_threshold'], 'money')} "
         f"({mc.ruin_pct:g}% of starting capital)."),
    ], per_row=2)

    method_note = (
        "Bootstrap resamples trades with replacement (sampling + sequence "
        "risk)."
        if method == MC_BOOTSTRAP else
        "Shuffle order permutes the same trades (path / sequence risk only)."
    )
    st.caption(
        f"Observed backtest ({scope_label}: {mc.n_trades:,} trades) — return "
        f"**{st_stats['observed_return_pct']:+.2f}%**, max drawdown "
        f"**{st_stats['observed_max_dd_pct']:.2f}%**, final equity "
        f"{format_metric(st_stats['observed_final_equity'], 'money2')}. "
        f"{method_note}{split_note}"
    )

    st.plotly_chart(
        charts.monte_carlo_fan_figure(mc),
        key="mc_fan_chart", width="stretch",
        alt="Monte Carlo equity fan chart with 5th to 95th and 25th to 75th "
            "percentile bands, median path and observed backtest equity",
    )

    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            charts.monte_carlo_hist_figure(
                mc.total_return_pct, st_stats["observed_return_pct"],
                "Distribution of total return", "Total return (%)",
                charts.BLUE,
            ),
            key="mc_hist_return", width="stretch",
            alt="Histogram of simulated total returns with the observed "
                "backtest return marked",
        )
    with right:
        st.plotly_chart(
            charts.monte_carlo_hist_figure(
                mc.max_dd_pct, st_stats["observed_max_dd_pct"],
                "Max drawdown distribution", "Max drawdown (%)",
                charts.RED,
            ),
            key="mc_hist_dd", width="stretch",
            alt="Histogram of simulated maximum drawdowns with the observed "
                "backtest drawdown marked",
        )

    with st.expander("Percentile equity path table"):
        steps = sorted(set(
            [0, mc.n_trades]
            + [int(round(q * mc.n_trades)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)]
        ))
        idx = [i for i in steps if i in mc.percentiles.index]
        show = pd.DataFrame({"Trade": idx})
        for col, label in [
            ("p5", "5th pct"), ("p25", "25th pct"), ("p50", "Median"),
            ("p75", "75th pct"), ("p95", "95th pct"), ("mean", "Mean"),
        ]:
            show[label] = [f"{float(mc.percentiles.loc[i, col]):,.2f}" for i in idx]
        show["Observed"] = [f"{float(mc.observed_equity[i]):,.2f}" for i in idx]
        st.dataframe(
            show, hide_index=True, width="stretch",
            alt="Monte Carlo equity percentiles and observed equity at "
                "selected trade counts",
        )
        st.download_button(
            "Download percentile paths CSV",
            data=mc.percentiles.to_csv().encode("utf-8"),
            file_name="orderflow_monte_carlo_percentiles.csv", mime="text/csv",
            icon=":material/download:", key="dl_mc",
        )

    with st.expander("How the Monte Carlo test works"):
        st.markdown(
            "- Every realised trade is converted to its **return on equity at "
            "entry** (`net_pnl ÷ equity before the trade`) and compounded, so "
            "the model respects compounding under both fixed and risk-based "
            "sizing. The realised trade order reproduces the observed "
            "per-trade equity curve exactly.\n"
            "- **Bootstrap** draws the same number of trades as the backtest, "
            "with replacement, from the realised trades. **Shuffle order** "
            "keeps every trade but visits them in a random order — terminal "
            "equity is unchanged, so only drawdown and path statistics vary.\n"
            "- Percentiles describe the simulated distribution: the 5th "
            "percentile is the bad tail (95% of paths ended better), the 95th "
            "is the good tail. `P(DD deeper than observed)` is the share of "
            "paths with a worse drawdown than the actual backtest.\n"
            "- Drawdown here is measured on **closed-trade equity** (realised "
            "P&L after each trade); intratrade mark-to-market drawdown can be "
            "larger. The simulation assumes future trades are drawn from the "
            "same distribution as the realised ones — it cannot reveal an "
            "edge that is not in the trade sample, nor model new regimes, "
            "liquidity limits or changing costs.\n"
            "- Use the **Out-of-sample trades** scope for the most honest "
            "picture: resampling in-sample trades is contaminated by the "
            "same data the strategy was chosen on."
        )


def render_robustness_tab(result, metrics: dict, bars: pd.DataFrame,
                          long_sig, short_sig, config,
                          preset_name: str = "", balance_mode: bool = False,
                          balance_params=None) -> None:
    """Robustness checks: IS/OOS split, walk-forward and Monte Carlo."""
    if preset_name:
        st.markdown(f"**Robustness checks for:** {preset_name}")
    st.caption(
        "One backtest is a single draw. These tests split the history, roll "
        "optimise-on-train / trade-on-test windows and resample trades to "
        "show how fragile or robust the result is. They are heuristics, not "
        "proof of future performance."
    )
    sub_is, sub_wf, sub_mc = st.tabs([
        "In-sample / out-of-sample", "Walk-forward", "Monte Carlo",
    ])
    split = None
    with sub_is:
        split = _render_is_oos(result, metrics, bars, long_sig, short_sig, config)
    with sub_wf:
        _render_walk_forward(bars, long_sig, short_sig, config, preset_name,
                             balance_mode=balance_mode, balance_params=balance_params)
    with sub_mc:
        _render_monte_carlo(result, split, config, bars)
