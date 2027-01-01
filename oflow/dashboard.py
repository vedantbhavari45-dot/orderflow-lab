"""Streamlit tab renderers for OrderFlow Lab.

All functions here are called from ``app.py`` after the market data and the
backtest result have been computed, so every tab reads the same state.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from . import charts
from .indicators import volume_profile
from .metrics import compact_number, format_metric
from .report import build_html_report
from .strategy import CONDITIONS


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------

def _metric_grid(items: list[tuple[str, str, str | None, str]]) -> None:
    """Render metrics in rows of four.

    Each item: (label, value, delta, help_text).
    """
    for start in range(0, len(items), 4):
        cols = st.columns(4)
        for col, (label, value, delta, help_text) in zip(
            cols, items[start:start + 4]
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
