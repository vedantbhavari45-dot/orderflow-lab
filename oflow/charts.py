"""Plotly figure builders for OrderFlow Lab."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Trading-style palette (works on both light and dark Streamlit themes).
GREEN = "#089981"
RED = "#f23645"
BLUE = "#2962ff"
GOLD = "#f5a623"
PURPLE = "#9c27b0"
GRID = "rgba(128,128,128,0.18)"


def _base_layout(fig: go.Figure, height: int, title: str | None = None) -> go.Figure:
    fig.update_layout(
        title=title,
        height=height,
        margin=dict(l=10, r=10, t=40 if title else 10, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hovermode="x unified",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(size=12),
    )
    fig.update_xaxes(showgrid=True, gridcolor=GRID, rangeslider_visible=False)
    fig.update_yaxes(showgrid=True, gridcolor=GRID)
    return fig


# ---------------------------------------------------------------------------
# Main chart: candles + delta + CVD
# ---------------------------------------------------------------------------

def price_delta_cvd_figure(
    bars: pd.DataFrame,
    trades: pd.DataFrame | None = None,
    show_ema: bool = True,
    show_vwap: bool = True,
    show_poc: bool = False,
) -> go.Figure:
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        row_heights=[0.58, 0.20, 0.22],
        vertical_spacing=0.03,
        subplot_titles=("Price & orderflow", "Bar delta", "Cumulative delta (CVD)"),
    )

    x = bars["start_time"]

    fig.add_trace(go.Candlestick(
        x=x, open=bars["open"], high=bars["high"], low=bars["low"],
        close=bars["close"], name="Price",
        increasing_line_color=GREEN, increasing_fillcolor=GREEN,
        decreasing_line_color=RED, decreasing_fillcolor=RED,
        whiskerwidth=0.6,
    ), row=1, col=1)

    if show_ema and "ema_fast" in bars:
        fig.add_trace(go.Scatter(
            x=x, y=bars["ema_fast"], name="EMA fast",
            line=dict(width=1.2, color=GOLD),
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=x, y=bars["ema_slow"], name="EMA slow",
            line=dict(width=1.2, color=PURPLE),
        ), row=1, col=1)

    if show_vwap and "vwap" in bars:
        fig.add_trace(go.Scatter(
            x=x, y=bars["vwap"], name="VWAP",
            line=dict(width=1.6, color=BLUE),
        ), row=1, col=1)
        if "vwap_upper" in bars:
            fig.add_trace(go.Scatter(
                x=x, y=bars["vwap_upper"], name="VWAP +bands",
                line=dict(width=0.8, color=BLUE, dash="dot"),
                opacity=0.6, showlegend=False,
            ), row=1, col=1)
            fig.add_trace(go.Scatter(
                x=x, y=bars["vwap_lower"], name="VWAP -bands",
                line=dict(width=0.8, color=BLUE, dash="dot"),
                opacity=0.6, showlegend=False,
            ), row=1, col=1)

    if show_poc and "poc_price" in bars:
        fig.add_trace(go.Scatter(
            x=x, y=bars["poc_price"], name="Bar POC",
            mode="lines", line=dict(width=1.0, color=GOLD, dash="dash"),
            opacity=0.7,
        ), row=1, col=1)

    # Trade markers
    if trades is not None and not trades.empty:
        longs = trades[trades["direction"] == "long"]
        shorts = trades[trades["direction"] == "short"]
        fig.add_trace(go.Scatter(
            x=longs["entry_time"], y=longs["entry_price"], mode="markers",
            name="Long entry", marker=dict(symbol="triangle-up", size=11,
                                           color=GREEN, line=dict(width=0.5)),
            customdata=np.stack([longs["trade_id"], longs["qty"]], axis=-1),
            hovertemplate="Long #%{customdata[0]}<br>Entry %{y}<br>Qty %{customdata[1]}<extra></extra>",
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=shorts["entry_time"], y=shorts["entry_price"], mode="markers",
            name="Short entry", marker=dict(symbol="triangle-down", size=11,
                                            color=RED, line=dict(width=0.5)),
            customdata=np.stack([shorts["trade_id"], shorts["qty"]], axis=-1),
            hovertemplate="Short #%{customdata[0]}<br>Entry %{y}<br>Qty %{customdata[1]}<extra></extra>",
        ), row=1, col=1)
        exit_colors = [GREEN if p > 0 else RED for p in trades["net_pnl"]]
        fig.add_trace(go.Scatter(
            x=trades["exit_time"], y=trades["exit_price"], mode="markers",
            name="Exit", marker=dict(symbol="x", size=9, color=exit_colors),
            customdata=np.stack(
                [trades["trade_id"], trades["net_pnl"], trades["exit_reason"]],
                axis=-1,
            ),
            hovertemplate="Exit #%{customdata[0]}<br>Price %{y}<br>"
                          "PnL %{customdata[1]:.2f}<br>%{customdata[2]}<extra></extra>",
        ), row=1, col=1)

    delta_colors = [GREEN if d >= 0 else RED for d in bars["delta"]]
    fig.add_trace(go.Bar(
        x=x, y=bars["delta"], name="Delta",
        marker_color=delta_colors, opacity=0.75,
    ), row=2, col=1)
    if "delta_ma" in bars:
        fig.add_trace(go.Scatter(
            x=x, y=bars["delta_ma"], name="Delta MA",
            line=dict(width=1.2, color=GOLD),
        ), row=2, col=1)

    fig.add_trace(go.Scatter(
        x=x, y=bars["cvd"], name="CVD",
        line=dict(width=1.8, color=BLUE),
        fill="tozeroy", fillcolor="rgba(41,98,255,0.08)",
    ), row=3, col=1)

    fig.update_yaxes(title_text="Price", row=1, col=1)
    fig.update_yaxes(title_text="Delta", row=2, col=1)
    fig.update_yaxes(title_text="CVD", row=3, col=1)
    fig.update_xaxes(rangeslider_visible=False, row=1, col=1)
    fig.update_xaxes(rangeslider_visible=False, row=2, col=1)
    fig.update_xaxes(rangeslider_visible=False, row=3, col=1)
    _base_layout(fig, 860)
    return fig


# ---------------------------------------------------------------------------
# Footprint for one bar
# ---------------------------------------------------------------------------

def footprint_table(fp_bar: pd.DataFrame) -> pd.DataFrame:
    """Display-ready footprint grid, highest price on top."""
    if fp_bar.empty:
        return pd.DataFrame(columns=["Price", "Bid (sell)", "Ask (buy)",
                                     "Delta", "Imbalance"])
    t = fp_bar.sort_values("price", ascending=False).copy()

    def imb_label(row):
        if bool(row.get("buy_imb", False)):
            return "Buy imbalance"
        if bool(row.get("sell_imb", False)):
            return "Sell imbalance"
        return ""

    t["Imbalance"] = t.apply(imb_label, axis=1)
    out = pd.DataFrame({
        "Price": t["price"].map(lambda v: f"{v:g}"),
        "Bid (sell)": t["sell_vol"].map(lambda v: f"{v:,.0f}"),
        "Ask (buy)": t["buy_vol"].map(lambda v: f"{v:,.0f}"),
        "Delta": t["delta"].map(lambda v: f"{v:+,.0f}"),
        "Imbalance": t["Imbalance"],
    })
    return out.reset_index(drop=True)


def footprint_bar_figure(fp_bar: pd.DataFrame) -> go.Figure:
    n = len(fp_bar)
    height = int(np.clip(150 + 26 * n, 380, 950))
    fig = go.Figure()
    if fp_bar.empty:
        _base_layout(fig, 300, "No footprint data for this bar")
        return fig

    d = fp_bar.sort_values("price")
    buy_line = ["rgba(245,166,35,0.9)" if b else "rgba(0,0,0,0)"
                for b in d.get("buy_imb", pd.Series([False] * len(d)))]
    sell_line = ["rgba(245,166,35,0.9)" if s else "rgba(0,0,0,0)"
                 for s in d.get("sell_imb", pd.Series([False] * len(d)))]

    fig.add_trace(go.Bar(
        y=d["price"], x=-d["sell_vol"], orientation="h",
        name="Sell (bid)", marker_color=RED, opacity=0.8,
        marker_line=dict(color=sell_line, width=2),
        customdata=np.stack([d["price"], d["sell_vol"], d["buy_vol"], d["delta"]], axis=-1),
        hovertemplate="Price %{customdata[0]:g}<br>Sell %{customdata[1]:,.0f}"
                      "<br>Buy %{customdata[2]:,.0f}<br>Delta %{customdata[3]:+,.0f}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        y=d["price"], x=d["buy_vol"], orientation="h",
        name="Buy (ask)", marker_color=GREEN, opacity=0.8,
        marker_line=dict(color=buy_line, width=2),
        customdata=np.stack([d["price"], d["sell_vol"], d["buy_vol"], d["delta"]], axis=-1),
        hovertemplate="Price %{customdata[0]:g}<br>Sell %{customdata[1]:,.0f}"
                      "<br>Buy %{customdata[2]:,.0f}<br>Delta %{customdata[3]:+,.0f}<extra></extra>",
    ))
    fig.add_vline(x=0, line_color="rgba(128,128,128,0.6)", line_width=1)
    fig.update_layout(barmode="overlay", bargap=0.15)
    fig.update_xaxes(title_text="Volume  (sell left / buy right)")
    fig.update_yaxes(title_text="Price", type="linear")
    _base_layout(fig, height, "Footprint: volume traded at each price")
    return fig


# ---------------------------------------------------------------------------
# Footprint heatmap across bars
# ---------------------------------------------------------------------------

def footprint_heatmap_figure(
    footprint: pd.DataFrame,
    bars: pd.DataFrame,
    last_n: int = 120,
    metric: str = "delta",
) -> go.Figure:
    fig = go.Figure()
    if footprint.empty or bars.empty:
        _base_layout(fig, 300, "No footprint data")
        return fig

    recent_ids = bars["bar_id"].tail(last_n).tolist()
    sub = footprint[footprint["bar_id"].isin(recent_ids)]
    if sub.empty:
        _base_layout(fig, 300, "No footprint data in range")
        return fig

    value_col = metric if metric in ("delta", "total_vol", "buy_vol", "sell_vol") else "delta"
    piv = sub.pivot_table(index="price", columns="bar_id",
                          values=value_col, aggfunc="sum")
    piv = piv.reindex(columns=recent_ids)

    time_map = bars.set_index("bar_id")["start_time"].to_dict()
    x = [time_map.get(b, b) for b in piv.columns]
    z = piv.to_numpy(dtype=float)

    if value_col == "delta":
        colorscale = "RdYlGn"
        zmid = 0.0
        colorbar_title = "Delta"
    elif value_col == "total_vol":
        colorscale = "Blues"
        zmid = None
        colorbar_title = "Volume"
    elif value_col == "buy_vol":
        colorscale = "Greens"
        zmid = None
        colorbar_title = "Buy vol"
    else:
        colorscale = "Reds"
        zmid = None
        colorbar_title = "Sell vol"

    fig.add_trace(go.Heatmap(
        x=x, y=piv.index, z=z, colorscale=colorscale, zmid=zmid,
        colorbar=dict(title=colorbar_title),
        hovertemplate="%{x|%m-%d %H:%M}<br>Price %{y:g}<br>"
                      + colorbar_title + " %{z:,.0f}<extra></extra>",
        connectgaps=False,
    ))
    fig.update_yaxes(title_text="Price")
    fig.update_xaxes(title_text="Bar time")
    _base_layout(fig, 620, f"Footprint heatmap - {colorbar_title.lower()} per price/bar")
    return fig


# ---------------------------------------------------------------------------
# Volume profile
# ---------------------------------------------------------------------------

def volume_profile_figure(vp) -> go.Figure:
    fig = go.Figure()
    if vp is None or vp.profile.empty:
        _base_layout(fig, 300, "No volume profile data")
        return fig

    d = vp.profile.sort_values("price")
    height = int(np.clip(120 + 16 * len(d), 420, 900))

    fig.add_trace(go.Bar(
        y=d["price"], x=d["sell_vol"], orientation="h",
        name="Sell volume", marker_color=RED, opacity=0.75,
        hovertemplate="Price %{y:g}<br>Sell %{x:,.0f}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        y=d["price"], x=d["buy_vol"], orientation="h",
        name="Buy volume", marker_color=GREEN, opacity=0.75,
        hovertemplate="Price %{y:g}<br>Buy %{x:,.0f}<extra></extra>",
    ))
    fig.update_layout(barmode="stack", bargap=0.1)

    fig.add_hline(y=vp.poc, line_color=GOLD, line_width=2.2,
                  annotation_text=f"POC {vp.poc:g}", annotation_position="top right")
    fig.add_hline(y=vp.vah, line_color=BLUE, line_width=1.4, line_dash="dash",
                  annotation_text=f"VAH {vp.vah:g}", annotation_position="bottom right")
    fig.add_hline(y=vp.val, line_color=BLUE, line_width=1.4, line_dash="dash",
                  annotation_text=f"VAL {vp.val:g}", annotation_position="top left")

    fig.update_xaxes(title_text="Volume")
    fig.update_yaxes(title_text="Price", type="linear")
    _base_layout(fig, height, "Volume profile with POC and 70% value area")
    return fig


# ---------------------------------------------------------------------------
# Equity curve + drawdown + trade PnL
# ---------------------------------------------------------------------------

def equity_figure(equity: pd.DataFrame, trades: pd.DataFrame | None = None) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.72, 0.28], vertical_spacing=0.04,
        subplot_titles=("Equity vs buy & hold", "Drawdown"),
    )
    if equity.empty:
        _base_layout(fig, 500, "No equity data")
        return fig

    fig.add_trace(go.Scatter(
        x=equity["time"], y=equity["equity"], name="Strategy equity",
        line=dict(width=2, color=BLUE),
    ), row=1, col=1)
    if "benchmark" in equity:
        fig.add_trace(go.Scatter(
            x=equity["time"], y=equity["benchmark"], name="Buy & hold",
            line=dict(width=1.4, color="gray", dash="dash"),
        ), row=1, col=1)

    if trades is not None and not trades.empty:
        exit_eq = []
        for b in trades["exit_bar"]:
            if 0 <= int(b) < len(equity):
                exit_eq.append(float(equity["equity"].iloc[int(b)]))
            else:
                exit_eq.append(np.nan)
        colors = [GREEN if p > 0 else RED for p in trades["net_pnl"]]
        fig.add_trace(go.Scatter(
            x=trades["exit_time"], y=exit_eq, mode="markers", name="Trade exit",
            marker=dict(symbol="circle", size=7, color=colors,
                        line=dict(width=0.5, color="white")),
            customdata=np.stack([trades["trade_id"], trades["net_pnl"]], axis=-1),
            hovertemplate="Trade #%{customdata[0]}<br>Equity %{y:,.0f}"
                          "<br>PnL %{customdata[1]:,.2f}<extra></extra>",
        ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=equity["time"], y=equity["drawdown"] * 100, name="Drawdown %",
        line=dict(width=1.2, color=RED),
        fill="tozeroy", fillcolor="rgba(242,54,69,0.15)",
    ), row=2, col=1)

    fig.update_yaxes(title_text="Equity", row=1, col=1)
    fig.update_yaxes(title_text="DD %", row=2, col=1)
    _base_layout(fig, 640)
    return fig


def trade_pnl_figure(trades: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if trades is None or trades.empty:
        _base_layout(fig, 280, "No trades")
        return fig
    colors = [GREEN if p > 0 else RED for p in trades["net_pnl"]]
    fig.add_trace(go.Bar(
        x=trades["trade_id"], y=trades["net_pnl"], marker_color=colors,
        name="Net PnL",
        customdata=np.stack([trades["direction"], trades["exit_reason"],
                             trades["bars_held"]], axis=-1),
        hovertemplate="Trade #%{x}<br>PnL %{y:,.2f}<br>%{customdata[0]} · "
                      "%{customdata[1]} · %{customdata[2]} bars<extra></extra>",
    ))
    fig.add_hline(y=0, line_color="rgba(128,128,128,0.7)", line_width=1)
    fig.update_xaxes(title_text="Trade #")
    fig.update_yaxes(title_text="Net PnL (after costs)")
    _base_layout(fig, 320, "Per-trade net PnL")
    return fig
