"""Performance statistics for a backtest result."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BacktestConfig


def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b not in (0, None) and np.isfinite(b) and b != 0 else 0.0


def compute_metrics(
    trades: pd.DataFrame,
    equity: pd.DataFrame,
    config: BacktestConfig,
    bars: pd.DataFrame | None = None,
) -> dict:
    """Compute a flat dictionary of display-ready metrics."""
    initial = float(config.initial_capital)
    m: dict[str, object] = {
        "initial_capital": initial,
        "final_equity": initial,
        "net_profit": 0.0,
        "total_return_pct": 0.0,
        "benchmark_return_pct": 0.0,
        "alpha_vs_bh_pct": 0.0,
        "cagr_pct": 0.0,
        "max_drawdown_pct": 0.0,
        "sharpe": 0.0,
        "sortino": 0.0,
        "n_trades": 0,
        "win_rate_pct": 0.0,
        "profit_factor": 0.0,
        "expectancy": 0.0,
        "avg_trade": 0.0,
        "avg_win": 0.0,
        "avg_loss": 0.0,
        "payoff_ratio": 0.0,
        "largest_win": 0.0,
        "largest_loss": 0.0,
        "avg_bars_held": 0.0,
        "total_fees": 0.0,
        "exposure_pct": 0.0,
        "span_days": 0.0,
        "bars_per_year": 0.0,
    }

    if equity is None or equity.empty:
        return m

    eq = equity["equity"].astype(float)
    final = float(eq.iloc[-1])
    m["final_equity"] = final
    m["net_profit"] = final - initial
    m["total_return_pct"] = _safe_div(final - initial, initial) * 100

    # Time span / annualisation factor from the bar timestamps.
    times = pd.to_datetime(equity["time"])
    span_days = max((times.iloc[-1] - times.iloc[0]).total_seconds() / 86400.0, 0.0)
    m["span_days"] = span_days
    n_bars = len(equity)
    if span_days > 0:
        bpy = n_bars * 365.25 / span_days
    else:
        bpy = 252 * 78  # fallback: ~5m bars
    m["bars_per_year"] = bpy

    if span_days > 0 and final > 0 and initial > 0:
        years = span_days / 365.25
        if years > 0:
            m["cagr_pct"] = ((final / initial) ** (1 / years) - 1) * 100

    # Buy & hold benchmark (same initial capital, first close).
    if "benchmark" in equity.columns:
        bh_final = float(equity["benchmark"].iloc[-1])
        m["benchmark_return_pct"] = _safe_div(bh_final - initial, initial) * 100
        m["alpha_vs_bh_pct"] = (
            float(m["total_return_pct"]) - float(m["benchmark_return_pct"])
        )

    # Drawdown.
    dd = eq / eq.cummax() - 1.0
    m["max_drawdown_pct"] = float(dd.min()) * 100

    # Risk-adjusted returns from *daily* equity changes.  Intraday bar returns
    # are mostly zero while flat and would distort annualisation; daily equity
    # is the standard basis.  Crypto/24h data uses 365 days, otherwise 252.
    daily_eq = eq.copy()
    daily_eq.index = pd.to_datetime(equity["time"])
    daily = daily_eq.resample("D").last().dropna()
    daily_rets = daily.pct_change().replace(
        [np.inf, -np.inf], np.nan
    ).dropna()
    periods_per_year = 365.25 if span_days > 10 else 252.0
    if len(daily_rets) >= 3 and daily_rets.std(ddof=1) > 0:
        m["sharpe"] = float(
            daily_rets.mean() / daily_rets.std(ddof=1)
            * np.sqrt(periods_per_year)
        )
    downside = daily_rets[daily_rets < 0]
    if len(downside) > 1 and downside.std(ddof=1) > 0:
        m["sortino"] = float(
            daily_rets.mean() / downside.std(ddof=1)
            * np.sqrt(periods_per_year)
        )

    # Exposure.
    if "position" in equity.columns:
        m["exposure_pct"] = float((equity["position"] != 0).mean()) * 100

    if trades is None or trades.empty:
        return m

    pnl = trades["net_pnl"].astype(float)
    wins = pnl[pnl > 0]
    losses = pnl[pnl <= 0]
    gross_profit = float(wins.sum())
    gross_loss = abs(float(losses.sum()))

    m["n_trades"] = int(len(trades))
    m["win_rate_pct"] = _safe_div(len(wins), len(pnl)) * 100
    m["profit_factor"] = _safe_div(gross_profit, gross_loss)
    m["expectancy"] = float(pnl.mean())
    m["avg_trade"] = float(pnl.mean())
    m["avg_win"] = float(wins.mean()) if len(wins) else 0.0
    m["avg_loss"] = float(losses.mean()) if len(losses) else 0.0
    m["payoff_ratio"] = _safe_div(
        float(wins.mean()) if len(wins) else 0.0,
        abs(float(losses.mean())) if len(losses) else 0.0,
    )
    m["largest_win"] = float(pnl.max())
    m["largest_loss"] = float(pnl.min())
    m["avg_bars_held"] = float(trades["bars_held"].mean())
    m["total_fees"] = float(trades["fees"].sum())
    return m


def compact_number(value: object, prefix: str = "") -> str:
    """Compact large numbers for metric cards, e.g. 80000 -> '80K'."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(v):
        return "—"
    sign = "-" if v < 0 else ""
    a = abs(v)
    if a >= 1e9:
        body = f"{a / 1e9:.1f}B"
    elif a >= 1e6:
        body = f"{a / 1e6:.1f}M"
    elif a >= 1e4:
        body = f"{a / 1e3:.0f}K"
    elif a >= 1e3:
        body = f"{a / 1e3:.1f}K"
    else:
        body = f"{a:.0f}"
    return f"{sign}{prefix}{body}"


def format_metric(value: object, kind: str) -> str:
    """Format a metric value for display."""
    if value is None:
        return "—"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(v):
        return "—"
    if kind == "money":
        return f"{v:,.0f}"
    if kind == "money2":
        return f"{v:,.2f}"
    if kind == "pct":
        return f"{v:+.2f}%"
    if kind == "pct_plain":
        return f"{v:.2f}%"
    if kind == "num2":
        return f"{v:.2f}"
    if kind == "int":
        return f"{v:,.0f}"
    if kind == "ticks":
        return f"{v:.1f}"
    return str(v)
