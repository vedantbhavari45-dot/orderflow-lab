"""Aggregate ticks into bars and build footprint (bid/ask at price) data."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BAR_TICK, BAR_TIME, BAR_VOLUME, BarConfig


def assign_bar_ids(ticks: pd.DataFrame, cfg: BarConfig) -> np.ndarray:
    """Return a dense 0..m-1 bar id for every tick."""
    n = len(ticks)
    if n == 0:
        return np.array([], dtype=np.int64)

    if cfg.bar_type == BAR_TIME:
        minutes = float(cfg.bar_value)
        if minutes <= 0:
            minutes = 1.0
        # pandas floor accepts e.g. "3min"; build an offset robustly.
        if float(minutes).is_integer():
            freq = f"{int(minutes)}min"
        else:
            # Fractional minutes -> seconds
            freq = f"{max(1, int(round(minutes * 60)))}s"
        floored = ticks["ts"].dt.floor(freq)
        ids = pd.factorize(floored, sort=False)[0]
        return ids.astype(np.int64)

    if cfg.bar_type == BAR_TICK:
        size = max(1, int(cfg.bar_value))
        raw = np.arange(n, dtype=np.int64) // size
        return pd.factorize(raw, sort=False)[0].astype(np.int64)

    if cfg.bar_type == BAR_VOLUME:
        size = max(1.0, float(cfg.bar_value))
        cum = ticks["volume"].cumsum().to_numpy()
        raw = np.floor((cum - 1e-9) / size).astype(np.int64)
        return pd.factorize(raw, sort=False)[0].astype(np.int64)

    raise ValueError(f"Unknown bar type: {cfg.bar_type}")


def build_bars(
    ticks: pd.DataFrame, cfg: BarConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate ticks into bars and a long-format footprint table.

    Returns
    -------
    bars : DataFrame, one row per bar (bar_id == row index)
    footprint : DataFrame with columns
        bar_id, price, buy_vol, sell_vol, total_vol, delta
    """
    if ticks is None or len(ticks) == 0:
        empty_bars = pd.DataFrame(
            columns=[
                "bar_id", "start_time", "end_time", "open", "high", "low",
                "close", "volume", "buy_vol", "sell_vol", "delta",
                "delta_pct", "tick_count", "buy_count", "sell_count",
                "poc_price", "poc_volume",
            ]
        )
        empty_fp = pd.DataFrame(
            columns=["bar_id", "price", "buy_vol", "sell_vol",
                     "total_vol", "delta"]
        )
        return empty_bars, empty_fp

    work = ticks[["ts", "price", "volume", "side"]].copy()
    work["bar_id"] = assign_bar_ids(work, cfg)
    work["buy_vol"] = np.where(work["side"] > 0, work["volume"], 0.0)
    work["sell_vol"] = np.where(work["side"] < 0, work["volume"], 0.0)
    work["signed_vol"] = work["volume"] * work["side"]
    work["is_buy"] = (work["side"] > 0).astype(np.int64)
    work["is_sell"] = (work["side"] < 0).astype(np.int64)

    bars = (
        work.groupby("bar_id", sort=True)
        .agg(
            start_time=("ts", "first"),
            end_time=("ts", "last"),
            open=("price", "first"),
            high=("price", "max"),
            low=("price", "min"),
            close=("price", "last"),
            volume=("volume", "sum"),
            buy_vol=("buy_vol", "sum"),
            sell_vol=("sell_vol", "sum"),
            delta=("signed_vol", "sum"),
            tick_count=("price", "size"),
            buy_count=("is_buy", "sum"),
            sell_count=("is_sell", "sum"),
        )
        .reset_index()
    )
    bars["delta_pct"] = np.where(
        bars["volume"] > 0, bars["delta"] / bars["volume"], 0.0
    )

    footprint = (
        work.groupby(["bar_id", "price"], sort=True)
        .agg(
            buy_vol=("buy_vol", "sum"),
            sell_vol=("sell_vol", "sum"),
            total_vol=("volume", "sum"),
            delta=("signed_vol", "sum"),
        )
        .reset_index()
    )

    # Point of control per bar (highest traded volume price)
    poc_idx = footprint.groupby("bar_id")["total_vol"].idxmax()
    poc = footprint.loc[poc_idx, ["bar_id", "price", "total_vol"]].rename(
        columns={"price": "poc_price", "total_vol": "poc_volume"}
    )
    bars = bars.merge(poc, on="bar_id", how="left")

    # Guarantee a clean 0..m-1 row index aligned with bar_id.
    bars = bars.sort_values("bar_id").reset_index(drop=True)
    footprint = footprint.sort_values(["bar_id", "price"]).reset_index(drop=True)
    return bars, footprint


def bar_price_levels(footprint: pd.DataFrame, bar_id: int) -> pd.DataFrame:
    """Convenience: footprint rows for a single bar, sorted ascending."""
    sub = footprint.loc[footprint["bar_id"] == bar_id].copy()
    return sub.sort_values("price").reset_index(drop=True)
