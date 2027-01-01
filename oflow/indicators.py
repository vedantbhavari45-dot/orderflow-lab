"""Orderflow indicators computed on aggregated bars + footprint tables."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import IndicatorParams

# Signal column names (the strategy registry references these exact names).
SIGNAL_COLUMNS = [
    "div_bull", "div_bear",
    "buy_stack", "sell_stack",
    "abs_bottom", "abs_top",
    "climax_bottom", "climax_top",
    "delta_pos", "delta_neg",
    "cvd_rising", "cvd_falling",
    "above_vwap", "below_vwap",
    "trend_up", "trend_down",
]


# ---------------------------------------------------------------------------
# Delta / CVD / trend
# ---------------------------------------------------------------------------

def add_delta_features(bars: pd.DataFrame, p: IndicatorParams) -> pd.DataFrame:
    bars = bars.copy()
    bars["cvd"] = bars["delta"].cumsum()
    bars["delta_ma"] = bars["delta"].rolling(
        p.vol_lookback, min_periods=3
    ).mean()
    mean = bars["delta"].rolling(p.delta_z_window, min_periods=10).mean()
    std = bars["delta"].rolling(p.delta_z_window, min_periods=10).std()
    bars["delta_z"] = ((bars["delta"] - mean) / std.replace(0, np.nan)).fillna(0.0)

    bars["delta_pos"] = bars["delta"] > 0
    bars["delta_neg"] = bars["delta"] < 0
    bars["cvd_rising"] = bars["cvd"] > bars["cvd"].shift(3)
    bars["cvd_falling"] = bars["cvd"] < bars["cvd"].shift(3)
    return bars


def add_emas(bars: pd.DataFrame, p: IndicatorParams) -> pd.DataFrame:
    bars = bars.copy()
    bars["ema_fast"] = bars["close"].ewm(span=p.ema_fast, adjust=False).mean()
    bars["ema_slow"] = bars["close"].ewm(span=p.ema_slow, adjust=False).mean()
    bars["trend_up"] = (
        (bars["close"] > bars["ema_slow"]) & (bars["ema_fast"] > bars["ema_slow"])
    )
    bars["trend_down"] = (
        (bars["close"] < bars["ema_slow"]) & (bars["ema_fast"] < bars["ema_slow"])
    )
    return bars


def add_vwap(bars: pd.DataFrame, p: IndicatorParams, session: str = "daily") -> pd.DataFrame:
    bars = bars.copy()
    tp = (bars["high"] + bars["low"] + bars["close"]) / 3.0
    bars["_tp"] = tp
    bars["_pv"] = tp * bars["volume"]
    bars["_p2v"] = tp * tp * bars["volume"]

    if session == "daily":
        keys = bars["start_time"].dt.normalize()
    else:
        keys = pd.Series(0, index=bars.index)

    grp = bars.groupby(keys)
    cum_v = grp["volume"].cumsum()
    cum_pv = grp["_pv"].cumsum()
    cum_p2v = grp["_p2v"].cumsum()

    vwap = cum_pv / cum_v.replace(0, np.nan)
    variance = (cum_p2v / cum_v.replace(0, np.nan) - vwap**2).clip(lower=0)
    std = np.sqrt(variance)

    bars["vwap"] = vwap
    bars["vwap_upper"] = vwap + p.vwap_band_mult * std
    bars["vwap_lower"] = vwap - p.vwap_band_mult * std
    bars["above_vwap"] = bars["close"] > bars["vwap"]
    bars["below_vwap"] = bars["close"] < bars["vwap"]
    bars.drop(columns=["_tp", "_pv", "_p2v"], inplace=True)
    return bars


# ---------------------------------------------------------------------------
# Footprint diagonal imbalance + stacked imbalance
# ---------------------------------------------------------------------------

def _max_consecutive(footprint: pd.DataFrame, flag: str, out: str) -> pd.Series:
    """Max run length of True per bar, returned as a Series indexed by bar_id."""
    false_count = (~footprint[flag]).groupby(footprint["bar_id"]).cumsum()
    position = footprint.groupby(["bar_id", false_count]).cumcount()
    run_len = (position + 1).where(footprint[flag], 0)
    return run_len.groupby(footprint["bar_id"]).max().rename(out)


def add_footprint_imbalance(
    bars: pd.DataFrame, footprint: pd.DataFrame, p: IndicatorParams
) -> tuple[pd.DataFrame, pd.DataFrame]:
    fp = footprint.copy()
    fp = fp.sort_values(["bar_id", "price"]).reset_index(drop=True)

    grp = fp.groupby("bar_id", sort=False)
    # Diagonal comparison: buy volume at price p vs sell volume one level below;
    # sell volume at p vs buy volume one level above.
    fp["sell_below"] = grp["sell_vol"].shift(1)
    fp["buy_above"] = grp["buy_vol"].shift(-1)

    base_buy = fp["sell_below"].fillna(0.0)
    base_sell = fp["buy_above"].fillna(0.0)

    fp["buy_imb"] = (
        (fp["buy_vol"] >= p.imb_min_vol)
        & (
            (base_buy <= 0)
            | (fp["buy_vol"] >= p.imb_ratio * base_buy)
        )
    )
    fp["sell_imb"] = (
        (fp["sell_vol"] >= p.imb_min_vol)
        & (
            (base_sell <= 0)
            | (fp["sell_vol"] >= p.imb_ratio * base_sell)
        )
    )

    buy_count = fp.groupby("bar_id")["buy_imb"].sum().rename("buy_imb_count")
    sell_count = fp.groupby("bar_id")["sell_imb"].sum().rename("sell_imb_count")
    buy_stack = _max_consecutive(fp, "buy_imb", "buy_stack")
    sell_stack = _max_consecutive(fp, "sell_imb", "sell_stack")

    bars = bars.copy()
    bars["buy_imb_count"] = bars["bar_id"].map(buy_count).fillna(0).astype(int)
    bars["sell_imb_count"] = bars["bar_id"].map(sell_count).fillna(0).astype(int)
    bars["buy_stack_len"] = bars["bar_id"].map(buy_stack).fillna(0).astype(int)
    bars["sell_stack_len"] = bars["bar_id"].map(sell_stack).fillna(0).astype(int)

    bars["buy_stack_signal"] = bars["buy_stack_len"] >= p.stack_len
    bars["sell_stack_signal"] = bars["sell_stack_len"] >= p.stack_len
    # Strategy registry uses the short boolean names:
    bars["buy_stack"] = bars["buy_stack_signal"]
    bars["sell_stack"] = bars["sell_stack_signal"]
    return bars, fp


# ---------------------------------------------------------------------------
# Absorption / exhaustion
# ---------------------------------------------------------------------------

def add_absorption_exhaustion(
    bars: pd.DataFrame, p: IndicatorParams
) -> pd.DataFrame:
    bars = bars.copy()
    high, low, opn, close = bars["high"], bars["low"], bars["open"], bars["close"]
    rng = (high - low).replace(0, np.nan)
    body = (close - opn).abs()
    upper_wick = high - np.maximum(opn, close)
    lower_wick = np.minimum(opn, close) - low
    close_pos = ((close - low) / rng).fillna(0.5)

    vol_ma = bars["volume"].rolling(p.vol_lookback, min_periods=5).mean()
    high_volume = bars["volume"] > p.vol_mult * vol_ma

    small_body = (body / rng <= 0.55)
    long_wick = ((upper_wick / rng >= 0.40) | (lower_wick / rng >= 0.40))
    stalled = small_body | long_wick

    # Heavy aggressive buying that cannot push price up -> top absorption.
    bars["abs_top"] = (
        high_volume
        & stalled
        & (close_pos <= 0.45)
        & (bars["delta"] > 0)
    ).fillna(False)

    # Heavy aggressive selling that cannot push price down -> bottom absorption.
    bars["abs_bottom"] = (
        high_volume
        & stalled
        & (close_pos >= 0.55)
        & (bars["delta"] < 0)
    ).fillna(False)

    # Climax / exhaustion: extreme delta z-score + volume + price extreme,
    # but a weak close (rejection).
    at_high = high >= high.rolling(p.vol_lookback, min_periods=5).max()
    at_low = low <= low.rolling(p.vol_lookback, min_periods=5).min()

    bars["climax_top"] = (
        (bars["delta_z"] >= p.delta_z_thresh)
        & high_volume
        & at_high.fillna(False)
        & (close_pos <= 0.55)
    ).fillna(False)

    bars["climax_bottom"] = (
        (bars["delta_z"] <= -p.delta_z_thresh)
        & high_volume
        & at_low.fillna(False)
        & (close_pos >= 0.45)
    ).fillna(False)

    # A 0-100 score for display / sorting.
    bars["absorption_score"] = np.clip(
        (bars["volume"] / vol_ma.replace(0, np.nan)).fillna(1) * 25
        + (1 - (body / rng).fillna(1)) * 40
        + bars["delta_z"].abs() * 8,
        0, 100,
    )
    return bars


# ---------------------------------------------------------------------------
# CVD / price divergence (fractal pivots, signal at confirmation bar)
# ---------------------------------------------------------------------------

def add_divergence(bars: pd.DataFrame, p: IndicatorParams) -> pd.DataFrame:
    bars = bars.copy()
    n = len(bars)
    div_bull = np.zeros(n, dtype=bool)
    div_bear = np.zeros(n, dtype=bool)
    if n < 2 * p.div_pivot_k + 3:
        bars["div_bull"] = div_bull
        bars["div_bear"] = div_bear
        return bars

    high = bars["high"].to_numpy()
    low = bars["low"].to_numpy()
    cvd = bars["cvd"].to_numpy()
    k = p.div_pivot_k

    high_pivots: list[tuple[int, float, float]] = []
    low_pivots: list[tuple[int, float, float]] = []

    for i in range(k, n - k):
        window_h = high[i - k:i + k + 1]
        window_l = low[i - k:i + k + 1]
        if high[i] == window_h.max() and high[i] > high[i - 1] and high[i] > high[i + 1]:
            high_pivots.append((i, float(high[i]), float(cvd[i])))
        if low[i] == window_l.min() and low[i] < low[i - 1] and low[i] < low[i + 1]:
            low_pivots.append((i, float(low[i]), float(cvd[i])))

    # Bearish: higher high in price, lower high in CVD.
    for (i1, px1, cv1), (i2, px2, cv2) in zip(high_pivots, high_pivots[1:]):
        if px2 > px1 and cv2 < cv1:
            confirm = min(i2 + k, n - 1)
            div_bear[confirm] = True

    # Bullish: lower low in price, higher low in CVD.
    for (i1, px1, cv1), (i2, px2, cv2) in zip(low_pivots, low_pivots[1:]):
        if px2 < px1 and cv2 > cv1:
            confirm = min(i2 + k, n - 1)
            div_bull[confirm] = True

    bars["div_bull"] = div_bull
    bars["div_bear"] = div_bear
    return bars


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def compute_indicators(
    bars: pd.DataFrame,
    footprint: pd.DataFrame,
    params: IndicatorParams | None = None,
    vwap_session: str = "daily",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the full indicator pipeline. Returns (bars, footprint)."""
    p = params or IndicatorParams()
    if bars.empty:
        return bars, footprint

    bars = add_delta_features(bars, p)
    bars = add_emas(bars, p)
    bars = add_vwap(bars, p, session=vwap_session)
    bars, footprint = add_footprint_imbalance(bars, footprint, p)
    bars = add_absorption_exhaustion(bars, p)
    bars = add_divergence(bars, p)

    # Ensure every signal column exists with a boolean dtype.
    for col in SIGNAL_COLUMNS:
        if col not in bars.columns:
            bars[col] = False
        bars[col] = bars[col].fillna(False).astype(bool)
    return bars, footprint


# ---------------------------------------------------------------------------
# Volume profile
# ---------------------------------------------------------------------------

@dataclass
class VolumeProfileResult:
    profile: pd.DataFrame
    poc: float
    vah: float
    val: float
    total_volume: float
    value_area_volume: float
    value_area_pct: float


def volume_profile(
    footprint: pd.DataFrame,
    bar_ids: list[int] | np.ndarray | None = None,
    value_area: float = 0.70,
) -> VolumeProfileResult | None:
    """Aggregate footprint into a volume-by-price profile with POC / VA."""
    if footprint is None or footprint.empty:
        return None
    fp = footprint
    if bar_ids is not None:
        id_set = set(int(x) for x in bar_ids)
        fp = fp[fp["bar_id"].isin(id_set)]
    if fp.empty:
        return None

    prof = (
        fp.groupby("price", as_index=False)
        .agg(
            buy_vol=("buy_vol", "sum"),
            sell_vol=("sell_vol", "sum"),
            total_vol=("total_vol", "sum"),
            delta=("delta", "sum"),
        )
        .sort_values("price")
        .reset_index(drop=True)
    )

    total = float(prof["total_vol"].sum())
    poc_i = int(prof["total_vol"].idxmax())
    poc = float(prof.loc[poc_i, "price"])

    # Expand the value area from the POC, taking the larger neighbouring
    # volume until `value_area` of total volume is included.
    target = value_area * total
    lo = hi = poc_i
    included = float(prof.loc[poc_i, "total_vol"])
    n = len(prof)
    while included < target and (lo > 0 or hi < n - 1):
        up_vol = float(prof.loc[hi + 1, "total_vol"]) if hi + 1 < n else -1.0
        dn_vol = float(prof.loc[lo - 1, "total_vol"]) if lo > 0 else -1.0
        if up_vol >= dn_vol:
            hi += 1
            included += up_vol
        else:
            lo -= 1
            included += dn_vol

    val = float(prof.loc[lo, "price"])
    vah = float(prof.loc[hi, "price"])
    return VolumeProfileResult(
        profile=prof,
        poc=poc,
        vah=vah,
        val=val,
        total_volume=total,
        value_area_volume=included,
        value_area_pct=value_area,
    )
