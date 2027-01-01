"""Balanced-regime key-level fade strategy (the "IVB" method).

This module turns a discretionary framework into explicit, causal rules that
the bar-replay engine can backtest:

* **Top-down key levels** - swing highs and lows from 4h and 1h bars (fractal
  pivots, using only confirmed pivots), the previous NY-session high / low
  (PDH / PDL) and the overnight high / low (ONH / ONL, previous 16:00 ET to
  09:30 ET).
* **Initial Value Balance (IVB / IB) levels** - the high and low of the first
  hour of the New York session (09:30-10:30 ET).  Extension levels sit at
  multiples of the IB range above IBH and below IBL: ``IBH + k*IBR`` and
  ``IBL - k*IBR``.  IBH and IBL themselves also act as key fade levels once
  the first hour is complete.
* **Balanced-regime filter** - ADX(14) on the last completed 1h bar and 4h bar
  must both be below their thresholds (no strong trend).
* **Timing** - signals only on bars starting between 10:30 ET (IB complete)
  and the entry cut-off (15:00 ET by default), Monday-Friday.  Positions are
  flattened at the 16:00 ET session close.  Timestamps are treated as UTC.
* **Entry confirmation** - the bar tests a key level (bar low/high within
  ``touch_atr`` x ATR(14) of the level and closes back on the right side) and
  prints absorption or exhaustion: ``abs_bottom`` / ``climax_bottom`` for
  longs, ``abs_top`` / ``climax_top`` for shorts (from ``indicators.py``).
* **Risk** - stop just beyond the confirmation bar / level (buffer in ATR);
  target at the **next IVB ladder level** in the trade direction; trades with
  reward:risk below ``min_rr`` are skipped.  Signals fill on the next bar
  open in the engine; per-bar ``entry_stop``, ``entry_target`` and
  ``entry_deadline`` columns carry these levels into ``engine.py``.

Everything is computed causally: higher-timeframe pivots only become available
once confirmed, prior-day levels use completed sessions, and indicators are
computed on the full series before signals are read on closed bars only.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from .config import BacktestConfig, IndicatorParams
from .engine import BacktestResult, run_backtest
from .indicators import add_absorption_exhaustion, add_delta_features
from .metrics import compute_metrics

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

BALANCE_CONFIRMATIONS = ("abs", "climax")


@dataclass
class BalanceParams:
    """Parameters of the balanced key-level fade strategy."""

    # Session clock (minutes from midnight, exchange timezone)
    tz: str = "America/New_York"
    open_minutes: int = 570          # 09:30 ET NYSE open
    ib_minutes: int = 60             # initial balance = first hour
    close_minutes: int = 960         # 16:00 ET session close
    entry_end_minutes: int = 900     # no new entries from 15:00 ET
    weekdays_only: bool = True

    # Higher-timeframe key levels (fractal pivots)
    h4_pivot_k: int = 2
    h4_levels: int = 2
    h1_pivot_k: int = 3
    h1_levels: int = 2

    # Balanced-regime filter
    adx_period: int = 14
    adx_max_1h: float = 25.0
    adx_max_4h: float = 25.0

    # Entry zone / risk
    atr_period: int = 14
    touch_atr: float = 0.25
    stop_buf_atr: float = 0.25
    min_rr: float = 1.0
    confirmations: tuple[str, ...] = ("abs", "climax")
    include_ib_levels: bool = True
    allow_long: bool = True
    allow_short: bool = True

    def describe(self) -> str:
        confs = " + ".join(
            "absorption" if c == "abs" else "exhaustion"
            for c in self.confirmations
        ) or "none"
        return (
            f"NY 09:30-10:30 ET IB; entries 10:30-{self.entry_end_minutes // 60:02d}:"
            f"{self.entry_end_minutes % 60:02d} ET, flat at 16:00 ET; "
            f"4h/1h pivots + PDH/PDL + ONH/ONL"
            + (" + IBH/IBL" if self.include_ib_levels else "")
            + f"; ADX(1h)<{self.adx_max_1h:g} & ADX(4h)<{self.adx_max_4h:g}; "
            f"touch {self.touch_atr:g}xATR, stop buffer {self.stop_buf_atr:g}xATR, "
            f"target next IVB level, min R:R {self.min_rr:g}; {confs}."
        )


def validate_balance_params(p: BalanceParams) -> None:
    if p.ib_minutes <= 0:
        raise ValueError("IB length must be positive.")
    if not 0 <= p.entry_end_minutes <= p.close_minutes:
        raise ValueError("Entry cut-off must fall inside the session.")
    if p.open_minutes + p.ib_minutes >= p.close_minutes:
        raise ValueError("IB must finish before the session close.")
    if p.touch_atr < 0 or p.stop_buf_atr < 0:
        raise ValueError("ATR tolerances cannot be negative.")
    if p.min_rr < 0:
        raise ValueError("Minimum reward:risk cannot be negative.")
    if p.adx_period < 2 or p.atr_period < 1:
        raise ValueError("Indicator periods are too small.")
    bad = [c for c in p.confirmations if c not in BALANCE_CONFIRMATIONS]
    if bad:
        raise ValueError(f"Unknown confirmation type(s): {bad}")
    if not p.confirmations:
        raise ValueError("Select at least one confirmation type.")
    for name in ("h4_pivot_k", "h1_pivot_k"):
        if int(getattr(p, name)) < 1:
            raise ValueError("Pivot width must be at least 1.")
    for name in ("h4_levels", "h1_levels"):
        if not 1 <= int(getattr(p, name)) <= 4:
            raise ValueError("Levels per timeframe must be between 1 and 4.")


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------

def wilder_atr(high, low, close, period: int = 14) -> np.ndarray:
    """Wilder's Average True Range as a numpy array (NaN during warm-up)."""
    high = pd.Series(np.asarray(high, dtype=float))
    low = pd.Series(np.asarray(low, dtype=float))
    close = pd.Series(np.asarray(close, dtype=float))
    if len(close) == 0:
        return np.array([], dtype=float)
    prev = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev).abs(), (low - prev).abs()], axis=1
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    return atr.to_numpy(dtype=float)


def wilder_adx(high, low, close, period: int = 14) -> np.ndarray:
    """Wilder's ADX as a numpy array (NaN during warm-up)."""
    high = pd.Series(np.asarray(high, dtype=float))
    low = pd.Series(np.asarray(low, dtype=float))
    close = pd.Series(np.asarray(close, dtype=float))
    if len(close) == 0:
        return np.array([], dtype=float)
    prev = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev).abs(), (low - prev).abs()], axis=1
    ).max(axis=1)
    up = high.diff()
    down = -low.diff()
    plus_dm = pd.Series(
        np.where((up > down) & (up > 0), up, 0.0), index=high.index, dtype=float
    )
    minus_dm = pd.Series(
        np.where((down > up) & (down > 0), down, 0.0), index=high.index, dtype=float
    )
    alpha = 1.0 / period
    atr = tr.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    plus = plus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    minus = minus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        pdi = 100.0 * plus / atr
        mdi = 100.0 * minus / atr
        denom = (pdi + mdi).replace(0, np.nan)
        dx = 100.0 * (pdi - mdi).abs() / denom
    adx = dx.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    return adx.to_numpy(dtype=float)


def next_ivb_above(price, ibh, ibl, ibr):
    """Next IVB ladder level strictly above ``price``.

    Ladder: ..., IBL-IBR, IBL, IBH, IBH+IBR, IBH+2*IBR, ...
    """
    price = np.asarray(price, dtype=float)
    ibh = np.asarray(ibh, dtype=float)
    ibl = np.asarray(ibl, dtype=float)
    ibr = np.asarray(ibr, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        ext = ibh + (np.floor((price - ibh) / ibr) + 1.0) * ibr
        out = np.where(price < ibl, ibl, np.where(price < ibh, ibh, ext))
    return out


def next_ivb_below(price, ibh, ibl, ibr):
    """Next IVB ladder level strictly below ``price``."""
    price = np.asarray(price, dtype=float)
    ibh = np.asarray(ibh, dtype=float)
    ibl = np.asarray(ibl, dtype=float)
    ibr = np.asarray(ibr, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        ext = ibl - (np.floor((ibl - price) / ibr) + 1.0) * ibr
        out = np.where(price > ibh, ibh, np.where(price > ibl, ibl, ext))
    return out


# ---------------------------------------------------------------------------
# Higher-timeframe levels
# ---------------------------------------------------------------------------

def _resample_htf(times, o, h, l, c, rule: str) -> pd.DataFrame:
    df = pd.DataFrame(
        {"open": o, "high": h, "low": l, "close": c},
        index=pd.DatetimeIndex(pd.to_datetime(times)),
    )
    out = df.resample(rule, label="left", closed="left").agg({
        "open": "first", "high": "max", "low": "min", "close": "last",
    })
    return out.dropna(subset=["high"])


def _pivot_events(htf: pd.DataFrame, k: int, stride: pd.Timedelta) -> dict:
    """Confirmed fractal pivots with their confirmation timestamps."""
    res = {}
    n = len(htf)
    if n < 2 * k + 1:
        empty = pd.DataFrame({"avail": pd.Series(dtype="datetime64[ns]"),
                              "price": pd.Series(dtype=float)})
        return {"hi": empty, "lo": empty.copy()}
    for side, col in (("hi", "high"), ("lo", "low")):
        s = pd.Series(htf[col].to_numpy(dtype=float))
        win = s.rolling(2 * k + 1, center=True, min_periods=2 * k + 1)
        if side == "hi":
            flag = (s == win.max()) & (s > s.shift(1)) & (s > s.shift(-1))
        else:
            flag = (s == win.min()) & (s < s.shift(1)) & (s < s.shift(-1))
        idx = np.flatnonzero(flag.fillna(False).to_numpy())
        avail = htf.index.to_numpy()[idx] + (k + 1) * stride.to_timedelta64()
        events = pd.DataFrame({"avail": avail, "price": s.to_numpy()[idx]})
        events = events.sort_values("avail", kind="mergesort").reset_index(drop=True)
        res[side] = events
    return res


def _asof_level_columns(
    events: pd.DataFrame, bar_close: pd.Series, n_levels: int
) -> dict[str, np.ndarray]:
    """Last N confirmed pivot prices as of every bar close."""
    n = len(bar_close)
    prefix_cols = [f"lvl{j + 1}" for j in range(n_levels)]
    if events is None or events.empty:
        return {c: np.full(n, np.nan) for c in prefix_cols}
    ev = events.copy()
    for j, col in enumerate(prefix_cols):
        ev[col] = ev["price"].shift(j)
    ev = ev[["avail"] + prefix_cols]
    left = pd.DataFrame({"t": bar_close.to_numpy()})
    merged = pd.merge_asof(
        left, ev.sort_values("avail"), left_on="t", right_on="avail",
        direction="backward", allow_exact_matches=True,
    )
    return {c: merged[c].to_numpy(dtype=float) for c in prefix_cols}


# ---------------------------------------------------------------------------
# Main strategy computation
# ---------------------------------------------------------------------------

@dataclass
class BalanceResult:
    """Enriched bars + entry signals for the balanced key-level fade."""

    bars: pd.DataFrame
    long_signal: np.ndarray
    short_signal: np.ndarray
    params: BalanceParams
    stats: dict = field(default_factory=dict)
    bar_minutes: float = 5.0

    def summary(self) -> dict:
        return dict(self.stats)


def _ensure_confirmations(bars: pd.DataFrame, ip: IndicatorParams) -> pd.DataFrame:
    needed = ("abs_bottom", "abs_top", "climax_bottom", "climax_top")
    if all(c in bars.columns for c in needed):
        return bars
    work = bars.copy()
    if "delta" not in work.columns:
        raise ValueError("Balance strategy needs a 'delta' column or OHLCV ticks.")
    if "delta_z" not in work.columns or "cvd" not in work.columns:
        work = add_delta_features(work, ip)
    work = add_absorption_exhaustion(work, ip)
    return work


def _normalise_times(series: pd.Series) -> pd.Series:
    t = pd.to_datetime(series)
    if t.dt.tz is not None:
        t = t.dt.tz_convert("UTC").dt.tz_localize(None)
    return t


def apply_balance(
    bars: pd.DataFrame,
    params: BalanceParams | None = None,
    indicator_params: IndicatorParams | None = None,
    attach_levels: bool = True,
) -> BalanceResult:
    """Compute key levels, balance filter, signals and exit levels.

    Returns a :class:`BalanceResult` whose ``bars`` copy contains:

    ``bal_long`` / ``bal_short`` signals, per-bar ``entry_stop``,
    ``entry_target`` and ``entry_deadline`` columns consumed by the engine,
    plus (when ``attach_levels``) session levels and ADX columns for charts.
    """
    p = params or BalanceParams()
    validate_balance_params(p)
    ip = indicator_params or IndicatorParams()

    if bars is None or len(bars) == 0:
        empty = bars.copy() if bars is not None else pd.DataFrame()
        for col in ("entry_stop", "entry_target", "entry_deadline"):
            empty[col] = np.nan
        empty["bal_long"] = False
        empty["bal_short"] = False
        return BalanceResult(empty, np.zeros(len(empty), bool),
                             np.zeros(len(empty), bool), p, {"n_bars": 0})

    work = _ensure_confirmations(bars, ip).copy().reset_index(drop=True)
    times = _normalise_times(work["start_time"])
    if not times.is_monotonic_increasing:
        order = np.argsort(times.to_numpy(), kind="mergesort")
        work = work.iloc[order].reset_index(drop=True)
        times = times.iloc[order].reset_index(drop=True)
    work["start_time"] = times

    n = len(work)
    o = work["open"].to_numpy(dtype=float)
    h = work["high"].to_numpy(dtype=float)
    l = work["low"].to_numpy(dtype=float)
    c = work["close"].to_numpy(dtype=float)

    if n >= 2:
        diffs = times.diff().dropna()
        bar_minutes = (
            float(diffs.median().total_seconds() / 60.0) if len(diffs) else 5.0
        )
    else:
        bar_minutes = 5.0
    if not np.isfinite(bar_minutes) or bar_minutes <= 0:
        bar_minutes = 5.0
    times_np = times.to_numpy()
    bar_close = pd.Series(times_np + np.timedelta64(int(round(bar_minutes * 60)), "s"))

    # --- Exchange-time session clock --------------------------------------
    et = times.dt.tz_localize("UTC").dt.tz_convert(p.tz)
    et_naive = et.dt.tz_localize(None)
    et_date = et_naive.dt.normalize()
    et_min = ((et_naive - et_date).dt.total_seconds() / 60.0).to_numpy()
    weekday = et.dt.day_of_week.to_numpy()
    valid_day = (weekday < 5) if p.weekdays_only else np.ones(n, dtype=bool)
    day_open = int(p.open_minutes)
    ib_end = day_open + int(p.ib_minutes)
    day_close = int(p.close_minutes)
    sess_mask = (et_min >= day_open) & (et_min < day_close) & valid_day
    ib_mask = sess_mask & (et_min < ib_end)
    after_ib = (et_min >= ib_end) & (et_min < day_close) & valid_day
    in_window = (et_min >= ib_end) & (et_min < int(p.entry_end_minutes)) & valid_day
    date_np = et_date.to_numpy()

    def by_date(series_by_date: pd.Series) -> np.ndarray:
        if len(series_by_date) == 0:
            return np.full(n, np.nan)
        return pd.Series(date_np).map(series_by_date).to_numpy(dtype=float)

    # --- Initial Balance (IVB) levels -------------------------------------
    ib = pd.DataFrame({
        "date": date_np[ib_mask], "high": h[ib_mask], "low": l[ib_mask],
    })
    ib = ib.groupby("date").agg(ih=("high", "max"), il=("low", "min"))
    ibh = by_date(ib["ih"]) if len(ib) else np.full(n, np.nan)
    ibl = by_date(ib["il"]) if len(ib) else np.full(n, np.nan)
    ibh = np.where(after_ib, ibh, np.nan)
    ibl = np.where(after_ib, ibl, np.nan)
    ibr = ibh - ibl

    # --- Prior-day and overnight levels -----------------------------------
    sess_df = pd.DataFrame({
        "date": date_np[sess_mask], "high": h[sess_mask], "low": l[sess_mask],
    })
    sess = (
        sess_df.groupby("date").agg(sh=("high", "max"), sl=("low", "min"))
        .sort_index()
    )
    session_dates = pd.DatetimeIndex(sess.index)
    dates = pd.DatetimeIndex(np.unique(date_np))
    if len(session_dates):
        pos = np.searchsorted(session_dates.values, dates.values, side="left") - 1
    else:
        pos = np.full(len(dates), -1, dtype=int)
    prev_ok = pos >= 0
    clip_pos = np.clip(pos, 0, None)
    pdh_date = pd.Series(
        np.where(prev_ok, sess["sh"].to_numpy()[clip_pos] if len(sess) else np.nan,
                 np.nan),
        index=dates,
    )
    pdl_date = pd.Series(
        np.where(prev_ok, sess["sl"].to_numpy()[clip_pos] if len(sess) else np.nan,
                 np.nan),
        index=dates,
    )
    pdh = by_date(pdh_date)
    pdl = by_date(pdl_date)

    onh_date = pd.Series(np.full(len(dates), np.nan), index=dates)
    onl_date = pd.Series(np.full(len(dates), np.nan), index=dates)
    if len(session_dates):
        for k_i, d in enumerate(dates):
            if not prev_ok[k_i]:
                continue
            prev_d = session_dates[pos[k_i]]
            start_et = prev_d + pd.Timedelta(minutes=day_close)
            end_et = d + pd.Timedelta(minutes=day_open)
            s_utc = np.datetime64(
                start_et.tz_localize(p.tz).tz_convert("UTC").tz_localize(None)
            )
            e_utc = np.datetime64(
                end_et.tz_localize(p.tz).tz_convert("UTC").tz_localize(None)
            )
            lo_i = int(np.searchsorted(times_np, s_utc, side="left"))
            hi_i = int(np.searchsorted(times_np, e_utc, side="left"))
            if hi_i > lo_i:
                onh_date.iloc[k_i] = float(np.nanmax(h[lo_i:hi_i]))
                onl_date.iloc[k_i] = float(np.nanmin(l[lo_i:hi_i]))
    onh = np.where(valid_day & (et_min >= day_open), by_date(onh_date), np.nan)
    onl = np.where(valid_day & (et_min >= day_open), by_date(onl_date), np.nan)

    # Session-close timestamp (deadline for flattening at the bell).  Stored
    # as a timestamp rather than a bar index so the engine still flattens at
    # the right moment when the bar table is sliced for IS/OOS/WF runs.
    close_et = (et_date + pd.to_timedelta(day_close, unit="m")).dt.tz_localize(p.tz)
    close_utc = close_et.dt.tz_convert("UTC").dt.tz_localize(None)
    deadline = np.where(valid_day, close_utc.to_numpy(), np.datetime64("NaT"))

    # --- ATR on the trading bars ------------------------------------------
    atr = wilder_atr(h, l, c, p.atr_period) if n > p.atr_period else np.full(n, np.nan)

    # --- Higher-timeframe pivots and ADX ----------------------------------
    h4 = _resample_htf(times_np, o, h, l, c, "4h")
    h1 = _resample_htf(times_np, o, h, l, c, "1h")
    h4_stride = pd.Timedelta(hours=4)
    h1_stride = pd.Timedelta(hours=1)

    level_cols: dict[str, np.ndarray] = {}
    if len(h4) >= 2 * p.h4_pivot_k + 1:
        ev4 = _pivot_events(h4, p.h4_pivot_k, h4_stride)
        for side in ("hi", "lo"):
            cols = _asof_level_columns(ev4[side], bar_close, p.h4_levels)
            for j, arr in enumerate(cols.values()):
                level_cols[f"h4_{side}_{j + 1}"] = arr
    if len(h1) >= 2 * p.h1_pivot_k + 1:
        ev1 = _pivot_events(h1, p.h1_pivot_k, h1_stride)
        for side in ("hi", "lo"):
            cols = _asof_level_columns(ev1[side], bar_close, p.h1_levels)
            for j, arr in enumerate(cols.values()):
                level_cols[f"h1_{side}_{j + 1}"] = arr

    def _htf_adx(htf: pd.DataFrame, stride: pd.Timedelta) -> np.ndarray:
        if len(htf) < p.adx_period + 2:
            return np.full(n, np.nan)
        adx_vals = wilder_adx(htf["high"], htf["low"], htf["close"], p.adx_period)
        ev = pd.DataFrame({
            "avail": htf.index.to_numpy() + stride.to_timedelta64(),
            "adx": adx_vals,
        }).dropna(subset=["adx"]).sort_values("avail")
        if ev.empty:
            return np.full(n, np.nan)
        merged = pd.merge_asof(
            pd.DataFrame({"t": bar_close.to_numpy()}), ev,
            left_on="t", right_on="avail", direction="backward",
            allow_exact_matches=True,
        )
        return merged["adx"].to_numpy(dtype=float)

    adx_1h = _htf_adx(h1, h1_stride)
    adx_4h = _htf_adx(h4, h4_stride)
    with np.errstate(invalid="ignore"):
        balanced = (adx_1h < p.adx_max_1h) & (adx_4h < p.adx_max_4h)

    # --- Touch detection at active key levels -----------------------------
    level_cols["pdh"] = pdh
    level_cols["pdl"] = pdl
    level_cols["onh"] = onh
    level_cols["onl"] = onl
    if p.include_ib_levels:
        level_cols["ibh"] = ibh
        level_cols["ibl"] = ibl
    levels_iter = list(level_cols.values())

    tol = p.touch_atr * atr
    support_lvl = np.full(n, np.nan)
    resist_lvl = np.full(n, np.nan)
    if levels_iter:
        with np.errstate(invalid="ignore"):
            best_d = np.full(n, np.inf)
            for lv in levels_iter:
                diff = np.abs(lv - l)
                valid = np.isfinite(lv) & np.isfinite(tol) & (diff <= tol) & (c >= lv) & (diff < best_d)
                best_d[valid] = diff[valid]
                support_lvl[valid] = lv[valid]
            best_d = np.full(n, np.inf)
            for lv in levels_iter:
                diff = np.abs(lv - h)
                valid = np.isfinite(lv) & np.isfinite(tol) & (diff <= tol) & (c <= lv) & (diff < best_d)
                best_d[valid] = diff[valid]
                resist_lvl[valid] = lv[valid]

    # --- Confirmations -----------------------------------------------------
    confs = set(p.confirmations)
    conf_long = np.zeros(n, dtype=bool)
    conf_short = np.zeros(n, dtype=bool)
    if "abs" in confs:
        conf_long |= work["abs_bottom"].fillna(False).astype(bool).to_numpy()
        conf_short |= work["abs_top"].fillna(False).astype(bool).to_numpy()
    if "climax" in confs:
        conf_long |= work["climax_bottom"].fillna(False).astype(bool).to_numpy()
        conf_short |= work["climax_top"].fillna(False).astype(bool).to_numpy()

    # --- Stops, targets and final signals ---------------------------------
    with np.errstate(invalid="ignore", divide="ignore"):
        valid_ib = np.isfinite(ibh) & np.isfinite(ibl) & (ibr > 0)
        base_long = in_window & balanced & valid_ib & np.isfinite(support_lvl) & conf_long
        base_short = in_window & balanced & valid_ib & np.isfinite(resist_lvl) & conf_short

        stop_long = np.minimum(l, support_lvl) - p.stop_buf_atr * atr
        risk_long = c - stop_long
        target_long = next_ivb_above(c, ibh, ibl, ibr)
        reward_long = target_long - c
        ok_long = (
            base_long & np.isfinite(stop_long) & np.isfinite(target_long)
            & (risk_long > 0) & (reward_long >= p.min_rr * risk_long)
        )

        stop_short = np.maximum(h, resist_lvl) + p.stop_buf_atr * atr
        risk_short = stop_short - c
        target_short = next_ivb_below(c, ibh, ibl, ibr)
        reward_short = c - target_short
        ok_short = (
            base_short & np.isfinite(stop_short) & np.isfinite(target_short)
            & (risk_short > 0) & (reward_short >= p.min_rr * risk_short)
        )

    setup_long = base_long.copy()
    setup_short = base_short.copy()
    ok_long = ok_long & bool(p.allow_long)
    ok_short = ok_short & bool(p.allow_short)
    conflict = ok_long & ok_short
    ok_long &= ~conflict
    ok_short &= ~conflict

    entry_stop = np.where(ok_long, stop_long, np.where(ok_short, stop_short, np.nan))
    entry_target = np.where(ok_long, target_long, np.where(ok_short, target_short, np.nan))

    out = work
    out["entry_stop"] = entry_stop.astype(float)
    out["entry_target"] = entry_target.astype(float)
    out["entry_deadline"] = deadline.astype("datetime64[ns]")
    out["bal_long"] = ok_long
    out["bal_short"] = ok_short

    if attach_levels:
        out["bal_balanced"] = balanced
        out["bal_adx_1h"] = adx_1h
        out["bal_adx_4h"] = adx_4h
        out["bal_atr"] = atr
        out["bal_ibh"] = ibh
        out["bal_ibl"] = ibl
        out["bal_pdh"] = pdh
        out["bal_pdl"] = pdl
        out["bal_onh"] = onh
        out["bal_onl"] = onl
        out["bal_support"] = np.where(ok_long, support_lvl, np.nan)
        out["bal_resistance"] = np.where(ok_short, resist_lvl, np.nan)

    win = in_window
    stats = {
        "n_bars": int(n),
        "n_sessions": int(len(dates)),
        "bar_minutes": float(bar_minutes),
        "window_bars": int(win.sum()),
        "balanced_share_pct": float(balanced[win].mean() * 100.0) if win.any() else 0.0,
        "confirm_long_bars": int((win & balanced & conf_long).sum()),
        "confirm_short_bars": int((win & balanced & conf_short).sum()),
        "touch_long_bars": int((win & balanced & np.isfinite(support_lvl)).sum()),
        "touch_short_bars": int((win & balanced & np.isfinite(resist_lvl)).sum()),
        "setup_long_bars": int(setup_long.sum()),
        "setup_short_bars": int(setup_short.sum()),
        "signals_long": int(ok_long.sum()),
        "signals_short": int(ok_short.sum()),
        "levels_active": int(len(levels_iter)),
    }
    return BalanceResult(
        bars=out,
        long_signal=ok_long,
        short_signal=ok_short,
        params=p,
        stats=stats,
        bar_minutes=float(bar_minutes),
    )




# ---------------------------------------------------------------------------
# Walk-forward analysis for the balance strategy
# ---------------------------------------------------------------------------

BALANCE_WF_PARAMS = {
    "stop_buf_atr": "Stop buffer (x ATR)",
    "touch_atr": "Touch tolerance (x ATR)",
    "adx_max_1h": "Balanced ADX cap (1h)",
    "min_rr": "Minimum reward:risk",
}

BALANCE_WF_GRIDS = {
    "stop_buf_atr": (0.15, 0.30, 0.50, 0.80),
    "touch_atr": (0.15, 0.25, 0.40),
    "adx_max_1h": (20.0, 25.0, 30.0, 35.0),
    "min_rr": (0.5, 1.0, 1.5, 2.0),
}


@dataclass
class BalanceWalkForwardResult:
    """Result container mirroring ``robustness.WalkForwardResult``."""

    windows: pd.DataFrame
    trades: pd.DataFrame
    equity: pd.DataFrame
    metrics: dict
    param: str
    grid: tuple
    objective: str
    anchored: bool
    n_windows: int
    test_pct: float
    train_bars: int
    test_bars: int
    wfe_pct: float
    profitable_windows_pct: float
    param_stability_pct: float
    warnings: list[str] = field(default_factory=list)

    @property
    def has_trades(self) -> bool:
        return self.trades is not None and not self.trades.empty


def balance_walk_forward(
    bars: pd.DataFrame,
    config: BacktestConfig,
    *,
    base_params: BalanceParams | None = None,
    indicator_params: IndicatorParams | None = None,
    param: str = "stop_buf_atr",
    grid: tuple | list | None = None,
    n_windows: int = 8,
    test_pct: float = 1.0 / 3.0,
    anchored: bool = False,
    objective: str = "net_profit",
    progress=None,
) -> BalanceWalkForwardResult:
    """Walk-forward where each training window re-selects one strategy param.

    The balance strategy's exits are price levels, so this variant regenerates
    the signals causally for every candidate value, scores each candidate on
    the training segment and trades the next untouched test segment with the
    winner.  Test segments are contiguous and compound capital.

    Candidate signals are always generated once on the full history (causal)
    and then sliced, so a test window starts with warmed-up levels and no
    look-ahead.  Test runs are simulated with constant starting capital and
    rescaled to the compounded capital of the chain; risk-based sizing is
    linear in equity, so the stitched curve is equivalent to rerunning each
    window with the prior window's ending equity.
    """
    from .robustness import (  # local import keeps the import graph simple
        _objective_score, _wfe_pct, walk_forward_windows,
    )

    base = base_params or BalanceParams()
    validate_balance_params(base)
    if param not in BALANCE_WF_PARAMS:
        raise ValueError(f"Unknown balance walk-forward parameter: {param}")
    if objective not in ("net_profit", "profit_factor", "sharpe",
                         "expectancy", "return_dd"):
        raise ValueError(f"Unknown walk-forward objective: {objective}")
    raw_grid = grid if grid is not None else BALANCE_WF_GRIDS[param]
    vals = []
    for raw in raw_grid:
        try:
            v = float(raw)
        except (TypeError, ValueError):
            continue
        if np.isfinite(v) and v >= 0 and not (param in ("adx_max_1h",) and v <= 0):
            vals.append(round(v, 6))
    grid = tuple(sorted(set(vals)))
    if not grid:
        raise ValueError("Walk-forward grid needs at least one valid value.")

    n = len(bars)
    windows = walk_forward_windows(
        n, n_windows=n_windows, test_pct=test_pct, anchored=anchored
    )
    n_grid, n_win = len(grid), len(windows)
    train_scores = np.full((n_grid, n_win), -np.inf)
    train_metrics: dict[tuple[int, int], dict] = {}
    warnings: list[str] = []

    # Phase 1: score every candidate on each training segment.
    for gi, g in enumerate(grid):
        params_g = replace(base, **{param: float(g)})
        setup = apply_balance(bars, params_g, indicator_params, attach_levels=False)
        for wi, spec in enumerate(windows):
            tr_s, tr_e = spec["train_start"], spec["train_end"]
            tr_res = run_backtest(
                setup.bars.iloc[tr_s:tr_e].reset_index(drop=True),
                setup.long_signal[tr_s:tr_e], setup.short_signal[tr_s:tr_e],
                config,
            )
            tm = compute_metrics(tr_res.trades, tr_res.equity, config)
            train_metrics[(gi, wi)] = tm
            train_scores[gi, wi] = _objective_score(tm, tr_res.trades, objective)
        if progress is not None:
            progress(gi + 1, 2 * n_grid)
        del setup

    chosen: list[int] = []
    for wi, spec in enumerate(windows):
        col = train_scores[:, wi]
        if not np.isfinite(col).any():
            chosen.append(0)
            warnings.append(
                f"Window {spec['window']}: no candidate produced training "
                f"trades; kept {param}={grid[0]:g}."
            )
        else:
            # argmax keeps the first maximum -> smaller grid value on ties.
            chosen.append(int(np.argmax(np.where(np.isfinite(col), col, -np.inf))))

    # Phase 2: simulate the selected candidates on their test segments.
    c0 = float(config.initial_capital)
    tests: dict[int, BacktestResult] = {}
    for step, gi in enumerate(sorted(set(chosen))):
        g = grid[gi]
        setup = apply_balance(
            bars, replace(base, **{param: float(g)}), indicator_params,
            attach_levels=False,
        )
        for wi, spec in enumerate(windows):
            if chosen[wi] != gi:
                continue
            te_s, te_e = spec["test_start"], spec["test_end"]
            tests[wi] = run_backtest(
                setup.bars.iloc[te_s:te_e].reset_index(drop=True),
                setup.long_signal[te_s:te_e], setup.short_signal[te_s:te_e],
                config,
            )
        if progress is not None:
            progress(n_grid + step + 1, 2 * n_grid)
        del setup

    # Phase 3: compound capital across contiguous test windows.
    times = bars["start_time"] if "start_time" in bars.columns else None
    capital = c0
    rows: list[dict] = []
    trade_frames: list[pd.DataFrame] = []
    equity_frames: list[pd.DataFrame] = []
    for wi, spec in enumerate(windows):
        gi = chosen[wi]
        g = grid[gi]
        te_s, te_e = spec["test_start"], spec["test_end"]
        res0 = tests[wi]
        factor = capital / c0 if c0 > 0 else 1.0
        cfg_w = replace(config, initial_capital=capital)

        trades = res0.trades.copy()
        equity = res0.equity.copy()
        if not trades.empty:
            for col in ("qty", "gross_pnl", "fees", "net_pnl"):
                if col in trades.columns:
                    trades[col] = trades[col].astype(float) * factor
            trades["entry_bar"] = trades["entry_bar"].astype(int) + te_s
            trades["exit_bar"] = trades["exit_bar"].astype(int) + te_s
            trades["window"] = int(spec["window"])
            trades["param_value"] = float(g)
            trade_frames.append(trades)
        if not equity.empty:
            for col in ("equity", "cash", "benchmark"):
                if col in equity.columns:
                    equity[col] = equity[col].astype(float) * factor
            equity["window"] = int(spec["window"])
            equity_frames.append(equity)
            capital = float(equity["equity"].iloc[-1])

        tm = compute_metrics(trades, equity, cfg_w)
        tm_win = train_metrics[(gi, wi)]
        is_ret = float(tm_win["total_return_pct"])
        oos_ret = float(tm["total_return_pct"])
        rows.append({
            "window": int(spec["window"]),
            "train_start": times.iloc[spec["train_start"]] if times is not None else spec["train_start"],
            "train_end": times.iloc[spec["train_end"] - 1] if times is not None else spec["train_end"] - 1,
            "test_start": times.iloc[te_s] if times is not None else te_s,
            "test_end": times.iloc[te_e - 1] if times is not None else te_e - 1,
            "train_bars": int(spec["train_end"] - spec["train_start"]),
            "test_bars": int(te_e - te_s),
            "param_value": float(g),
            "train_score": float(train_scores[gi, wi]),
            "is_return_pct": is_ret,
            "is_net_profit": float(tm_win["net_profit"]),
            "is_trades": int(tm_win["n_trades"]),
            "is_profit_factor": float(tm_win["profit_factor"]),
            "is_max_dd_pct": float(tm_win["max_drawdown_pct"]),
            "oos_return_pct": oos_ret,
            "oos_net_profit": float(tm["net_profit"]),
            "oos_trades": int(tm["n_trades"]),
            "oos_profit_factor": float(tm["profit_factor"]),
            "oos_max_dd_pct": float(tm["max_drawdown_pct"]),
            "wfe_pct": _wfe_pct(is_ret, oos_ret),
        })

    windows_df = pd.DataFrame(rows)
    if equity_frames:
        stitched = pd.concat(equity_frames, ignore_index=True)
        stitched["drawdown"] = stitched["equity"] / stitched["equity"].cummax() - 1.0
        first_close = float(stitched["close"].iloc[0])
        stitched["benchmark"] = (
            c0 * stitched["close"] / first_close if first_close else c0
        )
    else:
        stitched = pd.DataFrame(columns=[
            "bar_id", "time", "equity", "cash", "position", "close", "window",
            "drawdown", "benchmark",
        ])
    if trade_frames:
        stitched_trades = pd.concat(trade_frames, ignore_index=True)
        stitched_trades["trade_id"] = np.arange(1, len(stitched_trades) + 1)
    else:
        stitched_trades = pd.DataFrame(columns=["trade_id", "window", "param_value"])

    wf_metrics = compute_metrics(
        stitched_trades, stitched, replace(config, initial_capital=c0)
    )
    is_returns = windows_df["is_return_pct"].astype(float)
    oos_returns = windows_df["oos_return_pct"].astype(float)
    overall_wfe = (
        float(oos_returns.mean() / is_returns.mean() * 100.0)
        if float(is_returns.mean()) > 0 else float("nan")
    )
    profitable_pct = float((windows_df["oos_net_profit"] > 0).mean() * 100.0)
    counts = windows_df["param_value"].map(lambda v: round(float(v), 6)).value_counts()
    stability = float(counts.iloc[0] / len(windows_df) * 100.0) if len(counts) else 0.0
    if stitched_trades.empty:
        warnings.append("Walk-forward test windows produced no trades.")

    return BalanceWalkForwardResult(
        windows=windows_df,
        trades=stitched_trades,
        equity=stitched,
        metrics=wf_metrics,
        param=param,
        grid=grid,
        objective=objective,
        anchored=bool(anchored),
        n_windows=int(n_windows),
        test_pct=float(test_pct) if float(test_pct) <= 1 else float(test_pct) / 100.0,
        train_bars=int(windows[0]["train_end"] - windows[0]["train_start"]),
        test_bars=int(windows[0]["test_end"] - windows[0]["test_start"]),
        wfe_pct=overall_wfe,
        profitable_windows_pct=profitable_pct,
        param_stability_pct=stability,
        warnings=warnings,
    )
