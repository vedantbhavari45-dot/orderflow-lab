"""Binance historical klines (candles) for multi-year backtests.

The app's tick pipeline (aggTrades) is ideal for footprint analysis but only
practical for a few days at a time.  For multi-year studies this module pulls
Binance's public **kline** archives from data.binance.vision and returns a
bar table that the backtesting engine can consume directly.

Kline files include taker-buy volume, so every bar carries an exact aggressor
split (``delta = 2 * taker_buy - volume``) even though there is no per-price
footprint.  That is enough for delta, absorption / exhaustion, ADX, session and
key-level logic, but not for footprint-imbalance rules.

Archives are published as monthly zips with daily zips for the current,
incomplete month.  Files are cached on disk so repeated studies only download
what is missing.
"""

from __future__ import annotations

import calendar
import io
import pathlib
import time
import urllib.error
import urllib.request
import zipfile
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume",
    "ignore",
]

KLINE_MARKETS = {
    "futures": "https://data.binance.vision/data/futures/um/{freq}/klines/"
               "{symbol}/{interval}/{symbol}-{interval}-{period}.zip",
    "spot": "https://data.binance.vision/data/spot/{freq}/klines/"
            "{symbol}/{interval}/{symbol}-{interval}-{period}.zip",
}

_INTERVAL_MINUTES = {
    "1m": 1, "3m": 3, "5m": 5, "15m": 15, "30m": 30,
    "1h": 60, "2h": 120, "4h": 240, "6h": 360, "8h": 480, "12h": 720,
    "1d": 1440,
}

_ARCHIVE_TIMEOUT = 90.0
_ARCHIVE_RETRIES = 3


# ---------------------------------------------------------------------------
# URLs
# ---------------------------------------------------------------------------

def interval_minutes(interval: str) -> int:
    """Minutes per bar for a Binance interval such as ``5m`` or ``1h``."""
    key = str(interval).strip().lower()
    if key not in _INTERVAL_MINUTES:
        raise ValueError(
            f"Unsupported interval {interval!r}. Use one of "
            f"{', '.join(_INTERVAL_MINUTES)}."
        )
    return _INTERVAL_MINUTES[key]


def binance_klines_url(
    symbol: str, interval: str, period: str, market: str = "futures"
) -> str:
    """Build the data.binance.vision URL for one monthly or daily kline zip.

    ``period`` is ``YYYY-MM`` for a monthly archive or ``YYYY-MM-DD`` for a
    daily archive.  ``market`` is ``"futures"`` (USDT-M perpetuals) or
    ``"spot"``.
    """
    if market not in KLINE_MARKETS:
        raise ValueError("market must be 'futures' or 'spot'.")
    sym = str(symbol).strip().upper()
    if not sym.isalnum() or not 4 <= len(sym) <= 25:
        raise ValueError(
            f"Invalid Binance symbol {symbol!r} - use e.g. BTCUSDT."
        )
    interval_minutes(interval)
    per = str(period).strip()
    if len(per) == 7:  # YYYY-MM
        freq, period = "monthly", f"{per[:4]}-{per[5:7]}"
        _ = pd.Timestamp(int(per[:4]), int(per[5:7]), 1)
    elif len(per) == 10:  # YYYY-MM-DD
        freq = "daily"
        period = pd.Timestamp(per).strftime("%Y-%m-%d")
    else:
        raise ValueError(
            f"Invalid period {period!r} - expected YYYY-MM or YYYY-MM-DD."
        )
    return KLINE_MARKETS[market].format(
        freq=freq, symbol=sym, interval=str(interval).strip().lower(),
        period=period,
    )


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def _read_zip_csv(data: bytes) -> pd.DataFrame:
    if data[:2] != b"PK":
        return pd.read_csv(io.BytesIO(data), header=None)
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise ValueError("Downloaded kline file is not a valid zip archive.") from exc
    names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
    if not names:
        names = [n for n in zf.namelist() if not n.endswith("/")]
    if not names:
        raise ValueError("The kline zip archive contains no CSV file.")
    with zf.open(names[0]) as fh:
        return pd.read_csv(fh, header=None)


def parse_binance_klines(data: bytes) -> pd.DataFrame:
    """Parse one Binance kline zip (or raw CSV) into a bar table.

    Monthly and daily archives differ: some include a header row, some do not,
    and timestamps are milliseconds on older files and microseconds on newer
    ones.  All variants are handled.  Returned timestamps are naive UTC.
    """
    raw = _read_zip_csv(data)
    if raw.empty:
        raise ValueError("Binance kline file contains no rows.")

    # Headerless files start directly with a numeric open_time.
    first_cell = raw.iloc[0, 0]
    try:
        first_num = float(first_cell)
    except (TypeError, ValueError):
        first_num = float("nan")
    if not np.isfinite(first_num):
        header = [str(c).strip() for c in raw.iloc[0].tolist()]
        raw = raw.iloc[1:].reset_index(drop=True)
        if len(header) >= 12 and header[0] == "open_time":
            raw.columns = header[: raw.shape[1]]
    if raw.empty:
        raise ValueError("Binance kline file contains no data rows.")

    if "open_time" in raw.columns:
        for col in KLINE_COLUMNS[1:]:
            if col in raw.columns:
                raw[col] = pd.to_numeric(raw[col], errors="coerce")
        raw = raw[KLINE_COLUMNS].copy()
    else:
        if raw.shape[1] < 11:
            raise ValueError(
                "Unexpected Binance kline layout: expected 12 columns, "
                f"got {raw.shape[1]}."
            )
        raw = raw.iloc[:, : len(KLINE_COLUMNS)].copy()
        raw.columns = KLINE_COLUMNS
        raw = raw.apply(pd.to_numeric, errors="coerce")

    raw = raw.dropna(subset=["open_time", "open", "high", "low", "close", "volume"])
    if raw.empty:
        raise ValueError("No valid kline rows found.")
    stamp = raw["open_time"].astype("int64")
    unit = "us" if stamp.abs().median() > 1e14 else "ms"
    start = (
        pd.to_datetime(stamp, unit=unit, utc=True).dt.tz_localize(None)
    )
    unit_close = "us" if raw["close_time"].abs().median() > 1e14 else "ms"
    end = pd.to_datetime(
        pd.to_numeric(raw["close_time"], errors="coerce").fillna(0).astype("int64"),
        unit=unit_close, utc=True,
    ).dt.tz_localize(None)

    volume = raw["volume"].astype(float)
    taker_buy = raw["taker_buy_volume"].fillna(0.0).astype(float).clip(0.0, volume)
    sell = volume - taker_buy

    bars = pd.DataFrame({
        "start_time": start.to_numpy(),
        "end_time": end.to_numpy(),
        "open": raw["open"].astype(float).to_numpy(),
        "high": raw["high"].astype(float).to_numpy(),
        "low": raw["low"].astype(float).to_numpy(),
        "close": raw["close"].astype(float).to_numpy(),
        "volume": volume.to_numpy(),
        "buy_vol": taker_buy.to_numpy(),
        "sell_vol": sell.to_numpy(),
        "delta": (taker_buy - sell).to_numpy(),
        "tick_count": pd.to_numeric(raw["count"], errors="coerce")
        .fillna(0).astype("int64").to_numpy(),
    })
    bars["delta_pct"] = np.where(
        bars["volume"] > 0, bars["delta"] / bars["volume"], 0.0
    )
    bars = bars.sort_values("start_time", kind="mergesort")
    bars = bars.drop_duplicates("start_time", keep="last").reset_index(drop=True)
    return bars


# ---------------------------------------------------------------------------
# Download + cache
# ---------------------------------------------------------------------------

def _download(url: str, timeout: float = _ARCHIVE_TIMEOUT) -> bytes | None:
    """GET a URL; return None on 404.  Retries transient failures."""
    last_exc: Exception | None = None
    for attempt in range(_ARCHIVE_RETRIES):
        req = urllib.request.Request(url, headers={"User-Agent": "OrderFlowLab/1.1"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            last_exc = exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_exc = exc
        time.sleep(0.6 * (attempt + 1))
    raise ValueError(f"Could not download {url} ({last_exc}).")


def _month_periods(start: pd.Timestamp, end: pd.Timestamp) -> list[str]:
    periods = []
    cur = pd.Timestamp(start.year, start.month, 1)
    last = pd.Timestamp(end.year, end.month, 1)
    while cur <= last:
        periods.append(f"{cur.year:04d}-{cur.month:02d}")
        cur = cur + pd.offsets.MonthBegin(1)
    return periods


def fetch_binance_klines(
    symbol: str,
    interval: str = "5m",
    start: str | date | datetime = "2022-01-01",
    end: str | date | datetime = "2026-12-31",
    market: str = "futures",
    cache_dir: str | pathlib.Path | None = None,
    timeout: float = _ARCHIVE_TIMEOUT,
    progress=None,
) -> pd.DataFrame:
    """Download (with disk cache) Binance klines covering ``start``..``end``.

    Monthly archives are tried first; any month without a monthly zip (the
    current month, typically) falls back to its daily archives.  ``end`` is
    inclusive in UTC.  ``progress`` is an optional callable ``(done, total)``.
    """
    sym = str(symbol).strip().upper()
    iv = str(interval).strip().lower()
    interval_minutes(iv)
    if market not in KLINE_MARKETS:
        raise ValueError("market must be 'futures' or 'spot'.")
    if cache_dir is None:
        cache_dir = pathlib.Path.home() / ".orderflow_lab_cache" / "klines"
    cache = pathlib.Path(cache_dir) / market / sym / iv
    cache.mkdir(parents=True, exist_ok=True)

    t_start = pd.Timestamp(start).normalize()
    t_end = pd.Timestamp(end).normalize() + pd.Timedelta(days=1)
    months = _month_periods(t_start, t_end - pd.Timedelta(days=1))

    def fetch(period: str) -> bytes | None:
        url = binance_klines_url(sym, iv, period, market=market)
        path = cache / f"{sym}-{iv}-{period}.zip"
        if path.exists() and path.stat().st_size > 0:
            return path.read_bytes()
        data = _download(url, timeout=timeout)
        if data is not None:
            path.write_bytes(data)
        return data

    pieces: list[bytes] = []
    total_steps = len(months)
    done = 0
    for month in months:
        data = fetch(month)
        if data is None:
            # Fall back to daily archives for this month (current month).
            cur = pd.Timestamp(month + "-01")
            nxt = cur + pd.offsets.MonthBegin(1)
            day = cur
            while day < nxt:
                daily = fetch(day.strftime("%Y-%m-%d"))
                if daily is not None:
                    pieces.append(daily)
                day += pd.Timedelta(days=1)
        else:
            pieces.append(data)
        done += 1
        if progress is not None:
            progress(done, total_steps)

    if not pieces:
        raise ValueError(
            f"No Binance kline archives found for {sym} {iv} ({market}) "
            f"between {t_start:%Y-%m-%d} and {t_end - pd.Timedelta(days=1):%Y-%m-%d}."
        )

    frames = [parse_binance_klines(p) for p in pieces]
    bars = pd.concat(frames, ignore_index=True)
    bars = bars.sort_values("start_time", kind="mergesort")
    bars = bars.drop_duplicates("start_time", keep="last").reset_index(drop=True)
    bars = bars.loc[
        (bars["start_time"] >= t_start) & (bars["start_time"] < t_end)
    ].reset_index(drop=True)
    bars.insert(0, "bar_id", np.arange(len(bars), dtype="int64"))
    return bars


def kline_gap_report(bars: pd.DataFrame, interval: str = "5m") -> dict:
    """Summarise missing bars in a kline table (expected vs actual)."""
    if bars is None or bars.empty:
        return {"expected": 0, "actual": 0, "missing": 0, "max_gap_min": 0.0}
    step = pd.Timedelta(minutes=interval_minutes(interval))
    t = pd.to_datetime(bars["start_time"])
    gaps = t.diff().dropna()
    expected = int(((t.iloc[-1] - t.iloc[0]) / step) + 1)
    missing = max(expected - len(t), 0)
    max_gap = float((gaps.max() - step).total_seconds() / 60.0) if len(gaps) else 0.0
    return {
        "expected": expected,
        "actual": int(len(t)),
        "missing": missing,
        "max_gap_min": max(max_gap, 0.0),
    }
