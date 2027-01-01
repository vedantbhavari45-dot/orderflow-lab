"""Data ingestion: CSV parsing / mapping, side normalisation, sample ticks.

The canonical tick table used throughout the app has exactly four columns:

    ts      datetime64   timestamp of the print
    price   float64      traded price
    volume  float64      traded size (contracts / units)
    side    int8         +1 = aggressive buy (lifted ask),
                         -1 = aggressive sell (hit bid)
"""

from __future__ import annotations

import io
import re
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import (
    BUY,
    SELL,
    SIDE_AUTO,
    SIDE_MAKER,
    SIDE_SIGNED,
    SIDE_TEXT,
    SIDE_TICK_RULE,
)

# ---------------------------------------------------------------------------
# Column auto-detection
# ---------------------------------------------------------------------------

COLUMN_HINTS: dict[str, list[str]] = {
    "ts": [
        "timestamp", "date_time", "datetime", "transact_time", "trade_time",
        "time_stamp", "timestamp_utc", "open_time", "date", "time", "ts",
    ],
    "price": [
        "price", "last_price", "last", "trade_price", "px", "rate",
        "close", "p",
    ],
    "volume": [
        "volume", "qty", "quantity", "size", "trade_qty", "vol", "amount", "v",
    ],
    "side": [
        "side", "aggressor_side", "aggressor", "taker_side", "direction",
        "is_buyer_maker", "buyer_maker", "is_buyer", "type", "m",
    ],
}

CANONICAL_LABELS = {
    "ts": "Timestamp column",
    "price": "Price column",
    "volume": "Volume column",
    "side": "Side / aggressor column (optional)",
}


def _norm_name(name: object) -> str:
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def detect_mapping(columns: list[str]) -> dict[str, str | None]:
    """Best-effort mapping of canonical fields to actual CSV columns."""
    norm = {col: _norm_name(col) for col in columns}
    mapping: dict[str, str | None] = {"ts": None, "price": None,
                                      "volume": None, "side": None}
    used: set[str] = set()
    # Exact hint match first
    for field, hints in COLUMN_HINTS.items():
        for col, nname in norm.items():
            if col in used:
                continue
            if nname in hints:
                mapping[field] = col
                used.add(col)
                break
    # Substring fallback
    for field, hints in COLUMN_HINTS.items():
        if mapping[field] is not None:
            continue
        for col, nname in norm.items():
            if col in used:
                continue
            if any(h in nname for h in hints if len(h) > 1):
                mapping[field] = col
                used.add(col)
                break
    return mapping


def read_csv_bytes(data: bytes) -> pd.DataFrame:
    """Read an uploaded CSV, tolerating comma / semicolon / tab separators."""
    buf = io.BytesIO(data)
    try:
        df = pd.read_csv(buf)
    except Exception:
        df = None  # type: ignore[assignment]
    if df is not None and df.shape[1] > 1:
        return df
    for sep in [";", "\t", "|"]:
        try:
            buf.seek(0)
            candidate = pd.read_csv(buf, sep=sep)
            if candidate.shape[1] > 1:
                return candidate
        except Exception:
            continue
    buf.seek(0)
    return pd.read_csv(buf)


# ---------------------------------------------------------------------------
# Side normalisation
# ---------------------------------------------------------------------------

_BUY_WORDS = {"buy", "b", "buyer", "bid", "up", "ask", "buyer_initiated", "1"}
_SELL_WORDS = {"sell", "s", "seller", "offer", "down", "hit", "-1", "0"}


def tick_rule_side(price: pd.Series) -> pd.Series:
    """Infer aggressor side from consecutive price changes (tick rule)."""
    diff = price.diff()
    side = np.where(diff > 0, BUY, np.where(diff < 0, SELL, 0))
    s = pd.Series(side, index=price.index, dtype="float64")
    s = s.replace(0, np.nan).ffill().fillna(BUY)
    return s.astype("int8")


def _is_maker_name(col_name: str | None) -> bool:
    if not col_name:
        return False
    n = _norm_name(col_name)
    return "maker" in n


def parse_side(
    raw_side: pd.Series | None,
    mode: str,
    price: pd.Series,
    col_name: str | None = None,
) -> pd.Series:
    """Return an int8 Series of +1 / -1 aggressor sides."""
    result: pd.Series | np.ndarray

    if mode == SIDE_TICK_RULE or raw_side is None:
        return tick_rule_side(price)

    if mode == SIDE_AUTO:
        # Boolean / maker columns
        if raw_side.dtype == bool or set(raw_side.dropna().unique()).issubset(
            {True, False, "True", "False", "true", "false", 0, 1}
        ):
            truthy = raw_side.astype(str).str.strip().str.lower().isin(
                {"true", "1", "1.0"}
            )
            if _is_maker_name(col_name):
                # is_buyer_maker == True -> the buyer is the resting maker,
                # so the aggressor was a seller.
                result = np.where(truthy, SELL, BUY)
            else:
                # Generic boolean: True treated as buy.
                result = np.where(truthy, BUY, SELL)

        else:
            # Numeric signed
            nums = pd.to_numeric(raw_side, errors="coerce")
            uniq = set(nums.dropna().unique().tolist())
            if uniq.issubset({-1, 1}):
                result = nums.fillna(0).to_numpy()
                result = np.where(result == 0, BUY, result)
            elif uniq.issubset({0, 1}):
                if _is_maker_name(col_name):
                    result = np.where(nums == 1, SELL, BUY)
                else:
                    result = np.where(nums == 1, BUY, SELL)
            else:
                # Text
                text = raw_side.astype(str).str.strip().str.lower()
                mapped = text.map(
                    lambda x: BUY if x in _BUY_WORDS
                    else SELL if x in _SELL_WORDS else 0
                )
                if (mapped == 0).any():
                    inferred = tick_rule_side(price)
                    mapped = mapped.where(mapped != 0, inferred)
                result = mapped.to_numpy()

    elif mode == SIDE_TEXT:
        text = raw_side.astype(str).str.strip().str.lower()
        mapped = text.map(
            lambda x: BUY if x in _BUY_WORDS else SELL if x in _SELL_WORDS else 0
        )
        if (mapped == 0).any():
            inferred = tick_rule_side(price)
            mapped = mapped.where(mapped != 0, inferred)
        result = mapped.to_numpy()

    elif mode == SIDE_SIGNED:
        nums = pd.to_numeric(raw_side, errors="coerce")
        side = np.where(nums >= 0, BUY, SELL)
        side_s = pd.Series(side, index=price.index, dtype="int8")
        # zeros / NaN -> tick rule
        bad = nums.isna() | (nums == 0)
        if bad.any():
            side_s = side_s.where(~bad, tick_rule_side(price))
        return side_s.astype("int8")

    elif mode == SIDE_MAKER:
        truthy = raw_side.astype(str).str.strip().str.lower().isin(
            {"true", "1", "1.0"}
        )
        result = np.where(truthy, SELL, BUY)

    else:
        # Fallback
        return tick_rule_side(price)

    return pd.Series(np.asarray(result), index=price.index, dtype="int8")


# ---------------------------------------------------------------------------
# Normalisation / validation
# ---------------------------------------------------------------------------

@dataclass
class LoadReport:
    rows_raw: int = 0
    rows_final: int = 0
    dropped_bad_time: int = 0
    dropped_bad_price: int = 0
    dropped_bad_volume: int = 0
    buy_ticks: int = 0
    sell_ticks: int = 0
    start_time: object = None
    end_time: object = None
    used_tick_rule: bool = False

    def as_dict(self) -> dict:
        return {
            "rows_raw": self.rows_raw,
            "rows_final": self.rows_final,
            "dropped_bad_time": self.dropped_bad_time,
            "dropped_bad_price": self.dropped_bad_price,
            "dropped_bad_volume": self.dropped_bad_volume,
            "buy_ticks": self.buy_ticks,
            "sell_ticks": self.sell_ticks,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "used_tick_rule": self.used_tick_rule,
        }


def normalize_ticks(
    raw: pd.DataFrame,
    mapping: dict[str, str | None],
    side_mode: str = SIDE_AUTO,
    dayfirst: bool = False,
) -> tuple[pd.DataFrame, LoadReport]:
    """Validate and normalise a raw CSV DataFrame into canonical ticks."""
    report = LoadReport(rows_raw=len(raw))

    ts_col = mapping.get("ts")
    px_col = mapping.get("price")
    vol_col = mapping.get("volume")
    side_col = mapping.get("side")

    if not ts_col or ts_col not in raw.columns:
        raise ValueError("Please select a valid timestamp column.")
    if not px_col or px_col not in raw.columns:
        raise ValueError("Please select a valid price column.")

    out = pd.DataFrame(index=raw.index)

    ts = pd.to_datetime(raw[ts_col], errors="coerce", dayfirst=dayfirst)
    if ts.isna().mean() > 0.2:
        ts = pd.to_datetime(
            raw[ts_col], errors="coerce", format="mixed", dayfirst=dayfirst
        )
    out["ts"] = ts

    out["price"] = pd.to_numeric(raw[px_col], errors="coerce")

    if vol_col and vol_col in raw.columns:
        out["volume"] = pd.to_numeric(raw[vol_col], errors="coerce")
    else:
        out["volume"] = 1.0

    # Side needs the cleaned price for the tick-rule fallback, so clean first.
    bad_time = out["ts"].isna()
    bad_price = out["price"].isna() | (out["price"] <= 0)
    bad_vol = out["volume"].isna() | (out["volume"] <= 0)
    report.dropped_bad_time = int(bad_time.sum())
    report.dropped_bad_price = int(bad_price.sum())
    report.dropped_bad_volume = int(bad_vol.sum())

    valid = ~(bad_time | bad_price | bad_vol)
    out = out.loc[valid].copy()
    raw_side = raw.loc[valid, side_col] if side_col and side_col in raw.columns else None

    used_rule = side_mode == SIDE_TICK_RULE or raw_side is None
    out["side"] = parse_side(
        raw_side, side_mode, out["price"], col_name=side_col
    ).to_numpy()
    report.used_tick_rule = used_rule

    out = out.sort_values("ts", kind="mergesort").reset_index(drop=True)
    out["price"] = out["price"].astype("float64")
    out["volume"] = out["volume"].astype("float64")
    out["side"] = out["side"].astype("int8")

    report.rows_final = len(out)
    report.buy_ticks = int((out["side"] == BUY).sum())
    report.sell_ticks = int((out["side"] == SELL).sum())
    if len(out):
        report.start_time = out["ts"].iloc[0]
        report.end_time = out["ts"].iloc[-1]
    return out, report


# ---------------------------------------------------------------------------
# Tick size inference
# ---------------------------------------------------------------------------

def nice_tick_size(x: float) -> float:
    """Round a measured increment to a conventional 1/2/2.5/5 x 10^k tick."""
    if not np.isfinite(x) or x <= 0:
        return 0.01
    k = int(np.floor(np.log10(x)))
    base = 10.0**k
    for mult in (1.0, 2.0, 2.5, 5.0, 10.0):
        if x <= mult * base * 1.0001:
            return round(mult * base, 10)
    return round(x, 10)


def infer_tick_size(price: pd.Series) -> float:
    """Infer the minimum price increment from unique traded prices."""
    uniq = np.sort(pd.unique(price.dropna()))
    if len(uniq) < 2:
        return 0.01
    diffs = np.diff(uniq)
    diffs = diffs[diffs > 0]
    if len(diffs) == 0:
        return 0.01
    candidate = float(diffs.min())
    median = float(np.median(diffs))
    # A single outlier print far below the real grid should not dominate.
    if candidate < median / 100.0:
        candidate = median
    return nice_tick_size(candidate)


# ---------------------------------------------------------------------------
# Binance public archive (data.binance.vision daily aggTrades)
# ---------------------------------------------------------------------------

BINANCE_AGG_URL = (
    "https://data.binance.vision/data/spot/daily/aggTrades/"
    "{symbol}/{symbol}-aggTrades-{date}.zip"
)
BINANCE_AGG_COLUMNS = [
    "agg_trade_id", "price", "quantity", "first_trade_id", "last_trade_id",
    "transact_time", "is_buyer_maker", "is_best_match",
]
_SYMBOL_RE = re.compile(r"^[A-Z0-9]{2,25}$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def binance_agg_trades_url(symbol: str, date: str) -> str:
    """Build the data.binance.vision URL for one UTC day of spot aggTrades."""
    sym = str(symbol).strip().upper()
    if not _SYMBOL_RE.match(sym):
        raise ValueError(
            f"Invalid Binance symbol {symbol!r} - use the spot pair, e.g. SOLUSDT."
        )
    day = str(date).strip()
    if not _DATE_RE.match(day):
        raise ValueError(f"Invalid date {date!r} - expected YYYY-MM-DD.")
    try:
        pd.Timestamp(day)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Invalid date {date!r} - expected YYYY-MM-DD.") from exc
    return BINANCE_AGG_URL.format(symbol=sym, date=day)


def download_binance_agg_trades(
    symbol: str, date: str, timeout: float = 60.0
) -> bytes:
    """Download one daily aggTrades zip from the public Binance archive."""
    sym = str(symbol).strip().upper()
    url = binance_agg_trades_url(sym, date)
    req = urllib.request.Request(url, headers={"User-Agent": "OrderFlowLab/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise ValueError(
                f"No Binance aggTrades archive for {sym} on {date}. Daily files "
                "are published with a delay - try an earlier UTC day."
            ) from exc
        raise ValueError(
            f"Binance archive returned HTTP {exc.code} for {sym} on {date}."
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ValueError(
            f"Could not download Binance data for {sym} on {date} ({exc}). "
            "Check your internet connection, or use CSV / sample data."
        ) from exc
    if not data:
        raise ValueError(f"Binance returned an empty archive for {sym} on {date}.")
    return data


def parse_binance_agg_trades(data: bytes) -> pd.DataFrame:
    """Parse a Binance daily aggTrades zip (or raw CSV) into canonical ticks.

    Binance daily files are headerless CSVs with columns
    ``agg_trade_id, price, quantity, first_trade_id, last_trade_id,
    transact_time, is_buyer_maker, is_best_match``. Timestamps are
    milliseconds on older files and microseconds since 2025; both are
    detected automatically. ``is_buyer_maker == True`` means the aggressor
    was a seller. Timestamps are returned as naive UTC.
    """
    if data[:2] == b"PK":
        try:
            zf = zipfile.ZipFile(io.BytesIO(data))
        except zipfile.BadZipFile as exc:
            raise ValueError("Downloaded file is not a valid zip archive.") from exc
        names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not names:
            names = [n for n in zf.namelist() if not n.endswith("/")]
        if not names:
            raise ValueError("The zip archive contains no CSV file.")
        with zf.open(names[0]) as fh:
            raw = pd.read_csv(fh, header=None)
    else:
        raw = pd.read_csv(io.BytesIO(data), header=None)

    if raw.empty:
        raise ValueError("Binance file contains no rows.")
    # Daily archives are headerless; tolerate an optional header row.
    first = pd.to_numeric(pd.Series([raw.iloc[0, 0]]), errors="coerce").iloc[0]
    if pd.isna(first):
        raw = raw.iloc[1:].reset_index(drop=True)
    if raw.empty:
        raise ValueError("Binance file contains no data rows.")
    if raw.shape[1] < len(BINANCE_AGG_COLUMNS):
        raise ValueError(
            "Unexpected Binance aggTrades layout: expected 8 columns, "
            f"got {raw.shape[1]}."
        )
    raw = raw.iloc[:, : len(BINANCE_AGG_COLUMNS)].copy()
    raw.columns = BINANCE_AGG_COLUMNS

    stamp = pd.to_numeric(raw["transact_time"], errors="coerce")
    # ~1.7e12 = milliseconds, ~1.7e15 = microseconds (Binance change, 2025).
    unit = "us" if stamp.abs().median() > 1e14 else "ms"
    raw["transact_time"] = (
        pd.to_datetime(stamp, unit=unit, errors="coerce", utc=True)
        .dt.tz_localize(None)
    )

    mapping = {
        "ts": "transact_time",
        "price": "price",
        "volume": "quantity",
        "side": "is_buyer_maker",
    }
    ticks, _ = normalize_ticks(raw, mapping, side_mode=SIDE_MAKER)
    if ticks.empty:
        raise ValueError("No valid trades found in the Binance archive.")
    return ticks


def load_binance_agg_trades(
    symbol: str, date: str, timeout: float = 60.0
) -> pd.DataFrame:
    """Download and parse one UTC day of Binance spot aggTrades."""
    return parse_binance_agg_trades(
        download_binance_agg_trades(symbol, date, timeout=timeout)
    )


# ---------------------------------------------------------------------------
# Synthetic orderflow tick generator
# ---------------------------------------------------------------------------

def generate_sample_ticks(
    days: int = 8,
    ticks_per_day: int = 10_000,
    seed: int = 11,
    base_price: float = 5000.0,
    tick_size: float = 0.25,
    start: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Generate realistic-looking orderflow tick data.

    The generator builds alternating trend / range regimes with persistent
    bar-scale swings, injects climax volume at trend ends, absorption walls
    at regime turns and range edges, and occasional whale prints.  It is
    intended for demos and testing, not as a faithful market simulation.
    """
    rng = np.random.default_rng(seed)
    n = int(days) * int(ticks_per_day)
    if n < 200:
        n = 200

    # Pre-generate all randomness so the per-tick loop is pure arithmetic.
    noise = rng.standard_normal(n)
    u_side = rng.random(n)
    size0 = rng.lognormal(mean=0.15, sigma=0.85, size=n)
    whale = rng.random(n) > 0.996
    whale_mult = rng.integers(6, 18, size=n)
    gaps = rng.exponential(86_400.0 / max(ticks_per_day, 1), size=n)
    gaps = np.clip(gaps, 0.25, 600.0)

    # --- Regime schedule ---------------------------------------------------
    # Drift / noise are expressed in *ticks per tick*.  Values are calibrated
    # so that 5-30 minute bars show clear swings and orderflow patterns.
    drift = np.zeros(n)          # ticks of drift per tick
    vol = np.full(n, 1.0)        # noise in ticks per tick
    bias = np.zeros(n)           # aggressor-side logit bias
    regime = np.full(n, "range", dtype=object)
    segments: list[tuple[int, int, str]] = []

    i = 0
    last_trend = None
    while i < n:
        # Long regimes (roughly 20-60 fifteen-minute bars) so trend-following
        # logic has sustained moves to latch onto.
        length = int(rng.integers(2200, 5200))
        j = min(n, i + length)
        choice = rng.choice(["up", "down", "range"], p=[0.40, 0.40, 0.20])
        if choice in ("up", "down") and choice == last_trend:
            choice = "range"
        if choice == "up":
            d, v, b = 0.095, 1.10, 0.50
            last_trend = "up"
        elif choice == "down":
            d, v, b = -0.095, 1.10, -0.50
            last_trend = "down"
        else:
            d, v, b = 0.0, 0.85, 0.0
        drift[i:j] = d
        vol[i:j] = v
        bias[i:j] = b
        regime[i:j] = choice
        segments.append((i, j, choice))
        i = j

    # Add gentle pullback wobble inside trend regimes so moves are not
    # one-way vertical lines (creates continuation entries).
    for s, e, reg in segments:
        if reg in ("up", "down") and e - s > 400:
            sign = 1.0 if reg == "up" else -1.0
            span = e - s
            wobble = 0.045 * np.sin(np.linspace(0, 3.2 * np.pi, span))
            drift[s:e] += -sign * wobble  # counter-trend waves = pullbacks

    # Event multipliers: climax + absorption at *some* trend ends (major
    # turns), not every segment, so trends can also continue.
    size_mult = np.ones(n)
    for idx, (s, e, reg) in enumerate(segments):
        if reg in ("up", "down") and rng.random() < 0.7:
            sign = 1.0 if reg == "up" else -1.0
            c0 = max(s, e - 110)
            # Climax push: huge aligned aggression into the extreme
            drift[c0:e] += sign * 0.11
            bias[c0:e] += sign * 1.7
            vol[c0:e] *= 1.3
            size_mult[c0:e] = rng.uniform(5.0, 12.0, size=e - c0)
            # Absorption wall at the start of the next segment
            a1 = min(e + 140, n)
            if a1 > e:
                drift[e:a1] = 0.0
                vol[e:a1] *= 0.7
                bias[e:a1] = sign * 2.0
                size_mult[e:a1] = rng.uniform(8.0, 16.0, size=a1 - e)

    # --- Tick loop ----------------------------------------------------------
    prices = np.empty(n, dtype="float64")
    sides = np.empty(n, dtype="int8")
    volumes = np.empty(n, dtype="float64")

    price = float(base_price)
    range_anchor = float(base_price)
    seg_idx = 0

    for k in range(n):
        # Advance the regime pointer at segment boundaries and re-anchor ranges.
        while seg_idx < len(segments) and k >= segments[seg_idx][1]:
            seg_idx += 1
            if seg_idx < len(segments) and segments[seg_idx][2] == "range":
                range_anchor = price

        d = drift[k]
        v = vol[k]
        b = bias[k]
        sm = size_mult[k]

        if regime[k] == "range":
            dev_ticks = (price - range_anchor) / tick_size
            # Gentle mean reversion toward the range anchor
            d += -0.006 * dev_ticks
            if abs(dev_ticks) > 26:
                # Range-edge absorption: aggressive probes get absorbed
                d += -0.05 * np.sign(dev_ticks)
                b += np.sign(dev_ticks) * 1.9
                sm *= 6.0

        ret_ticks = d + noise[k] * v
        new_price = price + ret_ticks * tick_size
        new_price = round(new_price / tick_size) * tick_size
        if new_price <= 0:
            new_price = tick_size

        p_buy = 1.0 / (1.0 + np.exp(-(1.9 * ret_ticks + b)))
        side = BUY if u_side[k] < p_buy else SELL

        sz = size0[k] * sm
        if whale[k]:
            sz *= float(whale_mult[k])
        sz = max(1.0, round(sz))

        prices[k] = new_price
        sides[k] = side
        volumes[k] = sz
        price = new_price

    if start is None:
        start = pd.Timestamp(2026, 12, 7, 9, 30)
    start = pd.Timestamp(start)
    elapsed = np.cumsum(gaps)
    elapsed -= elapsed[0]
    ts = start + pd.to_timedelta(elapsed, unit="s")

    ticks = pd.DataFrame(
        {"ts": ts, "price": prices, "volume": volumes, "side": sides}
    )
    return ticks
