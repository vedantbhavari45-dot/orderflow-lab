"""Tests for the OrderFlow Lab core engine.

Run from the project folder:
    python -m pytest tests/ -v
or directly:
    python tests/test_core.py
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oflow.config import (  # noqa: E402
    BacktestConfig, BarConfig, IndicatorParams, SIZE_RISK,
)
from oflow.dataio import (  # noqa: E402
    binance_agg_trades_url, detect_mapping, generate_sample_ticks,
    infer_tick_size, load_binance_agg_trades, normalize_ticks,
    parse_binance_agg_trades, read_csv_bytes,
)
from oflow.aggregate import build_bars  # noqa: E402
from oflow.indicators import compute_indicators, volume_profile  # noqa: E402
from oflow.strategy import PRESETS, build_entry_signals  # noqa: E402
from oflow.engine import run_backtest  # noqa: E402
from oflow.metrics import compute_metrics  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

def sample_pipeline(seed: int = 11, bar_value: float = 15.0):
    ticks = generate_sample_ticks(seed=seed)
    bars, fp = build_bars(ticks, BarConfig("time", bar_value, 0.25))
    bars, fp = compute_indicators(bars, fp, IndicatorParams())
    return ticks, bars, fp


def run_preset(bars, name, **cfg_over):
    p = PRESETS[name]
    long_sig, short_sig = build_entry_signals(
        bars, list(p.long), list(p.short), p.combine
    )
    params = dict(
        fee_bps=0.5, slippage_ticks=1.0, tick_size=0.25,
        sizing_mode=SIZE_RISK, risk_pct=1.0,
        sl_value=p.sl_ticks, tp_value=p.tp_ticks,
        trailing_ticks=p.trailing_ticks, max_bars=p.max_bars,
        exit_opposite=p.exit_opposite, allow_flip=p.allow_flip,
    )
    params.update(cfg_over)
    cfg = BacktestConfig(**params)
    res = run_backtest(bars, long_sig, short_sig, cfg)
    metrics = compute_metrics(res.trades, res.equity, cfg, bars)
    return res, metrics


# ---------------------------------------------------------------------------
# Data layer
# ---------------------------------------------------------------------------

def test_generator_shape_and_sides():
    ticks = generate_sample_ticks(days=2, ticks_per_day=2000, seed=3)
    assert len(ticks) == 4000
    assert list(ticks.columns) == ["ts", "price", "volume", "side"]
    assert set(ticks.side.unique()).issubset({-1, 1})
    assert (ticks.price > 0).all()
    assert (ticks.volume > 0).all()
    assert ticks.ts.is_monotonic_increasing


def test_infer_tick_size():
    px = pd.Series([100.00, 100.25, 100.50, 100.75, 101.00])
    assert infer_tick_size(px) == 0.25
    px2 = pd.Series([10.0, 10.5, 11.0, 11.5])
    assert infer_tick_size(px2) == 0.5


def test_csv_mapping_and_maker_side():
    csv = (
        "timestamp,price,qty,is_buyer_maker\n"
        "2026-01-01 09:30:00,5000.00,3,False\n"
        "2026-01-01 09:30:01,5000.25,5,True\n"
        "2026-01-01 09:30:02,5000.25,2,False\n"
    )
    raw = read_csv_bytes(csv.encode())
    mapping = detect_mapping(list(raw.columns))
    assert mapping["ts"] == "timestamp"
    assert mapping["price"] == "price"
    assert mapping["volume"] == "qty"
    assert mapping["side"] == "is_buyer_maker"

    ticks, report = normalize_ticks(raw, mapping, "auto")
    assert len(ticks) == 3
    # False maker -> aggressor buy (+1), True maker -> aggressor sell (-1)
    assert ticks.side.tolist() == [1, -1, 1]
    assert report.buy_ticks == 2 and report.sell_ticks == 1


def test_csv_text_side_and_tick_rule():
    csv = (
        "datetime,last,size,side\n"
        "2026-01-01 09:30:00,100.0,10,buy\n"
        "2026-01-01 09:30:01,100.5,4,sell\n"
        "2026-01-01 09:30:02,100.75,7,B\n"
    )
    raw = read_csv_bytes(csv.encode())
    mapping = detect_mapping(list(raw.columns))
    ticks, _ = normalize_ticks(raw, mapping, "text")
    assert ticks.side.tolist() == [1, -1, 1]

    # No side column -> tick rule
    csv2 = "ts,price,volume\n2026-01-01,10,1\n2026-01-01,11,1\n2026-01-01,10.5,1\n"
    raw2 = read_csv_bytes(csv2.encode())
    m2 = detect_mapping(list(raw2.columns))
    m2["side"] = None
    ticks2, rep2 = normalize_ticks(raw2, m2, "tick_rule")
    assert rep2.used_tick_rule
    assert ticks2.side.tolist() == [1, 1, -1]  # first print defaults to buy


def test_bad_rows_are_dropped():
    csv = (
        "ts,price,volume,side\n"
        "2026-01-01,100,5,buy\n"
        "not-a-date,101,5,buy\n"
        "2026-01-01,0,5,buy\n"
        "2026-01-01,102,-3,buy\n"
        "2026-01-01,103,2,sell\n"
    )
    raw = read_csv_bytes(csv.encode())
    m = detect_mapping(list(raw.columns))
    ticks, rep = normalize_ticks(raw, m, "text")
    assert len(ticks) == 2
    assert rep.dropped_bad_time == 1
    assert rep.dropped_bad_price == 1
    assert rep.dropped_bad_volume == 1


# ---------------------------------------------------------------------------
# Aggregation / indicators
# ---------------------------------------------------------------------------

def test_aggregation_reconciles():
    ticks, bars, fp = sample_pipeline()
    assert len(bars) > 100
    # Every tick lands in exactly one bar
    assert bars.tick_count.sum() == len(ticks)
    assert np.isclose(bars.volume.sum(), ticks.volume.sum())
    assert np.isclose(bars.delta.sum(), (ticks.volume * ticks.side).sum())
    # Footprint totals reconcile to bars
    fp_vol = fp.groupby("bar_id").total_vol.sum()
    assert np.allclose(fp_vol.sort_index().values, bars.volume.values)
    # OHLC sanity
    assert (bars.high >= bars.low).all()
    assert (bars.high >= bars.open).all() and (bars.high >= bars.close).all()
    assert (bars.low <= bars.open).all() and (bars.low <= bars.close).all()
    # bar_id is dense and aligned with row index
    assert bars.bar_id.tolist() == list(range(len(bars)))


def test_bar_types():
    ticks = generate_sample_ticks(days=2, ticks_per_day=3000, seed=5)
    for cfg in [
        BarConfig("tick", 100, 0.25),
        BarConfig("volume", 800, 0.25),
        BarConfig("time", 30, 0.25),
    ]:
        bars, fp = build_bars(ticks, cfg)
        assert len(bars) > 5
        assert bars.tick_count.sum() == len(ticks)


def test_indicator_columns_and_no_nan_signals():
    _, bars, fp = sample_pipeline()
    expected = ["cvd", "vwap", "ema_fast", "ema_slow", "delta_z",
                "buy_imb_count", "sell_imb_count", "buy_stack", "sell_stack",
                "abs_top", "abs_bottom", "climax_top", "climax_bottom",
                "div_bull", "div_bear", "trend_up", "trend_down"]
    for col in expected:
        assert col in bars.columns, col
    from oflow.indicators import SIGNAL_COLUMNS
    for col in SIGNAL_COLUMNS:
        assert bars[col].dtype == bool
        assert not bars[col].isna().any()
    assert {"buy_imb", "sell_imb"}.issubset(fp.columns)


def test_volume_profile():
    _, bars, fp = sample_pipeline()
    vp = volume_profile(fp)
    assert vp is not None
    assert vp.val <= vp.poc <= vp.vah
    assert vp.profile.total_vol.sum() > 0
    # Subset of bars
    vp2 = volume_profile(fp, bar_ids=bars.bar_id.tail(50).tolist())
    assert vp2 is not None and vp2.total_volume < vp.total_volume


# ---------------------------------------------------------------------------
# Strategy / engine
# ---------------------------------------------------------------------------

def test_signal_conflict_resolution():
    _, bars, _ = sample_pipeline()
    # The same always-true condition on both sides is ambiguous and must
    # produce no entry.
    bars = bars.copy()
    bars["always_on"] = True
    long_sig, short_sig = build_entry_signals(
        bars, ["always_on"], ["always_on"], "all"
    )
    assert not long_sig.any() and not short_sig.any()

    # Mutually exclusive delta conditions ANDed together are all False.
    long_sig2, short_sig2 = build_entry_signals(
        bars, ["delta_pos", "delta_neg"], ["delta_pos", "delta_neg"], "all"
    )
    assert not long_sig2.any() and not short_sig2.any()


def test_engine_invariants():
    _, bars, _ = sample_pipeline()
    res, metrics = run_preset(bars, "Stacked imbalance momentum")
    eq = res.equity
    assert len(eq) == len(bars)
    assert not eq.equity.isna().any()
    assert (eq.equity > 0).all()
    # Final equity equals initial + sum of net trade PnL
    assert np.isclose(
        eq.equity.iloc[-1],
        100_000 + res.trades.net_pnl.sum(),
        atol=1e-6,
    )
    if res.has_trades:
        t = res.trades
        assert (t.qty > 0).all()
        assert (t.entry_bar <= t.exit_bar).all()
        assert (t.fees >= 0).all()
        assert set(t.direction).issubset({"long", "short"})
        # Every exit has a known reason
        assert t.exit_reason.astype(str).str.len().min() > 0
        # Metrics consistency
        assert metrics["n_trades"] == len(t)
        assert 0 <= metrics["win_rate_pct"] <= 100
        assert metrics["max_drawdown_pct"] <= 0


def test_engine_handles_no_signals():
    _, bars, _ = sample_pipeline()
    cfg = BacktestConfig(tick_size=0.25)
    res = run_backtest(
        bars,
        pd.Series(False, index=bars.index),
        pd.Series(False, index=bars.index),
        cfg,
    )
    assert res.trades.empty
    assert len(res.equity) == len(bars)
    assert np.allclose(res.equity.equity, 100_000)
    m = compute_metrics(res.trades, res.equity, cfg, bars)
    assert m["n_trades"] == 0 and m["sharpe"] == 0.0


def test_fixed_sizing_and_costs():
    ticks = generate_sample_ticks(days=2, ticks_per_day=3000, seed=9)
    bars, fp = build_bars(ticks, BarConfig("time", 15, 0.25))
    bars, fp = compute_indicators(bars, fp, IndicatorParams())
    p = PRESETS["VWAP delta trend"]
    ls, ss = build_entry_signals(bars, list(p.long), list(p.short), p.combine)
    cfg = BacktestConfig(
        sizing_mode="fixed", fixed_qty=5, fee_bps=2.0, slippage_ticks=1.0,
        tick_size=0.25, sl_value=p.sl_ticks, tp_value=p.tp_ticks,
        trailing_ticks=p.trailing_ticks, max_bars=p.max_bars,
        allow_flip=p.allow_flip,
    )
    res = run_backtest(bars, ls, ss, cfg)
    if res.has_trades:
        assert (res.trades.qty == 5).all()
        # Fees charged on both sides -> positive fees
        assert (res.trades.fees > 0).all()


def test_all_presets_run():
    _, bars, _ = sample_pipeline()
    for name in PRESETS:
        if name == "Custom":
            continue
        res, metrics = run_preset(bars, name)
        assert len(res.equity) == len(bars)
        assert metrics["n_trades"] >= 0


def test_risk_sizing_never_negative_qty():
    _, bars, _ = sample_pipeline()
    res, _ = run_preset(bars, "Delta divergence reversal", risk_pct=5.0)
    if res.has_trades:
        assert (res.trades.qty > 0).all()


def _binance_zip(lines: list[str], name: str = "SOLUSDT-aggTrades-2026-12-25.csv") -> bytes:
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(name, "\n".join(lines) + "\n")
    return buf.getvalue()


def test_binance_agg_trades_parse_microseconds_zip():
    # Headerless daily aggTrades with microsecond timestamps (2025+ format).
    lines = [
        "1,61.22000000,3.76800000,10,12,1798156800181622,False,True",
        "2,61.23000000,0.09000000,13,13,1798156800191281,True,True",
        "3,61.20000000,2.00000000,14,14,1798156800192000,False,True",
    ]
    ticks = parse_binance_agg_trades(_binance_zip(lines))
    assert list(ticks.columns) == ["ts", "price", "volume", "side"]
    assert len(ticks) == 3
    # is_buyer_maker False -> aggressive buy, True -> aggressive sell
    assert ticks["side"].tolist() == [1, -1, 1]
    assert ticks["price"].tolist() == [61.22, 61.23, 61.20]
    assert ticks["volume"].tolist() == [3.768, 0.09, 2.0]
    expected = pd.Timestamp("2026-12-25 00:00:00.181622")
    assert abs((ticks["ts"].iloc[0] - expected).total_seconds()) < 1e-6
    assert ticks["ts"].iloc[0].tzinfo is None


def test_binance_agg_trades_parse_milliseconds_with_header_csv():
    # Older files use millisecond timestamps; tolerate an optional header row.
    lines = [
        "agg_trade_id,price,quantity,first_trade_id,last_trade_id,"
        "transact_time,is_buyer_maker,is_best_match",
        "1,2500.50,1.5,10,11,1700000000000,True,True",
        "2,2500.75,2.0,12,12,1700000000500,False,True",
    ]
    ticks = parse_binance_agg_trades(("\n".join(lines) + "\n").encode())
    assert len(ticks) == 2
    assert ticks["side"].tolist() == [-1, 1]
    expected = pd.Timestamp("2023-11-14 22:13:20")
    assert abs((ticks["ts"].iloc[0] - expected).total_seconds()) < 1e-6
    assert abs((ticks["ts"].iloc[1] - expected).total_seconds() - 0.5) < 1e-6


def test_binance_url_validation_and_loader():
    import oflow.dataio as dataio_mod

    url = binance_agg_trades_url("solusdt", "2026-12-25")
    assert url == (
        "https://data.binance.vision/data/spot/daily/aggTrades/"
        "SOLUSDT/SOLUSDT-aggTrades-2026-12-25.zip"
    )
    for bad_symbol, bad_date in [
        ("BAD SYMBOL", "2026-12-25"),
        ("", "2026-12-25"),
        ("SOLUSDT", "25-12-2026"),
        ("SOLUSDT", "2026-13-40"),
    ]:
        try:
            binance_agg_trades_url(bad_symbol, bad_date)
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError((bad_symbol, bad_date))

    # load_binance_agg_trades = download + parse; patch the downloader so the
    # test stays offline.
    payload = _binance_zip([
        "1,61.22,3.768,10,12,1798156800181622,False,True",
        "2,61.23,0.090,13,13,1798156800191281,True,True",
    ])
    orig = dataio_mod.download_binance_agg_trades
    calls = []

    def fake_download(symbol, date, timeout=60.0):
        calls.append((symbol, date))
        return payload

    try:
        dataio_mod.download_binance_agg_trades = fake_download
        ticks = load_binance_agg_trades("SOLUSDT", "2026-12-25")
    finally:
        dataio_mod.download_binance_agg_trades = orig
    assert calls == [("SOLUSDT", "2026-12-25")]
    assert len(ticks) == 2 and ticks["side"].tolist() == [1, -1]


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
