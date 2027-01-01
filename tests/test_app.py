"""AppTest UI tests for the Streamlit app (run with pytest or directly)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

APP = ROOT / "app.py"

def _make_csv_bytes(rows: int = 600) -> bytes:
    """A small random-walk tick CSV with unique, spaced timestamps."""
    import numpy as np
    rng = np.random.default_rng(42)
    price = 5000.0
    lines = ["timestamp,price,volume,side"]
    t0 = pd.Timestamp("2026-12-07 09:30:00")
    for i in range(rows):
        price += float(rng.normal(0, 0.6))
        price = round(price / 0.25) * 0.25
        side = "buy" if rng.random() < 0.5 else "sell"
        vol = int(rng.integers(1, 25))
        ts = t0 + pd.Timedelta(seconds=20 * i)
        lines.append(f"{ts:%Y-%m-%d %H:%M:%S},{price:.2f},{vol},{side}")
    return ("\n".join(lines) + "\n").encode()


CSV_BYTES = _make_csv_bytes()


def test_app_first_run_renders():
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.title
    # Six tabs, six plotly charts on the default run.
    assert len(at.get("plotly_chart")) >= 5
    assert len(at.metric) >= 20


def test_app_every_preset_runs():
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    box = at.selectbox(key="preset_name")
    for name in box.options:
        box.select(name).run()
        assert not at.exception, (name, [e.value for e in at.exception])


def test_app_bar_type_switch():
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    at.segmented_control(key="bar_type").select("tick").run()
    assert not at.exception, [e.value for e in at.exception]
    at.segmented_control(key="bar_type").select("volume").run()
    assert not at.exception, [e.value for e in at.exception]
    at.segmented_control(key="bar_type").select("time").run()
    assert not at.exception, [e.value for e in at.exception]


def test_app_csv_upload_path():
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    # Switch to CSV source (segmented control in the sidebar).
    at.segmented_control(key="data_source").select("CSV").run()
    assert not at.exception, [e.value for e in at.exception]
    at.file_uploader(key="csv_file").upload("ticks.csv", CSV_BYTES).run()
    assert not at.exception, [e.value for e in at.exception]
    # Mapping widgets should exist and data metrics should render.
    assert at.selectbox(key="map_ts") is not None
    assert at.selectbox(key="map_price") is not None
    # The app should still render charts after normalising the upload.
    assert len(at.get("plotly_chart")) >= 5


def _make_binance_zip(date_str: str, rows: int = 400) -> bytes:
    """Fake headerless Binance aggTrades zip (microsecond timestamps, UTC day)."""
    import io
    import zipfile
    import numpy as np
    rng = np.random.default_rng(7)
    price = 61.0
    base_us = int(pd.Timestamp(date_str).value // 1000)
    step_us = 86_400_000_000 // rows  # spread across the 24h UTC day
    lines = []
    for i in range(rows):
        price += float(rng.normal(0, 0.03))
        price = round(price / 0.01) * 0.01
        maker = "True" if rng.random() < 0.5 else "False"
        vol = float(rng.integers(1, 50)) / 10
        lines.append(
            f"{i + 1},{price:.2f},{vol:.1f},{i},{i},{base_us + i * step_us},{maker},True"
        )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(f"SOLUSDT-aggTrades-{date_str}.csv", "\n".join(lines) + "\n")
    return buf.getvalue()


def test_app_binance_source_renders():
    import oflow.dataio as dataio_mod

    orig = dataio_mod.download_binance_agg_trades
    calls = []

    def fake_download(symbol, date, timeout=60.0):
        dataio_mod.binance_agg_trades_url(symbol, date)  # same validation as real
        calls.append((symbol, date))
        return _make_binance_zip(date)

    dataio_mod.download_binance_agg_trades = fake_download
    try:
        at = AppTest.from_file(str(APP), default_timeout=120).run()
        at.segmented_control(key="data_source").select("Binance").run()
        assert not at.exception, [e.value for e in at.exception]
        assert not at.error, [e.value for e in at.error]
        assert at.text_input(key="bn_symbol").value == "SOLUSDT"
        assert at.selectbox(key="bn_days").value == 3
        assert len(calls) == 3  # three consecutive UTC days
        assert len(set(calls)) == 3
        assert len(at.get("plotly_chart")) >= 5
        # 3 days x 400 fake ticks -> compact "Ticks" KPI shows 1.2K.
        assert any(m.value == "1.2K" for m in at.metric), [m.value for m in at.metric]

        # A bad symbol surfaces a friendly error instead of crashing.
        at.text_input(key="bn_symbol").set_value("BAD SYMBOL").run()
        assert not at.exception, [e.value for e in at.exception]
        assert at.error, "expected an inline error for an invalid symbol"
    finally:
        dataio_mod.download_binance_agg_trades = orig


def test_app_footprint_slider():
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    if at.slider(key="fp_bar_idx"):
        at.slider(key="fp_bar_idx").set_value(3).run()
        assert not at.exception, [e.value for e in at.exception]


def test_app_robustness_tab_renders_and_controls():
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    # Default robustness view: IS/OOS chart, Monte Carlo fan + 2 histograms.
    assert at.slider(key="rob_split_pct") is not None
    assert at.selectbox(key="mc_scope") is not None
    assert at.segmented_control(key="mc_method") is not None
    assert len(at.get("plotly_chart")) >= 10
    # Split slider feeds both the IS/OOS test and the Monte Carlo scopes.
    at.slider(key="rob_split_pct").set_value(60).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["rob_split_pct"] == 60
    at.selectbox(key="mc_scope").select("oos").run()
    assert not at.exception, [e.value for e in at.exception]
    at.selectbox(key="mc_scope").select("is").run()
    assert not at.exception, [e.value for e in at.exception]
    at.segmented_control(key="mc_method").select("shuffle").run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["mc_method"] == "shuffle"
    assert len(at.get("plotly_chart")) >= 10


def test_app_walk_forward_runs():
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.slider(key="wf_windows") is not None
    # Stage a small, fast run: 2 windows x 3 grid values.
    at.slider(key="wf_windows").set_value(2)
    at.number_input(key="wf_values").set_value(3)
    assert at.form_submit_button, "walk-forward form submit button missing"
    at.form_submit_button[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    # st.error is also used for the IS/OOS verdict banner, so check the
    # walk-forward error slot specifically.
    try:
        wf_error = at.session_state["wf_error"]
    except KeyError:
        wf_error = None
    assert not wf_error, wf_error
    wf = at.session_state["wf_result"]
    assert wf is not None
    assert len(wf.windows) == 2
    assert wf.n_windows == 2
    assert len(wf.grid) == 3
    # Walk-forward equity chart is rendered after the run.
    assert len(at.get("plotly_chart")) >= 11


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
