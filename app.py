"""OrderFlow Lab - orderflow / footprint backtesting app.

Run:
    streamlit run app.py

The heavy lifting lives in the ``oflow`` package; this file owns Streamlit
state, the sidebar control panel, caching and tab composition.
"""

from __future__ import annotations

import random
from datetime import date, timedelta

import pandas as pd
import streamlit as st

from oflow import dashboard
from oflow.config import (
    BAR_TICK, BAR_TIME, BAR_VOLUME, EXIT_NONE, EXIT_PERCENT, EXIT_TICKS,
    SIZE_FIXED, SIZE_RISK, SIDE_AUTO, SIDE_MODE_LABELS, BacktestConfig,
    BarConfig, IndicatorParams,
)
from oflow.dataio import (
    detect_mapping, generate_sample_ticks, infer_tick_size,
    load_binance_agg_trades, normalize_ticks, read_csv_bytes,
)
from oflow.aggregate import build_bars
from oflow.indicators import compute_indicators
from oflow.strategy import (
    CONDITIONS, LONG_KEYS, PRESETS, PRESET_NAMES, SHORT_KEYS,
    build_entry_signals,
)
from oflow.balance import BalanceParams, apply_balance
from oflow.engine import run_backtest
from oflow.metrics import compact_number, compute_metrics

st.set_page_config(
    page_title="OrderFlow Lab - orderflow backtester",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

SOURCE_SAMPLE = "Sample"
SOURCE_CSV = "CSV"
SOURCE_BINANCE = "Binance"
NONE = "— none —"
DEFAULT_PRESET = "Stacked imbalance momentum"


# ---------------------------------------------------------------------------
# Cached compute
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def cached_sample(days: int, ticks_per_day: int, seed: int) -> pd.DataFrame:
    return generate_sample_ticks(
        days=days, ticks_per_day=ticks_per_day, seed=seed
    )


@st.cache_data(show_spinner=False)
def cached_csv(data: bytes) -> pd.DataFrame:
    return read_csv_bytes(data)


@st.cache_data(show_spinner=False, max_entries=6)
def cached_binance(symbol: str, end_date_iso: str, days: int) -> pd.DataFrame:
    """Download + parse consecutive UTC days of Binance spot aggTrades."""
    end = date.fromisoformat(end_date_iso)
    frames = [
        load_binance_agg_trades(symbol, (end - timedelta(days=offset)).isoformat())
        for offset in range(max(int(days), 1))
    ]
    ticks = pd.concat(frames, ignore_index=True)
    return ticks.sort_values("ts", kind="mergesort").reset_index(drop=True)


@st.cache_data(show_spinner="Building bars, footprint and orderflow indicators…")
def cached_market(
    ticks: pd.DataFrame,
    bar_type: str,
    bar_value: float,
    tick_size: float,
    imb_ratio: float,
    stack_len: int,
    div_k: int,
    vol_mult: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    bar_cfg = BarConfig(bar_type=bar_type, bar_value=float(bar_value),
                        tick_size=float(tick_size))
    bars, footprint = build_bars(ticks, bar_cfg)
    params = IndicatorParams(
        imb_ratio=float(imb_ratio),
        stack_len=int(stack_len),
        div_pivot_k=int(div_k),
        vol_mult=float(vol_mult),
    )
    bars, footprint = compute_indicators(bars, footprint, params)
    return bars, footprint


# ---------------------------------------------------------------------------
# Session state defaults (single source of truth for widget keys)
# ---------------------------------------------------------------------------

def init_state() -> None:
    p = PRESETS[DEFAULT_PRESET]
    defaults = {
        # data
        "data_source": SOURCE_SAMPLE,
        "sample_days": 8,
        "sample_tpd": 10_000,
        "sample_seed": 11,
        "side_mode": SIDE_AUTO,
        "dayfirst": False,
        "bn_symbol": "SOLUSDT",
        "bn_date": date.today() - timedelta(days=7),
        "bn_days": 3,
        # bars / instrument
        "bar_type": BAR_TIME,
        "bar_time": 15,
        "bar_tick": 200,
        "bar_vol": 5_000,
        "tick_size": 0.25,
        "multiplier": 1.0,
        "fee_bps": 0.5,
        "slippage": 1.0,
        # strategy
        "strategy_mode": "conditions",
        "preset_name": DEFAULT_PRESET,
        "long_conds": list(p.long),
        "short_conds": list(p.short),
        "combine_mode": p.combine,
        # balance strategy
        "bal_adx_1h": 25.0,
        "bal_adx_4h": 25.0,
        "bal_touch_atr": 0.25,
        "bal_stop_buf": 0.25,
        "bal_min_rr": 1.0,
        "bal_entry_end": 900,
        "bal_confirm_abs": True,
        "bal_confirm_climax": True,
        # indicators
        "imb_ratio": 3.0,
        "stack_len": 3,
        "div_k": 3,
        "vol_mult": 1.5,
        # exits / sizing
        "capital": 100_000.0,
        "sizing_mode": SIZE_RISK,
        "fixed_qty": 1.0,
        "risk_pct": 1.0,
        "sl_mode": EXIT_TICKS,
        "sl_value": float(p.sl_ticks),
        "tp_mode": EXIT_TICKS,
        "tp_value": float(p.tp_ticks),
        "trail": float(p.trailing_ticks),
        "max_bars": int(p.max_bars),
        "exit_opp": bool(p.exit_opposite),
        "allow_flip": bool(p.allow_flip),
        # robustness
        "rob_split_pct": 70,
        "mc_scope": "all",
        "mc_method": "bootstrap",
        "mc_sims": 1000,
        "mc_seed": 42,
        "mc_ruin": 50,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def apply_preset() -> None:
    """Callback: load a preset's condition + exit values into widget state."""
    name = st.session_state.preset_name
    preset = PRESETS.get(name)
    if preset is None:
        return
    st.session_state.long_conds = list(preset.long)
    st.session_state.short_conds = list(preset.short)
    st.session_state.combine_mode = preset.combine
    st.session_state.sl_mode = EXIT_TICKS
    st.session_state.sl_value = float(preset.sl_ticks)
    st.session_state.tp_mode = EXIT_TICKS
    st.session_state.tp_value = float(preset.tp_ticks)
    st.session_state.trail = float(preset.trailing_ticks)
    st.session_state.max_bars = int(preset.max_bars)
    st.session_state.exit_opp = bool(preset.exit_opposite)
    st.session_state.allow_flip = bool(preset.allow_flip)


def mark_custom() -> None:
    """Any manual condition edit switches the preset selector to Custom."""
    if st.session_state.get("preset_name") != "Custom":
        st.session_state.preset_name = "Custom"


def randomize_seed() -> None:
    st.session_state.sample_seed = random.randint(1, 999_999)


def use_sample_data() -> None:
    st.session_state.data_source = SOURCE_SAMPLE


init_state()


# ---------------------------------------------------------------------------
# Sidebar: data
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("OrderFlow Lab")
    st.caption("Footprint & orderflow backtesting")

    with st.expander("1 · Data source", expanded=True):
        source = st.segmented_control(
            "Data source",
            options=[SOURCE_SAMPLE, SOURCE_CSV, SOURCE_BINANCE],
            key="data_source",
            label_visibility="collapsed",
        )

        ticks: pd.DataFrame | None = None
        source_name = ""
        load_report: dict | None = None
        data_error: str | None = None

        if source == SOURCE_SAMPLE:
            c1, c2 = st.columns(2)
            days = c1.slider("Days", 1, 20, key="sample_days")
            tpd = c2.selectbox(
                "Ticks / day",
                options=[2_000, 4_000, 8_000, 10_000, 15_000, 20_000],
                key="sample_tpd",
            )
            seed_col, dice_col = st.columns([3, 1])
            seed = seed_col.number_input(
                "Random seed", min_value=1, max_value=999_999,
                key="sample_seed",
            )
            dice_col.button(
                "", icon=":material/casino:", key="dice_seed",
                help="Randomise the sample seed", width="stretch",
                on_click=randomize_seed,
            )
            st.caption(
                "Synthetic ticks with trending/ranging regimes, climax and "
                "absorption events. Designed to demonstrate orderflow patterns."
            )
            try:
                ticks = cached_sample(int(days), int(tpd), int(seed))
                source_name = f"Synthetic sample · seed {seed}"
            except Exception as exc:  # pragma: no cover - defensive
                data_error = f"Could not generate sample data: {exc}"

        elif source == SOURCE_BINANCE:
            symbol = st.text_input(
                "Symbol", key="bn_symbol",
                help="Binance spot pair, e.g. SOLUSDT, BTCUSDT, ETHUSDT.",
            ).strip().upper()
            bd1, bd2 = st.columns([3, 2])
            bn_date = bd1.date_input(
                "End day (UTC)", key="bn_date",
                min_value=date(2020, 1, 1), max_value=date.today(),
                help="Daily archives are published a few days after the UTC day ends.",
            )
            bn_days = bd2.selectbox(
                "Days", options=[1, 2, 3, 5, 7], key="bn_days",
                help="Number of consecutive UTC days ending on the chosen day.",
            )
            st.caption(
                "Public daily aggTrades from data.binance.vision (spot). "
                "Timestamps are UTC and is_buyer_maker is converted to the "
                "aggressor side. Large pairs can be memory-heavy."
            )
            if not symbol:
                data_error = "Enter a Binance spot symbol, e.g. SOLUSDT."
            elif not isinstance(bn_date, date):
                data_error = "Choose an end day for the Binance download."
            else:
                try:
                    with st.spinner(
                        f"Downloading {symbol} · {bn_days} day(s)…"
                    ):
                        ticks = cached_binance(
                            symbol, bn_date.isoformat(), int(bn_days)
                        )
                    source_name = (
                        f"Binance {symbol} · {bn_days}d to "
                        f"{bn_date.isoformat()} UTC"
                    )
                except Exception as exc:  # noqa: BLE001
                    data_error = str(exc)
                    ticks = None

        else:
            uploaded = st.file_uploader(
                "Upload tick CSV", type=["csv", "txt"], key="csv_file",
                help="One row per traded print. Columns are mapped below.",
            )
            if uploaded is not None:
                try:
                    raw = cached_csv(uploaded.getvalue())
                    cols = list(raw.columns)
                    detected = detect_mapping(cols)

                    # Reconcile persisted mapping with the newly uploaded file.
                    for field in ("ts", "price", "volume", "side"):
                        key = f"map_{field}"
                        current = st.session_state.get(key)
                        valid = cols + [NONE]
                        if current not in valid:
                            guess = detected.get(field)
                            if guess in cols:
                                st.session_state[key] = guess
                            elif field in ("volume", "side"):
                                st.session_state[key] = NONE
                            else:
                                st.session_state[key] = cols[0]

                    st.selectbox("Timestamp column", options=cols,
                                 key="map_ts")
                    st.selectbox("Price column", options=cols, key="map_price")
                    st.selectbox("Volume column (optional)",
                                 options=[NONE] + cols, key="map_volume")
                    st.selectbox("Side column (optional)",
                                 options=[NONE] + cols, key="map_side")
                    st.selectbox(
                        "Side format",
                        options=list(SIDE_MODE_LABELS.keys()),
                        format_func=lambda k: SIDE_MODE_LABELS[k],
                        key="side_mode",
                    )
                    st.toggle("Timestamps are day-first (DD/MM)",
                              key="dayfirst")

                    mapping = {
                        "ts": st.session_state.map_ts,
                        "price": st.session_state.map_price,
                        "volume": (None if st.session_state.map_volume == NONE
                                   else st.session_state.map_volume),
                        "side": (None if st.session_state.map_side == NONE
                                 else st.session_state.map_side),
                    }
                    ticks, report = normalize_ticks(
                        raw, mapping,
                        side_mode=st.session_state.side_mode,
                        dayfirst=st.session_state.dayfirst,
                    )
                    load_report = report.as_dict()
                    source_name = uploaded.name
                except Exception as exc:
                    data_error = f"Could not read CSV: {exc}"
                    ticks = None
            else:
                st.info("Upload a tick CSV, or switch back to sample data.")

    # Auto-detect tick size once per dataset, BEFORE the instrument widget is
    # instantiated (Streamlit forbids changing a widget key after creation).
    if ticks is not None and len(ticks) > 0:
        auto_tick = (
            0.25 if source == SOURCE_SAMPLE
            else infer_tick_size(ticks["price"])
        )
        sig = (f"{source_name}|{len(ticks)}|"
               f"{ticks['ts'].iloc[0]}|{ticks['ts'].iloc[-1]}")
        if st.session_state.get("data_sig") != sig:
            st.session_state.data_sig = sig
            st.session_state.tick_size = float(auto_tick)

    # --- Bar aggregation ---------------------------------------------------
    with st.expander("2 · Bar aggregation"):
        bar_type = st.segmented_control(
            "Bar type",
            options=[BAR_TIME, BAR_TICK, BAR_VOLUME],
            format_func=lambda x: {
                BAR_TIME: "Time", BAR_TICK: "Tick count",
                BAR_VOLUME: "Volume",
            }[x],
            key="bar_type",
        )
        if bar_type == BAR_TIME:
            bar_value = st.selectbox(
                "Bar length (minutes)",
                options=[1, 2, 3, 5, 10, 15, 30, 60, 120, 240],
                key="bar_time",
            )
        elif bar_type == BAR_TICK:
            bar_value = st.number_input(
                "Ticks per bar", min_value=20, max_value=10_000, step=10,
                key="bar_tick",
            )
        else:
            bar_value = st.number_input(
                "Volume per bar", min_value=100, max_value=1_000_000,
                step=100, key="bar_vol",
            )
        st.caption("Footprint levels are built from every tick inside each bar.")

    # --- Instrument & costs ------------------------------------------------
    with st.expander("3 · Instrument & costs"):
        st.number_input("Tick size (price increment)", min_value=0.0001,
                        step=0.01, format="%.4f", key="tick_size")
        st.number_input("Contract multiplier", min_value=0.0001, step=1.0,
                        key="multiplier",
                        help="PnL = price difference × quantity × multiplier. "
                             "Use 1 for stocks/crypto units, 50 for ES, etc.")
        cc1, cc2 = st.columns(2)
        cc1.number_input("Fee (bps per side)", min_value=0.0, step=0.1,
                         key="fee_bps")
        cc2.number_input("Slippage (ticks)", min_value=0.0, step=1.0,
                         key="slippage")

    # --- Strategy ----------------------------------------------------------
    with st.expander("4 ? Strategy conditions", expanded=False):
        st.segmented_control(
            "Strategy mode",
            options=["conditions", "balance"],
            format_func=lambda x: "Condition builder" if x == "conditions" else "Balance NY key-level fade (IVB)",
            key="strategy_mode",
        )
        if st.session_state.strategy_mode == "balance":
            st.caption(
                "Mechanical NY IB/key-level fade: 4h/1h pivots + PDH/PDL + ONH/ONL + IBH/IBL, "
                "ADX balance filter, absorption/exhaustion confirmation, target = next IVB ladder level, "
                "flatten at 16:00 ET. Uses per-bar level exits (level stop/target override fixed distances)."
            )
            c1, c2 = st.columns(2)
            c1.number_input("ADX max 1h (balance)", min_value=5.0, max_value=100.0, step=1.0, key="bal_adx_1h")
            c2.number_input("ADX max 4h (balance)", min_value=5.0, max_value=100.0, step=1.0, key="bal_adx_4h")
            c3, c4 = st.columns(2)
            c3.number_input("Touch tolerance (x ATR)", min_value=0.0, max_value=2.0, step=0.05, key="bal_touch_atr")
            c4.number_input("Stop buffer (x ATR)", min_value=0.0, max_value=2.0, step=0.05, key="bal_stop_buf")
            c5, c6 = st.columns(2)
            c5.number_input("Min reward:risk", min_value=0.0, max_value=10.0, step=0.1, key="bal_min_rr")
            c6.selectbox("Entry cut-off (ET)", options=[840, 870, 900, 930],
                         format_func=lambda m: f"{m//60:02d}:{m%60:02d}", key="bal_entry_end")
            st.toggle("Use absorption confirmation", key="bal_confirm_abs")
            st.toggle("Use exhaustion confirmation", key="bal_confirm_climax")
            preset = None
        else:
            st.selectbox(
                "Strategy preset", options=PRESET_NAMES, key="preset_name",
                on_change=apply_preset,
            )
            preset = PRESETS.get(st.session_state.preset_name)
            if preset:
                st.caption(preset.description)
            st.segmented_control(
                "Combine conditions with",
                options=["all", "any"],
                format_func=lambda x: "All must hold (AND)" if x == "all"
                else "Any can trigger (OR)",
                key="combine_mode",
            )
            st.multiselect(
                "Long entry conditions", options=LONG_KEYS,
                format_func=lambda k: CONDITIONS[k].label,
                key="long_conds", on_change=mark_custom,
            )
            st.multiselect(
                "Short entry conditions", options=SHORT_KEYS,
                format_func=lambda k: CONDITIONS[k].label,
                key="short_conds", on_change=mark_custom,
            )

    # --- Indicator tuning --------------------------------------------------
    with st.expander("5 · Indicator tuning"):
        st.slider("Imbalance ratio (ask vs bid)", 1.5, 8.0, step=0.5,
                  key="imb_ratio",
                  help="Diagonal imbalance threshold, e.g. 3 = 3× volume.")
        st.slider("Stack length (levels)", 2, 8, step=1, key="stack_len")
        st.slider("Divergence pivot width (bars)", 2, 6, step=1, key="div_k")
        st.slider("High-volume multiplier", 1.1, 3.0, step=0.1,
                  key="vol_mult")

    # --- Exits & sizing ----------------------------------------------------
    with st.expander("6 · Exits & position sizing"):
        st.number_input("Initial capital", min_value=1_000.0, step=10_000.0,
                        key="capital")
        st.segmented_control(
            "Position sizing",
            options=[SIZE_RISK, SIZE_FIXED],
            format_func=lambda x: "Risk % of equity" if x == SIZE_RISK
            else "Fixed quantity",
            key="sizing_mode",
        )
        if st.session_state.sizing_mode == SIZE_FIXED:
            st.number_input("Quantity per trade", min_value=0.0001, step=1.0,
                            key="fixed_qty")
        else:
            st.slider("Risk per trade (% of equity)", 0.1, 5.0, step=0.1,
                      key="risk_pct")

        st.markdown("**Stop loss**")
        st.segmented_control(
            "SL mode", options=[EXIT_TICKS, EXIT_PERCENT, EXIT_NONE],
            format_func=lambda x: {"ticks": "Ticks", "percent": "%",
                                    "none": "Off"}[x],
            key="sl_mode", label_visibility="collapsed",
        )
        if st.session_state.sl_mode != EXIT_NONE:
            st.number_input(
                "Stop distance", min_value=0.0, step=1.0, key="sl_value",
                help="In ticks or percent depending on the mode above.",
            )

        st.markdown("**Take profit**")
        st.segmented_control(
            "TP mode", options=[EXIT_TICKS, EXIT_PERCENT, EXIT_NONE],
            format_func=lambda x: {"ticks": "Ticks", "percent": "%",
                                    "none": "Off"}[x],
            key="tp_mode", label_visibility="collapsed",
        )
        if st.session_state.tp_mode != EXIT_NONE:
            st.number_input("Target distance", min_value=0.0, step=1.0,
                            key="tp_value")

        st.number_input("Trailing stop (ticks, 0 = off)", min_value=0.0,
                        step=1.0, key="trail",
                        help="Wider than the hard stop so the hard stop defines "
                             "initial risk; the trail ratchets from extremes.")
        st.number_input("Time exit after bars (0 = off)", min_value=0,
                        step=1, key="max_bars")
        st.toggle("Exit on opposite signal", key="exit_opp")
        st.toggle("Allow opposite signal to reverse position",
                  key="allow_flip")


# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------

st.title("OrderFlow Lab")
st.caption(
    "Replay tick data as footprint bars, combine delta, imbalance, "
    "absorption and volume-profile signals, and backtest with realistic "
    "execution assumptions."
)

if data_error:
    st.error(data_error)

if ticks is None or len(ticks) == 0:
    with st.container(border=True):
        st.subheader("No data loaded")
        st.markdown(
            "Choose **Sample** in the sidebar for an instant demo, upload "
            "your own tick CSV, or pull public **Binance** trades. A CSV needs "
            "a timestamp and price column; volume and aggressor side are optional."
        )
        st.button("Load the sample dataset", type="primary",
                  icon=":material/auto_graph:", on_click=use_sample_data)
    st.stop()

bar_cfg = BarConfig(
    bar_type=st.session_state.bar_type,
    bar_value=float(bar_value),
    tick_size=float(st.session_state.tick_size),
)

bars, footprint = cached_market(
    ticks,
    bar_cfg.bar_type,
    bar_cfg.bar_value,
    bar_cfg.tick_size,
    st.session_state.imb_ratio,
    st.session_state.stack_len,
    st.session_state.div_k,
    st.session_state.vol_mult,
)

# --- Build strategy + run backtest ----------------------------------------
balance_mode = st.session_state.strategy_mode == "balance"
balance_result = None
bal_params = None
if balance_mode:
    confs = []
    if st.session_state.bal_confirm_abs:
        confs.append("abs")
    if st.session_state.bal_confirm_climax:
        confs.append("climax")
    if not confs:
        confs = ["abs", "climax"]
    bal_params = BalanceParams(
        adx_max_1h=float(st.session_state.bal_adx_1h),
        adx_max_4h=float(st.session_state.bal_adx_4h),
        touch_atr=float(st.session_state.bal_touch_atr),
        stop_buf_atr=float(st.session_state.bal_stop_buf),
        min_rr=float(st.session_state.bal_min_rr),
        entry_end_minutes=int(st.session_state.bal_entry_end),
        confirmations=tuple(confs),
    )
    balance_result = apply_balance(bars, bal_params, attach_levels=True)
    bars = balance_result.bars
    long_sig, short_sig = balance_result.long_signal, balance_result.short_signal
    long_keys, short_keys, combine = [], [], "all"
    preset_name = "Balance NY key-level fade (IVB)"
    preset_desc = bal_params.describe()
else:
    long_keys = list(st.session_state.long_conds)
    short_keys = list(st.session_state.short_conds)
    combine = st.session_state.combine_mode
    long_sig, short_sig = build_entry_signals(bars, long_keys, short_keys, combine)
    preset_name = st.session_state.preset_name
    preset = PRESETS.get(preset_name)
    preset_desc = preset.description if preset else ""

config = BacktestConfig(
    initial_capital=float(st.session_state.capital),
    fee_bps=float(st.session_state.fee_bps),
    slippage_ticks=float(st.session_state.slippage),
    tick_size=float(st.session_state.tick_size),
    multiplier=float(st.session_state.multiplier),
    sizing_mode=st.session_state.sizing_mode,
    fixed_qty=float(st.session_state.fixed_qty),
    risk_pct=float(st.session_state.risk_pct),
    sl_mode=st.session_state.sl_mode,
    sl_value=float(st.session_state.sl_value),
    tp_mode=st.session_state.tp_mode,
    tp_value=float(st.session_state.tp_value),
    trailing_ticks=float(st.session_state.trail),
    max_bars=int(st.session_state.max_bars),
    exit_opposite=bool(st.session_state.exit_opp),
    allow_flip=bool(st.session_state.allow_flip),
)

result = run_backtest(bars, long_sig, short_sig, config)
metrics = compute_metrics(result.trades, result.equity, config, bars)

# --- Top data KPI strip ----------------------------------------------------
buy_share = bars["buy_vol"].sum() / max(bars["volume"].sum(), 1) * 100
span_days = (
    ticks["ts"].iloc[-1] - ticks["ts"].iloc[0]
).total_seconds() / 86_400
ticks_per_bar = len(ticks) / max(len(bars), 1)
if bar_cfg.bar_type == BAR_TIME:
    bar_short = f"{bar_cfg.bar_value:g}m"
elif bar_cfg.bar_type == BAR_TICK:
    bar_short = f"{int(bar_cfg.bar_value):,}t"
else:
    bar_short = f"{bar_cfg.bar_value:g}v"

k1, k2, k3 = st.columns(3)
k1.metric("Ticks", compact_number(len(ticks)),
          help=f"{len(ticks):,} normalised ticks", border=True)
k2.metric("Bars", f"{len(bars):,}", border=True)
k3.metric("Span", f"{span_days:.0f}d",
          help=(f"{span_days:.1f} days · "
                f"{ticks['ts'].iloc[0]:%Y-%m-%d %H:%M} → "
                f"{ticks['ts'].iloc[-1]:%Y-%m-%d %H:%M}"),
          border=True)

k4, k5, k6 = st.columns(3)
k4.metric("Bar size", bar_short, help=bar_cfg.describe(), border=True)
k5.metric("Total delta", compact_number(bars["delta"].sum()),
          help="Sum of per-bar delta (aggressive buy minus sell volume)",
          border=True)
k6.metric("Buy / sell %", f"{buy_share:.0f}/{100 - buy_share:.0f}",
          help="Aggressive buy volume share vs sell volume share",
          border=True)

st.caption(
    f"Range {ticks['ts'].iloc[0]:%Y-%m-%d %H:%M} → "
    f"{ticks['ts'].iloc[-1]:%Y-%m-%d %H:%M} · {bar_cfg.describe()} · "
    f"tick size {config.tick_size:g} · multiplier {config.multiplier:g} · "
    f"{ticks_per_bar:.0f} ticks/bar · "
    f"total volume {compact_number(bars['volume'].sum())}"
)

# --- Tabs ------------------------------------------------------------------
tab_charts, tab_foot, tab_profile, tab_bt, tab_rob, tab_trades, tab_data = st.tabs([
    "Charts", "Footprint lab", "Volume profile", "Backtest", "Robustness",
    "Trades & report", "Data",
])

with tab_charts:
    dashboard.render_charts_tab(bars, result.trades)

with tab_foot:
    dashboard.render_footprint_tab(bars, footprint)

with tab_profile:
    dashboard.render_profile_tab(footprint, bars)

with tab_bt:
    if balance_mode and balance_result is not None:
        st.caption(f"Balance signals: {balance_result.stats.get('signals_long',0)} long / {balance_result.stats.get('signals_short',0)} short ? balanced bars {balance_result.stats.get('balanced_share_pct',0):.1f}% of after-IB window")
    dashboard.render_backtest_tab(
        result, metrics, preset_name,
        preset_desc,
        long_keys, short_keys, combine,
    )

with tab_rob:
    dashboard.render_robustness_tab(
        result, metrics, bars, long_sig, short_sig, config,
        preset_name,
        balance_mode=balance_mode,
        balance_params=bal_params if balance_mode else None,
    )

with tab_trades:
    def _labels(keys):
        return ", ".join(CONDITIONS[k].label for k in keys if k in CONDITIONS) or "—"

    param_rows = [
        ("Data source", source_name),
        ("Bar aggregation", bar_cfg.describe()),
        ("Ticks / bars", f"{len(ticks):,} / {len(bars):,}"),
        ("Tick size", f"{config.tick_size:g}"),
        ("Multiplier", f"{config.multiplier:g}"),
        ("Initial capital", f"{config.initial_capital:,.0f}"),
        ("Position sizing",
         (f"Risk {config.risk_pct}% equity" if config.sizing_mode == SIZE_RISK
          else f"Fixed {config.fixed_qty:g} units")),
        ("Fees / slippage",
         f"{config.fee_bps:g} bps/side · {config.slippage_ticks:g} ticks"),
        ("Strategy preset", preset_name),
        ("Long conditions", _labels(long_keys)),
        ("Short conditions", _labels(short_keys)),
        ("Condition combine", "AND (all)" if combine == "all" else "OR (any)"),
        ("Stop loss",
         (f"{config.sl_value:g} {config.sl_mode}" if config.sl_mode != EXIT_NONE
          else "Off")),
        ("Take profit",
         (f"{config.tp_value:g} {config.tp_mode}" if config.tp_mode != EXIT_NONE
          else "Off")),
        ("Trailing stop",
         f"{config.trailing_ticks:g} ticks" if config.trailing_ticks > 0 else "Off"),
        ("Time exit",
         f"{config.max_bars} bars" if config.max_bars > 0 else "Off"),
        ("Opposite-signal exit", "On" if config.exit_opposite else "Off"),
        ("Reverse on signal", "On" if config.allow_flip else "Off"),
    ]
    dashboard.render_trades_tab(
        result, metrics, bars, footprint, config, param_rows
    )

with tab_data:
    dashboard.render_data_tab(ticks, bars, footprint, source_name, load_report)

st.caption(
    "OrderFlow Lab is a research tool. Backtests are simulations with stated "
    "assumptions; they do not guarantee future results. Nothing here is "
    "investment advice."
)
