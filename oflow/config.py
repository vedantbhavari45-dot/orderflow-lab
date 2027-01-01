"""Configuration objects and shared constants for OrderFlow Lab."""

from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Bar aggregation
# ---------------------------------------------------------------------------

BAR_TIME = "time"
BAR_TICK = "tick"
BAR_VOLUME = "volume"

BAR_TYPE_LABELS = {
    BAR_TIME: "Time bars",
    BAR_TICK: "Tick bars",
    BAR_VOLUME: "Volume bars",
}

# ---------------------------------------------------------------------------
# Side / aggressor constants
# ---------------------------------------------------------------------------

BUY = 1
SELL = -1

SIDE_TEXT = {BUY: "buy", SELL: "sell", 0: "flat"}

# Side parsing modes (values are stored in session state / widgets)
SIDE_AUTO = "auto"
SIDE_TEXT = "text"
SIDE_SIGNED = "signed"
SIDE_MAKER = "maker"
SIDE_TICK_RULE = "tick_rule"

SIDE_MODE_LABELS = {
    SIDE_AUTO: "Auto detect",
    SIDE_TEXT: "Buy / Sell text column",
    SIDE_SIGNED: "+1 / -1 numeric",
    SIDE_MAKER: "is_buyer_maker (True = sell aggressor)",
    SIDE_TICK_RULE: "No side column - infer with tick rule",
}

# ---------------------------------------------------------------------------
# Sizing / exits
# ---------------------------------------------------------------------------

SIZE_FIXED = "fixed"
SIZE_RISK = "risk"

EXIT_NONE = "none"
EXIT_TICKS = "ticks"
EXIT_PERCENT = "percent"

COMBINE_ALL = "all"
COMBINE_ANY = "any"


@dataclass
class BarConfig:
    """How ticks are grouped into bars."""

    bar_type: str = BAR_TIME
    bar_value: float = 5.0  # minutes (time), tick count (tick), volume (volume)
    tick_size: float = 0.25

    def describe(self) -> str:
        if self.bar_type == BAR_TIME:
            v = self.bar_value
            if v >= 60 and v % 60 == 0:
                return f"{int(v // 60)}h bars"
            if float(v).is_integer():
                return f"{int(v)}m bars"
            return f"{v:g}m bars"
        if self.bar_type == BAR_TICK:
            return f"{int(self.bar_value):,}-tick bars"
        return f"{self.bar_value:g}-volume bars"


@dataclass
class IndicatorParams:
    """Parameters for orderflow indicators."""

    ema_fast: int = 20
    ema_slow: int = 50
    vwap_band_mult: float = 2.0
    imb_ratio: float = 3.0        # diagonal imbalance ratio
    imb_min_vol: float = 1.0      # minimum aggressor volume to count a level
    stack_len: int = 3            # consecutive imbalanced levels for a stack
    div_pivot_k: int = 3          # fractal half-width for divergence pivots
    vol_lookback: int = 20        # rolling window for "high volume" tests
    vol_mult: float = 1.5         # volume vs rolling average multiplier
    delta_z_window: int = 50       # window for delta exhaustion z-score
    delta_z_thresh: float = 2.2   # z-score threshold for climax bars


@dataclass
class BacktestConfig:
    """All execution / risk parameters for one backtest run."""

    initial_capital: float = 100_000.0
    # costs
    fee_bps: float = 1.0          # basis points of notional, per side
    slippage_ticks: float = 1.0   # adverse ticks on market orders
    # instrument
    tick_size: float = 0.25
    multiplier: float = 1.0       # contract multiplier (1 for stocks/crypto units)
    # sizing
    sizing_mode: str = SIZE_FIXED
    fixed_qty: float = 1.0
    risk_pct: float = 1.0         # % of current equity risked per trade
    # protective exits
    sl_mode: str = EXIT_TICKS
    sl_value: float = 20.0
    tp_mode: str = EXIT_TICKS
    tp_value: float = 40.0
    trailing_ticks: float = 0.0   # 0 disables trailing stop
    max_bars: int = 0             # 0 disables time exit
    # signal exits
    exit_opposite: bool = True
    allow_flip: bool = False

    def stop_distance(self, entry_price: float) -> float | None:
        """Initial stop distance in price units, or None if no stop."""
        if self.sl_mode == EXIT_TICKS and self.sl_value > 0:
            return self.sl_value * self.tick_size
        if self.sl_mode == EXIT_PERCENT and self.sl_value > 0:
            return entry_price * self.sl_value / 100.0
        return None

    def target_distance(self, entry_price: float) -> float | None:
        if self.tp_mode == EXIT_TICKS and self.tp_value > 0:
            return self.tp_value * self.tick_size
        if self.tp_mode == EXIT_PERCENT and self.tp_value > 0:
            return entry_price * self.tp_value / 100.0
        return None

    def fee(self, price: float, qty: float) -> float:
        return price * qty * self.multiplier * self.fee_bps / 10_000.0
