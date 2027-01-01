"""Composable orderflow strategy conditions and built-in presets.

A condition is simply a boolean column on the indicator-enriched bars table.
Long and short entry masks are built by AND/OR combining the selected columns.
The engine enters on the *next* bar open, so signals never look ahead.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import COMBINE_ALL, COMBINE_ANY


@dataclass(frozen=True)
class Condition:
    key: str
    label: str
    side: str  # "long" | "short" | "both"
    description: str


# key == the boolean column name produced by indicators.compute_indicators
CONDITIONS: dict[str, Condition] = {
    "div_bull": Condition(
        "div_bull", "Bullish CVD divergence", "long",
        "Price prints a lower low while cumulative delta prints a higher low "
        "(selling exhaustion). Signal appears when the pivot confirms.",
    ),
    "div_bear": Condition(
        "div_bear", "Bearish CVD divergence", "short",
        "Price prints a higher high while cumulative delta prints a lower high "
        "(buying exhaustion). Signal appears when the pivot confirms.",
    ),
    "buy_stack": Condition(
        "buy_stack", "Stacked buy imbalances", "long",
        "Three or more consecutive price levels show diagonal bid/ask buy "
        "imbalance - aggressive buyers sweeping offers.",
    ),
    "sell_stack": Condition(
        "sell_stack", "Stacked sell imbalances", "short",
        "Three or more consecutive levels show diagonal sell imbalance - "
        "aggressive sellers hitting bids.",
    ),
    "abs_bottom": Condition(
        "abs_bottom", "Absorption at lows", "long",
        "Very high volume and negative delta, but price closes off the lows "
        "with a small body / long lower wick: sellers are being absorbed.",
    ),
    "abs_top": Condition(
        "abs_top", "Absorption at highs", "short",
        "Very high volume and positive delta, but price closes off the highs "
        "with a small body / long upper wick: buyers are being absorbed.",
    ),
    "climax_bottom": Condition(
        "climax_bottom", "Selling climax / exhaustion", "long",
        "Extreme negative delta z-score with high volume at a new low and a "
        "rejection close - panic selling often marks a turn.",
    ),
    "climax_top": Condition(
        "climax_top", "Buying climax / exhaustion", "short",
        "Extreme positive delta z-score with high volume at a new high and a "
        "weak close - FOMO buying often marks a turn.",
    ),
    "delta_pos": Condition(
        "delta_pos", "Positive bar delta", "long",
        "Aggressive buy volume exceeds aggressive sell volume on the bar.",
    ),
    "delta_neg": Condition(
        "delta_neg", "Negative bar delta", "short",
        "Aggressive sell volume exceeds aggressive buy volume on the bar.",
    ),
    "cvd_rising": Condition(
        "cvd_rising", "CVD rising (3 bars)", "long",
        "Cumulative delta is higher than three bars ago - net aggressive "
        "buying pressure.",
    ),
    "cvd_falling": Condition(
        "cvd_falling", "CVD falling (3 bars)", "short",
        "Cumulative delta is lower than three bars ago - net aggressive "
        "selling pressure.",
    ),
    "above_vwap": Condition(
        "above_vwap", "Price above daily VWAP", "long",
        "Close is above the session volume-weighted average price.",
    ),
    "below_vwap": Condition(
        "below_vwap", "Price below daily VWAP", "short",
        "Close is below the session VWAP.",
    ),
    "trend_up": Condition(
        "trend_up", "EMA trend up (20/50)", "long",
        "Close above the slow EMA and fast EMA above slow EMA.",
    ),
    "trend_down": Condition(
        "trend_down", "EMA trend down (20/50)", "short",
        "Close below the slow EMA and fast EMA below slow EMA.",
    ),
}

LONG_KEYS = [k for k, c in CONDITIONS.items() if c.side in ("long", "both")]
SHORT_KEYS = [k for k, c in CONDITIONS.items() if c.side in ("short", "both")]


@dataclass(frozen=True)
class Preset:
    name: str
    long: tuple[str, ...]
    short: tuple[str, ...]
    combine: str
    description: str
    sl_ticks: float
    tp_ticks: float
    trailing_ticks: float
    max_bars: int
    exit_opposite: bool
    allow_flip: bool


PRESETS: dict[str, Preset] = {
    "Delta divergence reversal": Preset(
        name="Delta divergence reversal",
        long=("div_bull",),
        short=("div_bear",),
        combine=COMBINE_ALL,
        description=(
            "Fade price/CVD divergences at confirmed swing pivots. "
            "Hard stop beyond the pivot, ~2R target, wide trail for extended "
            "reversals, exit on opposite divergence."
        ),
        sl_ticks=35, tp_ticks=70, trailing_ticks=45, max_bars=40,
        exit_opposite=True, allow_flip=False,
    ),
    "Stacked imbalance momentum": Preset(
        name="Stacked imbalance momentum",
        long=("buy_stack", "trend_up"),
        short=("sell_stack", "trend_down"),
        combine=COMBINE_ALL,
        description=(
            "Trade with the EMA trend when stacked diagonal imbalances show "
            "aggressive participation. Hard stop defines risk; a wider "
            "trailing stop lets momentum winners run."
        ),
        sl_ticks=22, tp_ticks=75, trailing_ticks=30, max_bars=60,
        exit_opposite=True, allow_flip=False,
    ),
    "Absorption reversal": Preset(
        name="Absorption reversal",
        long=("abs_bottom",),
        short=("abs_top",),
        combine=COMBINE_ALL,
        description=(
            "Fade high-volume stalls where aggressive traders are absorbed "
            "at the extremes. Stop beyond the absorption bar, target at ~2R, "
            "wide trail once the reversal develops."
        ),
        sl_ticks=30, tp_ticks=55, trailing_ticks=38, max_bars=24,
        exit_opposite=True, allow_flip=False,
    ),
    "Exhaustion climax fade": Preset(
        name="Exhaustion climax fade",
        long=("climax_bottom",),
        short=("climax_top",),
        combine=COMBINE_ALL,
        description=(
            "Fade delta-climax bars at rolling extremes with rejection "
            "closes. Fixed stop and target with a short time stop; these "
            "setups are rare but sharp."
        ),
        sl_ticks=30, tp_ticks=55, trailing_ticks=0, max_bars=20,
        exit_opposite=True, allow_flip=False,
    ),
    "VWAP delta trend": Preset(
        name="VWAP delta trend",
        long=("above_vwap", "delta_pos", "cvd_rising"),
        short=("below_vwap", "delta_neg", "cvd_falling"),
        combine=COMBINE_ALL,
        description=(
            "Trend-following: only long above VWAP with positive delta and "
            "rising CVD (mirror for shorts). Wide trail manages the trend "
            "and opposite signals can reverse the position."
        ),
        sl_ticks=22, tp_ticks=90, trailing_ticks=32, max_bars=80,
        exit_opposite=True, allow_flip=True,
    ),
    "Custom": Preset(
        name="Custom",
        long=(), short=(), combine=COMBINE_ALL,
        description="Build your own entry logic from the condition pickers.",
        sl_ticks=20, tp_ticks=40, trailing_ticks=0, max_bars=0,
        exit_opposite=True, allow_flip=False,
    ),
}

PRESET_NAMES = list(PRESETS.keys())


def combine_mask(
    bars: pd.DataFrame, keys: list[str] | tuple[str, ...], how: str
) -> pd.Series:
    """Combine boolean condition columns with AND or OR."""
    if not keys:
        return pd.Series(False, index=bars.index)
    masks = []
    for key in keys:
        if key not in bars.columns:
            raise KeyError(f"Unknown condition column: {key}")
        masks.append(bars[key].fillna(False).astype(bool).to_numpy())
    if how == COMBINE_ANY:
        combined = np.logical_or.reduce(masks)
    else:
        combined = np.logical_and.reduce(masks)
    return pd.Series(combined, index=bars.index)


def build_entry_signals(
    bars: pd.DataFrame,
    long_keys: list[str],
    short_keys: list[str],
    combine: str = COMBINE_ALL,
) -> tuple[pd.Series, pd.Series]:
    """Return (long_signal, short_signal) boolean Series per bar.

    A bar where both directions fire is treated as ambiguous and produces
    no entry.
    """
    long_sig = combine_mask(bars, long_keys, combine)
    short_sig = combine_mask(bars, short_keys, combine)
    conflict = long_sig & short_sig
    if conflict.any():
        long_sig = long_sig & ~conflict
        short_sig = short_sig & ~conflict
    return long_sig, short_sig
