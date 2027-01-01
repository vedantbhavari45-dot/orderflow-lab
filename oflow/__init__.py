"""OrderFlow Lab - orderflow / footprint backtesting engine.

Modules
-------
config    : configuration dataclasses and constants
dataio    : CSV parsing, column mapping, synthetic tick generator
aggregate : tick -> bar aggregation with per-price footprint
indicators: delta/CVD, divergence, imbalance, absorption, profile, VWAP
strategy  : composable orderflow conditions and presets
engine    : bar-replay backtesting engine (entries, exits, costs, sizing)
metrics   : performance statistics
robustness: IS/OOS split, walk-forward analysis, Monte Carlo trade simulation
charts    : Plotly figures used by the Streamlit app
report    : standalone HTML report export
"""

__version__ = "1.1.0"
__all__ = ["__version__"]
