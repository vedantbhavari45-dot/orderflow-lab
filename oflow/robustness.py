"""Robustness tests for orderflow strategies.

Three complementary checks on top of the single full-period backtest:

* **In-sample / out-of-sample split** - run the strategy independently on the
  first part of the bars (in-sample) and on the untouched remainder
  (out-of-sample) and measure how much of the in-sample edge survived.
* **Walk-forward analysis** - roll an optimise-on-train / trade-on-test loop
  across the dataset, choosing one exit parameter on each training window and
  applying it to the following test window. Test windows are contiguous, so
  their results stitch into one out-of-sample equity curve.
* **Monte Carlo simulation** - resample (bootstrap) or shuffle the realised
  trades to estimate the distribution of outcomes: probability of profit,
  return percentiles, drawdown percentiles and risk of ruin.

The module is pure pandas/numpy (no Streamlit) so every piece is unit-testable.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from .config import BacktestConfig
from .engine import BacktestResult, run_backtest
from .metrics import compute_metrics

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MIN_TRAIN_BARS = 20
MIN_TEST_BARS = 10
MIN_SPLIT_BARS = 12

MC_BOOTSTRAP = "bootstrap"
MC_SHUFFLE = "shuffle"
MC_METHODS = {
    MC_BOOTSTRAP: "Bootstrap (resample trades)",
    MC_SHUFFLE: "Shuffle trade order",
}

MC_SCOPE_ALL = "all"
MC_SCOPE_IS = "is"
MC_SCOPE_OOS = "oos"
MC_SCOPES = {
    MC_SCOPE_ALL: "All trades",
    MC_SCOPE_IS: "In-sample trades",
    MC_SCOPE_OOS: "Out-of-sample trades",
}

WF_PARAMS = {
    "sl_value": "Stop loss distance",
    "tp_value": "Take profit distance",
    "trailing_ticks": "Trailing stop (ticks)",
    "max_bars": "Time exit (bars)",
}

WF_OBJECTIVES = {
    "net_profit": "Net profit",
    "profit_factor": "Profit factor",
    "sharpe": "Sharpe",
    "expectancy": "Expectancy / trade",
    "return_dd": "Return / max drawdown",
}


def _normalise_fraction(value: float, lo: float = 0.05, hi: float = 0.95) -> float:
    """Accept a fraction (0.7) or a percentage (70) and clamp it."""
    pct = float(value)
    if pct > 1.0:
        pct /= 100.0
    return float(np.clip(pct, lo, hi))


# ---------------------------------------------------------------------------
# In-sample / out-of-sample split
# ---------------------------------------------------------------------------

def split_point(n_bars: int, is_pct: float = 0.7) -> int:
    """Index of the first out-of-sample bar (both sides keep >= 1 bar)."""
    if n_bars < 2:
        raise ValueError(
            "Need at least 2 bars to split into in-sample and out-of-sample."
        )
    pct = _normalise_fraction(is_pct)
    k = int(round(n_bars * pct))
    return int(np.clip(k, 1, n_bars - 1))


def _wfe_pct(is_return_pct: float, oos_return_pct: float) -> float:
    """Walk-forward efficiency: OOS return as a share of the IS return."""
    if not np.isfinite(is_return_pct) or is_return_pct <= 0:
        return float("nan")
    return float(oos_return_pct / is_return_pct * 100.0)


@dataclass
class SplitResult:
    split_index: int
    split_time: object
    is_bars: pd.DataFrame
    oos_bars: pd.DataFrame
    is_result: BacktestResult
    oos_result: BacktestResult
    is_metrics: dict
    oos_metrics: dict
    is_pct: float = 0.7

    @property
    def summary(self) -> dict:
        is_ret = float(self.is_metrics["total_return_pct"])
        oos_ret = float(self.oos_metrics["total_return_pct"])
        wfe = _wfe_pct(is_ret, oos_ret)
        is_net = float(self.is_metrics["net_profit"])
        oos_net = float(self.oos_metrics["net_profit"])
        is_pf = float(self.is_metrics["profit_factor"])
        oos_pf = float(self.oos_metrics["profit_factor"])
        is_trades = int(self.is_metrics["n_trades"])
        oos_trades = int(self.oos_metrics["n_trades"])
        verdict, label, detail = _oos_verdict(
            is_ret, oos_ret, is_net, oos_net, is_pf, oos_pf, wfe,
            is_trades, oos_trades,
        )
        return {
            "is_pct": float(self.is_pct),
            "split_index": int(self.split_index),
            "n_bars": int(len(self.is_bars) + len(self.oos_bars)),
            "is_bars": int(len(self.is_bars)),
            "oos_bars": int(len(self.oos_bars)),
            "split_time": self.split_time,
            "is_return_pct": is_ret,
            "oos_return_pct": oos_ret,
            "is_net_profit": is_net,
            "oos_net_profit": oos_net,
            "wfe_pct": wfe,
            "is_profit_factor": is_pf,
            "oos_profit_factor": oos_pf,
            "is_trades": is_trades,
            "oos_trades": oos_trades,
            "verdict": verdict,
            "verdict_label": label,
            "verdict_detail": detail,
        }


def _oos_verdict(is_ret, oos_ret, is_net, oos_net, is_pf, oos_pf, wfe,
                 is_trades, oos_trades) -> tuple[str, str, str]:
    """Heuristic verdict on whether the edge survived out-of-sample."""
    if is_trades < 3 or oos_trades < 3:
        return (
            "insufficient",
            "Not enough trades for a verdict",
            f"In-sample generated {is_trades} trade(s) and out-of-sample "
            f"{oos_trades} trade(s); aim for at least 3 each (ideally 20+).",
        )
    if is_ret > 0 and oos_net > 0 and oos_pf >= 1.2 and wfe >= 50:
        return (
            "good",
            "Edge held up out-of-sample",
            f"OOS return {oos_ret:+.2f}% vs IS {is_ret:+.2f}% "
            f"(efficiency {wfe:.0f}%), OOS profit factor {oos_pf:.2f}.",
        )
    if oos_net > 0 and is_ret > 0:
        return (
            "mixed",
            "Positive out-of-sample, but weaker",
            f"OOS return {oos_ret:+.2f}% vs IS {is_ret:+.2f}% "
            f"(efficiency {wfe:.0f}%), OOS profit factor {oos_pf:.2f}. "
            "The edge faded - treat with caution.",
        )
    if oos_net > 0:
        return (
            "mixed",
            "OOS profitable, but IS was not",
            f"IS return {is_ret:+.2f}% vs OOS {oos_ret:+.2f}%. A gain that "
            "only appears out-of-sample may be luck or a regime change.",
        )
    return (
        "poor",
        "Edge did not survive out-of-sample",
        f"IS return {is_ret:+.2f}% vs OOS {oos_ret:+.2f}% "
        f"({oos_trades} OOS trades, profit factor {oos_pf:.2f}).",
    )


def run_split(
    bars: pd.DataFrame,
    long_signal,
    short_signal,
    config: BacktestConfig,
    is_pct: float = 0.7,
) -> SplitResult:
    """Run the same strategy/config on IS and OOS segments independently."""
    n = len(bars)
    k = split_point(n, is_pct)
    long_arr = np.asarray(long_signal, dtype=bool)
    short_arr = np.asarray(short_signal, dtype=bool)
    if len(long_arr) != n or len(short_arr) != n:
        raise ValueError("Signal length does not match bars length.")

    is_bars = bars.iloc[:k].reset_index(drop=True)
    oos_bars = bars.iloc[k:].reset_index(drop=True)
    is_result = run_backtest(is_bars, long_arr[:k], short_arr[:k], config)
    oos_result = run_backtest(oos_bars, long_arr[k:], short_arr[k:], config)
    is_metrics = compute_metrics(is_result.trades, is_result.equity, config, is_bars)
    oos_metrics = compute_metrics(
        oos_result.trades, oos_result.equity, config, oos_bars
    )
    split_time = bars["start_time"].iloc[k] if "start_time" in bars.columns else None
    return SplitResult(
        split_index=k,
        split_time=split_time,
        is_bars=is_bars,
        oos_bars=oos_bars,
        is_result=is_result,
        oos_result=oos_result,
        is_metrics=is_metrics,
        oos_metrics=oos_metrics,
        is_pct=_normalise_fraction(is_pct),
    )

# ---------------------------------------------------------------------------
# Walk-forward analysis
# ---------------------------------------------------------------------------

def walk_forward_windows(
    n_bars: int,
    n_windows: int = 4,
    test_pct: float = 0.3,
    anchored: bool = False,
    min_train: int = MIN_TRAIN_BARS,
    min_test: int = MIN_TEST_BARS,
) -> list[dict]:
    """Build contiguous, non-overlapping out-of-sample test windows.

    Each window owns a test block sized so that ``n_windows`` blocks plus the
    training history fit inside ``n_bars``.  Training data is either the fixed
    window immediately before the test block (rolling) or everything from bar 0
    up to the test block (anchored / expanding).
    """
    if n_bars < 2:
        raise ValueError("Not enough bars for walk-forward analysis.")
    n_windows = int(n_windows)
    if n_windows < 1:
        raise ValueError("Need at least one walk-forward window.")
    pct = float(test_pct)
    if pct > 1.0:
        pct /= 100.0
    if not 0.05 <= pct <= 0.95:
        raise ValueError("Test share must be between 5% and 95%.")

    # V = test length, total bars = V * (n_windows + (1 - pct) / pct)
    test_len = int(n_bars / (n_windows + (1.0 / pct - 1.0)))
    train_len = int(round(test_len * (1.0 - pct) / pct))
    if test_len < min_test or train_len < min_train:
        # Bars needed so both the training and test minimums can be met.
        need = max(
            int(np.ceil(min_test * (n_windows + (1.0 / pct - 1.0)))),
            int(np.ceil(min_train * (1.0 / (1.0 - pct))
                        + min_test * n_windows)),
        )
        raise ValueError(
            f"Not enough bars ({n_bars}) for {n_windows} window(s) with a "
            f"{pct * 100:.0f}% test share: each test segment would have "
            f"{test_len} bars (need >= {min_test}) and training {train_len} "
            f"bars (need >= {min_train}). Use fewer windows, a larger test "
            f"share, or more data (roughly {need}+ bars)."
        )

    windows: list[dict] = []
    for w in range(n_windows):
        test_end = n_bars - (n_windows - 1 - w) * test_len
        test_start = test_end - test_len
        train_end = test_start
        train_start = 0 if anchored else max(0, train_end - train_len)
        windows.append({
            "window": w + 1,
            "train_start": int(train_start),
            "train_end": int(train_end),
            "test_start": int(test_start),
            "test_end": int(test_end),
        })
    return windows


def _objective_score(metrics: dict, trades: pd.DataFrame | None,
                     objective: str) -> float:
    """Score a training run; configs that never trade rank last."""
    n = int(metrics.get("n_trades", 0))
    if n <= 0:
        return float("-inf")
    if objective == "net_profit":
        return float(metrics["net_profit"])
    if objective == "profit_factor":
        pnl = (
            pd.to_numeric(trades["net_pnl"], errors="coerce").fillna(0.0)
            if trades is not None and not trades.empty
            else pd.Series(dtype=float)
        )
        gross_profit = float(pnl[pnl > 0].sum())
        gross_loss = abs(float(pnl[pnl <= 0].sum()))
        if gross_loss <= 0:
            return 1e6 + gross_profit if gross_profit > 0 else 1e6
        return gross_profit / gross_loss
    if objective == "sharpe":
        return float(metrics["sharpe"])
    if objective == "expectancy":
        return float(metrics["expectancy"])
    if objective == "return_dd":
        ret = float(metrics["total_return_pct"])
        dd = abs(float(metrics["max_drawdown_pct"]))
        return ret / dd if dd > 1e-12 else ret
    raise ValueError(f"Unknown walk-forward objective: {objective}")


def _clean_grid(param: str, grid) -> tuple:
    """Validate and normalise candidate parameter values."""
    if param not in WF_PARAMS:
        raise ValueError(f"Unknown walk-forward parameter: {param}")
    values = []
    for raw in grid:
        try:
            v = float(raw)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(v):
            continue
        if param == "max_bars":
            v = int(round(max(v, 0.0)))
        else:
            if v < 0:
                continue
            if param in ("sl_value", "tp_value") and v <= 0:
                continue
            v = float(round(v, 6))
        values.append(v)
    unique = sorted(set(values))
    if not unique:
        if param in ("sl_value", "tp_value"):
            raise ValueError("Grid needs at least one positive value.")
        raise ValueError("Grid needs at least one non-negative value.")
    return tuple(unique)


@dataclass
class WalkForwardResult:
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


def walk_forward(
    bars: pd.DataFrame,
    long_signal,
    short_signal,
    config: BacktestConfig,
    *,
    n_windows: int = 4,
    test_pct: float = 0.3,
    anchored: bool = False,
    param: str = "sl_value",
    grid=(15, 20, 25, 30, 35),
    objective: str = "net_profit",
) -> WalkForwardResult:
    """Optimise one exit parameter on each training window, trade the test."""
    if objective not in WF_OBJECTIVES:
        raise ValueError(f"Unknown walk-forward objective: {objective}")
    grid = _clean_grid(param, grid)
    n = len(bars)
    long_arr = np.asarray(long_signal, dtype=bool)
    short_arr = np.asarray(short_signal, dtype=bool)
    if len(long_arr) != n or len(short_arr) != n:
        raise ValueError("Signal length does not match bars length.")

    windows = walk_forward_windows(
        n, n_windows=n_windows, test_pct=test_pct, anchored=anchored
    )
    initial_capital = float(config.initial_capital)
    capital = initial_capital
    window_rows: list[dict] = []
    trade_frames: list[pd.DataFrame] = []
    equity_frames: list[pd.DataFrame] = []
    warnings: list[str] = []

    times = bars["start_time"] if "start_time" in bars.columns else None
    for spec in windows:
        w = spec["window"]
        tr_s, tr_e = spec["train_start"], spec["train_end"]
        te_s, te_e = spec["test_start"], spec["test_end"]
        train_bars = bars.iloc[tr_s:tr_e].reset_index(drop=True)
        test_bars = bars.iloc[te_s:te_e].reset_index(drop=True)

        best_g = None
        best_score = float("-inf")
        best_train_metrics: dict | None = None
        for g in grid:
            cfg_g = replace(config, **{param: g})
            res = run_backtest(
                train_bars, long_arr[tr_s:tr_e], short_arr[tr_s:tr_e], cfg_g
            )
            m = compute_metrics(res.trades, res.equity, cfg_g, train_bars)
            score = _objective_score(m, res.trades, objective)
            if score > best_score:
                best_score = score
                best_g = g
                best_train_metrics = m
        if best_g is None:
            # Every candidate produced no trades: keep the first grid value.
            best_g = grid[0]
            cfg_g = replace(config, **{param: best_g})
            res = run_backtest(
                train_bars, long_arr[tr_s:tr_e], short_arr[tr_s:tr_e], cfg_g
            )
            best_train_metrics = compute_metrics(
                res.trades, res.equity, cfg_g, train_bars
            )
            warnings.append(
                f"Window {w}: no grid value produced training trades; "
                f"kept {param}={best_g}."
            )
        train_m = best_train_metrics

        # Trade the untouched test window with the chosen parameter and
        # compound capital across windows.
        test_cfg = replace(config, initial_capital=capital, **{param: best_g})
        test_res = run_backtest(
            test_bars, long_arr[te_s:te_e], short_arr[te_s:te_e], test_cfg
        )
        test_m = compute_metrics(test_res.trades, test_res.equity, test_cfg, test_bars)

        if test_res.has_trades:
            t = test_res.trades.copy()
            t["entry_bar"] = t["entry_bar"].astype(int) + te_s
            t["exit_bar"] = t["exit_bar"].astype(int) + te_s
            t["window"] = int(w)
            t["param_value"] = best_g
            trade_frames.append(t)
        if not test_res.equity.empty:
            eq = test_res.equity.copy()
            eq["window"] = int(w)
            equity_frames.append(eq)
            capital = float(eq["equity"].iloc[-1])

        is_ret = float(train_m["total_return_pct"])
        oos_ret = float(test_m["total_return_pct"])
        window_rows.append({
            "window": int(w),
            "train_start": times.iloc[tr_s] if times is not None else tr_s,
            "train_end": times.iloc[tr_e - 1] if times is not None else tr_e - 1,
            "test_start": times.iloc[te_s] if times is not None else te_s,
            "test_end": times.iloc[te_e - 1] if times is not None else te_e - 1,
            "train_bars": int(tr_e - tr_s),
            "test_bars": int(te_e - te_s),
            "param_value": best_g,
            "train_score": best_score,
            "is_return_pct": is_ret,
            "is_net_profit": float(train_m["net_profit"]),
            "is_trades": int(train_m["n_trades"]),
            "is_profit_factor": float(train_m["profit_factor"]),
            "is_max_dd_pct": float(train_m["max_drawdown_pct"]),
            "oos_return_pct": oos_ret,
            "oos_net_profit": float(test_m["net_profit"]),
            "oos_trades": int(test_m["n_trades"]),
            "oos_profit_factor": float(test_m["profit_factor"]),
            "oos_max_dd_pct": float(test_m["max_drawdown_pct"]),
            "wfe_pct": _wfe_pct(is_ret, oos_ret),
        })

    windows_df = pd.DataFrame(window_rows)

    if equity_frames:
        stitched_equity = pd.concat(equity_frames, ignore_index=True)
        stitched_equity["drawdown"] = (
            stitched_equity["equity"] / stitched_equity["equity"].cummax() - 1.0
        )
        first_close = float(stitched_equity["close"].iloc[0])
        if first_close:
            stitched_equity["benchmark"] = (
                initial_capital * stitched_equity["close"] / first_close
            )
        else:
            stitched_equity["benchmark"] = initial_capital
    else:
        stitched_equity = pd.DataFrame(
            columns=["bar_id", "time", "equity", "cash", "position", "close",
                     "window", "drawdown", "benchmark"]
        )

    if trade_frames:
        stitched_trades = pd.concat(trade_frames, ignore_index=True)
        stitched_trades["trade_id"] = np.arange(1, len(stitched_trades) + 1)
    else:
        stitched_trades = pd.DataFrame(columns=["trade_id", "window", "param_value"])

    wf_config = replace(config, initial_capital=initial_capital)
    wf_metrics = compute_metrics(stitched_trades, stitched_equity, wf_config, None)

    oos_returns = windows_df["oos_return_pct"].astype(float)
    is_returns = windows_df["is_return_pct"].astype(float)
    if float(is_returns.mean()) > 0:
        overall_wfe = float(oos_returns.mean() / is_returns.mean() * 100.0)
    else:
        overall_wfe = float("nan")
    profitable_pct = float((windows_df["oos_net_profit"] > 0).mean() * 100.0)
    counts = windows_df["param_value"].map(lambda v: round(float(v), 6)).value_counts()
    stability_pct = float(counts.iloc[0] / len(windows_df) * 100.0) if len(counts) else 0.0
    if stitched_trades.empty:
        warnings.append("Walk-forward test windows produced no trades.")

    return WalkForwardResult(
        windows=windows_df,
        trades=stitched_trades,
        equity=stitched_equity,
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
        param_stability_pct=stability_pct,
        warnings=warnings,
    )

# ---------------------------------------------------------------------------
# Monte Carlo simulation over realised trades
# ---------------------------------------------------------------------------

@dataclass
class MonteCarloResult:
    method: str
    n_sims: int
    n_trades: int
    seed: int
    initial_capital: float
    ruin_pct: float
    percentiles: pd.DataFrame
    sample_paths: np.ndarray
    observed_equity: np.ndarray
    final_equity: np.ndarray
    total_return_pct: np.ndarray
    max_dd_pct: np.ndarray
    stats: dict


def _max_drawdown_pct(equity: np.ndarray) -> np.ndarray:
    """Max drawdown in percent for a 1-D or 2-D array of equity paths."""
    running_max = np.maximum.accumulate(equity, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        dd = np.where(running_max > 0, equity / running_max - 1.0, 0.0)
    return dd.min(axis=-1) * 100.0


def monte_carlo_trades(
    trades: pd.DataFrame,
    initial_capital: float = 100_000.0,
    *,
    n_sims: int = 1_000,
    method: str = MC_BOOTSTRAP,
    seed: int = 42,
    ruin_pct: float = 50.0,
) -> MonteCarloResult:
    """Resample or shuffle realised trades to build an outcome distribution.

    Each trade is converted to its return on equity at entry
    (``net_pnl / equity_before_trade``) and compounded, so the model respects
    compounding under both fixed and risk-based sizing.  The observed trade
    order reproduces the realised per-trade equity curve exactly.
    """
    if method not in MC_METHODS:
        raise ValueError(f"Unknown Monte Carlo method: {method}")
    if trades is None or len(trades) == 0 or "net_pnl" not in trades.columns:
        raise ValueError("Monte Carlo needs at least one closed trade.")
    initial_capital = float(initial_capital)
    if not np.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("Initial capital must be positive.")
    n_sims = int(n_sims)
    if n_sims < 1:
        raise ValueError("Need at least one simulation.")
    if not 0.0 < float(ruin_pct) < 100.0:
        raise ValueError("Ruin threshold must be between 0% and 100%.")

    pnl = pd.to_numeric(trades["net_pnl"], errors="coerce").fillna(0.0)
    pnl = pnl.to_numpy(dtype=float)
    n_trades = int(len(pnl))
    equity_before = initial_capital + np.concatenate(([0.0], np.cumsum(pnl)[:-1]))
    with np.errstate(divide="ignore", invalid="ignore"):
        returns = np.where(equity_before > 0, pnl / equity_before, 0.0)
    # A single trade cannot lose more than 100% of equity in the model.
    returns = np.clip(returns, -1.0, None)

    observed_equity = np.concatenate(
        ([initial_capital], initial_capital * np.cumprod(1.0 + returns))
    )
    observed_final = float(observed_equity[-1])
    observed_return_pct = (observed_final / initial_capital - 1.0) * 100.0
    observed_max_dd_pct = float(_max_drawdown_pct(observed_equity))

    rng = np.random.default_rng(int(seed))
    if method == MC_BOOTSTRAP:
        indices = rng.integers(0, n_trades, size=(n_sims, n_trades))
    else:  # shuffle: every simulation is a random permutation of the trades
        indices = np.argsort(rng.random((n_sims, n_trades)), axis=1)
    factors = np.maximum(1.0 + returns[indices], 0.0)
    paths = initial_capital * np.cumprod(factors, axis=1)
    equity_paths = np.concatenate(
        (np.full((n_sims, 1), initial_capital), paths), axis=1
    )

    max_dd = _max_drawdown_pct(equity_paths)
    final_equity = equity_paths[:, -1]
    total_return_pct = (final_equity / initial_capital - 1.0) * 100.0
    min_equity = equity_paths.min(axis=1)
    ruin_threshold = initial_capital * float(ruin_pct) / 100.0

    levels = (5, 25, 50, 75, 95)
    pct_matrix = np.percentile(equity_paths, levels, axis=0)
    percentiles = pd.DataFrame(
        pct_matrix.T, columns=[f"p{lv}" for lv in levels]
    )
    percentiles["mean"] = equity_paths.mean(axis=0)
    percentiles.index.name = "trade"

    n_show = min(n_sims, 80)
    show_idx = np.unique(np.linspace(0, n_sims - 1, n_show).astype(int))
    sample_paths = equity_paths[show_idx]

    stats = {
        "n_trades": n_trades,
        "n_sims": n_sims,
        "method": method,
        "seed": int(seed),
        "initial_capital": initial_capital,
        "ruin_pct": float(ruin_pct),
        "ruin_threshold": float(ruin_threshold),
        "prob_profit_pct": float((final_equity > initial_capital).mean() * 100.0),
        "median_return_pct": float(np.median(total_return_pct)),
        "mean_return_pct": float(total_return_pct.mean()),
        "p5_return_pct": float(np.percentile(total_return_pct, 5)),
        "p95_return_pct": float(np.percentile(total_return_pct, 95)),
        "median_final_equity": float(np.median(final_equity)),
        "p5_final_equity": float(np.percentile(final_equity, 5)),
        "p95_final_equity": float(np.percentile(final_equity, 95)),
        "median_max_dd_pct": float(np.median(max_dd)),
        "p5_max_dd_pct": float(np.percentile(max_dd, 5)),
        "p95_max_dd_pct": float(np.percentile(max_dd, 95)),
        "prob_dd_worse_than_observed_pct": float(
            (max_dd < observed_max_dd_pct - 1e-12).mean() * 100.0
        ),
        "ruin_prob_pct": float((min_equity <= ruin_threshold).mean() * 100.0),
        "observed_final_equity": observed_final,
        "observed_return_pct": float(observed_return_pct),
        "observed_max_dd_pct": observed_max_dd_pct,
    }

    return MonteCarloResult(
        method=method,
        n_sims=n_sims,
        n_trades=n_trades,
        seed=int(seed),
        initial_capital=initial_capital,
        ruin_pct=float(ruin_pct),
        percentiles=percentiles,
        sample_paths=sample_paths,
        observed_equity=observed_equity,
        final_equity=final_equity,
        total_return_pct=total_return_pct,
        max_dd_pct=max_dd,
        stats=stats,
    )
