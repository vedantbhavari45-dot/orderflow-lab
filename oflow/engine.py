"""Bar-replay backtesting engine for orderflow strategies.

Execution model (deliberately conservative and explicit)
--------------------------------------------------------
* Signals are read from **closed** bars. Entries and signal-based exits
  (opposite signal) fill at the **next bar's open**, with slippage.
* Protective stop / target orders are resting and fill **intrabar**.
  When both could be hit in one bar, the stop is assumed to fill first.
  A stop is filled at the open when the bar gaps through it; a target
  filled through the open gets the better open price.
* Optional per-bar strategy levels: when the bars table carries
  ``entry_stop`` / ``entry_target`` columns, a valid level on the correct
  side of the fill price replaces the fixed tick/percent stop or target
  for that trade (risk sizing then uses that stop distance). An optional
  ``entry_deadline`` column forces a close at that bar's close
  (``session_close``), e.g. flattening before the session bell.
* Time exits and end-of-data exits fill at the bar close.
* One position at a time; an opposite signal may optionally reverse it.
* PnL uses a contract multiplier and fees are charged per side on notional.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import BacktestConfig, SIZE_RISK


@dataclass
class Position:
    direction: int
    qty: float
    entry_price: float
    entry_bar: int
    entry_time: object
    stop: float | None
    target: float | None
    extreme: float
    entry_fee: float
    mfe: float = 0.0   # max favourable excursion, price units
    mae: float = 0.0   # max adverse excursion, price units (>= 0 magnitude)
    deadline_bar: int | None = None  # forced close at this bar's close


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    equity: pd.DataFrame
    config: BacktestConfig
    warnings: list[str] = field(default_factory=list)

    @property
    def has_trades(self) -> bool:
        return self.trades is not None and len(self.trades) > 0


_EMPTY_TRADE_COLUMNS = [
    "trade_id", "direction", "entry_time", "entry_bar", "entry_price",
    "exit_time", "exit_bar", "exit_price", "qty", "multiplier",
    "gross_pnl", "fees", "net_pnl", "return_pct", "bars_held",
    "mfe_price", "mae_price", "mfe_ticks", "mae_ticks", "exit_reason",
]


class BacktestEngine:
    def __init__(
        self,
        bars: pd.DataFrame,
        long_signal: pd.Series | np.ndarray,
        short_signal: pd.Series | np.ndarray,
        config: BacktestConfig,
    ):
        self.bars = bars.reset_index(drop=True)
        self.long = np.asarray(long_signal, dtype=bool)
        self.short = np.asarray(short_signal, dtype=bool)
        self.cfg = config
        if len(self.long) != len(self.bars):
            raise ValueError("Signal length does not match bars length.")
        self.warnings: list[str] = []
        self.trades: list[dict] = []
        self.equity_rows: list[dict] = []
        self.cash = float(config.initial_capital)
        self.pos: Position | None = None
        # pending: ("entry", dir, signal_bar) or
        #          ("exit", reason, reverse_dir, signal_bar)
        self.pending: tuple | None = None
        self._trade_id = 0
        self._fallback_warned = False
        self._times_np = None

    # -- sizing -------------------------------------------------------------

    def _size(self, fill_price: float, stop_price: float | None = None) -> float:
        cfg = self.cfg
        if cfg.sizing_mode != SIZE_RISK:
            return float(cfg.fixed_qty)
        if stop_price is not None:
            dist = abs(fill_price - stop_price)
        else:
            dist = cfg.stop_distance(fill_price)
        if dist is None or dist <= 0:
            dist = fill_price * 0.01  # fallback: 1% risk distance
            if not self._fallback_warned:
                self.warnings.append(
                    "Risk sizing needs a stop loss; no SL was set, so a 1% "
                    "price distance was assumed for position sizing."
                )
                self._fallback_warned = True
        risk_amount = max(self.cash, 0.0) * cfg.risk_pct / 100.0
        qty = risk_amount / (dist * cfg.multiplier)
        qty = np.floor(qty * 1e6) / 1e6
        if qty <= 0:
            self.warnings.append(
                "Risk-based size rounded to zero; trade skipped (check "
                "risk %, stop distance and multiplier)."
            )
        return float(qty)

    # -- order handling -----------------------------------------------------

    def _bar_value(self, column: str, i: int) -> float | None:
        """Finite float from an optional per-bar column, else None."""
        if column not in self.bars.columns:
            return None
        try:
            value = float(self.bars[column].iloc[i])
        except (TypeError, ValueError):
            return None
        return value if np.isfinite(value) else None

    def _deadline_bar(self, value) -> int | None:
        """Convert a strategy deadline timestamp into a bar index.

        The deadline is the moment the position must be flat (e.g. 16:00 ET
        session close).  The engine closes at the close of the last bar whose
        *start* is strictly before that moment.  Timestamps keep deadlines
        valid when the bars table is sliced for IS/OOS or walk-forward runs.
        """
        if value is None:
            return None
        try:
            ts = pd.Timestamp(value)
        except (TypeError, ValueError):
            return None
        if pd.isna(ts):
            return None
        if ts.tz is not None:
            ts = ts.tz_convert("UTC").tz_localize(None)
        times = self._times_np
        if times is None or len(times) == 0:
            return None
        target_ns = np.datetime64(ts.to_datetime64()).astype("datetime64[ns]").astype("int64")
        times_ns = times.astype("datetime64[ns]").astype("int64")
        idx = int(np.searchsorted(times_ns, target_ns, side="left")) - 1
        if idx < 0:
            idx = 0
        return min(idx, len(times) - 1)

    def _open(self, i: int, direction: int, raw_open: float,
              signal_i: int | None = None) -> None:
        """Open a position at bar ``i`` from the signal on bar ``signal_i``.

        Optional strategy levels (``entry_stop``, ``entry_target``,
        ``entry_deadline``) are read from the signal bar, because that is the
        closed bar the decision was made on.  A strategy stop / target that is
        already on the wrong side of the fill price (the market gapped through
        the level) cancels the entry instead of silently using the fallback.
        """
        cfg = self.cfg
        slip = cfg.slippage_ticks * cfg.tick_size
        fill = raw_open + direction * slip
        if signal_i is None:
            signal_i = i - 1 if i > 0 else i

        stop_ref = self._bar_value("entry_stop", signal_i)
        if stop_ref is not None:
            if (direction == 1 and stop_ref >= fill) or (
                direction == -1 and stop_ref <= fill
            ):
                return
            stop = stop_ref
        else:
            sd = cfg.stop_distance(fill)
            stop = fill - direction * sd if sd else None

        target_ref = self._bar_value("entry_target", signal_i)
        if target_ref is not None:
            if (direction == 1 and target_ref <= fill) or (
                direction == -1 and target_ref >= fill
            ):
                return
            target = target_ref
        else:
            td = cfg.target_distance(fill)
            target = fill + direction * td if td else None

        qty = self._size(fill, stop)
        if qty <= 0:
            return

        entry_fee = cfg.fee(fill, qty)
        self.cash -= entry_fee

        if cfg.trailing_ticks > 0:
            trail = cfg.trailing_ticks * cfg.tick_size
            trail_stop = fill - direction * trail
            if stop is None:
                stop = trail_stop
            elif direction == 1:
                stop = max(stop, trail_stop)
            else:
                stop = min(stop, trail_stop)

        deadline_raw = None
        if "entry_deadline" in self.bars.columns:
            try:
                deadline_raw = self.bars["entry_deadline"].iloc[signal_i]
            except (IndexError, KeyError):
                deadline_raw = None
        deadline_bar = self._deadline_bar(deadline_raw)

        self.pos = Position(
            direction=direction,
            qty=qty,
            entry_price=fill,
            entry_bar=i,
            entry_time=self.bars["start_time"].iloc[i],
            stop=stop,
            target=target,
            extreme=fill,
            entry_fee=entry_fee,
            deadline_bar=deadline_bar,
        )

    def _close(self, i: int, raw_price: float, reason: str,
               limit: bool = False) -> None:
        pos = self.pos
        if pos is None:
            return
        cfg = self.cfg
        slip = 0.0 if limit else cfg.slippage_ticks * cfg.tick_size
        fill = raw_price - pos.direction * slip

        exit_fee = cfg.fee(fill, pos.qty)
        gross = ((fill - pos.entry_price) * pos.qty
                 * cfg.multiplier * pos.direction)
        net = gross - pos.entry_fee - exit_fee
        self.cash += gross - exit_fee

        notional = pos.entry_price * pos.qty * cfg.multiplier
        self._trade_id += 1
        self.trades.append({
            "trade_id": self._trade_id,
            "direction": "long" if pos.direction == 1 else "short",
            "entry_time": pos.entry_time,
            "entry_bar": pos.entry_bar,
            "entry_price": pos.entry_price,
            "exit_time": self.bars["start_time"].iloc[i],
            "exit_bar": i,
            "exit_price": fill,
            "qty": pos.qty,
            "multiplier": cfg.multiplier,
            "gross_pnl": gross,
            "fees": pos.entry_fee + exit_fee,
            "net_pnl": net,
            "return_pct": (net / notional * 100.0) if notional else 0.0,
            "bars_held": i - pos.entry_bar + 1,
            "mfe_price": pos.mfe,
            "mae_price": pos.mae,
            "mfe_ticks": pos.mfe / cfg.tick_size if cfg.tick_size else np.nan,
            "mae_ticks": pos.mae / cfg.tick_size if cfg.tick_size else np.nan,
            "exit_reason": reason,
        })
        self.pos = None

    def _process_open_orders(self, i: int, open_px: float) -> None:
        if self.pending is None:
            return
        pending = self.pending
        self.pending = None

        if pending[0] == "exit":
            _, reason, reverse_dir, signal_i = pending
            if self.pos is not None:
                self._close(i, open_px, reason)
            if reverse_dir and self.pos is None:
                self._open(i, reverse_dir, open_px, signal_i)
        elif pending[0] == "entry":
            _, direction, signal_i = pending
            if self.pos is None:
                self._open(i, direction, open_px, signal_i)

    def _check_intrabar(self, i: int, o: float, h: float,
                        l: float, c: float) -> None:
        pos = self.pos
        if pos is None:
            return

        # Excursion stats (informational only).
        if pos.direction == 1:
            pos.mfe = max(pos.mfe, h - pos.entry_price)
            pos.mae = max(pos.mae, pos.entry_price - l)
        else:
            pos.mfe = max(pos.mfe, pos.entry_price - l)
            pos.mae = max(pos.mae, h - pos.entry_price)

        # Protective stop (checked before target: conservative same-bar rule).
        if pos.stop is not None:
            if pos.direction == 1:
                hit = l <= pos.stop
                raw = o if o < pos.stop else pos.stop
            else:
                hit = h >= pos.stop
                raw = o if o > pos.stop else pos.stop
            if hit:
                self._close(i, raw, "stop_loss")
                return

        # Profit target (limit order, no slippage).  A gap through the
        # target fills the resting order at the better open price.
        if pos.target is not None:
            if pos.direction == 1 and h >= pos.target:
                raw = o if o > pos.target else pos.target
                self._close(i, raw, "take_profit", limit=True)
                return
            if pos.direction == -1 and l <= pos.target:
                raw = o if o < pos.target else pos.target
                self._close(i, raw, "take_profit", limit=True)
                return

    def _update_trailing(self, h: float, l: float) -> None:
        pos = self.pos
        if pos is None or self.cfg.trailing_ticks <= 0:
            return
        trail = self.cfg.trailing_ticks * self.cfg.tick_size
        if pos.direction == 1:
            pos.extreme = max(pos.extreme, h)
            candidate = pos.extreme - trail
            pos.stop = candidate if pos.stop is None else max(pos.stop, candidate)
        else:
            pos.extreme = min(pos.extreme, l)
            candidate = pos.extreme + trail
            pos.stop = candidate if pos.stop is None else min(pos.stop, candidate)

    def _mark_equity(self, close_px: float) -> float:
        if self.pos is None:
            return self.cash
        unreal = ((close_px - self.pos.entry_price) * self.pos.qty
                  * self.cfg.multiplier * self.pos.direction)
        return self.cash + unreal

    def _process_signals(self, i: int) -> None:
        if self.pos is None:
            if self.long[i] and not self.short[i]:
                self.pending = ("entry", 1, i)
            elif self.short[i] and not self.long[i]:
                self.pending = ("entry", -1, i)
            return

        pos = self.pos
        opposite = ((pos.direction == 1 and self.short[i])
                    or (pos.direction == -1 and self.long[i]))
        if opposite and self.cfg.exit_opposite:
            reverse = -pos.direction if self.cfg.allow_flip else 0
            self.pending = ("exit", "opposite_signal", reverse, i)

    # -- main loop ----------------------------------------------------------

    def run(self) -> BacktestResult:
        bars = self.bars
        if bars.empty:
            return BacktestResult(
                trades=pd.DataFrame(columns=_EMPTY_TRADE_COLUMNS),
                equity=pd.DataFrame(
                    columns=["bar_id", "time", "equity", "cash",
                             "position", "close"]
                ),
                config=self.cfg,
                warnings=["No bars to backtest."],
            )

        o = bars["open"].to_numpy(float)
        h = bars["high"].to_numpy(float)
        l = bars["low"].to_numpy(float)
        c = bars["close"].to_numpy(float)
        times = bars["start_time"]
        n = len(bars)
        t = pd.to_datetime(times)
        if t.dt.tz is not None:
            t = t.dt.tz_convert("UTC").dt.tz_localize(None)
        self._times_np = t.to_numpy()

        for i in range(n):
            self._process_open_orders(i, o[i])

            if self.pos is not None:
                self._check_intrabar(i, o[i], h[i], l[i], c[i])

            # Strategy deadline (e.g. flatten at the session close).
            if (
                self.pos is not None
                and self.pos.deadline_bar is not None
                and i >= self.pos.deadline_bar
            ):
                self._close(i, c[i], "session_close")

            # Time exit at the close of the max-bars bar.
            if self.pos is not None and self.cfg.max_bars > 0:
                held = i - self.pos.entry_bar + 1
                if held >= self.cfg.max_bars:
                    self._close(i, c[i], "time_exit")

            # Trailing stop ratchets from this bar's extreme for next bar.
            self._update_trailing(h[i], l[i])

            # Force-close at the final bar's close.
            if i == n - 1 and self.pos is not None:
                self._close(i, c[i], "end_of_data")

            equity = self._mark_equity(c[i])
            self.equity_rows.append({
                "bar_id": int(bars["bar_id"].iloc[i]) if "bar_id" in bars else i,
                "time": times.iloc[i],
                "equity": equity,
                "cash": self.cash,
                "position": self.pos.direction if self.pos else 0,
                "close": c[i],
            })

            if i < n - 1:
                self._process_signals(i)

        trades_df = (
            pd.DataFrame(self.trades, columns=_EMPTY_TRADE_COLUMNS)
            if self.trades
            else pd.DataFrame(columns=_EMPTY_TRADE_COLUMNS)
        )
        equity_df = pd.DataFrame(self.equity_rows)
        if not equity_df.empty:
            equity_df["benchmark"] = (
                self.cfg.initial_capital
                * equity_df["close"] / equity_df["close"].iloc[0]
            )
            equity_df["drawdown"] = (
                equity_df["equity"] / equity_df["equity"].cummax() - 1.0
            )

        return BacktestResult(
            trades=trades_df,
            equity=equity_df,
            config=self.cfg,
            warnings=self.warnings,
        )


def run_backtest(
    bars: pd.DataFrame,
    long_signal: pd.Series | np.ndarray,
    short_signal: pd.Series | np.ndarray,
    config: BacktestConfig,
) -> BacktestResult:
    """Convenience wrapper around :class:`BacktestEngine`."""
    return BacktestEngine(bars, long_signal, short_signal, config).run()
