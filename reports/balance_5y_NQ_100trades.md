# Balance NY Key-Level Fade - NQ 5Y (100+ Trade Relaxed Variant)

**Generated:** 2026 (local run)  
**Instrument:** NQ (CME E-mini Nasdaq-100), continuous front-month data as provided  
**Window:** 2021-01-03 23:00:00 UTC -> 2025-12-31 21:55:00 UTC (5 years)  
**Execution bars:** 5-minute bars resampled from 1-minute bars (353,711 bars)  
**Data:** local `NQ_ticks_2021_1min.csv.gz` ... `NQ_ticks_2025_1min.csv.gz` (verified: no missing/duplicate timestamps, no bad OHLC, no bad volume; 1m/5m bar data, not true tick footprint/40-range).

## Why this variant
The strict mechanical baseline (ADX 1h/4h < 25, touch 0.25*ATR, entries until 15:00 ET) produced only **29 trades in 5 years** (too few for statistical confidence).  
To satisfy **minimum 100 trades**, the smallest defensible relaxation was applied (core logic unchanged):

| Parameter | Strict baseline | 100+ trade variant |
|---|---:|---:|
| ADX max (1h/4h) | 25 / 25 | **35 / 35** |
| Touch tolerance | 0.25 * ATR | **0.40 * ATR** |
| Entry cut-off (ET) | 15:00 | **15:30** |
| Everything else | same | same |

Unchanged: NY 09:30-10:30 IB/IVB ladder, 4h/1h confirmed pivots + PDH/PDL + ONH/ONL + IBH/IBL, absorption/exhaustion confirmation, stop = level/bar extreme +/- 0.25*ATR buffer, TP = next IVB ladder level, min R:R 1.0, risk 1%/trade, flatten 16:00 ET, Mon-Fri.

## Costs / assumptions
- NQ tick 0.25, $20/point multiplier.
- Commission $2.50/side (modelled as 0.0625 bps of notional) + 1 tick slippage/side on market orders (targets limit, no slippage).
- $100,000 initial capital, 1% risk per trade.

## Full 5-year result (111 trades)
| Metric | Value |
|---|---:|
| Trades | **111** (meets >=100) |
| Win rate | 42.34% |
| Net profit | **$8,186.09** |
| Total return | **+8.19%** |
| Profit factor | **1.13** |
| Expectancy / trade | $73.75 |
| Avg win / avg loss | $1,523.80 / -$991.13 |
| Max drawdown | -10.02% |
| Sharpe (ann.) | 0.29 |
| Sortino (ann.) | 0.33 |
| Avg bars held | 11.0 |
| Total fees | $913.73 |
| Final equity | $108,186.09 |
| Exposure | 0.31% |

Exits: stop_loss 59, take_profit 22, session_close 30.  
By year: 2021=16, 2022=20, 2023=24, 2024=23, 2025=28.  
By side: long 75 (win 42.7%, net +$5,963) / short 36 (win 41.7%, net +$2,223).

## In-sample / Out-of-sample (70/30 chronological)
Split: 2024-07-01 19:20:00 UTC (IS 247,598 bars / OOS 106,113 bars).

| Metric | In-sample | Out-of-sample |
|---|---:|---:|
| Trades | 69 | 42 |
| Win rate | 42.03% | 42.86% |
| Net profit | $1,835.96 | $6,235.65 |
| Total return | +1.84% | **+6.24%** |
| Profit factor | 1.05 | **1.28** |
| Max drawdown | -10.02% | -7.28% |
| Sharpe (ann.) | 0.13 | 0.61 |
| Expectancy / trade | $26.61 | $148.47 |

Verdict (heuristic): **Edge held up out-of-sample** (WFE 340%). OOS is actually stronger than IS, but sample is still moderate (42 OOS trades).

## Monte Carlo (5,000 sims, seed 42, ruin = 50% of starting capital)
Bootstrap = resample trades with replacement (sampling + sequence risk). Shuffle = reorder only (terminal return unchanged).

| Scope | Method | Trades | P(profit) | Median return | 5th pct | 95th pct | Median max DD | 5th pct DD | Ruin |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OOS | bootstrap | 42 | 73.7% | +6.22% | -8.06% | +24.10% | -6.49% | -12.71% | 0.0% |
| OOS | shuffle | 42 | 100.0% | +6.24% | +6.24% | +6.24% | -6.30% | -9.80% | 0.0% |
| IS | bootstrap | 69 | 55.3% | +1.63% | -14.43% | +22.81% | -10.18% | -19.18% | 0.0% |
| IS | shuffle | 69 | 100.0% | +1.84% | +1.84% | +1.84% | -9.89% | -14.63% | 0.0% |
| All | bootstrap | 111 | 70.7% | +7.99% | -14.40% | +36.95% | -11.55% | -21.47% | 0.0% |
| All | shuffle | 111 | 100.0% | +8.19% | +8.19% | +8.19% | -11.12% | -17.06% | 0.0% |

## Cost / slippage sensitivity (full sample, 111 trades)
| Sweep | Setting | Net profit | Return | PF | Max DD |
|---|---|---:|---:|---:|---:|
| Fee | $0/side (0 bps) | $9,149 | +9.15% | 1.145 | -9.80% |
| Fee | ~$1.25/side | $8,667 | +8.67% | 1.137 | -9.91% |
| Fee | ~$2.50/side (base) | $8,186 | +8.19% | 1.129 | -10.02% |
| Fee | ~$5/side | $7,231 | +7.23% | 1.114 | -10.23% |
| Fee | ~$10/side | $5,347 | +5.35% | 1.083 | -10.75% |
| Slippage | 0 tick/side | $10,384 | +10.38% | 1.164 | -9.59% |
| Slippage | 1 tick/side (base) | $8,186 | +8.19% | 1.129 | -10.02% |
| Slippage | 2 ticks/side | $6,086 | +6.09% | 1.096 | -10.43% |
| Slippage | 3 ticks/side | $4,076 | +4.08% | 1.064 | -11.14% |
| Slippage | 4 ticks/side | $2,152 | +2.15% | 1.034 | -11.90% |

## Comparison vs strict baseline (29 trades)
| Metric | Strict (ADX25, touch0.25, to 15:00) | 100+ trade (ADX35, touch0.40, to 15:30) |
|---|---:|---:|
| Trades | 29 | 111 |
| Net return | +12.86% | +8.19% |
| Profit factor | 1.79 | 1.13 |
| Max DD | -7.69% | -10.02% |
| OOS return / PF | +7.92% / 2.88 | +6.24% / 1.28 |
| OOS trades | 10 | 42 |

## Honest interpretation
- The >=100-trade relaxed version **is net positive** (+8.19%, PF 1.13) and remains positive OOS (+6.24%, PF 1.28) with 42 OOS trades - better statistical sample than the 29-trade strict version.
- But the edge is **thin**: expectancy only ~$74/trade, PF 1.13, and 5th-percentile bootstrap (all trades) is **-14.40%** (IS 5th pct -14.43%). It is sensitive to costs/slippage (4 ticks/side drops to +2.15%, PF 1.03).
- Relaxing the rules increased trade count but **diluted edge quality** vs the strict 29-trade version (PF 1.79 -> 1.13). That's the real trade-off.
- This is a **mechanical bar-data proxy** (1m/5m OHLCV+delta, not true tick footprint / 40-range). No roll/fill/queue/commission schedule beyond fixed model. Not proof of discretionary execution.

Artifacts: `reports/nq_balance_100t_*` (trades/metrics/IS/OOS/MC/sensitivity/equity/summary JSON).
