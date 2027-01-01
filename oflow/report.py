"""Standalone HTML backtest report."""

from __future__ import annotations

import html
from datetime import datetime

import pandas as pd
import plotly.io as pio

from .metrics import format_metric


def _metric_cards(metrics: dict) -> str:
    cards = [
        ("Net profit", format_metric(metrics["net_profit"], "money"),
         format_metric(metrics["total_return_pct"], "pct")),
        ("Final equity", format_metric(metrics["final_equity"], "money"), None),
        ("Win rate", format_metric(metrics["win_rate_pct"], "pct_plain"),
         f"{metrics['n_trades']} trades"),
        ("Profit factor", format_metric(metrics["profit_factor"], "num2"), None),
        ("Max drawdown", format_metric(metrics["max_drawdown_pct"], "pct"), None),
        ("Sharpe (ann.)", format_metric(metrics["sharpe"], "num2"), None),
        ("Expectancy / trade", format_metric(metrics["expectancy"], "money2"), None),
        ("Buy & hold", format_metric(metrics["benchmark_return_pct"], "pct"), None),
    ]
    out = ['<div class="cards">']
    for label, value, sub in cards:
        sub_html = f'<div class="sub">{html.escape(sub)}</div>' if sub else ""
        out.append(
            f'<div class="card"><div class="label">{html.escape(label)}</div>'
            f'<div class="value">{html.escape(value)}</div>{sub_html}</div>'
        )
    out.append("</div>")
    return "".join(out)


def _params_table(param_rows: list[tuple[str, str]]) -> str:
    rows = "".join(
        f"<tr><th>{html.escape(k)}</th><td>{html.escape(str(v))}</td></tr>"
        for k, v in param_rows
    )
    return f'<table class="params"><tbody>{rows}</tbody></table>'


def build_html_report(
    title: str,
    subtitle: str,
    metrics: dict,
    param_rows: list[tuple[str, str]],
    figures: list[tuple[str, object]],
    trades: pd.DataFrame | None = None,
    max_trade_rows: int = 500,
) -> str:
    """Return a complete, self-contained HTML report string."""
    fig_html: list[str] = []
    for idx, (heading, fig) in enumerate(figures):
        if fig is None:
            continue
        inner = pio.to_html(
            fig,
            include_plotlyjs=True if idx == 0 else False,
            full_html=False,
            config={"displaylogo": False, "responsive": True},
        )
        fig_html.append(
            f'<section><h2>{html.escape(heading)}</h2>{inner}</section>'
        )

    trades_html = ""
    if trades is not None and not trades.empty:
        show = trades.head(max_trade_rows).copy()
        for col in ("entry_time", "exit_time"):
            if col in show:
                show[col] = pd.to_datetime(show[col]).dt.strftime("%Y-%m-%d %H:%M")
        for col in ("entry_price", "exit_price", "gross_pnl", "fees",
                    "net_pnl", "return_pct", "mfe_price", "mae_price"):
            if col in show:
                show[col] = show[col].map(
                    lambda v: f"{v:,.2f}" if pd.notna(v) else ""
                )
        table = show.to_html(index=False, escape=True, classes="trades",
                             border=0)
        note = ""
        if len(trades) > max_trade_rows:
            note = (f"<p class='note'>Showing first {max_trade_rows} of "
                    f"{len(trades)} trades. Download the CSV for the full log.</p>")
        trades_html = f"<section><h2>Trades</h2>{note}{table}</section>"

    generated = datetime.now().strftime("%Y-%m-%d %H:%M")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{html.escape(title)}</title>
<style>
  :root {{ color-scheme: light; }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif;
         margin: 0; background: #f4f6fa; color: #1c2333; }}
  header {{ background: #101828; color: #fff; padding: 28px 40px; }}
  header h1 {{ margin: 0 0 6px; font-size: 26px; }}
  header p {{ margin: 0; color: #b8c0d0; }}
  main {{ max-width: 1280px; margin: 0 auto; padding: 28px 24px 60px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
            gap: 14px; margin-bottom: 26px; }}
  .card {{ background: #fff; border: 1px solid #e4e8f0; border-radius: 12px;
           padding: 16px 18px; }}
  .card .label {{ font-size: 12px; text-transform: uppercase; letter-spacing: .04em;
                  color: #667085; margin-bottom: 6px; }}
  .card .value {{ font-size: 22px; font-weight: 700; }}
  .card .sub {{ font-size: 12px; color: #667085; margin-top: 4px; }}
  section {{ background: #fff; border: 1px solid #e4e8f0; border-radius: 12px;
             padding: 18px 20px; margin-bottom: 22px; }}
  section h2 {{ margin: 0 0 14px; font-size: 18px; }}
  .params {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
  .params th {{ text-align: left; color: #667085; font-weight: 600; width: 320px;
                padding: 6px 10px; border-bottom: 1px solid #eef1f6; }}
  .params td {{ padding: 6px 10px; border-bottom: 1px solid #eef1f6; }}
  table.trades {{ border-collapse: collapse; width: 100%; font-size: 12px; }}
  table.trades th {{ position: sticky; top: 0; background: #f0f3f9; text-align: left;
                    padding: 8px 10px; white-space: nowrap; }}
  table.trades td {{ padding: 6px 10px; border-bottom: 1px solid #eef1f6; white-space: nowrap; }}
  .note {{ color: #667085; font-size: 12px; }}
  footer {{ text-align: center; color: #98a2b3; font-size: 12px; padding: 20px; }}
</style>
</head>
<body>
<header>
  <h1>{html.escape(title)}</h1>
  <p>{html.escape(subtitle)} &middot; Generated {generated}</p>
</header>
<main>
  {_metric_cards(metrics)}
  <section><h2>Run configuration</h2>{_params_table(param_rows)}</section>
  {''.join(fig_html)}
  {trades_html}
</main>
<footer>OrderFlow Lab &middot; Synthetic/historical data backtest &middot; Not investment advice.</footer>
</body>
</html>"""
