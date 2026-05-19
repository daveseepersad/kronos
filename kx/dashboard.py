"""Dashboard renderer.

Reads var/last_forecast.json + trades ledger → writes demo.html with:
  - Plotly chart: blue history + orange MC forecast (mean / 10-90 / min-max)
  - Green ▲ / red ▼ markers for paper fills overlaid on history
  - Cards: last close, upside prob, vol amp, position, realized PnL today,
    last decision, killswitch state.
  - <meta refresh> so the page reloads on its own.
"""
from __future__ import annotations

import json
from pathlib import Path

from kx.config import Config, REPO_ROOT, load_config
from kx.ledger import JsonlLedger
from kx.risk import killswitch_locked

VAR_DIR = REPO_ROOT / "var"
LAST_FC = VAR_DIR / "last_forecast.json"


def _load_fills() -> list[dict]:
    led = JsonlLedger("trades", VAR_DIR / "ledgers" / "trades")
    return [r for r in led.replay() if r.get("event") == "order_filled"]


def _load_last_decision() -> dict:
    led = JsonlLedger("decisions", VAR_DIR / "ledgers" / "decisions")
    last = {}
    for r in led.replay():
        if r.get("event") in ("strategy_decision", "risk_verdict", "tick_skip_killswitch"):
            last = r
    return last


def render_from_state(cfg: Config, out_path: Path | None = None) -> Path:
    if not LAST_FC.exists():
        raise FileNotFoundError(
            f"{LAST_FC} missing — run scripts/run_once.py first."
        )
    data = json.loads(LAST_FC.read_text())
    ctx = data["context"]
    fc = data["forecast"]
    m = data["metrics"]
    pf = data.get("portfolio", {})

    fills = _load_fills()
    last_dec = _load_last_decision()
    ks_locked, ks_reason = killswitch_locked(cfg.risk)

    fill_buys_x = [f["ts_utc"] for f in fills if f["side"] == "buy"]
    fill_buys_y = [float(f["avg_fill_price"]) for f in fills if f["side"] == "buy"]
    fill_sells_x = [f["ts_utc"] for f in fills if f["side"] == "sell"]
    fill_sells_y = [float(f["avg_fill_price"]) for f in fills if f["side"] == "sell"]

    traces = [
        {"x": ctx["timestamps"], "y": ctx["close"], "type": "scatter", "mode": "lines",
         "name": "Historical Price", "line": {"color": "#1f77ff", "width": 1.8}},
        {"x": fc["timestamps"] + fc["timestamps"][::-1],
         "y": fc["max_close"] + fc["min_close"][::-1],
         "type": "scatter", "fill": "toself",
         "fillcolor": "rgba(255,140,0,0.12)", "line": {"color": "rgba(0,0,0,0)"},
         "hoverinfo": "skip", "name": "Forecast Range (min–max)"},
        {"x": fc["timestamps"] + fc["timestamps"][::-1],
         "y": fc["p90_close"] + fc["p10_close"][::-1],
         "type": "scatter", "fill": "toself",
         "fillcolor": "rgba(255,140,0,0.25)", "line": {"color": "rgba(0,0,0,0)"},
         "hoverinfo": "skip", "name": "Forecast 80% Band"},
        {"x": fc["timestamps"], "y": fc["mean_close"], "type": "scatter",
         "mode": "lines", "name": "Forecast (MC mean)",
         "line": {"color": "#ff8c00", "width": 2.2}},
    ]
    if fill_buys_x:
        traces.append({"x": fill_buys_x, "y": fill_buys_y, "type": "scatter",
                       "mode": "markers", "name": "Paper Buy",
                       "marker": {"symbol": "triangle-up", "size": 13, "color": "#2ecc71"}})
    if fill_sells_x:
        traces.append({"x": fill_sells_x, "y": fill_sells_y, "type": "scatter",
                       "mode": "markers", "name": "Paper Sell",
                       "marker": {"symbol": "triangle-down", "size": 13, "color": "#e74c3c"}})
    for p in fc["paths"][:20]:
        traces.append({"x": fc["timestamps"], "y": p, "type": "scatter",
                       "mode": "lines", "line": {"color": "rgba(255,140,0,0.18)", "width": 0.5},
                       "hoverinfo": "skip", "showlegend": False})

    layout = {
        "title": f"{data['symbol']} · {data['interval']} · Kronos-base 24h forecast",
        "xaxis": {"title": "Time (UTC)"}, "yaxis": {"title": "Price (USDT)"},
        "template": "plotly_white", "hovermode": "x unified",
        "legend": {"orientation": "h", "y": -0.18},
        "margin": {"l": 60, "r": 30, "t": 60, "b": 60},
    }

    upside_pct = m["upside_probability_24h"] * 100
    vol_pct = m["volatility_amplification_24h"] * 100
    vol_sign = "+" if vol_pct >= 0 else ""

    position_base = float(pf.get("position_base", "0"))
    notional = position_base * m["last_close"]
    pnl_today = float(pf.get("realized_pnl_today_usd", 0.0))
    avg_entry = float(pf.get("avg_entry_price", 0.0) or 0)

    if ks_locked:
        last_decision_str = f"🚨 KILLSWITCH — {ks_reason}"
        last_decision_cls = "neg"
    elif last_dec.get("event") == "strategy_decision":
        last_decision_str = last_dec.get("reason", "—")
        last_decision_cls = "accent"
    elif last_dec.get("event") == "risk_verdict":
        last_decision_str = f"{last_dec.get('decision')} — {last_dec.get('reason')}"
        last_decision_cls = "muted"
    else:
        last_decision_str = "—"
        last_decision_cls = "muted"

    out_path = out_path or (REPO_ROOT / cfg.runner.dashboard_path)

    html = f"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta http-equiv="refresh" content="60">
<title>invest-kronos · {data['symbol']} live</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root {{ --bg:#0e1117; --panel:#161b22; --ink:#e6edf3; --muted:#8b949e;
    --pos:#2ecc71; --neg:#e74c3c; --accent:#ff8c00; }}
  html,body {{ background:var(--bg); color:var(--ink); margin:0;
    font-family:-apple-system, "Segoe UI", Inter, sans-serif; }}
  .wrap {{ max-width:1180px; margin:0 auto; padding:24px; }}
  h1 {{ margin:0 0 4px; font-size:24px; }}
  .sub {{ color:var(--muted); margin-bottom:18px; font-size:13px; }}
  .cards {{ display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin-bottom:18px; }}
  .card {{ background:var(--panel); border:1px solid #21262d; border-radius:8px;
    padding:14px 16px; }}
  .card h3 {{ margin:0; font-size:11px; letter-spacing:.08em;
    text-transform:uppercase; color:var(--muted); font-weight:500; }}
  .card .val {{ font-size:22px; font-weight:700; margin-top:4px; }}
  .pos {{ color:var(--pos); }} .neg {{ color:var(--neg); }}
  .accent {{ color:var(--accent); }} .muted {{ color:var(--muted); }}
  .banner {{ background:rgba(231,76,60,0.18); color:#fff;
    border:1px solid #e74c3c; padding:10px 16px; border-radius:8px;
    margin-bottom:14px; font-weight:600; }}
  #chart {{ background:white; border-radius:8px; padding:4px; height:600px; }}
  footer {{ color:var(--muted); font-size:12px; margin-top:14px; }}
</style></head><body><div class="wrap">
  {"<div class='banner'>🚨 KILLSWITCH ENGAGED — " + (ks_reason or "") + "</div>" if ks_locked else ""}
  <h1>invest-kronos · {data['symbol']} ({cfg.broker.mode})</h1>
  <div class="sub">Updated {data['generated_at']} · {cfg.runner.lookback}h context →
    {cfg.runner.horizon}h horizon · {cfg.runner.n_samples} MC paths ·
    T={cfg.runner.temperature}, top_p={cfg.runner.top_p}</div>
  <div class="cards">
    <div class="card"><h3>Last Close</h3><div class="val">${m['last_close']:,.2f}</div></div>
    <div class="card"><h3>Upside Prob (24h)</h3>
      <div class="val {'pos' if upside_pct >= 50 else 'neg'}">{upside_pct:.1f}%</div></div>
    <div class="card"><h3>Vol Amp (24h)</h3>
      <div class="val accent">{vol_sign}{vol_pct:.1f}%</div></div>
    <div class="card"><h3>Position</h3>
      <div class="val">{position_base:.6f}</div>
      <div class="sub">≈ ${notional:,.2f}{(' @ $' + format(avg_entry, ',.2f')) if avg_entry else ''}</div></div>
    <div class="card"><h3>Realized PnL today</h3>
      <div class="val {'pos' if pnl_today >= 0 else 'neg'}">${pnl_today:,.2f}</div></div>
    <div class="card" style="grid-column:span 3"><h3>Last Decision</h3>
      <div class="val {last_decision_cls}">{last_decision_str}</div></div>
  </div>
  <div id="chart"></div>
  <footer>
    invest-kronos · paper={cfg.broker.mode!r} · live trades require
    <code>KX_I_UNDERSTAND_REAL_MONEY=yes</code>. Killswitch file:
    <code>{cfg.risk.killswitch_path}</code>.
  </footer>
</div>
<script>
Plotly.newPlot('chart', {json.dumps(traces)}, {json.dumps(layout)},
  {{responsive:true, displaylogo:false}});
</script></body></html>
"""
    out_path.write_text(html)
    return out_path


def main() -> None:
    cfg = load_config()
    p = render_from_state(cfg)
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
