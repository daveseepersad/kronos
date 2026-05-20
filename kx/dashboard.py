"""Dashboard renderer.

Reads var/last_forecast.json + var/forecasts/*.json + trades ledger →
writes demo.html with:

  - Plotly chart, freely zoomable / pannable, with built-in range selectors
    (6h, 24h, 3d, 7d, max) and a range-slider beneath the price.
  - Blue historical price (closed candles).
  - Orange current 24h forecast: dashed mean + p10/p90 band + min/max
    envelope + faint individual MC paths.
  - For every past forecast we have on disk, an overlay (mean only)
    rendered grey-translucent, with a single hidden legend entry
    ("Past forecasts") that lets you toggle them all on/off.
  - Highlighted overlays for the 3 most recent past forecasts (24h, 48h,
    72h ago) — distinct hues + dashed style — so you can compare what
    Kronos predicted then versus how price actually moved since.
  - Per-past-forecast accuracy stats summarised in a Hit-Rate / MAE / RMSE
    card derived from the realized closes that have since printed.
  - Green ▲ / red ▼ fill markers for paper trades.
  - Headline cards: last close, upside prob, vol amp, position, realized
    PnL today, last decision; killswitch banner if engaged.
  - <meta refresh> so the page reloads itself.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

from kx.config import Config, REPO_ROOT, load_config
from kx.ledger import JsonlLedger
from kx.risk import killswitch_locked

VAR_DIR = REPO_ROOT / "var"
LAST_FC = VAR_DIR / "last_forecast.json"
ARCHIVE_DIR = VAR_DIR / "forecasts"


# ---------------------------------------------------------------------------
# Ledger helpers
# ---------------------------------------------------------------------------

def _load_fills() -> list[dict]:
    led = JsonlLedger("trades", VAR_DIR / "ledgers" / "trades")
    return [r for r in led.replay() if r.get("event") == "order_filled"]


def _load_last_decision() -> dict:
    led = JsonlLedger("decisions", VAR_DIR / "ledgers" / "decisions")
    last: dict = {}
    for r in led.replay():
        if r.get("event") in ("strategy_decision", "risk_verdict", "tick_skip_killswitch"):
            last = r
    return last


def _load_past_forecasts(current_anchor_iso: str) -> list[dict]:
    """Return all archived forecasts strictly older than the current one,
    sorted oldest→newest. The currently-displayed forecast lives in
    `last_forecast.json` and is rendered separately; we exclude it here so
    it isn't double-drawn.
    """
    if not ARCHIVE_DIR.exists():
        return []
    snaps: list[dict] = []
    for p in sorted(ARCHIVE_DIR.glob("*.json")):
        try:
            s = json.loads(p.read_text())
        except Exception:
            continue
        if s.get("anchor_ts_utc") == current_anchor_iso:
            continue
        snaps.append(s)
    return snaps


# ---------------------------------------------------------------------------
# Accuracy stats: score each past forecast against the realized close path.
# ---------------------------------------------------------------------------

def _accuracy_stats(past: list[dict], ctx_ts: list[str], ctx_close: list[float]
                    ) -> tuple[list[dict], dict]:
    """For each past forecast, align its predicted timestamps with the
    realized history we now have. Returns per-forecast records plus an
    aggregate dict.
    """
    realized = dict(zip(ctx_ts, ctx_close))

    per: list[dict] = []
    abs_errs: list[float] = []
    sq_errs: list[float] = []
    direction_hits = 0
    direction_n = 0
    cov_n = 0       # how many points fell inside [p10, p90]
    cov_d = 0       # denominator for coverage

    for s in past:
        anchor_ts = s.get("anchor_ts_utc")
        anchor_px = realized.get(anchor_ts)
        if anchor_px is None:
            # If we can't pin the anchor against realized history, skip stats
            # but still keep the chart overlay.
            per.append({**s, "anchor_realized": None, "n_matched": 0,
                        "mae": None, "rmse": None,
                        "direction_hit": None, "coverage_pct": None})
            continue

        matched = []
        for ts, mean, p10, p90 in zip(
            s.get("forecast_timestamps", []),
            s.get("mean_close", []),
            s.get("p10_close", []),
            s.get("p90_close", []),
        ):
            rp = realized.get(ts)
            if rp is None:
                continue
            matched.append((ts, mean, p10, p90, rp))

        if not matched:
            per.append({**s, "anchor_realized": anchor_px, "n_matched": 0,
                        "mae": None, "rmse": None,
                        "direction_hit": None, "coverage_pct": None})
            continue

        local_abs = [abs(rp - mn) for (_, mn, _, _, rp) in matched]
        local_sq = [(rp - mn) ** 2 for (_, mn, _, _, rp) in matched]
        terminal_pred = matched[-1][1]
        terminal_real = matched[-1][4]
        pred_dir = 1 if terminal_pred > anchor_px else -1
        real_dir = 1 if terminal_real > anchor_px else -1
        hit = pred_dir == real_dir
        inside = sum(1 for (_, _, lo, hi, rp) in matched if lo <= rp <= hi)

        per.append({
            **s,
            "anchor_realized": anchor_px,
            "n_matched": len(matched),
            "mae": sum(local_abs) / len(local_abs),
            "rmse": math.sqrt(sum(local_sq) / len(local_sq)),
            "direction_hit": hit,
            "coverage_pct": inside / len(matched) * 100,
            "terminal_pred": terminal_pred,
            "terminal_real": terminal_real,
        })
        abs_errs.extend(local_abs)
        sq_errs.extend(local_sq)
        direction_n += 1
        direction_hits += 1 if hit else 0
        cov_n += inside
        cov_d += len(matched)

    agg = {
        "n_forecasts": len([p for p in per if p["n_matched"]]),
        "mae": (sum(abs_errs) / len(abs_errs)) if abs_errs else None,
        "rmse": math.sqrt(sum(sq_errs) / len(sq_errs)) if sq_errs else None,
        "direction_hit_rate": (direction_hits / direction_n) if direction_n else None,
        "p80_coverage": (cov_n / cov_d * 100) if cov_d else None,
    }
    return per, agg


# ---------------------------------------------------------------------------
# Chart trace assembly
# ---------------------------------------------------------------------------

_HIGHLIGHT_HUES = ["#9b59ff", "#06b6d4", "#f97373"]


def _build_traces(data: dict, past_stats: list[dict], current_anchor_iso: str,
                  fills: list[dict]) -> list[dict]:
    ctx = data["context"]
    fc = data["forecast"]
    traces: list[dict] = []

    # Historical price + an anchor marker so it's obvious where "now" is.
    traces.append({
        "x": ctx["timestamps"], "y": ctx["close"],
        "type": "scatter", "mode": "lines",
        "name": "Historical Price",
        "line": {"color": "#1f77ff", "width": 1.8},
        "hovertemplate": "%{x|%Y-%m-%d %H:%M}<br>$%{y:,.2f}<extra></extra>",
    })
    traces.append({
        "x": [current_anchor_iso], "y": [data["metrics"]["last_close"]],
        "type": "scatter", "mode": "markers",
        "name": "Forecast Anchor (now)",
        "marker": {"symbol": "diamond", "size": 11, "color": "#1f77ff",
                   "line": {"color": "white", "width": 2}},
        "hovertemplate": "anchor %{x|%Y-%m-%d %H:%M}<br>$%{y:,.2f}<extra></extra>",
    })

    # Faint overlays for ALL past forecasts (mean only, single legend entry
    # via legendgroup). One global toggle: hide/show every past forecast.
    for i, s in enumerate(past_stats):
        traces.append({
            "x": s["forecast_timestamps"],
            "y": s["mean_close"],
            "type": "scatter", "mode": "lines",
            "line": {"color": "rgba(140,140,160,0.35)", "width": 1.0, "dash": "dot"},
            "name": "Past forecasts",
            "legendgroup": "past_all",
            "showlegend": (i == 0),
            "hovertemplate": (
                f"past forecast @ {s['anchor_ts_utc'][:16]}<br>"
                "→ %{x|%Y-%m-%d %H:%M}: $%{y:,.2f}<extra></extra>"
            ),
        })

    # Highlight the 3 most-recent past forecasts in distinct hues. These have
    # their own legend entries so you can toggle them individually.
    highlights = list(reversed(past_stats[-3:])) if len(past_stats) else []
    for i, s in enumerate(highlights):
        color = _HIGHLIGHT_HUES[i % len(_HIGHLIGHT_HUES)]
        anchor = s["anchor_ts_utc"][:16].replace("T", " ")
        mae_txt = f" MAE ${s['mae']:,.0f}" if s.get("mae") is not None else ""
        hit_txt = (
            (" ✓dir" if s.get("direction_hit") else " ✗dir")
            if s.get("direction_hit") is not None else ""
        )
        traces.append({
            "x": s["forecast_timestamps"],
            "y": s["mean_close"],
            "type": "scatter", "mode": "lines",
            "line": {"color": color, "width": 1.8, "dash": "dash"},
            "name": f"Past @ {anchor}{mae_txt}{hit_txt}",
            "hovertemplate": (
                "%{x|%Y-%m-%d %H:%M}<br>$%{y:,.2f}<extra></extra>"
            ),
        })
        # Anchor dot.
        traces.append({
            "x": [s["anchor_ts_utc"]],
            "y": [s.get("anchor_realized") or s["last_close"]],
            "type": "scatter", "mode": "markers",
            "marker": {"symbol": "circle", "size": 7, "color": color,
                       "line": {"color": "white", "width": 1.5}},
            "showlegend": False, "hoverinfo": "skip",
        })

    # Current forecast: full envelope + 80% band + dashed mean + faint MC paths.
    traces.append({
        "x": fc["timestamps"] + fc["timestamps"][::-1],
        "y": fc["max_close"] + fc["min_close"][::-1],
        "type": "scatter", "fill": "toself",
        "fillcolor": "rgba(255,140,0,0.10)", "line": {"color": "rgba(0,0,0,0)"},
        "hoverinfo": "skip", "name": "Forecast min–max",
        "legendgroup": "fc_envelope",
    })
    traces.append({
        "x": fc["timestamps"] + fc["timestamps"][::-1],
        "y": fc["p90_close"] + fc["p10_close"][::-1],
        "type": "scatter", "fill": "toself",
        "fillcolor": "rgba(255,140,0,0.22)", "line": {"color": "rgba(0,0,0,0)"},
        "hoverinfo": "skip", "name": "Forecast p10–p90",
    })
    traces.append({
        "x": fc["timestamps"], "y": fc["mean_close"],
        "type": "scatter", "mode": "lines",
        "name": "Current forecast (MC mean)",
        "line": {"color": "#ff8c00", "width": 2.4, "dash": "dash"},
        "hovertemplate": "%{x|%Y-%m-%d %H:%M}<br>$%{y:,.2f}<extra></extra>",
    })
    for p in fc["paths"][:20]:
        traces.append({
            "x": fc["timestamps"], "y": p,
            "type": "scatter", "mode": "lines",
            "line": {"color": "rgba(255,140,0,0.16)", "width": 0.5},
            "hoverinfo": "skip", "showlegend": False,
        })

    # Paper fills.
    buys = [(f["ts_utc"], float(f["avg_fill_price"])) for f in fills if f["side"] == "buy"]
    sells = [(f["ts_utc"], float(f["avg_fill_price"])) for f in fills if f["side"] == "sell"]
    if buys:
        bx, by = zip(*buys)
        traces.append({
            "x": list(bx), "y": list(by), "type": "scatter", "mode": "markers",
            "name": "Paper Buy",
            "marker": {"symbol": "triangle-up", "size": 13, "color": "#2ecc71",
                       "line": {"color": "white", "width": 1}},
            "hovertemplate": "BUY %{x|%Y-%m-%d %H:%M}<br>$%{y:,.2f}<extra></extra>",
        })
    if sells:
        sx, sy = zip(*sells)
        traces.append({
            "x": list(sx), "y": list(sy), "type": "scatter", "mode": "markers",
            "name": "Paper Sell",
            "marker": {"symbol": "triangle-down", "size": 13, "color": "#e74c3c",
                       "line": {"color": "white", "width": 1}},
            "hovertemplate": "SELL %{x|%Y-%m-%d %H:%M}<br>$%{y:,.2f}<extra></extra>",
        })

    return traces


def _build_layout() -> dict:
    return {
        "title": "",
        "xaxis": {
            "title": None,
            "rangeslider": {"visible": True, "thickness": 0.06,
                             "bgcolor": "rgba(0,0,0,0.04)"},
            "rangeselector": {
                "buttons": [
                    {"count": 6, "step": "hour", "stepmode": "backward", "label": "6h"},
                    {"count": 24, "step": "hour", "stepmode": "backward", "label": "24h"},
                    {"count": 3, "step": "day", "stepmode": "backward", "label": "3d"},
                    {"count": 7, "step": "day", "stepmode": "backward", "label": "7d"},
                    {"step": "all", "label": "max"},
                ],
                "x": 0, "xanchor": "left", "y": 1.08, "yanchor": "bottom",
                "bgcolor": "#eef2f7", "activecolor": "#ff8c00",
            },
        },
        "yaxis": {"title": "Price (USDT)", "fixedrange": False},
        "template": "plotly_white",
        "hovermode": "x unified",
        "spikedistance": -1,
        # Legend pushed ~50px below the rangeslider so it doesn't overlap
        # the chart on a 640px-tall canvas (50 / 640 ≈ 0.08 in normalized
        # coords). Bottom margin grows to match so the legend isn't clipped.
        "legend": {"orientation": "h", "y": -0.36},
        "margin": {"l": 60, "r": 30, "t": 50, "b": 110},
        "dragmode": "zoom",
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def render_from_state(cfg: Config, out_path: Path | None = None) -> Path:
    if not LAST_FC.exists():
        raise FileNotFoundError(
            f"{LAST_FC} missing — run scripts/run_once.py first."
        )
    data = json.loads(LAST_FC.read_text())
    ctx = data["context"]
    m = data["metrics"]
    pf = data.get("portfolio", {})

    # Determine the current forecast's anchor — the last context timestamp.
    current_anchor_iso = ctx["timestamps"][-1] if ctx["timestamps"] else ""

    past = _load_past_forecasts(current_anchor_iso)
    past_stats, agg = _accuracy_stats(past, ctx["timestamps"], ctx["close"])

    fills = _load_fills()
    last_dec = _load_last_decision()
    ks_locked, ks_reason = killswitch_locked(cfg.risk)

    traces = _build_traces(data, past_stats, current_anchor_iso, fills)
    layout = _build_layout()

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

    # Accuracy card text (only meaningful once at least one past forecast
    # has had its full horizon elapse vs. the context window we hold).
    if agg["mae"] is not None:
        acc_lines = [
            f"<b>{agg['n_forecasts']}</b> past forecasts scored",
            f"MAE  <b>${agg['mae']:,.0f}</b>",
            f"RMSE <b>${agg['rmse']:,.0f}</b>",
            f"Direction hit rate <b>{agg['direction_hit_rate']*100:.0f}%</b>",
            f"p10–p90 coverage <b>{agg['p80_coverage']:.0f}%</b>",
        ]
    else:
        acc_lines = [
            "No completed past forecasts to score yet.",
            f"{len(past)} archived; horizon must elapse and overlap our 360h context window.",
        ]
    acc_html = "<br>".join(acc_lines)

    # Per-forecast detail table (most recent 12, descending).
    table_rows = []
    for s in reversed(past_stats[-12:]):
        anchor_iso = s["anchor_ts_utc"]
        anchor = f'<span class="local-ts" data-utc="{anchor_iso}">{anchor_iso[:16].replace("T", " ")}</span>'
        if s.get("mae") is not None:
            row = (
                f"<tr><td>{anchor}</td>"
                f"<td>${s['last_close']:,.0f}</td>"
                f"<td>${s.get('terminal_pred', 0):,.0f}</td>"
                f"<td>${s.get('terminal_real', 0):,.0f}</td>"
                f"<td>${s['mae']:,.0f}</td>"
                f"<td>${s['rmse']:,.0f}</td>"
                f"<td class='{'pos' if s['direction_hit'] else 'neg'}'>"
                f"{'✓' if s['direction_hit'] else '✗'}</td>"
                f"<td>{s.get('coverage_pct', 0):.0f}%</td>"
                f"</tr>"
            )
        else:
            row = (
                f"<tr><td>{anchor}</td>"
                f"<td>${s['last_close']:,.0f}</td>"
                f"<td>${s['mean_close'][-1]:,.0f}</td>"
                f"<td class='muted' colspan=5>horizon not yet elapsed</td></tr>"
            )
        table_rows.append(row)
    table_html = "".join(table_rows) or (
        "<tr><td colspan=8 class='muted'>No past forecasts archived yet.</td></tr>"
    )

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
    font-family:-apple-system,"Segoe UI",Inter,sans-serif; }}
  .wrap {{ max-width:1280px; margin:0 auto; padding:24px; }}
  h1 {{ margin:0 0 4px; font-size:24px; }}
  .sub {{ color:var(--muted); margin-bottom:18px; font-size:13px; }}
  .cards {{ display:grid; grid-template-columns:repeat(6,1fr); gap:12px; margin-bottom:14px; }}
  .card {{ background:var(--panel); border:1px solid #21262d; border-radius:8px;
    padding:12px 14px; }}
  .card h3 {{ margin:0; font-size:10px; letter-spacing:.08em;
    text-transform:uppercase; color:var(--muted); font-weight:500; }}
  .card .val {{ font-size:20px; font-weight:700; margin-top:4px; }}
  .pos {{ color:var(--pos); }} .neg {{ color:var(--neg); }}
  .accent {{ color:var(--accent); }} .muted {{ color:var(--muted); }}
  .banner {{ background:rgba(231,76,60,0.18); color:#fff;
    border:1px solid #e74c3c; padding:10px 16px; border-radius:8px;
    margin-bottom:14px; font-weight:600; }}
  #chart {{ background:white; border-radius:8px; padding:4px; height:640px; }}
  .row2 {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-top:14px; }}
  .panel {{ background:var(--panel); border:1px solid #21262d; border-radius:8px;
    padding:14px 16px; }}
  .panel h2 {{ margin:0 0 10px; font-size:13px; letter-spacing:.06em;
    text-transform:uppercase; color:var(--muted); font-weight:500; }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; }}
  th, td {{ text-align:left; padding:5px 8px; border-bottom:1px solid #21262d; }}
  th {{ color:var(--muted); font-weight:500; font-size:10px; letter-spacing:.06em; text-transform:uppercase; }}
  .legend-hint {{ color:var(--muted); font-size:12px; margin:8px 0 0; }}
  footer {{ color:var(--muted); font-size:12px; margin-top:14px; }}
  code {{ background:#1f242c; padding:1px 6px; border-radius:4px; }}
</style></head><body><div class="wrap">
  {"<div class='banner'>🚨 KILLSWITCH ENGAGED — " + (ks_reason or "") + "</div>" if ks_locked else ""}
  <h1>invest-kronos · {data['symbol']} ({cfg.broker.mode})</h1>
  <div class="sub">Updated <span class="local-ts" data-utc="{data['generated_at']}">{data['generated_at']}</span>
    (<span id="tz-label">UTC</span>) · {cfg.runner.lookback}h context →
    {cfg.runner.horizon}h horizon · {cfg.runner.n_samples} MC paths ·
    T={cfg.runner.temperature}, top_p={cfg.runner.top_p} · {len(past_stats)} past forecasts archived</div>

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
    <div class="card"><h3>Last Decision</h3>
      <div class="val {last_decision_cls}" style="font-size:14px;line-height:1.2">{last_decision_str}</div></div>
  </div>

  <div id="chart"></div>
  <div class="legend-hint">
    Drag to zoom · double-click to reset · click legend items to toggle.
    Use the bottom range slider to scrub long windows. Hover a past
    forecast line to see what Kronos predicted at that hour.
  </div>

  <div class="row2">
    <div class="panel">
      <h2>Forecast accuracy (vs. realized close)</h2>
      <div>{acc_html}</div>
    </div>
    <div class="panel">
      <h2>Recent past forecasts</h2>
      <table>
        <thead><tr>
          <th>Anchor</th><th>Anchor px</th><th>Pred T+24</th><th>Real T+24</th>
          <th>MAE</th><th>RMSE</th><th>Dir</th><th>Cov</th>
        </tr></thead>
        <tbody>{table_html}</tbody>
      </table>
    </div>
  </div>

  <footer>
    invest-kronos · broker={cfg.broker.mode!r} · live trades require
    <code>KX_I_UNDERSTAND_REAL_MONEY=yes</code>. Killswitch file:
    <code>{cfg.risk.killswitch_path}</code>. Past forecasts are stored
    under <code>var/forecasts/</code>; accuracy can only score what
    overlaps the current {cfg.runner.lookback}h context window.
  </footer>
</div>
<script>
const TRACES = {json.dumps(traces)};
const LAYOUT = {json.dumps(layout)};

// Render chart timestamps in the browser's local timezone.
// Plotly treats date strings as UTC unless we feed it offset-aware
// strings. We rewrite every trace's x array from "YYYY-MM-DDTHH:MM:SS+00:00"
// → "YYYY-MM-DD HH:MM:SS" in local wall-clock time, which Plotly then
// plots verbatim. The y/data values are unchanged.
const TZ = Intl.DateTimeFormat().resolvedOptions().timeZone || 'local';
const tzLabel = document.getElementById('tz-label');
if (tzLabel) tzLabel.textContent = TZ;

function isoToLocalString(s) {{
  if (typeof s !== 'string') return s;
  const d = new Date(s);
  if (isNaN(d)) return s;
  // toLocaleString with 'sv-SE' gives YYYY-MM-DD HH:MM:SS in local time —
  // matches the format Plotly expects from a naive date string.
  return d.toLocaleString('sv-SE', {{ hour12: false }}).replace('T', ' ');
}}

TRACES.forEach(t => {{
  if (Array.isArray(t.x)) t.x = t.x.map(isoToLocalString);
}});

// Convert any inline timestamp spans (cards / table / "Updated" line).
document.querySelectorAll('.local-ts').forEach(el => {{
  const utc = el.getAttribute('data-utc');
  if (!utc) return;
  const d = new Date(utc);
  if (isNaN(d)) return;
  el.textContent = d.toLocaleString(undefined, {{
    year: 'numeric', month: '2-digit', day: '2-digit',
    hour: '2-digit', minute: '2-digit', hour12: false,
  }});
}});

Plotly.newPlot('chart', TRACES, LAYOUT,
  {{responsive:true, displaylogo:false, scrollZoom:true,
    modeBarButtonsToAdd:['hoverclosest','hovercompare']}});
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
