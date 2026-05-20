"""Tick loop.

  fetch klines → forecast → snapshot portfolio → strategy.decide()
   → risk.evaluate() → broker.submit() → ledgers → dashboard.render()

Used both as a one-shot (`run_once`) and as a long-running service
(`run_forever`) aligned to candle close + tick_skew_seconds.
"""
from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Optional

from kx import OrderIntent, RiskVerdict
from kx.config import Config, load_config, REPO_ROOT
from kx.data import fetch_klines, last_price
from kx.broker import make_broker
from kx.forecaster import KronosForecaster
from kx.ledger import JsonlLedger
from kx.portfolio import realized_pnl_today, rebuild
from kx.risk import RiskGate, killswitch_locked
from kx.strategy import KronosProbThreshold

log = logging.getLogger("kx.runner")


VAR_DIR = REPO_ROOT / "var"
LEDGERS_DIR = VAR_DIR / "ledgers"
DECISIONS_DIR = LEDGERS_DIR / "decisions"
TRADES_DIR = LEDGERS_DIR / "trades"


def _interval_minutes(interval: str) -> int:
    units = {"m": 1, "h": 60, "d": 1440}
    return int(interval[:-1]) * units[interval[-1]]


async def tick(cfg: Config, forecaster: KronosForecaster) -> dict:
    """Run one tick. Returns a summary dict (also appended to decisions ledger)."""
    VAR_DIR.mkdir(parents=True, exist_ok=True)
    decisions = JsonlLedger("decisions", DECISIONS_DIR)
    trades = JsonlLedger("trades", TRADES_DIR)

    tick_ts = datetime.now(timezone.utc).isoformat()
    # Mutable bag the helper at the bottom uses to emit metrics regardless
    # of which return path the tick takes. Updated in place as we progress.
    m = {
        "fc": None, "snap": None, "pnl_today": 0.0,
        "fill_side": None, "killswitch": False,
    }

    locked, reason = killswitch_locked(cfg.risk)
    if locked:
        decisions.append("tick_skip_killswitch", reason=reason, tick_ts=tick_ts)
        m["killswitch"] = True
        _emit_tick_metrics(cfg, "tick_skip_killswitch", m)
        return {"event": "tick_skip_killswitch", "reason": reason, "tick_ts": tick_ts}

    # 1. Data.
    candles = fetch_klines(cfg.runner.symbol, cfg.runner.interval, cfg.runner.lookback + 4)
    candles = candles.tail(cfg.runner.lookback).reset_index(drop=True)
    px = float(candles["close"].iloc[-1])

    # 2. Forecast.
    fc = forecaster.forecast(
        candles=candles,
        symbol=cfg.runner.symbol,
        interval=cfg.runner.interval,
        horizon=cfg.runner.horizon,
        n_samples=cfg.runner.n_samples,
        temperature=cfg.runner.temperature,
        top_p=cfg.runner.top_p,
    )
    decisions.append("forecast", **fc.summary_dict())
    m["fc"] = fc

    # Stash the forecast JSON for the dashboard renderer.
    _persist_last_forecast(fc, candles)

    # 3. Portfolio snapshot.
    snap = rebuild(TRADES_DIR, cfg.broker.starting_capital_usd, last_price=px)
    m["snap"] = snap
    m["pnl_today"] = realized_pnl_today(TRADES_DIR)

    # 4. Strategy.
    strat = KronosProbThreshold(cfg.strategy)
    intent: Optional[OrderIntent]
    intent, reason_s = strat.decide(fc, snap)
    decisions.append(
        "strategy_decision",
        intent=asdict(intent) if intent else None,
        reason=reason_s,
        position_base=str(snap.position_base),
        exposure_pct=snap.exposure_pct,
        equity_usd=str(snap.equity_usd),
    )

    if intent is None:
        decisions.append("tick_complete", tick_ts=tick_ts,
                         n_intents=0, n_allowed=0, n_filled=0)
        _emit_tick_metrics(cfg, "tick_complete_hold", m)
        return {"event": "tick_complete_hold", "reason": reason_s, "tick_ts": tick_ts}

    # 5. Risk.
    gate = RiskGate(cfg.risk, cfg.broker.starting_capital_usd)
    verdict: RiskVerdict = gate.evaluate(intent, snap, fc)
    decisions.append(
        "risk_verdict",
        intent_id=intent.intent_id, side=intent.side,
        decision=verdict.decision, reason=verdict.reason,
        modified_qty_pct=verdict.modified_qty_pct,
    )
    if verdict.decision == "REJECT":
        decisions.append("tick_complete", tick_ts=tick_ts,
                         n_intents=1, n_allowed=0, n_filled=0)
        _emit_tick_metrics(cfg, "tick_complete_reject", m)
        return {"event": "tick_complete_reject", "reason": verdict.reason, "tick_ts": tick_ts}

    if verdict.modified_qty_pct is not None:
        intent.qty_pct_of_capital = verdict.modified_qty_pct

    # 6. Broker.
    broker = make_broker(cfg.broker)
    ack = broker.submit(intent, snap)
    if ack.accepted and ack.qty_base and ack.qty_base > 0:
        trades.append(
            "order_filled",
            order_id=ack.order_id,
            intent_id=intent.intent_id,
            symbol=intent.symbol,
            side=intent.side,
            qty_base=str(ack.qty_base),
            avg_fill_price=ack.fill_price,
            fee_usd=ack.fee_usd or 0.0,
            broker=broker.name,
            strategy=intent.strategy,
            reason=intent.reason,
        )
        decisions.append("tick_complete", tick_ts=tick_ts,
                         n_intents=1, n_allowed=1, n_filled=1)
        # Refresh the portfolio snapshot post-fill so equity/position
        # metrics reflect the new state immediately.
        m["snap"] = rebuild(TRADES_DIR, cfg.broker.starting_capital_usd, last_price=px)
        m["pnl_today"] = realized_pnl_today(TRADES_DIR)
        m["fill_side"] = intent.side
        _emit_tick_metrics(cfg, "tick_complete_fill", m)
        return {"event": "tick_complete_fill", "side": intent.side,
                "fill_price": ack.fill_price, "qty_base": str(ack.qty_base)}
    else:
        decisions.append(
            "order_submit_failed",
            intent_id=intent.intent_id, reason=ack.reason,
        )
        decisions.append("tick_complete", tick_ts=tick_ts,
                         n_intents=1, n_allowed=1, n_filled=0)
        _emit_tick_metrics(cfg, "tick_complete_failed", m)
        return {"event": "tick_complete_failed", "reason": ack.reason}


def _emit_tick_metrics(cfg: Config, event: str, m: dict) -> None:
    """Best-effort: never raise out of metric recording — the runner must
    survive even if prometheus_client is missing or the listener died."""
    try:
        from kx import metrics
        fc = m.get("fc")
        snap = m.get("snap")
        ks_locked, _ = killswitch_locked(cfg.risk)
        metrics.record_tick(
            event=event,
            symbol=cfg.runner.symbol,
            last_price=(fc.last_close if fc else 0.0),
            equity_usd=float(snap.equity_usd) if snap else 0.0,
            cash_usd=float(snap.cash_usd) if snap else 0.0,
            position_base=float(snap.position_base) if snap else 0.0,
            exposure_pct=snap.exposure_pct if snap else 0.0,
            realized_pnl_today=m.get("pnl_today", 0.0),
            upside_prob=(fc.upside_probability if fc else None),
            vol_amp=(fc.vol_amplification if fc else None),
            expected_move_pct=(fc.expected_move_pct if fc else None),
            killswitch_locked=ks_locked or m.get("killswitch", False),
            fill_side=m.get("fill_side"),
        )
        # Accuracy gauges are derived from the on-disk archive so they
        # match the dashboard exactly.
        mae, hit = _accuracy_aggregates()
        metrics.record_accuracy(cfg.runner.symbol, mae, hit)
    except Exception as e:  # noqa: BLE001
        log.debug("metrics emit failed: %s", e)


def _accuracy_aggregates() -> tuple[Optional[float], Optional[float]]:
    """Reuse the dashboard's stats calculator so Prometheus and the HTML
    panel agree on MAE / hit rate."""
    try:
        from kx.dashboard import _accuracy_stats, _load_past_forecasts
        if not (VAR_DIR / "last_forecast.json").exists():
            return None, None
        data = json.loads((VAR_DIR / "last_forecast.json").read_text())
        ctx = data["context"]
        past = _load_past_forecasts(ctx["timestamps"][-1] if ctx["timestamps"] else "")
        _, agg = _accuracy_stats(past, ctx["timestamps"], ctx["close"])
        return agg.get("mae"), agg.get("direction_hit_rate")
    except Exception:
        return None, None


def _persist_last_forecast(fc, candles) -> None:
    """Write var/last_forecast.json so the dashboard can render without re-running."""
    snap = rebuild(TRADES_DIR, starting_capital_usd=0.0,
                   last_price=fc.last_close)
    pnl = realized_pnl_today(TRADES_DIR)
    out = {
        "symbol": fc.symbol,
        "interval": fc.interval,
        "generated_at": fc.generated_at.isoformat(),
        "context": {
            "timestamps": [t.isoformat() for t in candles["timestamps"]],
            "open": candles["open"].tolist(),
            "high": candles["high"].tolist(),
            "low": candles["low"].tolist(),
            "close": candles["close"].tolist(),
        },
        "forecast": {
            "timestamps": [
                (candles["timestamps"].iloc[-1] + timedelta(hours=i + 1)).isoformat()
                for i in range(fc.horizon)
            ],
            "mean_close": fc.mean_close,
            "p10_close": fc.p10_close,
            "p90_close": fc.p90_close,
            "min_close": fc.min_close,
            "max_close": fc.max_close,
            "paths": fc.samples.tolist(),
        },
        "metrics": {
            "upside_probability_24h": fc.upside_probability,
            "volatility_amplification_24h": fc.vol_amplification,
            "last_close": fc.last_close,
        },
        "portfolio": {
            "position_base": str(snap.position_base),
            "avg_entry_price": snap.avg_entry_price,
            "cash_usd": str(snap.cash_usd),
            "realized_pnl_today_usd": pnl,
        },
    }
    (VAR_DIR / "last_forecast.json").write_text(json.dumps(out, default=str))

    # Also archive a per-tick snapshot keyed by the anchor candle (the last
    # closed bar). One file per anchor → idempotent if a tick re-runs the
    # same hour. The dashboard reads these to overlay past forecasts onto
    # the current price history for visual accuracy inspection.
    archive_dir = VAR_DIR / "forecasts"
    archive_dir.mkdir(parents=True, exist_ok=True)
    anchor_ts = candles["timestamps"].iloc[-1]
    anchor_key = anchor_ts.strftime("%Y%m%dT%H%M%SZ")
    snapshot = {
        "anchor_ts_utc": anchor_ts.isoformat(),
        "generated_at": fc.generated_at.isoformat(),
        "last_close": fc.last_close,
        "horizon": fc.horizon,
        "forecast_timestamps": out["forecast"]["timestamps"],
        "mean_close": fc.mean_close,
        "p10_close": fc.p10_close,
        "p90_close": fc.p90_close,
        "upside_probability": fc.upside_probability,
        "vol_amplification": fc.vol_amplification,
    }
    (archive_dir / f"{anchor_key}.json").write_text(json.dumps(snapshot, default=str))


# ---- scheduler ----------------------------------------------------------

def _next_tick_time(now: datetime, interval_minutes: int, skew_s: int) -> datetime:
    base = now.replace(second=0, microsecond=0)
    minutes_into = base.minute % interval_minutes
    base = base - timedelta(minutes=minutes_into) + timedelta(minutes=interval_minutes)
    return base + timedelta(seconds=skew_s)


async def run_once() -> dict:
    cfg = load_config()
    fcr = KronosForecaster.get()
    return await tick(cfg, fcr)


async def run_forever() -> None:
    cfg = load_config()
    fcr = KronosForecaster.get()
    # Spin up the Prometheus exporter on :9201 (or KX_METRICS_PORT) so the
    # Grafana / invest-prometheus stack can scrape kronos_* gauges.
    try:
        from kx.metrics import maybe_start_server
        maybe_start_server()
    except Exception as e:  # noqa: BLE001
        log.warning("metrics exporter not started: %s", e)
    mins = _interval_minutes(cfg.runner.interval)
    log.info("kx.runner start: %s %s every %dm on %s",
             cfg.runner.symbol, cfg.runner.interval, mins, fcr.device)
    while True:
        now = datetime.now(timezone.utc)
        target = _next_tick_time(now, mins, cfg.runner.tick_skew_seconds)
        sleep_s = max(1.0, (target - now).total_seconds())
        log.info("next tick @ %s (sleep %.1fs)", target.isoformat(), sleep_s)
        try:
            await asyncio.sleep(sleep_s)
            res = await tick(cfg, fcr)
            log.info("tick: %s", res)
            # After each tick, refresh the dashboard html on disk.
            try:
                from kx.dashboard import render_from_state
                render_from_state(cfg)
            except Exception as e:  # noqa: BLE001
                log.warning("dashboard render failed: %s", e)
        except Exception as e:  # noqa: BLE001
            log.exception("tick failed: %s", e)
            await asyncio.sleep(30.0)
