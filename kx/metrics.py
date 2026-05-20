"""Prometheus metrics for invest-kronos.

Exposes a `/metrics` endpoint (default :9201) with gauges the Grafana
dashboards consume. Designed to be cheap — gauges only, set from the
existing tick payload; nothing instrumented inside the hot inference
path.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Optional

from prometheus_client import Counter, Gauge, start_http_server

log = logging.getLogger("kx.metrics")


# ---- gauges (set on every tick) -----------------------------------------

LAST_TICK_TS = Gauge(
    "kronos_last_tick_unixtime",
    "UNIX time of the most recent runner tick (any outcome).",
)
LAST_FILL_TS = Gauge(
    "kronos_last_fill_unixtime",
    "UNIX time of the most recent broker fill.",
)
EQUITY_USD = Gauge(
    "kronos_paper_equity_usd",
    "Mark-to-market equity reconstructed from the trades ledger.",
)
CASH_USD = Gauge("kronos_cash_usd", "Cash (USDT) in the paper portfolio.")
POSITION_BASE = Gauge(
    "kronos_position_base",
    "Base-asset units currently held.",
    ["symbol"],
)
EXPOSURE_PCT = Gauge(
    "kronos_exposure_pct",
    "Position notional as % of equity.",
)
REALIZED_PNL_TODAY = Gauge(
    "kronos_realized_pnl_today_usd",
    "Realized PnL since UTC midnight.",
)
LAST_PRICE = Gauge(
    "kronos_last_price",
    "Last close price used by the tick.",
    ["symbol"],
)
UPSIDE_PROB = Gauge(
    "kronos_forecast_upside_probability",
    "P(close_T+horizon > last_close) from the MC sample distribution.",
    ["symbol"],
)
VOL_AMP = Gauge(
    "kronos_forecast_vol_amplification",
    "Forecast realized-vol divided by context realized-vol minus 1.",
    ["symbol"],
)
EXPECTED_MOVE_PCT = Gauge(
    "kronos_forecast_expected_move_pct",
    "(mean_close[-1] / last_close - 1).",
    ["symbol"],
)
FORECAST_MAE = Gauge(
    "kronos_forecast_mae_usd",
    "Aggregate MAE of past forecasts vs. realized close, over the available context window.",
    ["symbol"],
)
FORECAST_DIRECTION_HIT_RATE = Gauge(
    "kronos_forecast_direction_hit_rate",
    "Fraction of past forecasts whose terminal direction matched realized.",
    ["symbol"],
)
KILLSWITCH_LOCKED = Gauge(
    "kronos_killswitch_locked",
    "1 if killswitch file present, else 0.",
)

# ---- counters -----------------------------------------------------------

TICKS_TOTAL = Counter(
    "kronos_ticks_total",
    "Tick outcomes by event label.",
    ["event"],
)
FILLS_TOTAL = Counter(
    "kronos_fills_total",
    "Broker fills by side.",
    ["side"],
)


_started = False


def maybe_start_server() -> None:
    """Idempotent. Default port 9201; override with KX_METRICS_PORT."""
    global _started
    if _started:
        return
    port = int(os.environ.get("KX_METRICS_PORT", "9201"))
    try:
        start_http_server(port, addr="0.0.0.0")
        _started = True
        log.info("kx.metrics: prometheus exporter listening on :%d", port)
    except OSError as e:
        log.warning("kx.metrics: failed to bind :%d (%s); metrics disabled", port, e)


# ---- helpers consumed by runner -----------------------------------------

def record_tick(
    event: str,
    *,
    symbol: str,
    last_price: float,
    equity_usd: float,
    cash_usd: float,
    position_base: float,
    exposure_pct: float,
    realized_pnl_today: float,
    upside_prob: Optional[float],
    vol_amp: Optional[float],
    expected_move_pct: Optional[float],
    killswitch_locked: bool,
    fill_side: Optional[str] = None,
) -> None:
    LAST_TICK_TS.set(time.time())
    TICKS_TOTAL.labels(event=event).inc()
    LAST_PRICE.labels(symbol=symbol).set(last_price)
    EQUITY_USD.set(equity_usd)
    CASH_USD.set(cash_usd)
    POSITION_BASE.labels(symbol=symbol).set(position_base)
    EXPOSURE_PCT.set(exposure_pct)
    REALIZED_PNL_TODAY.set(realized_pnl_today)
    if upside_prob is not None:
        UPSIDE_PROB.labels(symbol=symbol).set(upside_prob)
    if vol_amp is not None:
        VOL_AMP.labels(symbol=symbol).set(vol_amp)
    if expected_move_pct is not None:
        EXPECTED_MOVE_PCT.labels(symbol=symbol).set(expected_move_pct)
    KILLSWITCH_LOCKED.set(1 if killswitch_locked else 0)
    if fill_side:
        FILLS_TOTAL.labels(side=fill_side).inc()
        LAST_FILL_TS.set(time.time())


def record_accuracy(symbol: str, mae_usd: Optional[float],
                    direction_hit_rate: Optional[float]) -> None:
    if mae_usd is not None:
        FORECAST_MAE.labels(symbol=symbol).set(mae_usd)
    if direction_hit_rate is not None:
        FORECAST_DIRECTION_HIT_RATE.labels(symbol=symbol).set(direction_hit_rate)
