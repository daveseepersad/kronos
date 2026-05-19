"""End-to-end paper tick with the real broker + ledgers but stubbed forecaster
and stubbed Binance fetcher. Validates that strategy → risk → broker → ledger
all wire up correctly.
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kx import Forecast, utcnow
from kx.config import Config, RunnerConfig, StrategyConfig, RiskConfig, BrokerConfig
from kx.ledger import JsonlLedger


def _synthetic_candles(n=64) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC")
    base = 100.0 + np.cumsum(np.random.RandomState(0).normal(0, 0.5, n))
    return pd.DataFrame({
        "timestamps": idx,
        "open": base, "high": base + 1, "low": base - 1, "close": base,
        "volume": np.full(n, 10.0), "amount": base * 10.0,
    })


class _StubForecaster:
    """Inject a bullish forecast so strategy enters long."""
    device = "cpu"

    def forecast(self, candles, symbol, interval, horizon, n_samples, temperature, top_p):
        last = float(candles["close"].iloc[-1])
        terminal = last * 1.02
        return Forecast(
            symbol=symbol, interval=interval, generated_at=utcnow(),
            last_close=last,
            mean_close=np.linspace(last, terminal, horizon).tolist(),
            p10_close=[terminal * 0.97] * horizon,
            p90_close=[terminal * 1.05] * horizon,
            min_close=[last * 0.95] * horizon,
            max_close=[last * 1.10] * horizon,
            samples=np.tile(np.linspace(last, terminal, horizon), (n_samples, 1))
                     + np.random.RandomState(0).normal(0, 0.1, (n_samples, horizon)),
            upside_probability=0.95,
            vol_amplification=0.05,
            horizon=horizon,
        )


def test_paper_tick_writes_fill(tmp_path, monkeypatch):
    # Redirect every var-path in kx.runner / kx.dashboard / kx.portfolio to tmp.
    import kx.runner as runner
    import kx.portfolio as portfolio
    import kx.risk as risk

    var_dir = tmp_path / "var"
    led_dir = var_dir / "ledgers"
    monkeypatch.setattr(runner, "VAR_DIR", var_dir)
    monkeypatch.setattr(runner, "LEDGERS_DIR", led_dir)
    monkeypatch.setattr(runner, "DECISIONS_DIR", led_dir / "decisions")
    monkeypatch.setattr(runner, "TRADES_DIR", led_dir / "trades")
    # Risk module reads REPO_ROOT to resolve killswitch_path; set an absolute path.
    ks_path = str(tmp_path / "ks.json")

    # Stub fetcher.
    monkeypatch.setattr(runner, "fetch_klines",
                        lambda symbol, interval, lookback: _synthetic_candles(lookback))

    cfg = Config(
        runner=RunnerConfig(symbol="BTCUSDT", interval="1h", lookback=64,
                            horizon=24, n_samples=4, tick_skew_seconds=1),
        strategy=StrategyConfig(p_long_enter=0.6, min_expected_move_bps=10,
                                magnitude_to_pct=500, max_pct_per_trade=20),
        risk=RiskConfig(killswitch_path=ks_path, max_forecast_age_s=3600,
                        daily_loss_pct=50, max_pct_per_trade=20, max_pct_total=90),
        broker=BrokerConfig(mode="paper", starting_capital_usd=1000.0,
                            fee_bps=60, slippage_bps=5),
    )

    res = asyncio.run(runner.tick(cfg, _StubForecaster()))
    assert res["event"] == "tick_complete_fill", res
    assert res["side"] == "buy"

    trades = list(JsonlLedger("trades", led_dir / "trades").replay())
    fills = [r for r in trades if r["event"] == "order_filled"]
    assert len(fills) == 1
    assert fills[0]["side"] == "buy"
    assert float(fills[0]["qty_base"]) > 0

    # Now simulate the forecast turning bearish — second tick should exit.
    class _StubBearish:
        device = "cpu"

        def forecast(self, candles, symbol, interval, horizon, n_samples, **_):
            last = float(candles["close"].iloc[-1])
            return Forecast(
                symbol=symbol, interval=interval, generated_at=utcnow(),
                last_close=last, mean_close=[last * 0.99] * horizon,
                p10_close=[last * 0.95] * horizon, p90_close=[last * 1.00] * horizon,
                min_close=[last * 0.90] * horizon, max_close=[last * 1.02] * horizon,
                samples=np.zeros((n_samples, horizon)),
                upside_probability=0.10, vol_amplification=0.0, horizon=horizon,
            )
    res2 = asyncio.run(runner.tick(cfg, _StubBearish()))
    assert res2["event"] == "tick_complete_fill"
    assert res2["side"] == "sell"

    # Ledger chain still verifies after two fills.
    ok, msg = JsonlLedger("trades", led_dir / "trades").verify_chain()
    assert ok, msg
    ok, msg = JsonlLedger("decisions", led_dir / "decisions").verify_chain()
    assert ok, msg
