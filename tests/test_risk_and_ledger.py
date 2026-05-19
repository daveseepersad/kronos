"""Risk gate caps, killswitch, and ledger chain integrity."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from kx import Forecast, OrderIntent, PortfolioSnapshot, utcnow
from kx.config import RiskConfig
from kx.ledger import JsonlLedger
from kx.risk import RiskGate, killswitch_locked, trigger_killswitch, unlock_killswitch


def _fc(last=100.0, fresh=True) -> Forecast:
    gen = utcnow() - (timedelta(seconds=0) if fresh else timedelta(hours=12))
    return Forecast(
        symbol="BTCUSDT", interval="1h", generated_at=gen,
        last_close=last, mean_close=[last] * 24, p10_close=[last] * 24,
        p90_close=[last] * 24, min_close=[last] * 24, max_close=[last] * 24,
        samples=np.zeros((1, 24)), upside_probability=0.7,
        vol_amplification=0.0, horizon=24,
    )


def _snap(equity=1000.0, exposure_pct=0.0) -> PortfolioSnapshot:
    last = 100.0
    pos = Decimal(str((equity * exposure_pct / 100.0) / last))
    cash = Decimal(str(equity)) - pos * Decimal(str(last))
    return PortfolioSnapshot(cash_usd=cash, position_base=pos,
                             avg_entry_price=last, last_price=last)


def _intent(side="buy", qty_pct=20.0) -> OrderIntent:
    return OrderIntent(intent_id="t1", ts_utc=utcnow().isoformat(),
                       symbol="BTCUSDT", side=side, qty_pct_of_capital=qty_pct)


def _risk_cfg(tmp: Path, **over) -> RiskConfig:
    return RiskConfig(killswitch_path=str(tmp / "ks.json"), **over)


def test_killswitch_blocks(tmp_path):
    cfg = _risk_cfg(tmp_path)
    trigger_killswitch(cfg, reason="test", locked_by="pytest")
    locked, reason = killswitch_locked(cfg)
    assert locked and "test" in reason
    assert unlock_killswitch(cfg)
    locked, _ = killswitch_locked(cfg)
    assert not locked


def test_risk_modifies_oversize(tmp_path):
    cfg = _risk_cfg(tmp_path, max_pct_per_trade=10.0)
    g = RiskGate(cfg, starting_capital_usd=1000)
    v = g.evaluate(_intent(qty_pct=50.0), _snap(), _fc())
    assert v.decision == "MODIFY"
    assert v.modified_qty_pct == 10.0


def test_risk_rejects_stale_forecast(tmp_path):
    cfg = _risk_cfg(tmp_path, max_forecast_age_s=60)
    g = RiskGate(cfg, starting_capital_usd=1000)
    v = g.evaluate(_intent(), _snap(), _fc(fresh=False))
    assert v.decision == "REJECT"
    assert "stale" in v.reason


def test_risk_blocks_when_already_at_cap(tmp_path):
    cfg = _risk_cfg(tmp_path, max_pct_total=80.0)
    g = RiskGate(cfg, starting_capital_usd=1000)
    v = g.evaluate(_intent(qty_pct=20.0), _snap(exposure_pct=80.0), _fc())
    assert v.decision == "REJECT"


def test_risk_daily_loss_triggers_killswitch(tmp_path):
    cfg = _risk_cfg(tmp_path, daily_loss_pct=5.0)
    g = RiskGate(cfg, starting_capital_usd=1000)
    # equity 940 = 6% loss → must trigger killswitch and reject.
    v = g.evaluate(_intent(), _snap(equity=940.0), _fc())
    assert v.decision == "REJECT"
    assert killswitch_locked(cfg)[0]


def test_ledger_chain_verifies(tmp_path):
    led = JsonlLedger("decisions", tmp_path)
    led.append("tick", foo=1)
    led.append("tick", foo=2)
    led.append("fill", price=100.0)
    ok, msg = led.verify_chain()
    assert ok, msg


def test_ledger_chain_detects_tamper(tmp_path):
    led = JsonlLedger("decisions", tmp_path)
    led.append("a", x=1); led.append("b", x=2)
    # Mutate the file.
    files = list(tmp_path.glob("decisions-*.jsonl"))
    assert len(files) == 1
    lines = files[0].read_text().splitlines()
    row = json.loads(lines[0])
    row["x"] = 99  # invalidates row_hash
    lines[0] = json.dumps(row)
    files[0].write_text("\n".join(lines) + "\n")
    ok, _ = JsonlLedger("decisions", tmp_path).verify_chain()
    assert not ok
