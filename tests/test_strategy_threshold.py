"""Strategy entry/exit/hold transitions on synthetic forecasts."""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

import numpy as np

from kx import Forecast, PortfolioSnapshot
from kx.config import StrategyConfig
from kx.strategy import KronosProbThreshold


def _fc(last: float, terminal: float, upside: float, p10: float | None = None) -> Forecast:
    horizon = 24
    mean = np.linspace(last, terminal, horizon).tolist()
    return Forecast(
        symbol="BTCUSDT", interval="1h",
        generated_at=datetime.now(timezone.utc),
        last_close=last,
        mean_close=mean,
        p10_close=[p10 if p10 is not None else terminal * 0.95] * horizon,
        p90_close=[terminal * 1.05] * horizon,
        min_close=[last * 0.9] * horizon,
        max_close=[last * 1.1] * horizon,
        samples=np.zeros((1, horizon)),
        upside_probability=upside,
        vol_amplification=0.0,
        horizon=horizon,
    )


def _flat(px: float) -> PortfolioSnapshot:
    return PortfolioSnapshot(
        cash_usd=Decimal("1000"), position_base=Decimal("0"),
        avg_entry_price=0.0, last_price=px,
    )


def _long(px: float, entry: float, qty: float = 0.01) -> PortfolioSnapshot:
    return PortfolioSnapshot(
        cash_usd=Decimal("100"), position_base=Decimal(str(qty)),
        avg_entry_price=entry, last_price=px,
    )


def test_flat_enters_long_when_prob_and_move_clear():
    s = KronosProbThreshold(StrategyConfig())
    intent, _ = s.decide(_fc(100, 102, 0.80), _flat(100))
    assert intent is not None
    assert intent.side == "buy"
    assert 0 < intent.qty_pct_of_capital <= 25


def test_flat_holds_when_prob_below_enter():
    s = KronosProbThreshold(StrategyConfig())
    intent, reason = s.decide(_fc(100, 102, 0.50), _flat(100))
    assert intent is None
    assert "HOLD" in reason


def test_flat_holds_when_move_too_small():
    s = KronosProbThreshold(StrategyConfig(min_expected_move_bps=500))
    intent, _ = s.decide(_fc(100, 100.5, 0.80), _flat(100))
    assert intent is None


def test_long_exits_when_prob_below_exit():
    s = KronosProbThreshold(StrategyConfig(p_long_exit=0.55))
    intent, _ = s.decide(_fc(100, 101, 0.40), _long(100, entry=98))
    assert intent is not None
    assert intent.side == "sell"


def test_long_exits_on_stop_loss():
    s = KronosProbThreshold(StrategyConfig(stop_loss_bps=200))
    # last 95, entry 100 → -500 bps, well past -200 bps stop.
    intent, _ = s.decide(_fc(95, 96, 0.99), _long(95, entry=100))
    assert intent is not None
    assert intent.side == "sell"


def test_long_exits_on_envelope_p10_below_entry():
    s = KronosProbThreshold(StrategyConfig(envelope_exit=True))
    # p10 forced to 90 < entry 100.
    intent, _ = s.decide(_fc(101, 103, 0.85, p10=90), _long(101, entry=100))
    assert intent is not None
    assert intent.side == "sell"


def test_long_holds_when_thesis_intact():
    s = KronosProbThreshold(StrategyConfig(envelope_exit=False))
    intent, reason = s.decide(_fc(101, 105, 0.85), _long(101, entry=100))
    assert intent is None
    assert "HOLD" in reason
