"""invest-kronos / kx — paper-first live trader on top of Kronos-base.

Public contract types live here so they can be imported without pulling
torch in (callers that only need to read ledgers / verify chains).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from typing import Literal, Optional, Protocol

import numpy as np


Side = Literal["buy", "sell"]
Decision = Literal["ALLOW", "MODIFY", "REJECT"]


@dataclass
class Forecast:
    """In-process forecast handed from KronosForecaster to Strategy."""
    symbol: str
    interval: str
    generated_at: datetime
    last_close: float
    mean_close: list[float]
    p10_close: list[float]
    p90_close: list[float]
    min_close: list[float]
    max_close: list[float]
    samples: np.ndarray  # shape (S, T) — close-price MC paths
    upside_probability: float
    vol_amplification: float
    horizon: int

    @property
    def expected_move_pct(self) -> float:
        if self.last_close <= 0:
            return 0.0
        return (self.mean_close[-1] - self.last_close) / self.last_close

    def summary_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "interval": self.interval,
            "generated_at": self.generated_at.isoformat(),
            "last_close": self.last_close,
            "horizon": self.horizon,
            "upside_probability": self.upside_probability,
            "vol_amplification": self.vol_amplification,
            "expected_move_pct": self.expected_move_pct,
            "terminal_mean_close": self.mean_close[-1],
            "terminal_p10_close": self.p10_close[-1],
            "terminal_p90_close": self.p90_close[-1],
        }


@dataclass
class OrderIntent:
    intent_id: str
    ts_utc: str
    symbol: str
    side: Side
    qty_pct_of_capital: float  # 0..100
    order_type: Literal["market"] = "market"
    strategy: str = "kronos_prob_threshold"
    forecast_id: Optional[str] = None
    reason: str = ""


@dataclass
class RiskVerdict:
    decision: Decision
    reason: str
    modified_qty_pct: Optional[float] = None


@dataclass
class OrderAck:
    accepted: bool
    order_id: str
    fill_price: Optional[float] = None
    qty_base: Optional[Decimal] = None
    fee_usd: Optional[float] = None
    reason: str = ""


@dataclass
class PortfolioSnapshot:
    """Marked-to-market view used by strategy + risk + dashboard."""
    cash_usd: Decimal
    position_base: Decimal       # base-asset units held
    avg_entry_price: float       # 0.0 if flat
    last_price: float
    equity_usd: Decimal = field(init=False)

    def __post_init__(self) -> None:
        self.equity_usd = self.cash_usd + (
            self.position_base * Decimal(str(self.last_price))
        )

    @property
    def is_flat(self) -> bool:
        return self.position_base <= Decimal("0")

    @property
    def exposure_pct(self) -> float:
        if self.equity_usd <= 0:
            return 0.0
        notional = float(self.position_base) * self.last_price
        return notional / float(self.equity_usd) * 100.0


class Broker(Protocol):
    name: str

    def submit(self, intent: OrderIntent, snap: PortfolioSnapshot) -> OrderAck: ...


def utcnow() -> datetime:
    return datetime.now(timezone.utc)
