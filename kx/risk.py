"""Risk gate + killswitch.

Single class, ordered checks. Returns RiskVerdict.

Killswitch: presence of the file at `cfg.killswitch_path` locks the
runner. Reasons live in the file as JSON; absence = unlocked. Operators
flip it manually via `scripts/lock_killswitch.py` /
`scripts/unlock_killswitch.py`.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from kx import (
    Forecast,
    OrderIntent,
    PortfolioSnapshot,
    RiskVerdict,
    utcnow,
)
from kx.config import RiskConfig


REPO_ROOT = Path(__file__).resolve().parents[1]


def _killswitch_file(cfg: RiskConfig) -> Path:
    p = Path(cfg.killswitch_path)
    if not p.is_absolute():
        p = REPO_ROOT / p
    return p


def killswitch_locked(cfg: RiskConfig) -> tuple[bool, Optional[str]]:
    p = _killswitch_file(cfg)
    if not p.exists():
        return False, None
    try:
        data = json.loads(p.read_text())
        return True, str(data.get("reason", "locked"))
    except Exception:
        return True, "locked (unreadable killswitch file)"


def trigger_killswitch(cfg: RiskConfig, reason: str, locked_by: str = "auto") -> None:
    p = _killswitch_file(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({
        "reason": reason,
        "locked_by": locked_by,
        "ts_utc": utcnow().isoformat(),
    }, indent=2))


def unlock_killswitch(cfg: RiskConfig) -> bool:
    p = _killswitch_file(cfg)
    if not p.exists():
        return False
    p.unlink()
    return True


class RiskGate:
    """Ordered risk evaluation. The runner calls evaluate() exactly once
    per intent and obeys the returned verdict.
    """

    def __init__(self, cfg: RiskConfig, starting_capital_usd: float) -> None:
        self.cfg = cfg
        self.starting_capital_usd = starting_capital_usd

    def evaluate(
        self,
        intent: OrderIntent,
        snap: PortfolioSnapshot,
        forecast: Forecast,
    ) -> RiskVerdict:
        # 1. Killswitch
        locked, reason = killswitch_locked(self.cfg)
        if locked:
            return RiskVerdict("REJECT", f"killswitch: {reason}")

        # 2. Model staleness
        age_s = (utcnow() - forecast.generated_at).total_seconds()
        if age_s > self.cfg.max_forecast_age_s:
            return RiskVerdict("REJECT", f"forecast stale: age={age_s:.0f}s")

        # 3. Daily loss floor — equity drop > daily_loss_pct from starting capital
        floor = self.starting_capital_usd * (1 - self.cfg.daily_loss_pct / 100.0)
        if float(snap.equity_usd) < floor:
            trigger_killswitch(
                self.cfg,
                reason=f"daily_loss_breach equity={float(snap.equity_usd):.2f} < {floor:.2f}",
                locked_by="risk_auto",
            )
            return RiskVerdict("REJECT", "daily_loss_breach → killswitch triggered")

        # SELL: always allow (we want to be able to exit risk).
        if intent.side == "sell":
            return RiskVerdict("ALLOW", "sell allowed")

        # BUY: enforce sizing caps.
        # 4. Per-trade size cap
        qty = intent.qty_pct_of_capital
        if qty > self.cfg.max_pct_per_trade:
            qty = self.cfg.max_pct_per_trade
            return RiskVerdict(
                "MODIFY", f"clipped to max_pct_per_trade={qty:.2f}", modified_qty_pct=qty
            )

        # 5. Gross exposure
        if snap.exposure_pct + qty > self.cfg.max_pct_total:
            headroom = max(0.0, self.cfg.max_pct_total - snap.exposure_pct)
            if headroom <= 0:
                return RiskVerdict("REJECT", "gross_exposure_cap")
            return RiskVerdict(
                "MODIFY", f"clipped to exposure headroom={headroom:.2f}",
                modified_qty_pct=headroom,
            )

        return RiskVerdict("ALLOW", "within all caps")
