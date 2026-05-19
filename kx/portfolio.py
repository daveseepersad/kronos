"""Portfolio reconstruction from the trades ledger.

We deliberately don't snapshot state to disk; we always rebuild from the
JSONL trades log on each tick. Slower but immune to drift / corruption.
"""
from __future__ import annotations

from decimal import Decimal
from pathlib import Path

from kx import PortfolioSnapshot
from kx.ledger import JsonlLedger


def rebuild(
    trades_dir: Path | str,
    starting_capital_usd: float,
    last_price: float,
) -> PortfolioSnapshot:
    led = JsonlLedger("trades", trades_dir)

    cash = Decimal(str(starting_capital_usd))
    position = Decimal("0")
    cost_basis_usd = Decimal("0")        # used for avg entry price

    for row in led.replay():
        if row.get("event") != "order_filled":
            continue
        side = row["side"]
        qty = Decimal(str(row["qty_base"]))
        px = Decimal(str(row["avg_fill_price"]))
        fee = Decimal(str(row.get("fee_usd", 0)))
        notional = qty * px
        if side == "buy":
            cash -= notional + fee
            cost_basis_usd += notional
            position += qty
        else:  # sell
            cash += notional - fee
            # Reduce cost basis proportionally to share of position sold.
            if position > 0:
                share_sold = min(qty / position, Decimal("1"))
                cost_basis_usd *= (Decimal("1") - share_sold)
                position -= qty
            else:
                position = Decimal("0")

    avg_entry = float(cost_basis_usd / position) if position > 0 else 0.0
    return PortfolioSnapshot(
        cash_usd=cash,
        position_base=position,
        avg_entry_price=avg_entry,
        last_price=last_price,
    )


def realized_pnl_today(trades_dir: Path | str) -> float:
    """Crude realized-PnL-since-UTC-midnight: sum(sell_notional - buy_notional) today.
    Sufficient for dashboard headline; not the final tax basis."""
    from datetime import datetime, timezone
    today = datetime.now(timezone.utc).date().isoformat()
    led = JsonlLedger("trades", trades_dir)
    realized = 0.0
    open_basis: list[tuple[float, float]] = []  # (qty, px) lots
    for row in led.replay():
        if row.get("event") != "order_filled":
            continue
        ts = row.get("ts_utc", "")[:10]
        side = row["side"]
        qty = float(row["qty_base"])
        px = float(row["avg_fill_price"])
        fee = float(row.get("fee_usd", 0))
        if side == "buy":
            open_basis.append((qty, px))
            if ts == today:
                realized -= fee  # fee counts as a realized cost
        else:
            # FIFO against lots.
            remaining = qty
            while remaining > 0 and open_basis:
                lot_qty, lot_px = open_basis[0]
                take = min(lot_qty, remaining)
                if ts == today:
                    realized += take * (px - lot_px)
                remaining -= take
                if take >= lot_qty:
                    open_basis.pop(0)
                else:
                    open_basis[0] = (lot_qty - take, lot_px)
            if ts == today:
                realized -= fee
    return realized
