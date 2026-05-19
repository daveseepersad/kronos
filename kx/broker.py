"""Brokers — Paper (in-process simulator) and Binance.US (live REST).

Both implement the same `submit(intent, snap) -> OrderAck` contract.
The runner persists fills via the trades ledger; brokers do NOT write to
the ledger themselves so we keep one source of truth.
"""
from __future__ import annotations

import os
from decimal import Decimal
from uuid import uuid4

from kx import OrderAck, OrderIntent, PortfolioSnapshot
from kx.config import BrokerConfig
from kx import data as kxdata


class PaperBroker:
    """Deterministic paper broker. Fills at last_price ± slippage."""

    name = "paper"

    def __init__(self, cfg: BrokerConfig) -> None:
        self.cfg = cfg

    def submit(self, intent: OrderIntent, snap: PortfolioSnapshot) -> OrderAck:
        side_sign = 1 if intent.side == "buy" else -1
        slip = self.cfg.slippage_bps / 10_000.0 * side_sign
        fill_price = snap.last_price * (1.0 + slip)

        if intent.side == "buy":
            notional = float(snap.equity_usd) * (intent.qty_pct_of_capital / 100.0)
            qty_base = Decimal(str(notional / fill_price)) if fill_price > 0 else Decimal("0")
            if notional > float(snap.cash_usd):
                # PaperBroker won't margin — clip to available cash minus fee buffer.
                notional = max(0.0, float(snap.cash_usd) * 0.999)
                qty_base = Decimal(str(notional / fill_price)) if fill_price > 0 else Decimal("0")
            fee_usd = notional * (self.cfg.fee_bps / 10_000.0)
        else:
            # Sell whole position (strategy v1: full liquidation).
            qty_base = snap.position_base
            notional = float(qty_base) * fill_price
            fee_usd = notional * (self.cfg.fee_bps / 10_000.0)

        return OrderAck(
            accepted=qty_base > 0,
            order_id=f"paper-{uuid4()}",
            fill_price=fill_price,
            qty_base=qty_base,
            fee_usd=fee_usd,
            reason="paper_fill" if qty_base > 0 else "zero_qty",
        )


class BinanceUSBroker:
    """Live broker. Refuses to construct unless explicit env ack is set."""

    name = "binance_us"

    def __init__(self, cfg: BrokerConfig) -> None:
        self.cfg = cfg
        if os.environ.get("KX_I_UNDERSTAND_REAL_MONEY", "").lower() != "yes":
            raise RuntimeError(
                "BinanceUSBroker blocked: set KX_I_UNDERSTAND_REAL_MONEY=yes "
                "to enable live trading."
            )
        if not (os.environ.get("BINANCE_US_API_KEY") and os.environ.get("BINANCE_US_API_SECRET")):
            raise RuntimeError("Missing BINANCE_US_API_KEY/SECRET in env.")

    def submit(self, intent: OrderIntent, snap: PortfolioSnapshot) -> OrderAck:
        # Convert qty_pct → quoteOrderQty in USDT.
        if intent.side == "buy":
            quote_qty = float(snap.equity_usd) * (intent.qty_pct_of_capital / 100.0)
            params = {
                "symbol": intent.symbol,
                "side": "BUY",
                "type": "MARKET",
                "quoteOrderQty": f"{quote_qty:.2f}",
                "newClientOrderId": intent.intent_id[:36],
            }
        else:
            base_qty = float(snap.position_base)
            params = {
                "symbol": intent.symbol,
                "side": "SELL",
                "type": "MARKET",
                "quantity": f"{base_qty:.8f}",
                "newClientOrderId": intent.intent_id[:36],
            }
        try:
            resp = kxdata.signed_post("/api/v3/order", params)
        except Exception as e:  # noqa: BLE001
            return OrderAck(
                accepted=False, order_id="", reason=f"binance_error: {e}"
            )

        fills = resp.get("fills") or []
        if fills:
            qty = sum(float(f["qty"]) for f in fills)
            cost = sum(float(f["qty"]) * float(f["price"]) for f in fills)
            fee = sum(float(f.get("commission", 0)) for f in fills)
            avg = cost / qty if qty > 0 else 0.0
            return OrderAck(
                accepted=True, order_id=str(resp.get("orderId", "")),
                fill_price=avg, qty_base=Decimal(str(qty)),
                fee_usd=fee, reason="binance_filled",
            )
        # Order accepted but no fills (e.g., LIMIT-IOC). Treat as pending.
        return OrderAck(
            accepted=False, order_id=str(resp.get("orderId", "")),
            reason=f"binance_no_fills: status={resp.get('status')}",
        )


def make_broker(cfg: BrokerConfig):
    if cfg.mode == "paper":
        return PaperBroker(cfg)
    if cfg.mode == "binance_us":
        return BinanceUSBroker(cfg)
    raise ValueError(f"unknown broker mode: {cfg.mode}")
