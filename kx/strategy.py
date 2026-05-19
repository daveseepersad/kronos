"""KronosProbThreshold — long/flat strategy keyed on upside probability.

Decision rules per tick:
  - Flat → Long: upside_prob ≥ p_long_enter AND |expected_move_bps|
                 ≥ min_expected_move_bps → buy size proportional to the
                 expected move, capped by max_pct_per_trade.
  - Long → Flat: upside_prob ≤ p_long_exit, OR realized PnL ≤ -stop_loss
                 (against avg_entry_price), OR (envelope_exit and the
                 forecast p10 dips below the entry price).
  - Hold otherwise.

Single intent per tick (no pyramiding). No shorts in v1.
"""
from __future__ import annotations

from typing import Optional
from uuid import uuid4

from kx import Forecast, OrderIntent, PortfolioSnapshot, utcnow
from kx.config import StrategyConfig


class KronosProbThreshold:
    name = "kronos_prob_threshold"

    def __init__(self, cfg: StrategyConfig) -> None:
        self.cfg = cfg

    def decide(
        self, fc: Forecast, snap: PortfolioSnapshot
    ) -> tuple[Optional[OrderIntent], str]:
        """Returns (intent_or_None, human-readable reason)."""
        cfg = self.cfg
        last = fc.last_close
        terminal = fc.mean_close[-1]
        move_pct = (terminal - last) / last if last > 0 else 0.0
        move_bps = move_pct * 10_000

        # --- already long: look for exit reasons ----------------------
        if not snap.is_flat:
            entry = snap.avg_entry_price or snap.last_price
            pnl_bps = (snap.last_price - entry) / entry * 10_000 if entry else 0.0
            if fc.upside_probability <= cfg.p_long_exit:
                return self._sell(fc, snap, f"exit: p={fc.upside_probability:.2f} ≤ p_exit"), "EXIT_PROB"
            if pnl_bps <= -cfg.stop_loss_bps:
                return self._sell(fc, snap, f"exit: stop_loss pnl={pnl_bps:.0f}bps"), "EXIT_STOP"
            if cfg.envelope_exit and fc.p10_close[-1] < entry:
                return self._sell(fc, snap, f"exit: p10 {fc.p10_close[-1]:.0f} < entry {entry:.0f}"), "EXIT_ENV"
            return None, f"HOLD long pnl={pnl_bps:+.0f}bps p={fc.upside_probability:.2f}"

        # --- flat: look for entry reasons -----------------------------
        if fc.upside_probability < cfg.p_long_enter:
            return None, f"HOLD flat p={fc.upside_probability:.2f} < {cfg.p_long_enter:.2f}"
        if abs(move_bps) < cfg.min_expected_move_bps:
            return None, f"HOLD flat |move|={move_bps:.0f}bps < {cfg.min_expected_move_bps:.0f}"
        if move_pct <= 0:
            return None, f"HOLD flat: prob OK but mean move negative ({move_bps:.0f}bps)"

        qty_pct = min(cfg.max_pct_per_trade, abs(move_pct) * 100.0 * cfg.magnitude_to_pct)
        intent = OrderIntent(
            intent_id=str(uuid4()),
            ts_utc=utcnow().isoformat(),
            symbol=fc.symbol,
            side="buy",
            qty_pct_of_capital=round(qty_pct, 4),
            order_type="market",
            strategy=self.name,
            forecast_id=None,
            reason=f"BUY p={fc.upside_probability:.2f} move={move_bps:+.0f}bps",
        )
        return intent, intent.reason

    # ------------------------------------------------------------------

    def _sell(self, fc: Forecast, snap: PortfolioSnapshot, reason: str) -> OrderIntent:
        # Liquidate full position. qty_pct_of_capital is interpreted by
        # the broker against current equity; for a SELL we mark
        # qty_pct_of_capital as snap.exposure_pct so the broker sells
        # exactly the held base amount.
        return OrderIntent(
            intent_id=str(uuid4()),
            ts_utc=utcnow().isoformat(),
            symbol=fc.symbol,
            side="sell",
            qty_pct_of_capital=round(snap.exposure_pct, 4),
            order_type="market",
            strategy=self.name,
            forecast_id=None,
            reason=reason,
        )
