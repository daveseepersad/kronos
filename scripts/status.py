"""Print current portfolio state + last few ledger events."""
from __future__ import annotations

import sys

from kx.config import load_config, REPO_ROOT
from kx.data import last_price
from kx.ledger import JsonlLedger
from kx.portfolio import realized_pnl_today, rebuild
from kx.risk import killswitch_locked


def main() -> int:
    cfg = load_config()
    var = REPO_ROOT / "var"
    trades_dir = var / "ledgers" / "trades"

    try:
        px = last_price(cfg.runner.symbol)
    except Exception as e:  # noqa: BLE001
        print(f"warning: last_price fetch failed ({e}); using 0", file=sys.stderr)
        px = 0.0
    snap = rebuild(trades_dir, cfg.broker.starting_capital_usd, last_price=px)
    pnl_today = realized_pnl_today(trades_dir)
    locked, reason = killswitch_locked(cfg.risk)

    print(f"symbol           {cfg.runner.symbol}")
    print(f"last_price       ${px:,.2f}")
    print(f"position_base    {snap.position_base}")
    print(f"avg_entry_price  ${snap.avg_entry_price:,.2f}")
    print(f"cash_usd         ${snap.cash_usd}")
    print(f"equity_usd       ${snap.equity_usd}")
    print(f"exposure_pct     {snap.exposure_pct:.2f}%")
    print(f"realized_pnl_today ${pnl_today:,.2f}")
    print(f"killswitch       {'LOCKED — ' + reason if locked else 'unlocked'}")

    led = JsonlLedger("decisions", var / "ledgers" / "decisions")
    last = list(led.replay())[-5:]
    print("---- last decisions ----")
    for r in last:
        print(f"  {r['ts_utc']}  {r['event']}  {r.get('reason') or ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
