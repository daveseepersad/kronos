"""Render demo.html from var/last_forecast.json (live state, includes
positions + PnL + fill markers) if available, otherwise fall back to the
one-shot forecast.json output.
"""
from __future__ import annotations

from pathlib import Path

from kx.config import REPO_ROOT, load_config

LAST = REPO_ROOT / "var" / "last_forecast.json"
ONESHOT = REPO_ROOT / "forecast.json"


def main() -> int:
    cfg = load_config()
    if LAST.exists():
        from kx.dashboard import render_from_state
        p = render_from_state(cfg)
        print(f"wrote {p} (live state)")
        return 0

    # Fallback: simulate the live var/last_forecast.json from forecast.json
    # so the standalone demo.html still works without ever running a tick.
    if not ONESHOT.exists():
        print("no forecast.json or var/last_forecast.json — run forecast.py first")
        return 2
    import json
    data = json.loads(ONESHOT.read_text())
    data.setdefault("portfolio", {"position_base": "0", "avg_entry_price": 0.0,
                                  "cash_usd": str(cfg.broker.starting_capital_usd),
                                  "realized_pnl_today_usd": 0.0})
    (REPO_ROOT / "var").mkdir(exist_ok=True)
    LAST.write_text(json.dumps(data))
    from kx.dashboard import render_from_state
    p = render_from_state(cfg)
    print(f"wrote {p} (from one-shot forecast.json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
