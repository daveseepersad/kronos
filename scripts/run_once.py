"""Run a single tick (fetch → forecast → strategy → risk → broker → ledger).
Exits 0 on success regardless of HOLD vs FILL — both are valid outcomes.
"""
from __future__ import annotations

import asyncio
import json
import logging
import sys

from kx.runner import run_once
from kx.dashboard import render_from_state
from kx.config import load_config


def main() -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    res = asyncio.run(run_once())
    print(json.dumps(res, indent=2, default=str))
    try:
        cfg = load_config()
        p = render_from_state(cfg)
        print(f"dashboard: {p}")
    except Exception as e:  # noqa: BLE001
        print(f"dashboard render failed: {e}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
