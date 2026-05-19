"""Long-running scheduler. Aligns to candle close + tick_skew_seconds."""
from __future__ import annotations

import asyncio
import logging

from kx.runner import run_forever


def main() -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    asyncio.run(run_forever())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
