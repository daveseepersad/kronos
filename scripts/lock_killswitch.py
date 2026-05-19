"""Lock the runner. Idempotent — writing the killswitch file twice still locks."""
from __future__ import annotations

import sys

from kx.config import load_config
from kx.risk import trigger_killswitch


def main(argv: list[str]) -> int:
    cfg = load_config()
    reason = " ".join(argv[1:]) or "manual"
    trigger_killswitch(cfg.risk, reason=reason, locked_by="operator")
    print(f"killswitch locked: {reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
