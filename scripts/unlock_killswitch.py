"""Unlock the runner (only Dave should ever run this)."""
from __future__ import annotations

from kx.config import load_config
from kx.risk import unlock_killswitch


def main() -> int:
    cfg = load_config()
    if unlock_killswitch(cfg.risk):
        print("killswitch unlocked.")
        return 0
    print("killswitch already unlocked.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
