"""Append-only JSONL ledger with SHA-256 prev-hash chain.

Each row carries:
  ts_utc       — wall-clock ISO
  prev_hash    — sha256 of prior canonical row (genesis = "0" * 64)
  row_hash     — sha256 of canonical(this row, sans row_hash)
  event        — caller-supplied string label
  ...          — caller-supplied payload (must be json-serializable)

verify_chain() re-walks the file and reports the first mismatch.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

GENESIS_HASH = "0" * 64


def _canonical(obj: dict) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def _sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


class JsonlLedger:
    """Daily-rotated JSONL ledger. Thread-unsafe — call from one process."""

    def __init__(self, name: str, dirpath: Path | str) -> None:
        self.name = name
        self.dirpath = Path(dirpath)
        self.dirpath.mkdir(parents=True, exist_ok=True)
        self._last_hash: str | None = None

    # ---- write -------------------------------------------------------

    def _today_path(self) -> Path:
        day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        return self.dirpath / f"{self.name}-{day}.jsonl"

    def _bootstrap_last_hash(self) -> str:
        if self._last_hash is not None:
            return self._last_hash
        # Walk every file in name-*.jsonl order, take the last row_hash.
        files = sorted(self.dirpath.glob(f"{self.name}-*.jsonl"))
        last = GENESIS_HASH
        for f in files:
            with f.open() as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        last = json.loads(line)["row_hash"]
                    except Exception:
                        continue
        self._last_hash = last
        return last

    def append(self, event: str, **payload) -> str:
        prev = self._bootstrap_last_hash()
        row = {
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            "event": event,
            "prev_hash": prev,
            **payload,
        }
        row["row_hash"] = _sha256(_canonical(row))
        with self._today_path().open("a") as fh:
            fh.write(json.dumps(row, default=str) + "\n")
        self._last_hash = row["row_hash"]
        return row["row_hash"]

    # ---- read --------------------------------------------------------

    def replay(self) -> Iterator[dict]:
        for f in sorted(self.dirpath.glob(f"{self.name}-*.jsonl")):
            with f.open() as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        yield json.loads(line)

    def verify_chain(self) -> tuple[bool, str]:
        prev = GENESIS_HASH
        for row in self.replay():
            expected_prev = prev
            stated_prev = row.get("prev_hash")
            stated_hash = row.get("row_hash")
            if stated_prev != expected_prev:
                return False, f"prev_hash mismatch at row {row}"
            row_copy = {k: v for k, v in row.items() if k != "row_hash"}
            recomputed = _sha256(_canonical(row_copy))
            if recomputed != stated_hash:
                return False, f"row_hash mismatch at row {row}"
            prev = stated_hash
        return True, "ok"


# ---- CLI ----------------------------------------------------------------

def _main(argv: list[str]) -> int:
    if len(argv) < 3 or argv[1] != "verify":
        print("usage: python -m kx.ledger verify <ledger-dir>")
        return 2
    root = Path(argv[2])
    rc = 0
    for sub in ("decisions", "trades"):
        led_dir = root / sub
        if not led_dir.exists():
            print(f"  (skip) {led_dir} missing")
            continue
        ok, msg = JsonlLedger(sub, led_dir).verify_chain()
        print(f"  {sub}: {'OK' if ok else 'FAIL'} — {msg}")
        if not ok:
            rc = 1
    return rc


if __name__ == "__main__":
    import sys
    raise SystemExit(_main(sys.argv))
