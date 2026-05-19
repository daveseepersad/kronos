"""One-shot forecast → forecast.json (back-compat with the original demo).

For the live trading loop, prefer `scripts/run_once.py` or
`scripts/run_forever.py`; this file remains so the original
`forecast.py → render_demo.py` flow still works for snapshot reports.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from kx.config import load_config, REPO_ROOT
from kx.data import fetch_klines
from kx.forecaster import KronosForecaster


def main() -> int:
    cfg = load_config()
    candles = fetch_klines(cfg.runner.symbol, cfg.runner.interval, cfg.runner.lookback + 4)
    candles = candles.tail(cfg.runner.lookback).reset_index(drop=True)

    fc = KronosForecaster.get().forecast(
        candles=candles, symbol=cfg.runner.symbol, interval=cfg.runner.interval,
        horizon=cfg.runner.horizon, n_samples=cfg.runner.n_samples,
        temperature=cfg.runner.temperature, top_p=cfg.runner.top_p,
    )

    from datetime import timedelta
    out = {
        "symbol": cfg.runner.symbol, "interval": cfg.runner.interval,
        "generated_at": fc.generated_at.isoformat(),
        "context": {
            "timestamps": [t.isoformat() for t in candles["timestamps"]],
            "open": candles["open"].tolist(), "high": candles["high"].tolist(),
            "low": candles["low"].tolist(), "close": candles["close"].tolist(),
        },
        "forecast": {
            "timestamps": [
                (candles["timestamps"].iloc[-1] + timedelta(hours=i + 1)).isoformat()
                for i in range(fc.horizon)
            ],
            "mean_close": fc.mean_close, "p10_close": fc.p10_close,
            "p90_close": fc.p90_close, "min_close": fc.min_close,
            "max_close": fc.max_close, "paths": fc.samples.tolist(),
        },
        "metrics": {
            "upside_probability_24h": fc.upside_probability,
            "volatility_amplification_24h": fc.vol_amplification,
            "last_close": fc.last_close,
        },
        "sampling": {
            "temperature": cfg.runner.temperature, "top_p": cfg.runner.top_p,
            "sample_count": cfg.runner.n_samples,
            "lookback": cfg.runner.lookback, "pred_len": cfg.runner.horizon,
            "model": "NeoQuasar/Kronos-base",
            "tokenizer": "NeoQuasar/Kronos-Tokenizer-base",
        },
    }
    (REPO_ROOT / "forecast.json").write_text(json.dumps(out))
    print(f"wrote {REPO_ROOT / 'forecast.json'}")
    print(f"  upside_prob_24h = {fc.upside_probability * 100:.1f}%")
    print(f"  vol_amp_24h     = {fc.vol_amplification * 100:+.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
