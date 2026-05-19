# invest-kronos — live paper-trading bot on top of Kronos-base

This started as a one-shot recreation of the [Kronos-demo][kronos-demo]
BTC/USDT forecast on Binance.US. It is now a **paper-first live trading
bot** that runs Kronos-base in-process, decides buy/sell on every closed
candle, and tracks an auditable virtual portfolio. The same code path
goes live by flipping one config line.

[kronos-demo]: https://shiyu-coder.github.io/Kronos-demo/

It is intentionally **independent of `invest/`** (the larger crypto bot
project): we share only the Kronos model weights from the local HF
cache.

## What it does on each tick

1. Fetch the last 360 hours of 1h BTC/USDT klines from Binance.US.
2. Run `NeoQuasar/Kronos-base` in-process (102M, T=0.6, top_p=0.90,
   N=30 Monte Carlo paths) for a 24h probabilistic forecast.
3. Compute the demo statistics — `upside_probability(24h)`,
   `volatility_amplification(24h)`, per-path envelope.
4. Reconstruct the paper portfolio from the trades ledger.
5. **KronosProbThreshold** decides:
   - **flat → long** when `upside_prob ≥ 0.65` AND expected move ≥ 25 bps
   - **long → flat** when `upside_prob ≤ 0.50`, hit stop loss, or the
     forecast 10th-percentile dips below entry price
   - **hold** otherwise
6. `RiskGate` enforces caps (per-trade, gross exposure, daily-loss,
   forecast staleness, killswitch file).
7. `PaperBroker` simulates the fill (taker fee + slippage) and writes
   to a hash-chained JSONL trades ledger.
8. Dashboard (`demo.html`) re-renders with current position, realized
   PnL today, and fill markers on the price chart.

## Quick start (Z8)

```bash
cd ~/invest-kronos
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python torch numpy pandas einops \
  huggingface_hub safetensors tqdm matplotlib python-dotenv httpx pytest

# One-shot smoke
.venv/bin/python -m scripts.run_once
.venv/bin/python -m scripts.status
.venv/bin/python -m kx.ledger verify var/ledgers/

# Long-running paper trader (1h cadence)
cp infra/systemd/*.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now invest-kronos.service
systemctl --user enable --now invest-kronos-dashboard.service
# → http://z8.lan:8765/demo.html
```

## Going live (gated)

Live trading is intentionally inconvenient:

1. Edit `config.json` → `broker.mode = "binance_us"`.
2. Add `Environment=KX_I_UNDERSTAND_REAL_MONEY=yes` to the systemd unit
   (or export it in your shell).
3. `.env` already has `BINANCE_US_API_KEY` / `BINANCE_US_API_SECRET`.
4. `systemctl --user restart invest-kronos`.

The runner refuses to instantiate `BinanceUSBroker` unless both the env
ack and the API key/secret pair are present. Per the v1 plan, leave
`max_pct_per_trade` very low until 14 days of live ledger data is in.

## Killswitch

```bash
# Stop the runner from placing any new orders.
.venv/bin/python -m scripts.lock_killswitch "drawdown"

# Re-enable (operator only).
.venv/bin/python -m scripts.unlock_killswitch
```

The risk gate also auto-locks if equity drops below `daily_loss_pct`
of starting capital.

## Layout

```
invest-kronos/
├── kronos_model/                vendored Kronos (with MC-sample patch)
├── kx/
│   ├── __init__.py              dataclasses: Forecast, OrderIntent, ...
│   ├── config.py                config.json + .env loader
│   ├── data.py                  Binance.US klines + signed REST
│   ├── forecaster.py            singleton in-process Kronos
│   ├── strategy.py              KronosProbThreshold
│   ├── broker.py                PaperBroker + BinanceUSBroker
│   ├── risk.py                  ordered checks + killswitch
│   ├── portfolio.py             rebuild_from_ledger + realized PnL
│   ├── ledger.py                hash-chained JSONL
│   ├── runner.py                async tick loop
│   └── dashboard.py             plotly demo.html with fill markers
├── scripts/                     run_once / run_forever / status / killswitch
├── infra/systemd/               2 user units (runner + http dashboard)
├── tests/                       15 tests; pytest in ~1s
├── config.json                  knobs
├── forecast.py                  back-compat one-shot → forecast.json
├── render_demo.py               back-compat one-shot → demo.html
└── var/                         ledgers, killswitch, last_forecast.json
```

## Verification (before any real capital)

- `pytest tests/` — strategy transitions + risk caps + ledger chain
- `python -m scripts.run_once` — one full tick against live Binance.US
- 72-hour paper soak — verify with `python -m kx.ledger verify var/ledgers/`
- Live dry-run at $10 size before any real position

## Paper learnings from arXiv:2508.02739 applied

| Paper finding | Where it lands here |
|---|---|
| T=0.6, top_p=0.90, multi-sample ensemble | `config.json` runner block |
| `max_context=512` | `KronosPredictor(max_context=512)` |
| Temporal embeddings (minute/hour/weekday/day/month) | `calc_time_stamps` from naive UTC `dt` |
| Inputs O/H/L/C + volume + amount | Binance.US `quote_asset_volume` mapped to `amount` |
| Probabilistic output → ensemble decoded paths | `tokenizer._last_samples` patch in `kronos_model/kronos.py` |

## What we explicitly do NOT do in v1

- Shorts. Long/flat only.
- Order types beyond `MARKET`. Limit orders later.
- Multi-strategy ensemble.
- WebSocket data feed (we poll the closed candle).
- Anything in `invest/` is read-only; nothing is imported across.
