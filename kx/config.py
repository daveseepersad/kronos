"""Config loader. Single config.json at repo root; .env for secrets."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config.json"


@dataclass
class StrategyConfig:
    p_long_enter: float = 0.65
    p_long_exit: float = 0.50
    min_expected_move_bps: float = 25.0     # 0.25%
    magnitude_to_pct: float = 200.0          # % equity per 1% expected move
    max_pct_per_trade: float = 25.0
    stop_loss_bps: float = 300.0             # 3% realized loss → exit
    envelope_exit: bool = True               # exit if p10 < entry_price


@dataclass
class RiskConfig:
    killswitch_path: str = "var/killswitch.json"
    max_forecast_age_s: int = 7200
    daily_loss_pct: float = 5.0
    max_pct_per_trade: float = 25.0
    max_pct_total: float = 90.0


@dataclass
class BrokerConfig:
    mode: str = "paper"                     # "paper" | "binance_us"
    starting_capital_usd: float = 1000.0
    fee_bps: float = 60.0                   # taker fee, 0.60% on Binance.US
    slippage_bps: float = 5.0


@dataclass
class RunnerConfig:
    symbol: str = "BTCUSDT"
    interval: str = "1h"
    lookback: int = 360
    horizon: int = 24
    n_samples: int = 30
    temperature: float = 0.6
    top_p: float = 0.90
    tick_skew_seconds: int = 60
    dashboard_path: str = "demo.html"


@dataclass
class Config:
    runner: RunnerConfig = field(default_factory=RunnerConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    broker: BrokerConfig = field(default_factory=BrokerConfig)

    @property
    def binance_api_key(self) -> Optional[str]:
        return os.environ.get("BINANCE_US_API_KEY")

    @property
    def binance_api_secret(self) -> Optional[str]:
        return os.environ.get("BINANCE_US_API_SECRET")

    @property
    def live_money_ack(self) -> bool:
        return os.environ.get("KX_I_UNDERSTAND_REAL_MONEY", "").lower() == "yes"


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> Config:
    """Load config.json (if present) layered on top of dataclass defaults.
    Missing file is OK — we just use defaults. .env is loaded into env vars.
    """
    load_dotenv(REPO_ROOT / ".env")
    raw: dict = {}
    p = Path(path)
    if p.exists():
        raw = json.loads(p.read_text())
    cfg = Config(
        runner=RunnerConfig(**raw.get("runner", {})),
        strategy=StrategyConfig(**raw.get("strategy", {})),
        risk=RiskConfig(**raw.get("risk", {})),
        broker=BrokerConfig(**raw.get("broker", {})),
    )
    return cfg
