"""In-process Kronos forecaster.

Singleton that owns the (tokenizer, model, predictor) trio. First call
loads weights from the HuggingFace cache on the local GPU; subsequent
calls reuse them. Each `forecast()` returns a Forecast dataclass that
strategy + dashboard consume.
"""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# kronos_model lives at the repo root; import is resolved by the package layout.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kronos_model import Kronos, KronosPredictor, KronosTokenizer  # noqa: E402

from kx import Forecast, utcnow  # noqa: E402


class KronosForecaster:
    """Thread-safe lazy singleton wrapping KronosPredictor."""

    _instance: Optional["KronosForecaster"] = None
    _lock = threading.Lock()

    @classmethod
    def get(
        cls,
        model_repo: str = "NeoQuasar/Kronos-base",
        tokenizer_repo: str = "NeoQuasar/Kronos-Tokenizer-base",
        max_context: int = 512,
    ) -> "KronosForecaster":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls(model_repo, tokenizer_repo, max_context)
            return cls._instance

    def __init__(self, model_repo: str, tokenizer_repo: str, max_context: int) -> None:
        self.model_repo = model_repo
        self.tokenizer_repo = tokenizer_repo
        self.max_context = max_context
        self.tokenizer = KronosTokenizer.from_pretrained(tokenizer_repo)
        self.model = Kronos.from_pretrained(model_repo)
        self.predictor = KronosPredictor(
            self.model, self.tokenizer, max_context=max_context
        )
        self.device = self.predictor.device

    # ------------------------------------------------------------------

    def forecast(
        self,
        candles: pd.DataFrame,
        symbol: str,
        interval: str,
        horizon: int = 24,
        n_samples: int = 30,
        temperature: float = 0.6,
        top_p: float = 0.90,
    ) -> Forecast:
        """Run a probabilistic forecast and compute the demo statistics.

        `candles` must have columns: timestamps (tz-aware UTC),
        open, high, low, close, volume, amount.
        """
        if len(candles) < 8:
            raise ValueError("need at least 8 candles for a forecast")

        x_df = candles[["open", "high", "low", "close", "volume", "amount"]]
        x_ts = candles["timestamps"].dt.tz_localize(None)
        step = x_ts.iloc[-1] - x_ts.iloc[-2]
        y_ts = pd.Series(
            [x_ts.iloc[-1] + step * (i + 1) for i in range(horizon)]
        )

        self.predictor.predict(
            df=x_df,
            x_timestamp=x_ts,
            y_timestamp=y_ts,
            pred_len=horizon,
            T=temperature,
            top_k=0,
            top_p=top_p,
            sample_count=n_samples,
            verbose=False,
        )
        samples_norm = getattr(self.tokenizer, "_last_samples", None)
        if samples_norm is None:
            raise RuntimeError(
                "Kronos tokenizer is missing _last_samples — was the "
                "kronos_model patch lost? See kronos_model/kronos.py:464."
            )
        samples_norm = samples_norm[0]  # (S, T, F)

        # Inverse the normalization the predictor applied (per-feature
        # mean/std of the context window) so samples live in price space.
        raw = x_df.values.astype(np.float32)
        x_mean, x_std = raw.mean(axis=0), raw.std(axis=0)
        samples_price = samples_norm * (x_std + 1e-5) + x_mean
        close_idx = ["open", "high", "low", "close", "volume", "amount"].index("close")
        close_samples = samples_price[:, :, close_idx]   # (S, T)

        mean_close = close_samples.mean(axis=0)
        p10 = np.percentile(close_samples, 10, axis=0)
        p90 = np.percentile(close_samples, 90, axis=0)

        last_close = float(candles["close"].iloc[-1])
        upside_prob = float(np.mean(close_samples[:, -1] > last_close))

        # Volatility amplification: per-path stdev of hourly log returns
        # vs context realized vol.
        ctx_log_ret = np.diff(np.log(candles["close"].values))
        ctx_vol = float(np.std(ctx_log_ret)) or 1e-9
        anchor = np.full((close_samples.shape[0], 1), last_close)
        fc_log_ret = np.diff(np.log(np.concatenate([anchor, close_samples], axis=1)), axis=1)
        vol_amp = float(np.mean(np.std(fc_log_ret, axis=1)) / ctx_vol) - 1.0

        return Forecast(
            symbol=symbol,
            interval=interval,
            generated_at=utcnow(),
            last_close=last_close,
            mean_close=mean_close.tolist(),
            p10_close=p10.tolist(),
            p90_close=p90.tolist(),
            min_close=close_samples.min(axis=0).tolist(),
            max_close=close_samples.max(axis=0).tolist(),
            samples=close_samples,
            upside_probability=upside_prob,
            vol_amplification=vol_amp,
            horizon=horizon,
        )
