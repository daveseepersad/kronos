"""Binance.US data fetch (klines + reference price + signed account ops).

Only the klines endpoint is used in paper mode. The signed endpoints
live here so the live BinanceUSBroker stays small.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import time
import urllib.parse
from typing import Optional

import httpx
import pandas as pd

BINANCE_US = "https://api.binance.us"


def _api_headers() -> dict[str, str]:
    key = os.environ.get("BINANCE_US_API_KEY")
    return {"X-MBX-APIKEY": key} if key else {}


def fetch_klines(symbol: str, interval: str, limit: int) -> pd.DataFrame:
    """Public endpoint — no auth required, but we include the API key for
    higher rate limits. Returns naive-UTC timestamps and float prices.
    Drops the in-progress final candle so callers always see closed bars.
    """
    r = httpx.get(
        f"{BINANCE_US}/api/v3/klines",
        params={"symbol": symbol, "interval": interval, "limit": limit},
        headers=_api_headers(),
        timeout=30,
    )
    r.raise_for_status()
    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_asset_volume", "trades",
        "taker_buy_base", "taker_buy_quote", "ignore",
    ]
    df = pd.DataFrame(r.json(), columns=cols)
    for c in ["open", "high", "low", "close", "volume", "quote_asset_volume"]:
        df[c] = df[c].astype(float)
    df["timestamps"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["amount"] = df["quote_asset_volume"]
    df = df[["timestamps", "open", "high", "low", "close", "volume", "amount"]]
    # Drop in-progress bar if the last open_time is within one interval.
    interval_ms = _interval_ms(interval)
    now_ms = int(time.time() * 1000)
    if interval_ms and (now_ms - int(r.json()[-1][0])) < interval_ms:
        df = df.iloc[:-1].reset_index(drop=True)
    return df


def _interval_ms(interval: str) -> Optional[int]:
    units = {"m": 60_000, "h": 3_600_000, "d": 86_400_000}
    try:
        return int(interval[:-1]) * units[interval[-1]]
    except Exception:
        return None


def last_price(symbol: str) -> float:
    r = httpx.get(
        f"{BINANCE_US}/api/v3/ticker/price",
        params={"symbol": symbol}, headers=_api_headers(), timeout=10,
    )
    r.raise_for_status()
    return float(r.json()["price"])


# ---- signed (live) ------------------------------------------------------

def _sign(params: dict, secret: str) -> str:
    qs = urllib.parse.urlencode(params)
    sig = hmac.new(secret.encode(), qs.encode(), hashlib.sha256).hexdigest()
    return f"{qs}&signature={sig}"


def signed_post(path: str, params: dict) -> dict:
    """Live REST call: POST /api/v3/order etc. Raises if keys missing."""
    key = os.environ.get("BINANCE_US_API_KEY")
    secret = os.environ.get("BINANCE_US_API_SECRET")
    if not key or not secret:
        raise RuntimeError("BINANCE_US_API_KEY/SECRET missing")
    params = {**params, "timestamp": int(time.time() * 1000), "recvWindow": 5000}
    body = _sign(params, secret)
    r = httpx.post(
        f"{BINANCE_US}{path}",
        content=body,
        headers={
            "X-MBX-APIKEY": key,
            "Content-Type": "application/x-www-form-urlencoded",
        },
        timeout=15,
    )
    if r.status_code >= 400:
        raise RuntimeError(f"binance signed_post {path} {r.status_code}: {r.text}")
    return r.json()


def signed_get(path: str, params: Optional[dict] = None) -> dict:
    key = os.environ.get("BINANCE_US_API_KEY")
    secret = os.environ.get("BINANCE_US_API_SECRET")
    if not key or not secret:
        raise RuntimeError("BINANCE_US_API_KEY/SECRET missing")
    params = dict(params or {})
    params["timestamp"] = int(time.time() * 1000)
    params["recvWindow"] = 5000
    qs = _sign(params, secret)
    r = httpx.get(
        f"{BINANCE_US}{path}?{qs}", headers={"X-MBX-APIKEY": key}, timeout=15,
    )
    if r.status_code >= 400:
        raise RuntimeError(f"binance signed_get {path} {r.status_code}: {r.text}")
    return r.json()
