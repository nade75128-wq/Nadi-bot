"""Public market data (read-only, no API keys): EUR/USD, GBP/USD, USD/JPY, BTC/USD.
Providers are tried in order (Kraken, Coinbase, Yahoo Finance). If none works, get_candles returns an
EMPTY frame labelled 'Unavailable': production never substitutes simulated prices.
Simulated candles exist only for automated tests (offline=True / BOS_OFFLINE=1)."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import requests

INSTRUMENTS = {  # start/vol are used only by the test-mode generator
    "EUR/USD": {"kraken": "EURUSD", "yahoo": "EURUSD=X", "dec": 5, "kind": "fx", "start": 1.0850, "vol": 0.00015},
    "GBP/USD": {"kraken": "GBPUSD", "yahoo": "GBPUSD=X", "dec": 5, "kind": "fx", "start": 1.2700, "vol": 0.00020},
    "USD/JPY": {"kraken": "USDJPY", "yahoo": "JPY=X", "dec": 3, "kind": "fx", "start": 150.00, "vol": 0.00018},
    "BTC/USD": {"kraken": "XBTUSD", "coinbase": "BTC-USD", "yahoo": "BTC-USD", "dec": 2, "kind": "crypto",
                "start": 65000.0, "vol": 0.0009},
}
TIMEFRAMES = {"1m": 1, "5m": 5, "15m": 15, "1h": 60}
COLS = ["ts", "time", "open", "high", "low", "close", "volume"]
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; edu-signal-dashboard/3.0)"}
TIMEOUT = 6
EPOCH = 1767225600  # 2026-01-01 UTC, anchor for the test-mode generator
ORDER = ("kraken", "coinbase", "yahoo")
NAMES = {"kraken": "Kraken", "coinbase": "Coinbase", "yahoo": "Yahoo Finance"}
EXPECTED = (requests.RequestException, ValueError, KeyError, IndexError, TypeError, StopIteration)


class DataError(Exception):
    pass


def _frame(rows) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df = df.astype({"ts": "int64", "open": float, "high": float, "low": float,
                    "close": float, "volume": float})
    df = df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    df["time"] = pd.to_datetime(df["ts"], unit="s")
    return df[COLS]


def fetch_kraken(sym: str, minutes: int) -> pd.DataFrame:
    r = requests.get("https://api.kraken.com/0/public/OHLC", headers=HEADERS, timeout=TIMEOUT,
                     params={"pair": INSTRUMENTS[sym]["kraken"], "interval": minutes})
    r.raise_for_status()
    j = r.json()
    if j.get("error"):
        raise DataError("; ".join(j["error"]))
    res = j["result"]
    key = next(k for k in res if k != "last")
    # row: [time, open, high, low, close, vwap, volume, count]
    return _frame([(c[0], c[1], c[2], c[3], c[4], c[6]) for c in res[key]])


def fetch_coinbase(sym: str, minutes: int) -> pd.DataFrame:
    r = requests.get(f"https://api.exchange.coinbase.com/products/{INSTRUMENTS[sym]['coinbase']}/candles",
                     headers=HEADERS, timeout=TIMEOUT, params={"granularity": minutes * 60})
    r.raise_for_status()
    # row: [time, low, high, open, close, volume], newest first
    return _frame([(c[0], c[3], c[2], c[1], c[4], c[5]) for c in r.json()])


def fetch_yahoo(sym: str, minutes: int) -> pd.DataFrame:
    interval = {1: "1m", 5: "5m", 15: "15m", 60: "60m"}[minutes]
    rng = {1: "2d", 5: "5d", 15: "10d", 60: "1mo"}[minutes]
    r = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{INSTRUMENTS[sym]['yahoo']}",
                     headers=HEADERS, timeout=TIMEOUT, params={"interval": interval, "range": rng})
    r.raise_for_status()
    j = r.json()["chart"]
    if j.get("error") or not j.get("result"):
        raise DataError(str(j.get("error")))
    res = j["result"][0]
    q = res["indicators"]["quote"][0]
    rows = [(t, o, h, l, c, v or 0.0) for t, o, h, l, c, v in
            zip(res["timestamp"], q["open"], q["high"], q["low"], q["close"], q["volume"])
            if None not in (o, h, l, c)]
    return _frame(rows)


def hash_seed(sym: str, minutes: int) -> int:
    return sum(ord(c) * 31 ** i for i, c in enumerate(f"{sym}|{minutes}")) % (2**32)


def synthetic(sym: str, minutes: int, now: float | None = None, n: int = 720) -> pd.DataFrame:
    """TEST ONLY: deterministic random-walk candles that roll forward with the clock."""
    cfg, step = INSTRUMENTS[sym], 60 * minutes
    idx_now = int((time.time() if now is None else now) // step)
    total = max(idx_now - EPOCH // step + 1, n)
    z = np.random.default_rng(hash_seed(sym, minutes)).normal(size=(total, 3))
    close = cfg["start"] * np.exp(np.cumsum(cfg["vol"] * np.sqrt(minutes) * z[:, 0]))
    open_ = np.r_[cfg["start"], close[:-1]]
    high = np.maximum(open_, close) * (1 + np.abs(z[:, 1]) * cfg["vol"] / 3)
    low = np.minimum(open_, close) * (1 - np.abs(z[:, 2]) * cfg["vol"] / 3)
    ts = (idx_now - total + 1 + np.arange(total)) * step
    df = _frame(list(zip(ts, open_, high, low, close, np.abs(z[:, 1]) * 100)))
    return df.tail(n).reset_index(drop=True)


def closed(df: pd.DataFrame, minutes: int, now: float | None = None) -> pd.DataFrame:
    """Drop the still-forming candle so signals/backtests only use finished data."""
    now = time.time() if now is None else now
    return df[df["ts"] + minutes * 60 <= now].reset_index(drop=True)


def is_stale(df: pd.DataFrame, minutes: int, now: float | None = None) -> bool:
    """True when the newest candle is older than 3 candles (min 10 min): market closed or feed stuck."""
    now = time.time() if now is None else now
    return df.empty or now - int(df["ts"].iloc[-1]) > max(180 * minutes, 600)


def get_candles(sym: str, tf: str, offline: bool = False, now: float | None = None):
    """Return (candles, label). Never raises. Empty frame + 'Unavailable' label if no real data."""
    minutes = TIMEFRAMES[tf]
    now = time.time() if now is None else now
    if offline:
        return synthetic(sym, minutes, now), "TEST DATA · simulated"
    cfg, errors, stale = INSTRUMENTS[sym], [], []
    for name in ORDER:
        if name not in cfg:
            continue
        try:
            df = globals()[f"fetch_{name}"](sym, minutes)
        except (*EXPECTED, DataError) as e:
            errors.append(f"{NAMES[name]}: {type(e).__name__}")
            continue
        if len(df) < 50:
            errors.append(f"{NAMES[name]}: too little data")
        elif not is_stale(df, minutes, now):
            return df, f"Live · {NAMES[name]}"
        else:
            stale.append((int(df["ts"].iloc[-1]), name, df))
    if stale:  # every provider is stale (e.g. weekend FX close): return the freshest, app pauses signals
        _, name, df = max(stale, key=lambda x: x[0])
        return df, f"Live · {NAMES[name]}"
    return pd.DataFrame(columns=COLS), "Unavailable · " + ("; ".join(errors) or "no provider")


if __name__ == "__main__":  # live connectivity check:  python marketdata.py
    for s, cfg in INSTRUMENTS.items():
        for name in ORDER:
            if name not in cfg:
                continue
            t0 = time.time()
            try:
                d = globals()[f"fetch_{name}"](s, 1)
                age = (time.time() - d.ts.iloc[-1]) / 60
                print(f"OK   {NAMES[name]:14} {s}: {len(d)} candles, last {d.close.iloc[-1]}, {age:.0f} min old, {time.time()-t0:.1f}s")
            except Exception as e:  # noqa: BLE001
                print(f"FAIL {NAMES[name]:14} {s}: {type(e).__name__}: {e}")
