"""Simulation, indicators, signals and virtual account. No network, no brokers."""
from __future__ import annotations

import numpy as np
import pandas as pd

DISCLAIMER = (
    "EDUCATIONAL SIMULATION ONLY. Market data is public and read-only; all trades are paper trades with virtual money. Signals come from simple indicator rules. "
    "They are not predictions, not guaranteed and not financial advice. Binary options are high-risk "
    "and restricted in many countries."
)
PAYOUT = 0.80  # profit on a winning trade, as a fraction of stake

# ----------------------------------------------------------------- indicators
def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def rsi(s: pd.Series, n: int = 14) -> pd.Series:
    d = s.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return (100 - 100 / (1 + gain / loss)).fillna(50)


def macd(s: pd.Series, fast=12, slow=26, signal=9) -> pd.DataFrame:
    line = ema(s, fast) - ema(s, slow)
    sig = ema(line, signal)
    return pd.DataFrame({"macd": line, "macd_signal": sig, "macd_hist": line - sig})


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ema9"], out["ema21"] = ema(out["close"], 9), ema(out["close"], 21)
    out["rsi"] = rsi(out["close"])
    return out.join(macd(out["close"]))


# -------------------------------------------------------------------- signals
def score_signal(ema_fast, ema_slow, rsi_v, hist, prev_hist) -> dict:
    """Each indicator votes +1 (bullish), -1 (bearish) or 0. |sum| >= 2 -> CALL/PUT."""
    reasons = []
    v = 1 if ema_fast > ema_slow else -1
    reasons.append(("EMA 9/21", v, "EMA9 is above EMA21: short-term uptrend." if v > 0
                    else "EMA9 is below EMA21: short-term downtrend."))
    if rsi_v < 35:
        v, t = 1, f"RSI {rsi_v:.0f} is oversold: a bounce is possible."
    elif rsi_v > 65:
        v, t = -1, f"RSI {rsi_v:.0f} is overbought: a pullback is possible."
    else:
        v, t = 0, f"RSI {rsi_v:.0f} is neutral: no extreme."
    reasons.append(("RSI 14", v, t))
    if hist > 0 and hist > prev_hist:
        v, t = 1, "MACD histogram is positive and rising: bullish momentum."
    elif hist < 0 and hist < prev_hist:
        v, t = -1, "MACD histogram is negative and falling: bearish momentum."
    else:
        v, t = 0, "MACD histogram is fading or mixed: momentum unclear."
    reasons.append(("MACD", v, t))
    score = sum(r[1] for r in reasons)
    signal = "CALL" if score >= 2 else "PUT" if score <= -2 else "WAIT"
    bull, bear = sum(r[1] > 0 for r in reasons), sum(r[1] < 0 for r in reasons)
    confirmations = bull if signal == "CALL" else bear if signal == "PUT" else max(bull, bear)
    return {"signal": signal, "score": score, "confirmations": confirmations,
            "reasons": reasons, "disclaimer": DISCLAIMER}


def generate_signal(df: pd.DataFrame) -> dict:
    if len(df) < 35:
        return {"signal": "WAIT", "score": 0, "confirmations": 0, "disclaimer": DISCLAIMER, "values": {},
                "reasons": [("Data", 0, "Not enough candles yet for reliable indicators.")]}
    d = add_indicators(df)
    a, b = d.iloc[-1], d.iloc[-2]
    out = score_signal(a.ema9, a.ema21, a.rsi, a.macd_hist, b.macd_hist)
    out["values"] = {"ema9": a.ema9, "ema21": a.ema21, "rsi": a.rsi, "macd": a.macd,
                     "macd_signal": a.macd_signal, "hist": a.macd_hist}
    return out


STRENGTH = {3: "Strong", 2: "Moderate"}


def describe_signal(closed_df: pd.DataFrame, minutes: int) -> dict:
    """Signal on the last CLOSED candle, stamped with when it was generated and its entry price."""
    sig = generate_signal(closed_df)
    sig["strength"] = "None" if sig["signal"] == "WAIT" else STRENGTH.get(sig["confirmations"], "Weak")
    if len(closed_df):
        last = closed_df.iloc[-1]
        sig["generated_ts"] = int(last["ts"]) + 60 * minutes  # candle close time
        sig["generated_at"] = pd.to_datetime(sig["generated_ts"], unit="s")
        sig["entry"] = float(last["close"])
    return sig


# -------------------------------------------------------------------- account
class Account:
    """Virtual account. Trades settle against 1-minute candle timestamps (real or demo data)."""

    def __init__(self, balance: float = 1000.0):
        self.start_balance = self.balance = float(balance)
        self.trades: list[dict] = []

    def place(self, symbol, direction, stake, entry, entry_ts, expiry_min, opened="") -> dict:
        if direction not in ("CALL", "PUT"):
            raise ValueError("Direction must be CALL or PUT.")
        if stake <= 0 or stake > self.balance:
            raise ValueError("Stake must be positive and within your virtual balance.")
        self.balance -= stake
        t = {"id": len(self.trades) + 1, "opened": opened, "symbol": symbol,
             "direction": direction, "stake": float(stake), "entry": float(entry),
             "entry_ts": int(entry_ts), "expiry_ts": int(entry_ts) + 60 * int(expiry_min),
             "status": "OPEN", "exit": None, "pnl": 0.0}
        self.trades.append(t)
        return t

    def settle(self, frames: dict) -> list[dict]:
        """Exit price = close of the 1-min candle opening at expiry_ts, once that candle has closed."""
        done = []
        for t in self.trades:
            df = frames.get(t["symbol"])
            if t["status"] != "OPEN" or df is None or df.empty:
                continue
            if df["ts"].iloc[-1] < t["expiry_ts"] + 60:
                continue  # expiry candle still forming
            prior = df[df["ts"] <= t["expiry_ts"]]
            if prior.empty:  # expiry fell outside the fetched history: refund
                t["status"] = "VOID"
                self.balance += t["stake"]
                done.append(t)
                continue
            t["exit"] = float(prior["close"].iloc[-1])
            up, down = t["exit"] > t["entry"], t["exit"] < t["entry"]
            if (t["direction"] == "CALL" and up) or (t["direction"] == "PUT" and down):
                t["status"], t["pnl"] = "WIN", t["stake"] * PAYOUT
                self.balance += t["stake"] + t["pnl"]
            elif up or down:
                t["status"], t["pnl"] = "LOSS", -t["stake"]
            else:
                t["status"] = "TIE"
                self.balance += t["stake"]
            done.append(t)
        return done

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.trades)


def stats(trades: list[dict], balance: float) -> dict:
    closed = [t for t in trades if t["status"] in ("WIN", "LOSS", "TIE")]
    wins = sum(t["status"] == "WIN" for t in closed)
    losses = sum(t["status"] == "LOSS" for t in closed)
    net = sum(t["pnl"] for t in closed)
    decided = wins + losses
    return {"closed": len(closed), "wins": wins, "losses": losses,
            "win_rate": wins / decided * 100 if decided else 0.0,
            "net_pnl": net, "avg_pnl": net / len(closed) if closed else 0.0,
            "best": max((t["pnl"] for t in closed), default=0.0),
            "worst": min((t["pnl"] for t in closed), default=0.0), "balance": balance}
