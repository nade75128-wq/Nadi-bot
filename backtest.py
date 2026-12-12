"""Backtest of the educational signal rules. Indicators are causal, so no look-ahead:
signal at candle i uses data <= i, entry = close[i], exit = close[i + expiry_bars]."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from core import PAYOUT, add_indicators, score_signal

TRADE_COLS = ["time", "signal", "confirmations", "entry", "exit", "outcome", "pnl"]


def run_backtest(df, expiry_bars=1, stake=10.0, payout=PAYOUT, non_overlapping=True, warmup=35):
    d = add_indicators(df.reset_index(drop=True))
    c = d["close"].to_numpy()
    e9, e21, rs, h = (d[x].to_numpy() for x in ("ema9", "ema21", "rsi", "macd_hist"))
    rows, free_at = [], 0
    for i in range(warmup, len(d) - expiry_bars):
        if non_overlapping and i < free_at:
            continue
        s = score_signal(e9[i], e21[i], rs[i], h[i], h[i - 1])
        if s["signal"] == "WAIT":
            continue
        entry, exit_ = c[i], c[i + expiry_bars]
        up, down = exit_ > entry, exit_ < entry
        win = (s["signal"] == "CALL" and up) or (s["signal"] == "PUT" and down)
        outcome = "WIN" if win else "LOSS" if (up or down) else "TIE"
        pnl = stake * payout if win else -stake if outcome == "LOSS" else 0.0
        rows.append((d["time"].iloc[i], s["signal"], s["confirmations"], entry, exit_, outcome, pnl))
        free_at = i + expiry_bars
    return pd.DataFrame(rows, columns=TRADE_COLS)


def market_up_rate(df, expiry_bars=1, warmup=35) -> float:
    """Share of windows where price simply rose: the 'no skill' baseline for always-CALL."""
    c = df["close"].to_numpy()
    if len(c) <= warmup + expiry_bars:
        return float("nan")
    return float(np.mean(c[warmup + expiry_bars:] > c[warmup:len(c) - expiry_bars]))


def wilson(w: int, n: int, z: float = 1.96):
    if n == 0:
        return 0.0, 0.0
    p = w / n
    den = 1 + z * z / n
    ctr = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, ctr - half), min(1.0, ctr + half)


def binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p), computed in log space."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    lp, lq = math.log(p), math.log1p(-p)
    t = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq
         for i in range(k, n + 1)]
    m = max(t)
    return min(1.0, math.exp(m) * sum(math.exp(x - m) for x in t))


def _wr(x):
    w = int((x["outcome"] == "WIN").sum())
    n = w + int((x["outcome"] == "LOSS").sum())
    return (w / n if n else None), n


def summarize(t: pd.DataFrame, stake=10.0, payout=PAYOUT) -> dict:
    be = 1 / (1 + payout)
    w, l = int((t["outcome"] == "WIN").sum()), int((t["outcome"] == "LOSS").sum())
    n = w + l
    eq = t["pnl"].cumsum().to_numpy()
    peak = np.maximum.accumulate(np.r_[0.0, eq])[1:]
    p = binom_sf(w, n, be) if n else 1.0
    wr = w / n if n else 0.0
    if len(t) == 0:
        verdict = "No signals were generated in this window."
    elif n < 30:
        verdict = "Too few decided trades (<30) to conclude anything."
    elif p < 0.05 and wr > be:
        verdict = (f"Win rate beat breakeven in this sample (p={p:.3f}). That is in-sample, tested on "
                   "one window, and not evidence of future profit.")
    else:
        verdict = (f"No statistically significant edge over the {be:.1%} breakeven win rate "
                   f"(p={p:.3f}).")
    lo, hi = wilson(w, n)
    half = len(t) // 2
    return {"signals": len(t), "decided": n, "wins": w, "losses": l,
            "ties": int((t["outcome"] == "TIE").sum()), "win_rate": wr, "ci_low": lo, "ci_high": hi,
            "breakeven": be, "net_pnl": float(t["pnl"].sum()),
            "expectancy": float(t["pnl"].mean()) if len(t) else 0.0,
            "max_drawdown": float((peak - eq).max()) if len(t) else 0.0, "p_value": p,
            "by_signal": {s: dict(zip(("win_rate", "n"), _wr(t[t["signal"] == s])))
                          for s in ("CALL", "PUT")},
            "by_conf": {c: dict(zip(("win_rate", "n"), _wr(t[t["confirmations"] == c]))) for c in (2, 3)},
            "halves": [_wr(t.iloc[:half])[0], _wr(t.iloc[half:])[0]], "verdict": verdict}


wr_n = _wr  # public alias: (win_rate or None, decided_trades)
