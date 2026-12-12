import os
import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from backtest import market_up_rate, run_backtest, summarize, wr_n
from core import DISCLAIMER, PAYOUT, Account, add_indicators, describe_signal, stats
from marketdata import INSTRUMENTS, TIMEFRAMES, closed, get_candles, is_stale

TEST = os.getenv("BOS_OFFLINE") == "1"  # automated tests only; never set in production
STAKE = 10.0  # fixed unit for backtest P/L
VOTE = {1: "✅ bullish", -1: "❌ bearish", 0: "➖ neutral"}
COLOR = {"CALL": "#22c55e", "PUT": "#ef4444", "WAIT": "#f59e0b"}

st.set_page_config(page_title="Signal Dashboard", page_icon="📈", layout="centered",
                   initial_sidebar_state="collapsed")
st.markdown("""<style>
.block-container{padding:.8rem .8rem 3rem;max-width:780px}
h1{font-size:1.5rem!important;padding:0!important}
.hero{border-radius:16px;padding:14px 16px;margin:8px 0;border:1px solid #1f2b47;background:#111a2e}
.hero.CALL{border-color:#166534;background:linear-gradient(160deg,#0f2a1d,#111a2e)}
.hero.PUT{border-color:#991b1b;background:linear-gradient(160deg,#2a1214,#111a2e)}
.hero.WAIT{border-color:#92400e}
.sigword{font-size:2.6rem;font-weight:800;line-height:1.1;margin:6px 0 2px}
.CALL .sigword{color:#22c55e}.PUT .sigword{color:#ef4444}.WAIT .sigword{color:#f59e0b}
.badge{display:inline-block;padding:2px 10px;border-radius:99px;font-size:.7rem;font-weight:700;letter-spacing:.05em}
.b-sim{background:#3b2f0b;color:#fbbf24}.b-ver{background:#0b3b25;color:#4ade80}
.muted{color:#94a3b8;font-size:.82rem}
.bar{height:8px;border-radius:99px;background:#1f2b47;margin:8px 0 6px;overflow:hidden}.bar i{display:block;height:100%}
.kv{display:flex;justify-content:space-between;gap:10px;font-size:.88rem;padding:5px 0;border-top:1px solid #1f2b47}
.kv span:first-child{color:#94a3b8}.kv span:last-child{text-align:right;font-weight:600}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:8px;margin:8px 0}
.tile{background:#111a2e;border:1px solid #1f2b47;border-radius:12px;padding:10px 12px}
.tl{color:#94a3b8;font-size:.74rem}.tv{font-size:1.15rem;font-weight:700;margin:2px 0}.ts{font-size:.76rem;color:#94a3b8}
@media (max-width:640px){.sigword{font-size:2.2rem}.block-container{padding:.5rem .5rem 3rem}}
</style>""", unsafe_allow_html=True)

if "account" not in st.session_state:
    st.session_state.account = Account()
with st.sidebar:
    st.header("Settings")
    st.checkbox("Auto-refresh every 30 s", True, key="auto")
    st.button("🔄 Refresh data now", on_click=st.cache_data.clear, key="refresh")
    st.button("Reset paper account", key="reset", on_click=lambda: st.session_state.update(account=Account()))


@st.cache_data(ttl=20, show_spinner=False)
def candles(sym: str, tf: str):
    return get_candles(sym, tf, offline=TEST)


def fmt(p, sym):
    return f"{p:,.{INSTRUMENTS[sym]['dec']}f}"


def ago(sec):
    sec = max(int(sec), 0)
    return f"{sec}s ago" if sec < 90 else f"{sec // 60} min ago" if sec < 7200 else f"{sec // 3600} h ago"


def tiles(items):
    st.markdown('<div class="grid">' + "".join(
        f'<div class="tile"><div class="tl">{a}</div><div class="tv">{b}</div><div class="ts">{c}</div></div>'
        for a, b, c in items) + "</div>", unsafe_allow_html=True)


def status(label, df, minutes) -> bool:
    """Show data status; return True only when fresh real data is available for signals."""
    if TEST:
        st.error(f"TEST MODE: simulated candles for automated testing. Never used in production. · refreshed {time.strftime('%H:%M:%S', time.gmtime())} UTC")
        return True
    if df.empty:
        st.error(f"⚠️ Live market data unavailable ({label}). No signals are shown without real data. Retrying automatically.")
        return False
    age = time.time() - int(df.ts.iloc[-1])
    if is_stale(df, minutes):
        st.warning(f"🕒 {label} · market closed or feed stale: last candle {df.time.iloc[-1]:%a %d %b %H:%M} UTC "
                   f"({ago(age)}). Signals are paused.")
        return False
    st.success(f"● {label} · last candle {ago(age)} · refreshed {time.strftime('%H:%M:%S', time.gmtime())} UTC")
    return True


def chart(df, sym):
    d = add_indicators(df).tail(70)
    x = d["time"]
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.56, 0.2, 0.24], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(x=x, open=d.open, high=d.high, low=d.low, close=d.close, name=sym,
                                 increasing_line_color="#22c55e", decreasing_line_color="#ef4444"), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=d.ema9, name="EMA 9", line=dict(color="#3b82f6", width=1.5)), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=d.ema21, name="EMA 21", line=dict(color="#f59e0b", width=1.5)), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=d.rsi, name="RSI 14", line=dict(color="#a78bfa", width=1.5)), 2, 1)
    for y in (30, 70):
        fig.add_hline(y=y, row=2, col=1, line_dash="dot", line_color="#64748b")
    fig.add_trace(go.Bar(x=x, y=d.macd_hist, name="MACD hist",
                         marker_color=["#22c55e" if v >= 0 else "#ef4444" for v in d.macd_hist]), 3, 1)
    fig.add_trace(go.Scatter(x=x, y=d.macd, name="MACD", line=dict(color="#3b82f6", width=1.2)), 3, 1)
    fig.add_trace(go.Scatter(x=x, y=d.macd_signal, name="Signal", line=dict(color="#f59e0b", width=1.2)), 3, 1)
    fig.update_layout(template="plotly_dark", height=480, margin=dict(l=4, r=4, t=8, b=4), font=dict(size=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=1.04), xaxis_rangeslider_visible=False)
    fig.update_xaxes(rangeslider_visible=False)
    return fig


def signals_tab():
    items = []
    for s, cfg in INSTRUMENTS.items():
        d = candles(s, "1m")[0]
        if d.empty:
            items.append((s, "n/a", "no data"))
        else:
            hrs = (d.ts.iloc[-1] - d.ts.iloc[0]) / 3600
            items.append((s, fmt(d.close.iloc[-1], s), f"{(d.close.iloc[-1] / d.close.iloc[0] - 1) * 100:+.2f}% / {hrs:.0f}h"))
    tiles(items)
    sym = st.radio("Instrument", list(INSTRUMENTS), horizontal=True, key="inst")
    tf = st.radio("Timeframe", list(TIMEFRAMES), horizontal=True, key="tf", index=1)
    m = TIMEFRAMES[tf]
    df, label = candles(sym, tf)
    if not status(label, df, m):
        return
    cl = closed(df, m)
    sig = describe_signal(cl, m)
    s, v = sig["signal"], sig["values"]
    now = time.time()
    html = f'<div class="hero {s}"><span class="badge b-sim">SIMULATED SIGNAL · UNVERIFIED</span>'
    html += f'<div class="sigword">{s}</div>'
    if s == "WAIT":
        html += f'<div class="muted">{sym} · {tf} · indicators do not agree enough ({sig["confirmations"]}/3). No entry.</div></div>'
    else:
        html += (f'<div class="muted">{sym} · {tf} · strength <b>{sig["strength"]}</b> '
                 f'({sig["confirmations"]}/3 indicators agree)</div>'
                 f'<div class="bar"><i style="width:{sig["confirmations"] / 3 * 100:.0f}%;background:{COLOR[s]}"></i></div>')
        cur = float(df.close.iloc[-1])
        move = (cur / sig["entry"] - 1) * 100
        verify = pd.to_datetime(sig["generated_ts"] + 60 * m, unit="s")
        for k_, v_ in (("Entry price (close of signal candle)", fmt(sig["entry"], sym)),
                       ("Signal generated", f'{sig["generated_at"]:%d %b %H:%M} UTC · {ago(now - sig["generated_ts"])}'),
                       ("Price now", f"{fmt(cur, sym)} ({move:+.3f}% vs entry)"),
                       ("Outcome verifiable at", f"{verify:%H:%M} UTC (1 candle later)")):
            html += f'<div class="kv"><span>{k_}</span><span>{v_}</span></div>'
        tr = run_backtest(cl, 1, STAKE, PAYOUT, False)
        w, n = wr_n(tr[tr.signal == s])
        if n:
            html += (f'<div class="muted" style="margin-top:8px">Verified history: past {s} signals on {sym} {tf} won '
                     f'{w:.0%} of {n} decided trades; breakeven needs {1 / (1 + PAYOUT):.1%}.'
                     f'{" Too few to be meaningful." if n < 30 else ""}</div>')
        html += "</div>"
    st.markdown(html, unsafe_allow_html=True)
    if v:
        dec = INSTRUMENTS[sym]["dec"]
        votes = {n: x for n, x, _ in sig["reasons"]}
        tiles([("EMA 9 / 21", f"{v['ema9']:.{dec}f} / {v['ema21']:.{dec}f}", VOTE[votes["EMA 9/21"]]),
               ("RSI 14", f"{v['rsi']:.1f}", VOTE[votes["RSI 14"]]),
               ("MACD histogram", f"{v['hist']:+.6g}", VOTE[votes["MACD"]])])
        with st.expander("Why this signal?"):
            for n, x, t in sig["reasons"]:
                st.markdown(f"**{n}** ({VOTE[x]}): {t}")
    st.plotly_chart(chart(df, sym), config={"displayModeBar": False})


def history_tab():
    st.markdown('<span class="badge b-ver">VERIFIED OUTCOMES</span> <span class="muted">Each result is decided by real '
                'later candles. Signals are reconstructed with the same causal rule the live card uses.</span>',
                unsafe_allow_html=True)
    sym = st.radio("Instrument", list(INSTRUMENTS), horizontal=True, key="h_inst")
    tf = st.radio("Timeframe", list(TIMEFRAMES), horizontal=True, key="h_tf", index=1)
    k = st.radio("Expiry (candles)", [1, 2, 3, 5], horizontal=True, key="h_k")
    non = st.checkbox("One trade at a time", True, key="h_non")
    m = TIMEFRAMES[tf]
    board = []
    for s in INSTRUMENTS:
        d = candles(s, tf)[0]
        if d.empty:
            continue
        r_ = summarize(run_backtest(closed(d, m), k, STAKE, PAYOUT, non), STAKE)
        board.append({"Instrument": s, "Signals": r_["decided"], "Win rate": f"{r_['win_rate']:.1%}",
                      "Breakeven": f"{r_['breakeven']:.1%}", "p-value": round(r_["p_value"], 3),
                      "Net P/L": round(r_["net_pnl"], 2)})
    if board:
        st.markdown("**All instruments**")
        st.dataframe(pd.DataFrame(board), hide_index=True)
    df, label = candles(sym, tf)
    if df.empty:
        st.error(f"Live market data unavailable ({label}).")
        return
    cl = closed(df, m)
    tr = run_backtest(cl, k, STAKE, PAYOUT, non)
    r = summarize(tr, STAKE)
    st.caption(f"{label} · {len(cl)} closed {tf} candles, {cl.time.iloc[0]:%d %b %H:%M} → {cl.time.iloc[-1]:%d %b %H:%M} UTC. "
               "Entry = signal candle close; exit = close N candles later. No fees or slippage.")
    if tr.empty:
        st.info(r["verdict"])
        return
    tiles([("Signals (W/L/T)", str(r["signals"]), f"{r['wins']}W / {r['losses']}L / {r['ties']}T"),
           ("Win rate", f"{r['win_rate']:.1%}", f"95% CI {r['ci_low']:.1%} to {r['ci_high']:.1%}"),
           ("Breakeven win rate", f"{r['breakeven']:.1%}", "needed at 80% payout"),
           ("Net P/L", f"${r['net_pnl']:+,.2f}", f"${r['expectancy']:+.2f} per trade"),
           ("Max drawdown", f"${r['max_drawdown']:,.2f}", f"stake ${STAKE:.0f}"),
           ("p-value vs breakeven", f"{r['p_value']:.3f}", "low = unlikely by chance"),
           ("Market up-rate", f"{market_up_rate(cl, k):.1%}", "always-CALL baseline"),
           ("Halves (1st / 2nd)", " / ".join("n/a" if x is None else f"{x:.0%}" for x in r["halves"]), "stability check")])
    st.info(r["verdict"])
    rows = [{"Group": g, "Decided": v["n"], "Win rate": "n/a" if v["win_rate"] is None else f"{v['win_rate']:.1%}"}
            for g, v in r["by_signal"].items()]
    rows += [{"Group": f"{n} ({c}/3 agree)", "Decided": r["by_conf"][c]["n"],
              "Win rate": "n/a" if r["by_conf"][c]["win_rate"] is None else f"{r['by_conf'][c]['win_rate']:.1%}"}
             for c, n in ((2, "Moderate"), (3, "Strong"))]
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.line_chart(tr["pnl"].cumsum().rename("Cumulative P/L ($)").reset_index(drop=True))
    log = tr.copy()
    log.insert(0, "signal_time_utc", log["time"] + pd.Timedelta(minutes=m))
    log = log.drop(columns=["time"]).iloc[::-1]
    st.markdown("**Signal history (verified outcomes)**")
    st.dataframe(log, hide_index=True)
    st.download_button("Download signal history (CSV)", log.to_csv(index=False), "signal_history.csv", "text/csv", key="csv")


def place_trade(sym, direction, stake, expiry):
    df = candles(sym, "1m")[0]
    if TEST is False and is_stale(df, 1):
        st.toast("Market closed or data unavailable: cannot open a paper trade.")
        return
    try:
        st.session_state.account.place(sym, direction, stake, df.close.iloc[-1], df.ts.iloc[-1], expiry,
                                       time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
        st.toast(f"Paper {direction} {sym} ${stake:,.2f} opened.")
    except ValueError as e:
        st.toast(str(e))


def paper_tab():
    a = st.session_state.account
    frames = {s: candles(s, "1m")[0] for s in INSTRUMENTS}
    for t in a.settle(frames):
        st.toast(f"#{t['id']} {t['symbol']} {t['direction']}: {t['status']} ({t['pnl']:+.2f})")
    s = stats(a.trades, a.balance)
    st.markdown('<span class="badge b-sim">SIMULATED · VIRTUAL MONEY · REAL PRICES</span>', unsafe_allow_html=True)
    tiles([("Paper balance", f"${a.balance:,.2f}", "starts at $1,000"), ("Net P/L", f"${s['net_pnl']:+,.2f}", f"{s['closed']} closed"),
           ("Win rate", f"{s['win_rate']:.0f}%", f"breakeven {1 / (1 + PAYOUT):.1%}"), ("Wins / losses", f"{s['wins']} / {s['losses']}", "")])
    sym = st.selectbox("Instrument", list(INSTRUMENTS), key="p_inst")
    if a.balance < 1:
        st.error("Balance too low. Reset the paper account in the sidebar.")
    else:
        direction = st.radio("Direction", ["CALL", "PUT"], horizontal=True, key="dir")
        stake = st.number_input("Stake ($)", 1.0, float(a.balance), min(10.0, float(a.balance)), step=1.0, key="stake")
        expiry = st.selectbox("Expiry", [1, 2, 5, 15], key="expiry", format_func=lambda x: f"{x} min")
        st.button("Place paper trade", on_click=place_trade, args=(sym, direction, stake, expiry), type="primary", key="place")
        st.caption("Entry = latest price. Exit = close of the 1-min candle `expiry` candles later (settles 1 to 2 min after nominal expiry).")
    tdf = a.frame()
    if tdf.empty:
        st.info("No paper trades yet.")
        return
    tdf["settles after (UTC)"] = pd.to_datetime(tdf.expiry_ts + 60, unit="s").dt.strftime("%H:%M:%S")
    st.dataframe(tdf[["id", "opened", "symbol", "direction", "stake", "entry", "exit", "status", "pnl", "settles after (UTC)"]].iloc[::-1],
                 hide_index=True)


def about_tab():
    st.markdown(f"""
**Simulated vs verified.** A *simulated signal* is the rule's current opinion on the last closed candle. It is
**unverified** until later real candles decide it. A *verified outcome* is a past signal whose result was decided
by real prices that came after it. Paper trades use virtual money at real prices.

**Data.** Read-only public feeds (Kraken, Coinbase, Yahoo Finance). No keys, accounts or orders. If no feed
works the app shows an error and **no signals**. Forex closes on weekends, so signals pause when the newest candle is stale.

**Signals.** EMA 9/21 trend, RSI 14 extremes (<35 / >65) and MACD histogram direction vote; two matching votes
give CALL/PUT, otherwise WAIT. Strength = how many of the 3 agree. Closed candles only, so a signal is stamped at its candle close.

**History & stats.** Fixed rules, nothing tuned, no look-ahead. At an {PAYOUT:.0%} payout you need a
{1 / (1 + PAYOUT):.1%} win rate to break even. History is limited to the last ~720 candles the feeds return per request.

**Limits.** Short, in-sample windows; no fees/spreads/slippage; real brokers price differently; past results do not
predict future ones. {DISCLAIMER}
""")


def dashboard():
    t1, t2, t3, t4 = st.tabs(["Signals", "History & stats", "Paper trading", "About"])
    with t1:
        signals_tab()
    with t2:
        history_tab()
    with t3:
        paper_tab()
    with t4:
        about_tab()


st.title("📈 Signal Dashboard")
st.warning(DISCLAIMER, icon="⚠️")
st.fragment(dashboard, run_every=30 if st.session_state.get("auto", True) else None)()
