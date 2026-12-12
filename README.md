# Signal Dashboard (educational, simulation-only)

A mobile-friendly web dashboard for **EUR/USD, GBP/USD, USD/JPY and BTC/USD**. It reads public market data,
computes CALL / PUT / WAIT signals from EMA 9/21, RSI 14 and MACD, and shows how those same rules would have
performed on real past candles. No broker, no real money, no orders. Educational only, not financial advice.

## What each label means
- **SIMULATED SIGNAL · UNVERIFIED**: the rule's current opinion on the last closed candle, with entry price and
  generation time. Nothing has decided it yet.
- **VERIFIED OUTCOMES**: past signals whose WIN/LOSS was decided by real prices that came after them. The signal
  history is reconstructed with the same causal rule, so it matches what the live card would have shown.
- **SIMULATED · VIRTUAL MONEY · REAL PRICES**: the paper-trading tab.
- If no real data can be fetched the app shows an error and **no signals**. It never substitutes made-up prices.
  (Simulated candles exist only for automated tests, behind the `BOS_OFFLINE=1` environment variable.)
- Forex closes on weekends. When the newest candle is stale the app says "market closed" and pauses signals.

## Put it online (browser only, about 5 minutes, free)
### Option A: Streamlit Community Cloud (recommended)
1. Create a GitHub repo (github.com/new) and upload the contents of this folder: **Add file > Upload files**, drag
   everything in (`app.py` and `requirements.txt` must be at the repo root).
2. Go to https://share.streamlit.io, sign in with GitHub, click **Create app**, choose the repo, branch `main`,
   main file `app.py`. Under **Advanced settings** pick Python 3.12. Click **Deploy**.
   (Shortcut link: `https://share.streamlit.io/deploy?repository=YOUR_USER/YOUR_REPO&branch=main&mainModule=app.py`)
3. You get `https://<name>.streamlit.app`. Open it in Chrome on Android, then menu (three dots) > **Add to Home screen**.

### Option B: Hugging Face Spaces (no git needed)
1. https://huggingface.co/new-space, SDK **Streamlit**, create.
2. Upload all files. Put this at the very top of the Space's `README.md`:
   ```
   ---
   title: Signal Dashboard
   emoji: 📈
   sdk: streamlit
   app_file: app.py
   ---
   ```
3. Open `https://<user>-<space>.hf.space`.

Notes: free apps sleep when idle and wake on the next visit (a few seconds). Paper-trading accounts live in each
visitor's browser session. Signal history and statistics are recomputed from real candles, so they are always
available. Each request returns at most ~720 candles per instrument and timeframe.

## Run locally (optional)
```bash
pip install -r requirements-dev.txt
python marketdata.py     # live connectivity check for every provider and instrument
streamlit run app.py
python -m pytest         # 35 tests, never touch the network
```
