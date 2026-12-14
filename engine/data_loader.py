import pandas as pd
import yfinance as yf

TICKERS = {"EURUSD": "EURUSD=X", "SP500": "^GSPC"}

def clean(df, ticker):
    if df is None or df.empty:
        raise RuntimeError(f"No data returned for {ticker}")
    if isinstance(df.columns, pd.MultiIndex):
        if ticker in df.columns.get_level_values(-1):
            df = df.xs(ticker, axis=1, level=-1)
        else:
            df.columns = df.columns.get_level_values(0)
    df = df.rename(columns={c: str(c).lower().replace(" ", "_") for c in df.columns})
    required = ["open", "high", "low", "close"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing OHLC columns for {ticker}: {missing}")
    cols = required + (["volume"] if "volume" in df.columns else [])
    df = df[cols].copy()
    df.index = pd.to_datetime(df.index, utc=True)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=required)

def fetch():
    result = {}
    for name, ticker in TICKERS.items():
        d1 = yf.download(ticker, period="5y", interval="1d", auto_adjust=False, progress=False, threads=False)
        h1 = yf.download(ticker, period="730d", interval="1h", auto_adjust=False, progress=False, threads=False)
        result[name] = {"ticker": ticker, "daily": clean(d1, ticker), "hourly": clean(h1, ticker)}
    return result

def to_h4(h1):
    rule = "4h"
    out = pd.DataFrame({
        "open": h1["open"].resample(rule, label="right", closed="right").first(),
        "high": h1["high"].resample(rule, label="right", closed="right").max(),
        "low": h1["low"].resample(rule, label="right", closed="right").min(),
        "close": h1["close"].resample(rule, label="right", closed="right").last(),
    })
    counts = h1["close"].resample(rule, label="right", closed="right").count()
    return out[counts >= 4].dropna()
