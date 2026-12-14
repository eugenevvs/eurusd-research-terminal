from __future__ import annotations
import pandas as pd
import yfinance as yf

TICKERS = {"EURUSD": "EURUSD=X", "SP500": "^GSPC"}

def clean(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if df is None or df.empty:
        raise RuntimeError(f"No data returned for {ticker}")
    if isinstance(df.columns, pd.MultiIndex):
        found = False
        for level in range(df.columns.nlevels):
            if ticker in df.columns.get_level_values(level):
                df = df.xs(ticker, axis=1, level=level)
                found = True
                break
        if not found:
            raise RuntimeError(f"Cannot identify ticker columns for {ticker}")
    df = df.rename(columns={c: str(c).lower().replace(" ", "_") for c in df.columns})
    required = ["open", "high", "low", "close"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing OHLC columns for {ticker}: {missing}")
    cols = required + (["volume"] if "volume" in df.columns else [])
    df = df[cols].copy()
    df.index = pd.to_datetime(df.index, utc=True)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    for col in cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=required)

def fetch() -> dict:
    result = {}
    now = pd.Timestamp.now(tz="UTC")
    today = now.normalize()
    for name, ticker in TICKERS.items():
        d1_raw = yf.download(ticker, period="5y", interval="1d", auto_adjust=False, progress=False, threads=False)
        h1_raw = yf.download(ticker, period="730d", interval="1h", auto_adjust=False, progress=False, threads=False)
        d1, h1 = clean(d1_raw, ticker), clean(h1_raw, ticker)
        d1 = d1[d1.index < today]
        h1 = h1[(h1.index + pd.Timedelta(hours=1)) <= now]
        if d1.empty or h1.empty:
            raise RuntimeError(f"Not enough completed bars for {ticker}")
        result[name] = {"ticker": ticker, "daily": d1, "hourly": h1}
    return result

def to_h4(h1: pd.DataFrame) -> pd.DataFrame:
    """Build UTC-aligned H4 bars; discard buckets without four complete H1 bars."""
    if h1.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close"])
    h1 = h1.sort_index()
    g = h1.resample("4h", origin="start_day", label="right", closed="left")
    out = pd.DataFrame({"open": g.open.first(), "high": g.high.max(), "low": g.low.min(), "close": g.close.last()})
    counts = g.close.count()
    now = pd.Timestamp.now(tz="UTC")
    out = out.loc[(counts == 4) & (out.index <= now)].dropna(subset=["open", "high", "low", "close"])
    if "volume" in h1.columns:
        out["volume"] = g.volume.sum().loc[out.index]
    return out
