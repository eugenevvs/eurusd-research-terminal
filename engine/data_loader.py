import pandas as pd
import yfinance as yf

TICKERS = {"EURUSD": "EURUSD=X", "SP500": "^GSPC"}


def clean(df, ticker):
    if df is None or df.empty:
        raise RuntimeError(f"No data returned for {ticker}")
    if isinstance(df.columns, pd.MultiIndex):
        if ticker in df.columns.get_level_values(-1):
            df = df.xs(ticker, axis=1, level=-1)
        elif ticker in df.columns.get_level_values(0):
            df = df.xs(ticker, axis=1, level=0)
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
    now = pd.Timestamp.now(tz="UTC")
    today_utc = now.normalize()

    for name, ticker in TICKERS.items():
        daily_raw = yf.download(
            ticker, period="5y", interval="1d", auto_adjust=False,
            progress=False, threads=False
        )
        hourly_raw = yf.download(
            ticker, period="730d", interval="1h", auto_adjust=False,
            progress=False, threads=False
        )

        daily = clean(daily_raw, ticker)
        hourly = clean(hourly_raw, ticker)

        # Yahoo daily bars are date-labelled. Exclude today's bar because it
        # may still be forming when the scheduled job runs.
        daily = daily[daily.index < today_utc]

        # Yahoo hourly timestamps label the start of each hourly candle.
        # Keep only candles whose full one-hour interval has elapsed.
        hourly = hourly[(hourly.index + pd.Timedelta(hours=1)) <= now]

        if daily.empty or hourly.empty:
            raise RuntimeError(f"Not enough completed bars for {ticker}")

        result[name] = {"ticker": ticker, "daily": daily, "hourly": hourly}

    return result


def to_h4(h1):
    # Hourly timestamps label candle starts. A 4-hour candle is labelled by
    # its closing time; only fully elapsed four-hour buckets are retained.
    rule = "4h"
    grouped = h1.resample(rule, label="right", closed="left")
    out = pd.DataFrame({
        "open": grouped["open"].first(),
        "high": grouped["high"].max(),
        "low": grouped["low"].min(),
        "close": grouped["close"].last(),
    })
    counts = grouped["close"].count()
    now = pd.Timestamp.now(tz="UTC")
    completed = out.index <= now
    return out[(counts == 4) & completed].dropna()
