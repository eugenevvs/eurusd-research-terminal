from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
MARKETS = {
    "DXY": {"ticker": "DX-Y.NYB", "role": "USD strength proxy", "inverse_eurusd": True},
    "SP500": {"ticker": "^GSPC", "role": "US equity risk appetite", "inverse_eurusd": False},
    "VIX": {"ticker": "^VIX", "role": "US equity implied volatility / stress", "inverse_eurusd": False},
    "DAX": {"ticker": "^GDAXI", "role": "European equity confirmation", "inverse_eurusd": False},
}


def _download(ticker: str) -> pd.DataFrame:
    raw = yf.download(
        ticker, period="5y", interval="1d", auto_adjust=False,
        progress=False, threads=False
    )
    if raw is None or raw.empty:
        raise RuntimeError(f"No daily data returned for {ticker}")
    if isinstance(raw.columns, pd.MultiIndex):
        selected = False
        for level in range(raw.columns.nlevels):
            if ticker in raw.columns.get_level_values(level):
                raw = raw.xs(ticker, axis=1, level=level)
                selected = True
                break
        if not selected:
            raise RuntimeError(f"Cannot identify ticker columns for {ticker}")

    raw = raw.rename(columns={c: str(c).lower().replace(" ", "_") for c in raw.columns})
    required = ["open", "high", "low", "close"]
    if any(c not in raw.columns for c in required):
        raise RuntimeError(f"Missing OHLC columns for {ticker}")

    out = raw[required].copy()
    out.index = pd.to_datetime(out.index, utc=True)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out = out.apply(pd.to_numeric, errors="coerce").dropna()
    # Yahoo date labels: do not use the current UTC date as a completed daily bar.
    out = out[out.index < pd.Timestamp.now(tz="UTC").normalize()]
    return out


def _features(frame: pd.DataFrame) -> pd.DataFrame:
    x = frame.copy()
    close = x["close"]
    x["return_1d_pct"] = close.pct_change() * 100
    x["return_20d_pct"] = (close / close.shift(20) - 1) * 100
    x["return_60d_pct"] = (close / close.shift(60) - 1) * 100
    x["sma20"] = close.rolling(20, min_periods=20).mean()
    x["sma50"] = close.rolling(50, min_periods=50).mean()
    x["volatility_20d"] = x["return_1d_pct"].rolling(20, min_periods=20).std()
    x["direction_20d"] = np.select(
        [x["return_20d_pct"] > 0, x["return_20d_pct"] < 0],
        ["POSITIVE", "NEGATIVE"], default="NEUTRAL"
    )
    x["trend_context"] = np.select(
        [
            (close > x["sma20"]) & (x["sma20"] > x["sma50"]),
            (close < x["sma20"]) & (x["sma20"] < x["sma50"]),
        ],
        ["BULLISH", "BEARISH"],
        default="MIXED",
    )
    return x


def _last_valid(x: pd.DataFrame) -> dict | None:
    valid = x.dropna(subset=["return_20d_pct", "return_60d_pct", "volatility_20d"])
    if valid.empty:
        return None
    r = valid.iloc[-1]

    def number(key):
        value = r[key]
        return None if pd.isna(value) else round(float(value), 5)

    return {
        "timestamp": valid.index[-1].isoformat(),
        "close": number("close"),
        "return_1d_pct": number("return_1d_pct"),
        "return_20d_pct": number("return_20d_pct"),
        "return_60d_pct": number("return_60d_pct"),
        "volatility_20d": number("volatility_20d"),
        "direction_20d": str(r["direction_20d"]),
        "trend_context": str(r["trend_context"]),
    }


def run_cross_asset() -> dict:
    ROOT.joinpath("data/market").mkdir(parents=True, exist_ok=True)
    market_frames: dict[str, pd.DataFrame] = {}
    instruments = {}
    errors = {}

    for name, meta in MARKETS.items():
        try:
            raw = _download(meta["ticker"])
            feat = _features(raw)
            feat.to_csv(ROOT / f"data/market/{name.lower()}_cross_asset_d1.csv")
            market_frames[name] = feat
            instruments[name] = {
                "ticker": meta["ticker"],
                "role": meta["role"],
                "latest": _last_valid(feat),
            }
        except Exception as exc:
            errors[name] = str(exc)
            instruments[name] = {
                "ticker": meta["ticker"],
                "role": meta["role"],
                "latest": None,
                "data_error": str(exc),
            }

    eurusd_path = ROOT / "data/market/eurusd_d1.csv"
    if not eurusd_path.exists():
        # Current run_analysis stores this file before cross-asset is invoked.
        eurusd = None
    else:
        eurusd = pd.read_csv(eurusd_path, index_col=0, parse_dates=True)
        eurusd.index = pd.to_datetime(eurusd.index, utc=True)
        eurusd = eurusd.sort_index()

    comparisons = {}
    if eurusd is not None and "close" in eurusd.columns:
        eurusd_returns = eurusd["close"].pct_change() * 100
        for name, frame in market_frames.items():
            aligned = pd.concat(
                [eurusd_returns.rename("eurusd"), frame["return_1d_pct"].rename(name)],
                axis=1,
                join="inner",
            ).dropna()
            if len(aligned) >= 60:
                corr20 = aligned.tail(20).corr().iloc[0, 1]
                corr60 = aligned.tail(60).corr().iloc[0, 1]
            else:
                corr20 = corr60 = np.nan
            comparisons[name] = {
                "observations": int(len(aligned)),
                "correlation_20d": None if pd.isna(corr20) else round(float(corr20), 4),
                "correlation_60d": None if pd.isna(corr60) else round(float(corr60), 4),
            }

    dxy = instruments.get("DXY", {}).get("latest")
    vix = instruments.get("VIX", {}).get("latest")
    sp = instruments.get("SP500", {}).get("latest")
    dax = instruments.get("DAX", {}).get("latest")

    usd_state = "UNAVAILABLE"
    if dxy:
        usd_state = "USD_STRENGTHENING" if dxy["return_20d_pct"] > 0 else (
            "USD_WEAKENING" if dxy["return_20d_pct"] < 0 else "USD_NEUTRAL"
        )

    risk_state = "UNAVAILABLE"
    if sp and vix:
        if sp["return_20d_pct"] < 0 and vix["return_20d_pct"] > 0:
            risk_state = "RISK_OFF"
        elif sp["return_20d_pct"] > 0 and vix["return_20d_pct"] < 0:
            risk_state = "RISK_ON"
        else:
            risk_state = "MIXED"

    europe_state = "UNAVAILABLE"
    if dax:
        europe_state = dax["trend_context"]

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "methodology": {
            "frequency": "D1",
            "returns": "Close-to-close percentage returns",
            "correlations": "Pearson correlation of daily returns, rolling 20 and 60 observations",
            "risk_context": "SP500 and VIX 20-session direction; descriptive, not a causal signal",
            "limitations": "Different exchange calendars; correlations use common dates only. Yahoo Finance data is indicative and may be revised.",
        },
        "summary": {
            "usd_context": usd_state,
            "risk_appetite": risk_state,
            "european_equity_context": europe_state,
        },
        "instruments": instruments,
        "eurusd_correlations": comparisons,
        "data_errors": errors,
    }
