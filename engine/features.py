from __future__ import annotations
import numpy as np
import pandas as pd

# Approximate two-year history in completed bars: 252 trading days/year; ~6 H4 bars/day.
RANK_WINDOWS = {"D1": 504, "H4": 3024}

def calculate(df: pd.DataFrame, timeframe: str = "D1", rank_window: int | None = None) -> pd.DataFrame:
    x = df.copy().sort_index()
    if not {"open", "high", "low", "close"}.issubset(x.columns):
        raise ValueError("Input data must contain open, high, low and close")
    c, h, l = x.close, x.high, x.low
    x["sma20"] = c.rolling(20, min_periods=20).mean()
    x["sma50"] = c.rolling(50, min_periods=50).mean()
    x["sma200"] = c.rolling(200, min_periods=200).mean()
    pc = c.shift(1)
    tr = pd.concat([h-l, (h-pc).abs(), (l-pc).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    x["atr14"] = atr
    x["atr_pct"] = 100 * atr / c.replace(0, np.nan)
    d = c.diff()
    gain = d.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rsi = 100 - 100/(1 + gain/loss.replace(0, np.nan))
    rsi = rsi.mask((loss == 0) & (gain > 0), 100).mask((gain == 0) & (loss > 0), 0)
    rsi = rsi.mask((gain == 0) & (loss == 0), 50)
    x["rsi14"] = rsi
    mid, sd = c.rolling(20, min_periods=20).mean(), c.rolling(20, min_periods=20).std(ddof=0)
    x["bb_width"] = 4 * sd / mid.replace(0, np.nan)
    x["roc20"] = 100 * (c/c.shift(20)-1)
    x["sma50_slope20"] = 100 * (x.sma50/x.sma50.shift(20)-1)
    up, down = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=x.index)
    mdm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=x.index)
    pdi = 100 * pdm.ewm(alpha=1/14, adjust=False, min_periods=14).mean()/atr
    mdi = 100 * mdm.ewm(alpha=1/14, adjust=False, min_periods=14).mean()/atr
    dx = 100 * (pdi-mdi).abs()/(pdi+mdi).replace(0, np.nan)
    x["plus_di"], x["minus_di"] = pdi, mdi
    x["adx14"] = dx.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    tf = timeframe.upper()
    if tf not in RANK_WINDOWS:
        raise ValueError(f"Unsupported timeframe: {timeframe}")
    window = rank_window if rank_window is not None else RANK_WINDOWS[tf]
    if window < 1:
        raise ValueError("rank_window must be a positive integer")
    x["atr_pct_rank_2y"] = x.atr_pct.rolling(window, min_periods=window).rank(pct=True)
    x["bb_width_rank_2y"] = x.bb_width.rolling(window, min_periods=window).rank(pct=True)
    return x
