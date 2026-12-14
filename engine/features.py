import numpy as np
import pandas as pd

def calculate(df):
    x = df.copy()
    c, h, l = x.close, x.high, x.low
    x["sma20"] = c.rolling(20).mean()
    x["sma50"] = c.rolling(50).mean()
    x["sma200"] = c.rolling(200).mean()
    pc = c.shift()
    tr = pd.concat([h-l, (h-pc).abs(), (l-pc).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    x["atr14"] = atr
    x["atr_pct"] = 100 * atr / c
    d = c.diff()
    gain = d.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    x["rsi14"] = 100 - 100/(1 + gain/loss.replace(0, np.nan))
    mid, sd = c.rolling(20).mean(), c.rolling(20).std(ddof=0)
    x["bb_width"] = 4*sd/mid
    x["roc20"] = 100*(c/c.shift(20)-1)
    x["sma50_slope20"] = 100*(x.sma50/x.sma50.shift(20)-1)
    up, down = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up > down)&(up > 0), up, 0.0), index=x.index)
    mdm = pd.Series(np.where((down > up)&(down > 0), down, 0.0), index=x.index)
    pdi = 100*pdm.ewm(alpha=1/14, adjust=False, min_periods=14).mean()/atr
    mdi = 100*mdm.ewm(alpha=1/14, adjust=False, min_periods=14).mean()/atr
    dx = 100*(pdi-mdi).abs()/(pdi+mdi).replace(0, np.nan)
    x["plus_di"], x["minus_di"] = pdi, mdi
    x["adx14"] = dx.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    x["atr_pct_rank_2y"] = x.atr_pct.rolling(504, min_periods=100).rank(pct=True)
    x["bb_width_rank_2y"] = x.bb_width.rolling(504, min_periods=100).rank(pct=True)
    return x
