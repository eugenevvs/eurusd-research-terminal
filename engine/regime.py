import pandas as pd

def classify(x, timeframe):
    x = x.copy()
    trend, vol, mom = [], [], []
    for _, r in x.iterrows():
        keys = ["close","sma50","sma200","sma50_slope20","adx14","plus_di","minus_di"]
        if any(pd.isna(r.get(k)) for k in keys):
            trend.append("INSUFFICIENT_DATA")
        elif r.close > r.sma50 > r.sma200 and r.sma50_slope20 > 0 and r.plus_di > r.minus_di and r.adx14 >= 20:
            trend.append("BULLISH_TREND")
        elif r.close < r.sma50 < r.sma200 and r.sma50_slope20 < 0 and r.minus_di > r.plus_di and r.adx14 >= 20:
            trend.append("BEARISH_TREND")
        else:
            trend.append("RANGE_OR_UNCONFIRMED")
        a, b = r.get("atr_pct_rank_2y"), r.get("bb_width_rank_2y")
        if pd.isna(a) or pd.isna(b): vol.append("INSUFFICIENT_DATA")
        elif a >= .80 and b >= .80: vol.append("HIGH_EXPANSION")
        elif a <= .20 and b <= .20: vol.append("LOW_CONTRACTION")
        else: vol.append("NORMAL")
        roc = r.get("roc20")
        mom.append("INSUFFICIENT_DATA" if pd.isna(roc) else ("POSITIVE" if roc > 0 else ("NEGATIVE" if roc < 0 else "NEUTRAL")))
    x["trend_regime"], x["volatility_regime"], x["momentum_state"] = trend, vol, mom
    x["timeframe"] = timeframe
    x["previous_trend"] = x.trend_regime.shift(1)
    x["regime_change"] = False
    x["confirmation"] = ""
    for i in range(2, len(x)):
        cur, prev, prev2 = x.trend_regime.iloc[i], x.trend_regime.iloc[i-1], x.trend_regime.iloc[i-2]
        if cur == prev and cur != prev2 and cur not in ("INSUFFICIENT_DATA",):
            x.iloc[i, x.columns.get_loc("regime_change")] = True
            x.iloc[i, x.columns.get_loc("confirmation")] = "2 consecutive completed bars"
    return x
