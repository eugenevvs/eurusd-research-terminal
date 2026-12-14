
import pandas as pd


def classify(x, timeframe):
    x = x.copy()

    trend = []
    vol = []
    mom = []

    # 1. TREND CLASSIFICATION

    for _, r in x.iterrows():

        keys = [
            "close",
            "sma50",
            "sma200",
            "sma50_slope20",
            "adx14",
            "plus_di",
            "minus_di"
        ]

        if any(pd.isna(r.get(k)) for k in keys):
            trend.append("INSUFFICIENT_DATA")

        elif (
            r.close > r.sma50 > r.sma200
            and r.sma50_slope20 > 0
            and r.plus_di > r.minus_di
            and r.adx14 >= 20
        ):
            trend.append("BULLISH_TREND")

        elif (
            r.close < r.sma50 < r.sma200
            and r.sma50_slope20 < 0
            and r.minus_di > r.plus_di
            and r.adx14 >= 20
        ):
            trend.append("BEARISH_TREND")

        else:
            trend.append("RANGE_OR_UNCONFIRMED")

    # 2. VOLATILITY CLASSIFICATION

    for _, r in x.iterrows():

        a = r.get("atr_pct_rank_2y")
        b = r.get("bb_width_rank_2y")

        if pd.isna(a) or pd.isna(b):
            vol.append("INSUFFICIENT_DATA")

        elif a >= 0.80 and b >= 0.80:
            vol.append("HIGH_EXPANSION")

        elif a <= 0.20 and b <= 0.20:
            vol.append("LOW_CONTRACTION")

        else:
            vol.append("NORMAL")

    # 3. MOMENTUM CLASSIFICATION

    for _, r in x.iterrows():

        roc = r.get("roc20")

        if pd.isna(roc):
            mom.append("INSUFFICIENT_DATA")

        elif roc > 0:
            mom.append("POSITIVE")

        elif roc < 0:
            mom.append("NEGATIVE")

        else:
            mom.append("NEUTRAL")

    x["trend_regime"] = trend
    x["volatility_regime"] = vol
    x["momentum_state"] = mom
    x["timeframe"] = timeframe

    # 4. REGIME TRANSITION DETECTION

    x["previous_trend"] = x["trend_regime"].shift(1)

    x["regime_change"] = False
    x["regime_disruption"] = False
    x["confirmation"] = ""
    x["transition_state"] = "ESTABLISHED"

    invalid = ["INSUFFICIENT_DATA"]

    for i in range(1, len(x)):

        current = x["trend_regime"].iloc[i]
        previous = x["trend_regime"].iloc[i - 1]

        # Missing data cannot confirm a regime change

        if current in invalid or previous in invalid:

            x.iloc[
                i,
                x.columns.get_loc("transition_state")
            ] = "INSUFFICIENT_DATA"

            continue

        # No change in classification

        if current == previous:
            continue

        # First observed disruption of previous regime

        x.iloc[
            i,
            x.columns.get_loc("regime_disruption")
        ] = True

        x.iloc[
            i,
            x.columns.get_loc("transition_state")
        ] = "DISRUPTION"

        # Confirm only if two consecutive completed bars
        # show the same new regime, different from the old one

        if i >= 2:

            previous_previous = x["trend_regime"].iloc[i - 2]

            if (
                previous_previous == previous
                and current != previous
            ):

                x.iloc[
                    i,
                    x.columns.get_loc("regime_change")
                ] = True

                x.iloc[
                    i,
                    x.columns.get_loc("confirmation")
                ] = "First bar of new regime; confirmation pending"

        # Two consecutive bars in the new regime

        if current == previous:

            x.iloc[
                i,
                x.columns.get_loc("transition_state")
            ] = "ESTABLISHED"

    return x
