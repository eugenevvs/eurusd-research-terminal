import pandas as pd


INVALID_REGIMES = {"INSUFFICIENT_DATA"}


def classify(x: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Classify trend/volatility/momentum and track regime transitions.

    A disruption starts on the first completed bar that differs from the
    established regime. A new regime is confirmed only after two consecutive
    completed bars carry the same new label. Returning to the established
    regime cancels the pending disruption.
    """
    x = x.copy().sort_index()

    trend = []
    volatility = []
    momentum = []

    for _, r in x.iterrows():
        required = [
            "close", "sma50", "sma200", "sma50_slope20",
            "adx14", "plus_di", "minus_di"
        ]
        if any(pd.isna(r.get(k)) for k in required):
            trend.append("INSUFFICIENT_DATA")
        elif (
            r["close"] > r["sma50"] > r["sma200"]
            and r["sma50_slope20"] > 0
            and r["plus_di"] > r["minus_di"]
            and r["adx14"] >= 20
        ):
            trend.append("BULLISH_TREND")
        elif (
            r["close"] < r["sma50"] < r["sma200"]
            and r["sma50_slope20"] < 0
            and r["minus_di"] > r["plus_di"]
            and r["adx14"] >= 20
        ):
            trend.append("BEARISH_TREND")
        else:
            trend.append("RANGE_OR_UNCONFIRMED")

        atr_rank = r.get("atr_pct_rank_2y")
        bb_rank = r.get("bb_width_rank_2y")
        if pd.isna(atr_rank) or pd.isna(bb_rank):
            volatility.append("INSUFFICIENT_DATA")
        elif atr_rank >= 0.80 and bb_rank >= 0.80:
            volatility.append("HIGH_EXPANSION")
        elif atr_rank <= 0.20 and bb_rank <= 0.20:
            volatility.append("LOW_CONTRACTION")
        else:
            volatility.append("NORMAL")

        roc = r.get("roc20")
        if pd.isna(roc):
            momentum.append("INSUFFICIENT_DATA")
        elif roc > 0:
            momentum.append("POSITIVE")
        elif roc < 0:
            momentum.append("NEGATIVE")
        else:
            momentum.append("NEUTRAL")

    x["trend_regime"] = trend
    x["volatility_regime"] = volatility
    x["momentum_state"] = momentum
    x["timeframe"] = timeframe

    # Transition audit columns. regime_change is True only on confirmation.
    x["previous_trend"] = x["trend_regime"].shift(1)
    x["established_regime"] = ""
    x["pending_regime"] = ""
    x["transition_state"] = "INSUFFICIENT_DATA"
    x["regime_disruption"] = False
    x["regime_change"] = False
    x["disruption_start"] = ""
    x["confirmation_timestamp"] = ""
    x["transition_from"] = ""
    x["transition_note"] = ""

    established = None
    pending = None
    pending_start = None
    pending_count = 0

    for i, (timestamp, row) in enumerate(x.iterrows()):
        current = row["trend_regime"]

        if current in INVALID_REGIMES:
            x.iat[i, x.columns.get_loc("transition_state")] = "INSUFFICIENT_DATA"
            x.iat[i, x.columns.get_loc("transition_note")] = "No transition decision: required features unavailable"
            if pending is not None:
                pending = None
                pending_start = None
                pending_count = 0
            continue

        if established is None:
            established = current
            x.iat[i, x.columns.get_loc("established_regime")] = established
            x.iat[i, x.columns.get_loc("transition_state")] = "INITIALIZED"
            x.iat[i, x.columns.get_loc("transition_note")] = "First valid classified regime; no prior regime to compare"
            continue

        if pending is None:
            if current == established:
                state = "ESTABLISHED"
            else:
                pending = current
                pending_start = timestamp
                pending_count = 1
                state = "DISRUPTION_PENDING"
                x.iat[i, x.columns.get_loc("regime_disruption")] = True
                x.iat[i, x.columns.get_loc("disruption_start")] = timestamp.isoformat()
                x.iat[i, x.columns.get_loc("transition_note")] = "First completed bar outside established regime"
        else:
            if current == established:
                state = "DISRUPTION_CANCELLED"
                x.iat[i, x.columns.get_loc("transition_note")] = "Price classification returned to established regime before confirmation"
                pending = None
                pending_start = None
                pending_count = 0
            elif current == pending:
                pending_count += 1
                if pending_count >= 2:
                    old_regime = established
                    established = pending
                    state = "CHANGE_CONFIRMED"
                    x.iat[i, x.columns.get_loc("regime_change")] = True
                    x.iat[i, x.columns.get_loc("transition_from")] = old_regime
                    x.iat[i, x.columns.get_loc("confirmation_timestamp")] = timestamp.isoformat()
                    x.iat[i, x.columns.get_loc("disruption_start")] = pending_start.isoformat()
                    x.iat[i, x.columns.get_loc("transition_note")] = f"Confirmed {old_regime} -> {established} after two consecutive completed bars"
                    pending = None
                    pending_start = None
                    pending_count = 0
                else:
                    state = "DISRUPTION_PENDING"
            else:
                # A different candidate appeared before the previous candidate
                # could be confirmed. Start a fresh pending disruption.
                pending = current
                pending_start = timestamp
                pending_count = 1
                state = "DISRUPTION_PENDING"
                x.iat[i, x.columns.get_loc("regime_disruption")] = True
                x.iat[i, x.columns.get_loc("disruption_start")] = timestamp.isoformat()
                x.iat[i, x.columns.get_loc("transition_note")] = "Pending candidate changed; confirmation counter restarted"

        x.iat[i, x.columns.get_loc("established_regime")] = established
        x.iat[i, x.columns.get_loc("pending_regime")] = pending or ""
        x.iat[i, x.columns.get_loc("transition_state")] = state

    return x
