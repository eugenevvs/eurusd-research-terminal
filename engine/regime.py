from __future__ import annotations
import pandas as pd

INVALID = {"INSUFFICIENT_DATA"}

def _candidate(r: pd.Series) -> str:
    keys = ["close", "sma50", "sma200", "sma50_slope20", "adx14", "plus_di", "minus_di"]
    if any(pd.isna(r.get(k)) for k in keys):
        return "INSUFFICIENT_DATA"
    if r.close > r.sma50 > r.sma200 and r.sma50_slope20 > 0 and r.plus_di > r.minus_di and r.adx14 >= 20:
        return "BULLISH_TREND"
    if r.close < r.sma50 < r.sma200 and r.sma50_slope20 < 0 and r.minus_di > r.plus_di and r.adx14 >= 20:
        return "BEARISH_TREND"
    return "RANGE_OR_UNCONFIRMED"

def _correction(r: pd.Series, established: str) -> str | None:
    keys = ["close", "sma50", "sma200", "sma50_slope20"]
    if any(pd.isna(r.get(k)) for k in keys):
        return None
    if established == "BULLISH_TREND" and r.close < r.sma50 and r.close > r.sma200 and r.sma50 > r.sma200 and r.sma50_slope20 > 0:
        return "BULLISH_CORRECTION"
    if established == "BEARISH_TREND" and r.close > r.sma50 and r.close < r.sma200 and r.sma50 < r.sma200 and r.sma50_slope20 < 0:
        return "BEARISH_CORRECTION"
    return None

def classify(x: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Classify trend/correction and confirm regime changes after two bars."""
    x = x.copy().sort_index()
    base = [_candidate(r) for _, r in x.iterrows()]
    x["base_candidate"] = base
    vol, mom = [], []
    for _, r in x.iterrows():
        a, b = r.get("atr_pct_rank_2y"), r.get("bb_width_rank_2y")
        if pd.isna(a) or pd.isna(b): vol.append("INSUFFICIENT_DATA")
        elif a >= .8 and b >= .8: vol.append("HIGH_EXPANSION")
        elif a <= .2 and b <= .2: vol.append("LOW_CONTRACTION")
        else: vol.append("NORMAL")
        roc = r.get("roc20")
        mom.append("INSUFFICIENT_DATA" if pd.isna(roc) else "POSITIVE" if roc > 0 else "NEGATIVE" if roc < 0 else "NEUTRAL")
    x["volatility_regime"], x["momentum_state"], x["timeframe"] = vol, mom, timeframe

    labels=[]; established_rows=[]; pending_rows=[]; states=[]; disruptions=[]; changes=[]
    starts=[]; confirms=[]; previous=[]; notes=[]
    established = pending = pending_start = None
    pending_count = 0
    for ts, r in x.iterrows():
        c = r.base_candidate
        disruption = change = False; start = confirm = old = note = ""
        if c in INVALID:
            pending = pending_start = None; pending_count = 0
            label, state, note = "INSUFFICIENT_DATA", "INSUFFICIENT_DATA", "Required features unavailable; pending sequence reset"
        elif established is None:
            established = c; label, state = c, "INITIALIZED"
            note = "First valid classified observation initializes baseline"
        else:
            correction = _correction(r, established)
            if correction:
                pending = pending_start = None; pending_count = 0
                label, state = correction, "CORRECTION"
                note = "Countertrend pullback while long-term SMA structure remains intact"
            elif pending is None:
                if c == established:
                    label, state = c, "ESTABLISHED"
                else:
                    pending, pending_start, pending_count = c, ts, 1
                    disruption = True; start = ts.isoformat()
                    label, state, note = "TRANSITION", "DISRUPTION_PENDING", "First completed bar outside established regime"
            elif c == established:
                label, state, note = established, "DISRUPTION_CANCELLED", "Returned to established regime before confirmation"
                pending = pending_start = None; pending_count = 0
            elif c == pending:
                pending_count += 1
                if pending_count >= 2:
                    old = established; established = pending; change = True
                    start, confirm = pending_start.isoformat(), ts.isoformat()
                    label, state = established, "CHANGE_CONFIRMED"
                    note = f"Confirmed {old} -> {established} after two consecutive candidate bars"
                    pending = pending_start = None; pending_count = 0
                else:
                    label, state = "TRANSITION", "DISRUPTION_PENDING"
            else:
                pending, pending_start, pending_count = c, ts, 1
                disruption = True; start = ts.isoformat()
                label, state, note = "TRANSITION", "DISRUPTION_PENDING", "Candidate changed; confirmation counter restarted"
        labels.append(label); established_rows.append(established or ""); pending_rows.append(pending or "")
        states.append(state); disruptions.append(disruption); changes.append(change)
        starts.append(start); confirms.append(confirm); previous.append(old); notes.append(note)
    x["trend_regime"], x["established_regime"], x["pending_regime"] = labels, established_rows, pending_rows
    x["transition_state"], x["regime_disruption"], x["regime_change"] = states, disruptions, changes
    x["disruption_start"], x["confirmation_timestamp"], x["transition_from"] = starts, confirms, previous
    x["transition_note"] = notes
    return x
