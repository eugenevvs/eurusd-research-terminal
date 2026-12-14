import json
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd

from engine.data_loader import fetch, to_h4
from engine.features import calculate
from engine.regime import classify

ROOT = Path(__file__).resolve().parents[1]
for folder in ["data/market", "data/regime_history", "public_data"]:
    (ROOT / folder).mkdir(parents=True, exist_ok=True)


def record(frame):
    if frame.empty:
        return None
    r = frame.iloc[-1]

    def val(key):
        value = r.get(key)
        return None if pd.isna(value) else float(value)

    return {
        "timestamp": frame.index[-1].isoformat(),
        "close": val("close"),
        "trend": r["trend_regime"],
        "volatility": r["volatility_regime"],
        "momentum": r["momentum_state"],
        "adx14": val("adx14"),
        "atr_pct": val("atr_pct"),
        "roc20": val("roc20"),
        "transition_state": r["transition_state"],
        "established_regime": r["established_regime"],
        "pending_regime": r["pending_regime"],
    }


def transition_events(frame):
    events = []
    for timestamp, row in frame.iterrows():
        if row["regime_disruption"]:
            events.append({
                "event": "DISRUPTION_STARTED",
                "timestamp": timestamp.isoformat(),
                "previous": row["established_regime"],
                "candidate": row["pending_regime"],
                "note": row["transition_note"],
            })
        if row["regime_change"]:
            events.append({
                "event": "REGIME_CONFIRMED",
                "timestamp": timestamp.isoformat(),
                "disruption_start": row["disruption_start"],
                "previous": row["transition_from"],
                "new": row["established_regime"],
                "confirmation_bars": 2,
                "note": row["transition_note"],
            })
        if row["transition_state"] == "DISRUPTION_CANCELLED":
            events.append({
                "event": "DISRUPTION_CANCELLED",
                "timestamp": timestamp.isoformat(),
                "established": row["established_regime"],
                "note": row["transition_note"],
            })
    return events[-200:]


def main():
    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "methodology_version": "1.1-transition-audit",
        "note": (
            "Research prototype. Trend thresholds remain provisional; "
            "not a trading signal. Only completed bars are analyzed."
        ),
        "transition_method": {
            "disruption": "First completed bar different from established regime",
            "confirmation": "Two consecutive completed bars with the same new regime",
            "cancellation": "Return to established regime before confirmation",
            "range_handling": "RANGE_OR_UNCONFIRMED is a separate classified state, not a directional reversal",
        },
        "instruments": {},
    }

    for name, item in fetch().items():
        d1 = item["daily"]
        h1 = item["hourly"]
        h4 = to_h4(h1)

        daily = classify(calculate(d1), "D1")
        four_hour = classify(calculate(h4), "H4")

        daily.to_csv(ROOT / f"data/regime_history/{name.lower()}_d1.csv")
        four_hour.to_csv(ROOT / f"data/regime_history/{name.lower()}_h4.csv")
        d1.to_csv(ROOT / f"data/market/{name.lower()}_d1.csv")
        h1.to_csv(ROOT / f"data/market/{name.lower()}_h1.csv")

        daily_valid = daily.dropna(subset=["sma200"])
        h4_valid = four_hour.dropna(subset=["sma200"])

        result["instruments"][name] = {
            "ticker": item["ticker"],
            "daily_rows": len(d1),
            "hourly_rows": len(h1),
            "h4_rows": len(h4),
            "d1_latest": record(daily_valid.tail(1)),
            "h4_latest": record(h4_valid.tail(1)),
            "d1_transition_events": transition_events(daily),
            "h4_transition_events": transition_events(four_hour),
            "d1_history": json.loads(
                daily.tail(400).to_json(orient="table", date_format="iso")
            ),
        }

    output = ROOT / "public_data/latest_analysis.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
