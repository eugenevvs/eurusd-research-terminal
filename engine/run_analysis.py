import json
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
from engine.data_loader import fetch, to_h4
from engine.features import calculate
from engine.regime import classify

ROOT = Path(__file__).resolve().parents[1]
for folder in ["data/market", "data/regime_history", "public_data"]:
    (ROOT/folder).mkdir(parents=True, exist_ok=True)

def record(frame):
    if frame.empty: return None
    r = frame.iloc[-1]
    def val(k):
        v = r.get(k)
        return None if pd.isna(v) else float(v)
    return {"timestamp": frame.index[-1].isoformat(), "close": val("close"),
            "trend": r.trend_regime, "volatility": r.volatility_regime,
            "momentum": r.momentum_state, "adx14": val("adx14"),
            "atr_pct": val("atr_pct"), "roc20": val("roc20")}

def main():
    result = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
              "methodology_version": "1.0-baseline",
              "note": "Research prototype. Provisional rules; not a trading signal.",
              "instruments": {}}
    for name, item in fetch().items():
        d1, h1 = item["daily"], item["hourly"]
        h4 = to_h4(h1)
        d = classify(calculate(d1), "D1")
        h = classify(calculate(h4), "H4")
        d.to_csv(ROOT/f"data/regime_history/{name.lower()}_d1.csv")
        h.to_csv(ROOT/f"data/regime_history/{name.lower()}_h4.csv")
        d1.to_csv(ROOT/f"data/market/{name.lower()}_d1.csv")
        result["instruments"][name] = {
            "ticker": item["ticker"], "daily_rows": len(d1), "hourly_rows": len(h1),
            "d1_latest": record(d.dropna(subset=["sma200"]).tail(1)),
            "h4_latest": record(h.dropna(subset=["sma200"]).tail(1)),
            "d1_transitions": [
                {"timestamp": idx.isoformat(), "previous": str(r.previous_trend),
                 "new": str(r.trend_regime), "confirmation": str(r.confirmation)}
                for idx, r in d[d.regime_change].iterrows()
            ][-100:],
            "d1_history": json.loads(d.tail(400).to_json(orient="table", date_format="iso"))
        }
    (ROOT/"public_data/latest_analysis.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Wrote public_data/latest_analysis.json")

if __name__ == "__main__":
    main()
