from __future__ import annotations
import json
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd

from engine.data_loader import fetch, to_h4
from engine.features import calculate
from engine.regime import classify
from engine.cross_asset import run_cross_asset
from engine.technical_analysis import run_technical_analysis

ROOT = Path(__file__).resolve().parents[1]
for folder in ["data/market", "data/regime_history", "public_data"]:
    (ROOT / folder).mkdir(parents=True, exist_ok=True)


def record(frame: pd.DataFrame):
    if frame.empty:
        return None
    r = frame.iloc[-1]
    def val(k):
        v = r.get(k)
        return None if pd.isna(v) else float(v)
    return {
        "timestamp": frame.index[-1].isoformat(),
        "close": val("close"),
        "trend": r.trend_regime,
        "base_candidate": r.base_candidate,
        "volatility": r.volatility_regime,
        "momentum": r.momentum_state,
        "adx14": val("adx14"),
        "atr_pct": val("atr_pct"),
        "roc20": val("roc20"),
        "transition_state": r.transition_state,
        "established_regime": r.established_regime,
        "pending_regime": r.pending_regime,
    }


def transition_events(frame: pd.DataFrame):
    events = []
    for ts, r in frame.iterrows():
        if bool(r.regime_disruption):
            events.append({
                "event": "DISRUPTION_STARTED", "timestamp": ts.isoformat(),
                "established": r.established_regime, "candidate": r.pending_regime,
                "note": r.transition_note,
            })
        if bool(r.regime_change):
            events.append({
                "event": "REGIME_CONFIRMED", "timestamp": ts.isoformat(),
                "disruption_start": r.disruption_start, "previous": r.transition_from,
                "new": r.established_regime, "confirmation_bars": 2,
                "note": r.transition_note,
            })
        if r.transition_state == "DISRUPTION_CANCELLED":
            events.append({
                "event": "DISRUPTION_CANCELLED", "timestamp": ts.isoformat(),
                "established": r.established_regime, "note": r.transition_note,
            })
    return events[-200:]


def main():
    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "methodology_version": "2.1-cross-asset",
        "note": "Research prototype. D1 is primary; H4 is secondary confirmation. Labels are descriptive, not trading signals.",
        "methodology": {
            "trend": "SMA50/SMA200 order, SMA50 slope, DI direction and ADX >= 20",
            "correction": "Countertrend close beyond SMA50 while SMA50/SMA200 structure and slope remain intact",
            "confirmation": "Two consecutive completed bars with the same new candidate",
            "volatility_rank": "Full rolling two-year lookback: D1 504 bars; H4 window depends on instrument session",
            "data": "Incomplete D1/H1/H4 bars excluded",
        },
        "instruments": {},
    }

    technical_output = None

    for name, item in fetch().items():
        d1 = classify(calculate(item["daily"], "D1"), "D1")
        h4_data = to_h4(item["hourly"])
        h4_rank_window = 3024 if name == "EURUSD" else 1008
        h4 = classify(calculate(h4_data, "H4", rank_window=h4_rank_window), "H4")

        d1.to_csv(ROOT / f"data/regime_history/{name.lower()}_d1.csv")
        h4.to_csv(ROOT / f"data/regime_history/{name.lower()}_h4.csv")
        item["daily"].to_csv(ROOT / f"data/market/{name.lower()}_d1.csv")
        item["hourly"].to_csv(ROOT / f"data/market/{name.lower()}_h1.csv")

        result["instruments"][name] = {
            "ticker": item["ticker"],
            "daily_rows": len(item["daily"]),
            "hourly_rows": len(item["hourly"]),
            "h4_rows": len(h4_data),
            "d1_latest": record(d1.dropna(subset=["sma200"]).tail(1)),
            "h4_latest": record(h4.dropna(subset=["sma200"]).tail(1)),
            "d1_transition_events": transition_events(d1),
            "h4_transition_events": transition_events(h4),
            "d1_history": json.loads(d1.tail(400).to_json(orient="table", date_format="iso")),
        }

        # Technical Analysis is a separate descriptive output. It does not alter regime classification.
        if name == "EURUSD":
            technical_output = run_technical_analysis(item["daily"], h4_data)

    try:
        result["cross_asset"] = run_cross_asset()
    except Exception as exc:
        result["cross_asset"] = {"status": "ERROR", "message": str(exc)}

    out = ROOT / "public_data/latest_analysis.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out}")

    if technical_output is not None:
        technical_path = ROOT / "public_data/latest_technical_analysis.json"
        technical_path.write_text(
            json.dumps(technical_output, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Wrote {technical_path}")
    else:
        raise RuntimeError("EURUSD technical analysis was not generated")


if __name__ == "__main__":
    main()
