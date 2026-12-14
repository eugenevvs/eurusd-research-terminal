from __future__ import annotations
"""Macro-Market Divergence v1: current-state comparison only.

Uses the latest macro snapshot and the latest completed EURUSD D1 regime.
This is descriptive research output, not a trading signal or historical backtest.
"""
from datetime import datetime, timezone
from pathlib import Path
import json
import math

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "public_data"
MACRO_PATH = PUBLIC / "latest_macro_regime.json"
MARKET_PATH = PUBLIC / "latest_analysis.json"
OUTPUT_PATH = PUBLIC / "latest_macro_divergence.json"

# Differences are US minus Euro Area, in percentage points.
# Positive score means relative USD support; negative means relative EUR support.
THRESHOLDS = {
    "policy_rate": 0.25,
    "inflation_yoy": 0.25,
    "unemployment": 0.25,
    "industrial_production_yoy": 0.50,
}
WEIGHTS = {key: 1.0 for key in THRESHOLDS}


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Required input not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def signed_factor(key, us_value, ea_value):
    us_value, ea_value = number(us_value), number(ea_value)
    if us_value is None or ea_value is None:
        return {"us_minus_ea": None, "usd_score": None, "status": "UNAVAILABLE"}
    diff = us_value - ea_value
    threshold = THRESHOLDS[key]
    # Higher US policy rate and industrial production are treated as USD-supportive.
    # Higher US inflation and unemployment are treated as USD-negative.
    direction = 1 if key in ("policy_rate", "industrial_production_yoy") else -1
    if abs(diff) < threshold:
        score = 0
        status = "NEUTRAL"
    else:
        score = (1 if diff > 0 else -1) * direction
        status = "USD_SUPPORTIVE" if score > 0 else "USD_NEGATIVE"
    return {"us_minus_ea": round(diff, 4), "threshold": threshold,
            "usd_score": score, "status": status}


def main():
    macro = load_json(MACRO_PATH)
    market = load_json(MARKET_PATH)
    us, ea = macro.get("regions", {}).get("US", {}), macro.get("regions", {}).get("EA", {})
    factor_map = {
        "policy_rate": "policy_rate",
        "inflation_yoy": "inflation_yoy",
        "unemployment": "unemployment",
        "industrial_production_yoy": "industrial_production_yoy",
    }
    factors = {}
    for key, metric_key in factor_map.items():
        factors[key] = signed_factor(key,
            (us.get(metric_key) or {}).get("value"),
            (ea.get(metric_key) or {}).get("value"))

    available = [v for v in factors.values() if v["usd_score"] is not None]
    if not available:
        usd_score = None
        usd_bias = "UNAVAILABLE"
        eurusd_bias = "UNAVAILABLE"
    else:
        weighted = sum(v["usd_score"] * WEIGHTS[k] for k, v in factors.items() if v["usd_score"] is not None)
        weight_sum = sum(WEIGHTS[k] for k, v in factors.items() if v["usd_score"] is not None)
        usd_score = round(100 * weighted / weight_sum)
        usd_bias = "USD_SUPPORTIVE" if usd_score >= 50 else "USD_NEGATIVE" if usd_score <= -50 else "MIXED"
        eurusd_bias = "BEARISH_EURUSD" if usd_bias == "USD_SUPPORTIVE" else "BULLISH_EURUSD" if usd_bias == "USD_NEGATIVE" else "NEUTRAL"

    eur = market.get("instruments", {}).get("EURUSD", {})
    d1 = eur.get("d1_latest") or {}
    h4 = eur.get("h4_latest") or {}
    market_regime = d1.get("established_regime") or d1.get("trend") or "UNAVAILABLE"
    market_direction = ("BULLISH_EURUSD" if market_regime == "BULLISH_TREND" else
                        "BEARISH_EURUSD" if market_regime == "BEARISH_TREND" else "NON_DIRECTIONAL")

    if eurusd_bias in ("BULLISH_EURUSD", "BEARISH_EURUSD") and market_direction in ("BULLISH_EURUSD", "BEARISH_EURUSD"):
        relationship = "ALIGNED" if eurusd_bias == market_direction else "DIVERGENCE"
    else:
        relationship = "NO_DIRECTIONAL_COMPARISON"

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "version": "1.0",
        "status": "OK" if len(available) == 4 and market_direction != "NON_DIRECTIONAL" else "PARTIAL",
        "scope": "CURRENT_STATE_ONLY",
        "macro": {"usd_score": usd_score, "usd_bias": usd_bias, "eurusd_bias": eurusd_bias,
                  "available_factors": len(available), "total_factors": 4, "factors": factors,
                  "source_timestamp": macro.get("generated_at_utc")},
        "market": {"instrument": "EURUSD", "primary_timeframe": "D1", "regime": market_regime,
                   "direction": market_direction, "timestamp": d1.get("timestamp"),
                   "close": d1.get("close"), "momentum": d1.get("momentum"),
                   "roc20": d1.get("roc20"), "h4_confirmation": h4.get("trend"),
                   "h4_timestamp": h4.get("timestamp"), "source_timestamp": market.get("generated_at_utc")},
        "assessment": {"relationship": relationship,
                       "summary": ("Macro bias and D1 market regime point in opposite directions." if relationship == "DIVERGENCE"
                                   else "Macro bias and D1 market regime point in the same direction." if relationship == "ALIGNED"
                                   else "Insufficient directional agreement for a divergence assessment.")},
        "methodology": {
            "score": "Equal-weight directional comparison of US minus Euro Area policy rate, CPI inflation, unemployment and industrial production.",
            "factor_logic": "Higher US policy rate and industrial production are USD-supportive; higher US inflation and unemployment are USD-negative.",
            "neutral_thresholds_pp": THRESHOLDS,
            "market_reference": "Latest completed EURUSD D1 established regime; H4 is displayed as secondary confirmation only.",
            "limitations": "Snapshot comparison only. Macro availability dates are estimates and historical vintages are unverified. Not a trading signal; no historical divergence duration or backtest is produced."
        }
    }
    PUBLIC.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
