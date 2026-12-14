from __future__ import annotations

"""
Macro Regime v1 for EURUSD Research Terminal.

Sources:
- FRED public graph CSV (US series)
- ECB Data Portal SDMX CSV (euro-area policy rate)
- Eurostat Statistics API (euro-area HICP, unemployment, industrial production)

Important:
This module reports the latest macro observations and their observation periods.
It does NOT claim exact historical publication timestamps or point-in-time vintages.
FRED graph CSV and Eurostat's current database do not provide a complete vintage
history in these endpoints. `availability_date` is therefore a conservative
publication-lag estimate, not an official release timestamp. Historical
backtests must not treat these estimates as verified release dates.
"""

from datetime import datetime, timezone
from pathlib import Path
import json
import logging

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "macro"
PUBLIC_DIR = ROOT / "public_data"

FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
EUROSTAT = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/{dataset}"

# Publication lags are deliberately conservative estimates in calendar days.
# They are metadata for cautious interpretation, not official release dates.
SERIES = {
    "US": {
        "policy_rate": {"provider": "FRED", "id": "FEDFUNDS", "label": "Fed funds effective rate", "lag_days": 5, "availability_mode": "monthly"},
        "inflation_yoy": {"provider": "FRED", "id": "CPIAUCSL", "label": "US CPI (YoY calculated)", "lag_days": 16, "transform": "yoy", "availability_mode": "monthly"},
        "unemployment": {"provider": "FRED", "id": "UNRATE", "label": "US unemployment rate", "lag_days": 8, "availability_mode": "monthly"},
        "industrial_production_yoy": {"provider": "FRED", "id": "INDPRO", "label": "US industrial production (YoY calculated)", "lag_days": 18, "transform": "yoy", "availability_mode": "monthly"},
    },
    "EA": {
        "policy_rate": {"provider": "ECB", "id": "FM/B.U2.EUR.4F.KR.MRR_FR.LEV", "label": "ECB main refinancing operations rate", "lag_days": 0, "availability_mode": "daily"},
        "inflation_yoy": {"provider": "Eurostat", "id": "prc_hicp_manr", "label": "Euro area HICP annual rate", "params": {"geo": "EA20", "coicop": "CP00", "unit": "RCH_A"}, "lag_days": 18, "availability_mode": "monthly"},
        "unemployment": {"provider": "Eurostat", "id": "une_rt_m", "label": "Euro area unemployment rate", "params": {"geo": "EA20", "sex": "T", "age": "Y15-74", "unit": "PC_ACT"}, "lag_days": 20, "availability_mode": "monthly"},
        "industrial_production_yoy": {"provider": "Eurostat", "id": "sts_inpr_m", "label": "Euro area industrial production (YoY calculated)", "params": {"geo": "EA20", "nace_r2": "B-D", "s_adj": "SCA", "unit": "I21"}, "lag_days": 45, "availability_mode": "monthly"},
    },
}

LOG = logging.getLogger(__name__)


def _fred_series(series_id: str) -> pd.Series:
    response = requests.get(FRED_CSV.format(series=series_id), timeout=30)
    response.raise_for_status()
    from io import StringIO
    frame = pd.read_csv(StringIO(response.text))
    if frame.shape[1] < 2:
        raise ValueError(f"Unexpected FRED CSV structure for {series_id}")
    frame = frame.iloc[:, :2]
    frame.columns = ["date", "value"]
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame = frame.dropna().set_index("date").sort_index()
    return frame["value"]


def _ecb_series(flow_key: str) -> pd.Series:
    url = f"https://data-api.ecb.europa.eu/service/data/{flow_key}"
    response = requests.get(
        url, params={"format": "csvdata", "startPeriod": "1999-01"}, timeout=30
    )
    response.raise_for_status()
    from io import StringIO
    frame = pd.read_csv(StringIO(response.text))
    time_col = next((c for c in frame.columns if c.upper() in {"TIME_PERIOD", "TIME"}), None)
    value_col = next((c for c in frame.columns if c.upper() in {"OBS_VALUE", "OBS.VALUE"}), None)
    if time_col is None or value_col is None:
        raise ValueError("ECB CSV did not contain TIME_PERIOD and OBS_VALUE")
    dates = pd.to_datetime(frame[time_col], errors="coerce")
    values = pd.to_numeric(frame[value_col], errors="coerce")
    result = pd.Series(values.values, index=dates).dropna().sort_index()
    return result


def _eurostat_series(dataset: str, params: dict) -> pd.Series:
    response = requests.get(EUROSTAT.format(dataset=dataset), params=params, timeout=45)
    response.raise_for_status()
    payload = response.json()
    values = payload.get("value", {})
    dims = payload.get("id", [])
    sizes = payload.get("size", [])
    if "time" not in dims:
        raise ValueError(f"Eurostat response has no time dimension for {dataset}")
    time_pos = dims.index("time")
    categories = payload["dimension"]["time"]["category"]["index"]
    # JSON-stat stores category positions; expand the time dimension while
    # selecting the requested one-country/one-measure slice.
    ordered_times = [k for k, _ in sorted(categories.items(), key=lambda kv: kv[1])]
    time_size = sizes[time_pos]
    other_size = 1
    for i, size in enumerate(sizes):
        if i != time_pos:
            other_size *= size
    if other_size != 1:
        raise ValueError(f"Eurostat query for {dataset} returned more than one series")
    series_values = []
    for i in range(time_size):
        value = values.get(str(i)) if isinstance(values, dict) else (values[i] if i < len(values) else None)
        series_values.append(pd.to_numeric(value, errors="coerce"))
    index = pd.to_datetime(ordered_times, errors="coerce")
    return pd.Series(series_values, index=index).dropna().sort_index()


def _fetch_one(region: str, key: str, meta: dict) -> pd.Series:
    provider = meta["provider"]
    if provider == "FRED":
        return _fred_series(meta["id"])
    if provider == "ECB":
        return _ecb_series(meta["id"])
    if provider == "Eurostat":
        return _eurostat_series(meta["id"], meta["params"])
    raise ValueError(f"Unsupported provider: {provider}")


def _latest_observation(region: str, key: str, meta: dict) -> dict:
    series = _fetch_one(region, key, meta)
    if series.empty:
        raise ValueError("No observations returned")
    observation_date = pd.Timestamp(series.index[-1])
    value = float(series.iloc[-1])
    if meta.get("transform") == "yoy":
        yoy = series.pct_change(12) * 100
        valid = yoy.dropna()
        if valid.empty:
            raise ValueError("Not enough history to calculate YoY")
        observation_date = pd.Timestamp(valid.index[-1])
        value = float(valid.iloc[-1])
    if meta.get("availability_mode") == "monthly":
        availability = observation_date + pd.offsets.MonthEnd(1) + pd.Timedelta(days=int(meta["lag_days"]))
    else:
        availability = observation_date + pd.Timedelta(days=int(meta["lag_days"]))
    return {
        "label": meta["label"],
        "provider": meta["provider"],
        "series_id": meta["id"],
        "observation_period": observation_date.strftime("%Y-%m-%d"),
        "value": round(value, 4),
        "unit": "percent",
        "availability_date_estimate": availability.strftime("%Y-%m-%d"),
        "availability_date_type": "estimated_conservative_lag",
        "vintage_verified": False,
    }


def _rate_differential(us: dict, ea: dict) -> float | None:
    a = us.get("policy_rate", {}).get("value")
    b = ea.get("policy_rate", {}).get("value")
    if a is None or b is None:
        return None
    return round(a - b, 4)


def run_macro_regime() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "version": "1.0",
        "frequency": "monthly_or_policy_update",
        "status": "PARTIAL",
        "regions": {"US": {}, "EA": {}},
        "comparisons": {},
        "methodology": {
            "policy_rates": "US effective federal funds rate; ECB main refinancing operations rate",
            "inflation": "US CPI and euro-area HICP annual percentage change",
            "growth": "Industrial production annual change; unemployment rate",
            "publication_timing": "Conservative estimated lag from observation period; not an official release timestamp",
            "vintages": "Not verified. Current revised histories must not be used as point-in-time backtest inputs.",
            "interpretation": "Descriptive macro context only; not a trading signal.",
        },
        "data_errors": {},
    }
    for region, metrics in SERIES.items():
        for key, meta in metrics.items():
            try:
                result["regions"][region][key] = _latest_observation(region, key, meta)
            except Exception as exc:
                result["data_errors"][f"{region}.{key}"] = str(exc)
                result["regions"][region][key] = {
                    "label": meta["label"],
                    "provider": meta["provider"],
                    "series_id": meta["id"],
                    "value": None,
                    "error": str(exc),
                }

    result["comparisons"]["policy_rate_differential_us_minus_ea_pct"] = _rate_differential(
        result["regions"]["US"], result["regions"]["EA"]
    )
    available = sum(
        1 for region in result["regions"].values()
        for metric in region.values() if metric.get("value") is not None
    )
    result["status"] = "OK" if available == 8 else ("PARTIAL" if available else "UNAVAILABLE")

    (OUT_DIR / "latest_macro_regime.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (PUBLIC_DIR / "latest_macro_regime.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    data = run_macro_regime()
    print(json.dumps(data, ensure_ascii=False, indent=2))
