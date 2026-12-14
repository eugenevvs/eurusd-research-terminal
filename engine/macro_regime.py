from __future__ import annotations
"""Macro Regime v1. Observation availability dates are estimates, not official
release timestamps. Historical vintages are not verified; do not use this
output as point-in-time backtest data.
"""
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
import json
import logging
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "macro"
PUBLIC_DIR = ROOT / "public_data"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
ECB_URL = "https://data-api.ecb.europa.eu/service/data"
EUROSTAT_URL = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data"
TIMEOUT = 40
LOG = logging.getLogger(__name__)

SERIES = {
    "US": {
        "policy_rate": {
            "provider": "FRED", "id": "FEDFUNDS",
            "label": "Fed funds effective rate",
            "lag_days": 5, "frequency": "monthly"
        },
        "inflation_yoy": {
            "provider": "FRED", "id": "CPIAUCSL",
            "label": "US CPI YoY",
            "lag_days": 16, "transform": "yoy", "frequency": "monthly"
        },
        "unemployment": {
            "provider": "FRED", "id": "UNRATE",
            "label": "US unemployment rate",
            "lag_days": 8, "frequency": "monthly"
        },
        "industrial_production_yoy": {
            "provider": "FRED", "id": "INDPRO",
            "label": "US industrial production YoY",
            "lag_days": 18, "transform": "yoy", "frequency": "monthly"
        },
    },
    "EA": {
        "policy_rate": {
            "provider": "ECB", "id": "FM.D.U2.EUR.4F.KR.MRR_FR.LEV",
            "label": "ECB main refinancing operations rate",
            "lag_days": 0, "frequency": "daily"
        },
        "inflation_yoy": {
            "provider": "Eurostat", "id": "prc_hicp_minr",
            "label": "Euro area HICP annual rate",
            "params": {
                "geo": "EA21", "coicop18": "TOTAL",
                "unit": "RCH_A"
            },
            "lag_days": 18, "frequency": "monthly"
        },
        "unemployment": {
            "provider": "Eurostat", "id": "une_rt_m",
            "label": "Euro area unemployment rate",
            "params": {
                "freq": "M", "s_adj": "SA",
                "age": "TOTAL", "sex": "T",
                "unit": "PC_ACT", "geo": "EA21"
            },
            "lag_days": 20, "frequency": "monthly"
        },
        "industrial_production_yoy": {
            "provider": "Eurostat", "id": "sts_inpr_m",
            "label": "Euro area industrial production YoY",
            "params": {
                "freq": "M", "geo": "EA21",
                "nace_r2": "B-D", "s_adj": "SCA",
                "unit": "I21"
            },
            "lag_days": 45, "transform": "yoy",
            "frequency": "monthly"
        },
    },
}

def _session():
    session = requests.Session()
    session.headers.update({"User-Agent":"EURUSD-Research-Terminal/1.0"})
    return session


def _fetch_fred(series_id):
    import time

    session = _session()
    last_error = None

    for attempt in range(3):
        try:
            response = session.get(
                FRED_URL,
                params={
                    "id": series_id,
                    "cosd": "2015-01-01",
                },
                timeout=(15, 35),
            )
            response.raise_for_status()

            frame = pd.read_csv(StringIO(response.text))

            if frame.shape[1] < 2:
                raise ValueError(
                    f"Unexpected FRED CSV format: {series_id}"
                )

            frame = frame.iloc[:, :2].copy()
            frame.columns = ["date", "value"]
            frame["date"] = pd.to_datetime(
                frame["date"], errors="coerce"
            )
            frame["value"] = pd.to_numeric(
                frame["value"], errors="coerce"
            )
            frame = frame.dropna().sort_values("date")

            if frame.empty:
                raise ValueError(
                    f"No FRED observations: {series_id}"
                )

            return pd.Series(
                frame["value"].to_numpy(),
                index=frame["date"]
            )

        except Exception as exc:
            last_error = exc
            LOG.warning(
                "FRED %s attempt %s failed: %s",
                series_id, attempt + 1, exc
            )
            if attempt < 2:
                time.sleep(2 ** attempt)

    raise last_error


def _fetch_ecb(series_id):
    flow, key = series_id.split(".", 1)

    response = _session().get(
        f"{ECB_URL}/{flow}/{key}",
        params={
            "format": "csvdata",
            "startPeriod": "1999-01-01"
        },
        timeout=TIMEOUT,
    )
    response.raise_for_status()

    frame = pd.read_csv(StringIO(response.text))

    time_col = next(
        (c for c in frame.columns if c.upper() == "TIME_PERIOD"),
        None
    )
    value_col = next(
        (c for c in frame.columns if c.upper() == "OBS_VALUE"),
        None
    )

    if time_col is None or value_col is None:
        raise ValueError("ECB response lacks TIME_PERIOD or OBS_VALUE")

    dates = pd.to_datetime(frame[time_col], errors="coerce")
    values = pd.to_numeric(frame[value_col], errors="coerce")

    return pd.Series(values.to_numpy(), index=dates).dropna().sort_index()

def _fetch_eurostat(dataset, params):
    response = _session().get(
        f"{EUROSTAT_URL}/{dataset}", params=params, timeout=TIMEOUT
    )
    response.raise_for_status()
    payload = response.json()
    dims, sizes = payload.get("id", []), payload.get("size", [])
    if "time" not in dims:
        raise ValueError(f"Eurostat response has no time dimension: {dataset}")
    time_pos = dims.index("time")
    other_count = 1
    for pos, size in enumerate(sizes):
        if pos != time_pos:
            other_count *= int(size)
    if other_count != 1:
        raise ValueError(f"Eurostat returned {other_count} series; expected 1")
    time_index = payload["dimension"]["time"]["category"]["index"]
    periods = [k for k,_ in sorted(time_index.items(), key=lambda item:item[1])]
    raw = payload.get("value", {})
    values = []
    for pos in range(int(sizes[time_pos])):
        value = raw.get(str(pos)) if isinstance(raw,dict) else (raw[pos] if pos<len(raw) else None)
        values.append(pd.to_numeric(value, errors="coerce"))
    dates = pd.to_datetime(periods, errors="coerce")
    return pd.Series(values, index=dates).dropna().sort_index()

def _fetch_series(meta):
    provider = meta["provider"]
    if provider == "FRED":
        return _fetch_fred(meta["id"])
    if provider == "ECB":
        return _fetch_ecb(meta["id"])
    if provider == "Eurostat":
        return _fetch_eurostat(meta["id"], meta["params"])
    raise ValueError(f"Unsupported provider: {provider}")

def _latest_observation(meta):
    series = _fetch_series(meta)
    if series.empty:
        raise ValueError("No observations returned")
    if meta.get("transform") == "yoy":
        series = (series.pct_change(12) * 100).dropna()
        if series.empty:
            raise ValueError("Not enough observations to calculate YoY")
    observation_date = pd.Timestamp(series.index[-1])
    value = float(series.iloc[-1])
    if meta["frequency"] == "monthly":
        availability = observation_date + pd.offsets.MonthEnd(1) + pd.Timedelta(days=int(meta["lag_days"]))
    else:
        availability = observation_date + pd.Timedelta(days=int(meta["lag_days"]))
    return {
        "label":meta["label"], "provider":meta["provider"], "series_id":meta["id"],
        "observation_period":observation_date.strftime("%Y-%m-%d"),
        "value":round(value,4), "unit":"percent",
        "availability_date_estimate":availability.strftime("%Y-%m-%d"),
        "availability_date_type":"estimated_conservative_lag",
        "vintage_verified":False,
    }

def _rate_differential(us, euro_area):
    us_rate = us.get("policy_rate",{}).get("value")
    ea_rate = euro_area.get("policy_rate",{}).get("value")
    if us_rate is None or ea_rate is None:
        return None
    return round(float(us_rate)-float(ea_rate),4)

def run_macro_regime():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    result = {
        "generated_at_utc":datetime.now(timezone.utc).isoformat(),
        "version":"1.0", "frequency":"monthly_or_policy_update",
        "status":"PARTIAL", "regions":{"US":{},"EA":{}}, "comparisons":{},
        "methodology":{
            "policy_rates":"US effective federal funds rate; ECB main refinancing operations rate",
            "inflation":"US CPI and euro-area HICP annual percentage change",
            "growth":"Industrial production annual change where calculated; unemployment rate",
            "publication_timing":"Estimated conservative lag, not official release timestamp",
            "vintages":"Not verified; current revised histories are not point-in-time backtest inputs",
            "interpretation":"Descriptive macro context only; not a trading signal",
        },
        "data_errors":{},
    }
    for region, metrics in SERIES.items():
        for key, meta in metrics.items():
            try:
                result["regions"][region][key] = _latest_observation(meta)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                LOG.exception("Failed to load %s.%s", region, key)
                result["data_errors"][f"{region}.{key}"] = error
                result["regions"][region][key] = {
                    "label":meta["label"], "provider":meta["provider"],
                    "series_id":meta["id"], "value":None, "error":error,
                }
    result["comparisons"]["policy_rate_differential_us_minus_ea_pct"] = _rate_differential(
        result["regions"]["US"], result["regions"]["EA"]
    )
    count = sum(1 for region in result["regions"].values()
                for metric in region.values() if metric.get("value") is not None)
    result["status"] = "OK" if count==8 else ("PARTIAL" if count else "UNAVAILABLE")
    output = json.dumps(result, ensure_ascii=False, indent=2)
    (OUT_DIR/"latest_macro_regime.json").write_text(output, encoding="utf-8")
    (PUBLIC_DIR/"latest_macro_regime.json").write_text(output, encoding="utf-8")
    return result

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    macro_data = run_macro_regime()
    print(json.dumps(macro_data, ensure_ascii=False, indent=2))
