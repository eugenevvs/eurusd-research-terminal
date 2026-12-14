from __future__ import annotations
"""Macro Regime v1. Publication lags are estimates; historical vintages are
not verified and this output is not point-in-time backtest data.
"""
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
import json
import logging
import re

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "macro"
PUBLIC_DIR = ROOT / "public_data"
BLS_URL = "https://api.bls.gov/publicAPI/v1/timeseries/data/"
FED_H15_URL = "https://www.federalreserve.gov/releases/H15/"
FED_G17_URL = "https://www.federalreserve.gov/releases/g17/Revisions/Current/ipdisk/ip_sa.txt"
ECB_URL = "https://data-api.ecb.europa.eu/service/data"
EUROSTAT_URL = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data"
TIMEOUT = 40
LOG = logging.getLogger(__name__)

SERIES = {
    "US": {
        "policy_rate": {"provider": "Federal Reserve H.15", "id": "Federal funds (effective)", "label": "Fed funds effective rate", "lag_days": 1, "frequency": "daily"},
        "inflation_yoy": {"provider": "BLS", "id": "CUSR0000SA0", "label": "US CPI YoY", "lag_days": 16, "transform": "yoy", "frequency": "monthly"},
        "unemployment": {"provider": "BLS", "id": "LNS14000000", "label": "US unemployment rate", "lag_days": 8, "frequency": "monthly"},
        "industrial_production_yoy": {"provider": "Federal Reserve G.17", "id": "B50001", "label": "US industrial production YoY", "lag_days": 18, "transform": "yoy", "frequency": "monthly"},
    },
    "EA": {
        "policy_rate": {"provider": "ECB", "id": "FM.D.U2.EUR.4F.KR.MRR_FR.LEV", "label": "ECB main refinancing operations rate", "lag_days": 0, "frequency": "daily"},
        "inflation_yoy": {"provider": "Eurostat", "id": "prc_hicp_minr", "label": "Euro area HICP annual rate", "params": {"geo": "EA21", "coicop18": "TOTAL", "unit": "RCH_A"}, "lag_days": 18, "frequency": "monthly"},
        "unemployment": {"provider": "Eurostat", "id": "une_rt_m", "label": "Euro area unemployment rate", "params": {"freq": "M", "s_adj": "SA", "age": "TOTAL", "sex": "T", "unit": "PC_ACT", "geo": "EA21"}, "lag_days": 20, "frequency": "monthly"},
        "industrial_production_yoy": {"provider": "Eurostat", "id": "sts_inpr_m", "label": "Euro area industrial production YoY", "params": {"freq": "M", "geo": "EA21", "nace_r2": "B-D", "s_adj": "SCA", "unit": "I21"}, "lag_days": 45, "transform": "yoy", "frequency": "monthly"},
    },
}


def _session():
    session = requests.Session()
    session.headers.update({"User-Agent": "EURUSD-Research-Terminal/1.0", "Accept": "*/*"})
    return session


def _month_date(year, month):
    return pd.Timestamp(year=int(year), month=int(month), day=1)


def _fetch_bls(series_ids):
    current_year = datetime.now(timezone.utc).year
    payload = {"seriesid": series_ids, "startyear": str(current_year - 9), "endyear": str(current_year)}
    response = _session().post(BLS_URL, json=payload, timeout=TIMEOUT)
    response.raise_for_status()
    payload = response.json()
    if payload.get("status") != "REQUEST_SUCCEEDED":
        raise ValueError(f"BLS request failed: {payload.get('message')}")
    output = {}
    for item in payload.get("Results", {}).get("series", []):
        observations = []
        for row in item.get("data", []):
            match = re.fullmatch(r"M(0[1-9]|1[0-2])", row.get("period", ""))
            if not match:
                continue
            value = pd.to_numeric(row.get("value"), errors="coerce")
            if pd.notna(value):
                observations.append((_month_date(row["year"], int(match.group(1))), float(value)))
        if observations:
            frame = pd.DataFrame(observations, columns=["date", "value"]).drop_duplicates("date").sort_values("date")
            output[item["seriesID"]] = pd.Series(frame["value"].to_numpy(), index=frame["date"])
    missing = [sid for sid in series_ids if sid not in output]
    if missing:
        raise ValueError(f"BLS returned no monthly observations for: {missing}")
    return output


def _fetch_fed_h15():
    response = _session().get(FED_H15_URL, timeout=TIMEOUT)
    response.raise_for_status()
    for table in pd.read_html(StringIO(response.text)):
        first_col = table.iloc[:, 0].astype(str)
        matches = first_col.str.contains(r"Federal funds\s*\(effective\)", case=False, regex=True)
        if not matches.any():
            continue
        row = table.loc[matches].iloc[0]
        values = [pd.to_numeric(str(x).replace(",", "").strip(), errors="coerce") for x in row.iloc[1:]]
        values = [float(x) for x in values if pd.notna(x)]
        if not values:
            continue
        header_dates = []
        for header in table.columns[1:]:
            header_text = " ".join(map(str, header)) if isinstance(header, tuple) else str(header)
            parsed = pd.to_datetime(header_text, errors="coerce")
            if pd.notna(parsed):
                header_dates.append(parsed)
        if not header_dates:
            raise ValueError("Could not parse H.15 observation date from table headers")
        return pd.Series([values[-1]], index=[max(header_dates)])
    raise ValueError("H.15 page did not contain Federal funds (effective)")


def _fetch_fed_g17():
    response = _session().get(FED_G17_URL, timeout=TIMEOUT)
    response.raise_for_status()
    observations = []
    for line in response.text.splitlines():
        match = re.match(r'^"([^"]+)"\s+(\d{4})\s+(.*)$', line.strip())
        if not match:
            continue
        series_id, year, raw_values = match.groups()
        if series_id != "B50001":
            continue
        for month, raw_value in enumerate(re.findall(r"-?\d+(?:\.\d+)?", raw_values)[:12], start=1):
            observations.append((_month_date(year, month), float(raw_value)))
    if not observations:
        raise ValueError("G.17 response contained no B50001 observations")
    frame = pd.DataFrame(observations, columns=["date", "value"]).drop_duplicates("date").sort_values("date")
    return pd.Series(frame["value"].to_numpy(), index=frame["date"])


def _fetch_ecb(series_id):
    flow, key = series_id.split(".", 1)
    response = _session().get(f"{ECB_URL}/{flow}/{key}", params={"format": "csvdata", "startPeriod": "1999-01-01"}, timeout=TIMEOUT)
    response.raise_for_status()
    frame = pd.read_csv(StringIO(response.text))
    time_col = next((c for c in frame.columns if c.upper() == "TIME_PERIOD"), None)
    value_col = next((c for c in frame.columns if c.upper() == "OBS_VALUE"), None)
    if time_col is None or value_col is None:
        raise ValueError("ECB response lacks TIME_PERIOD or OBS_VALUE")
    dates = pd.to_datetime(frame[time_col], errors="coerce")
    values = pd.to_numeric(frame[value_col], errors="coerce")
    return pd.Series(values.to_numpy(), index=dates).dropna().sort_index()


def _fetch_eurostat(dataset, params):
    response = _session().get(f"{EUROSTAT_URL}/{dataset}", params=params, timeout=TIMEOUT)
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
    periods = [key for key, _ in sorted(time_index.items(), key=lambda item: item[1])]
    raw = payload.get("value", {})
    values = []
    for pos in range(int(sizes[time_pos])):
        value = raw.get(str(pos)) if isinstance(raw, dict) else (raw[pos] if pos < len(raw) else None)
        values.append(pd.to_numeric(value, errors="coerce"))
    dates = pd.to_datetime(periods, errors="coerce")
    return pd.Series(values, index=dates).dropna().sort_index()


def _fetch_series(meta):
    provider = meta["provider"]
    if provider == "Federal Reserve H.15":
        return _fetch_fed_h15()
    if provider == "Federal Reserve G.17":
        return _fetch_fed_g17()
    if provider == "ECB":
        return _fetch_ecb(meta["id"])
    if provider == "Eurostat":
        return _fetch_eurostat(meta["id"], meta["params"])
    raise ValueError(f"Unsupported provider: {provider}")


def _format_observation(meta, series):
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
        "label": meta["label"], "provider": meta["provider"], "series_id": meta["id"],
        "observation_period": observation_date.strftime("%Y-%m-%d"),
        "value": round(value, 4), "unit": "percent",
        "availability_date_estimate": availability.strftime("%Y-%m-%d"),
        "availability_date_type": "estimated_conservative_lag", "vintage_verified": False,
    }


def _latest_observation(meta):
    return _format_observation(meta, _fetch_series(meta))


def _rate_differential(us, euro_area):
    us_rate = us.get("policy_rate", {}).get("value")
    ea_rate = euro_area.get("policy_rate", {}).get("value")
    if us_rate is None or ea_rate is None:
        return None
    return round(float(us_rate) - float(ea_rate), 4)


def run_macro_regime():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "version": "1.0", "frequency": "monthly_or_policy_update",
        "status": "PARTIAL", "regions": {"US": {}, "EA": {}}, "comparisons": {},
        "methodology": {
            "policy_rates": "US effective federal funds rate from Federal Reserve H.15; ECB main refinancing operations rate",
            "inflation": "US seasonally adjusted CPI index YoY; euro-area HICP annual percentage change",
            "growth": "Industrial production annual change where calculated; unemployment rate",
            "publication_timing": "Estimated conservative lag, not official release timestamp",
            "vintages": "Not verified; current revised histories are not point-in-time backtest inputs",
            "interpretation": "Descriptive macro context only; not a trading signal",
        },
        "data_errors": {},
    }

    try:
        bls_cache = _fetch_bls(["CUSR0000SA0", "LNS14000000"])
    except Exception as exc:
        bls_cache = {}
        LOG.exception("Failed to load BLS US series")
        result["data_errors"]["US.BLS"] = f"{type(exc).__name__}: {exc}"

    for region, metrics in SERIES.items():
        for key, meta in metrics.items():
            try:
                if region == "US" and meta["provider"] == "BLS":
                    series = bls_cache.get(meta["id"])
                    if series is None:
                        raise ValueError(f"BLS series unavailable: {meta['id']}")
                    observation = _format_observation(meta, series)
                else:
                    observation = _latest_observation(meta)
                result["regions"][region][key] = observation
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                LOG.exception("Failed to load %s.%s", region, key)
                result["data_errors"][f"{region}.{key}"] = error
                result["regions"][region][key] = {
                    "label": meta["label"], "provider": meta["provider"],
                    "series_id": meta["id"], "value": None, "error": error,
                }

    result["comparisons"]["policy_rate_differential_us_minus_ea_pct"] = _rate_differential(result["regions"]["US"], result["regions"]["EA"])
    count = sum(1 for region in result["regions"].values() for metric in region.values() if metric.get("value") is not None)
    result["status"] = "OK" if count == 8 else ("PARTIAL" if count else "UNAVAILABLE")
    output = json.dumps(result, ensure_ascii=False, indent=2)
    (OUT_DIR / "latest_macro_regime.json").write_text(output, encoding="utf-8")
    (PUBLIC_DIR / "latest_macro_regime.json").write_text(output, encoding="utf-8")
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    macro_data = run_macro_regime()
    print(json.dumps(macro_data, ensure_ascii=False, indent=2))
