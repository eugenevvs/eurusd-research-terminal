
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
