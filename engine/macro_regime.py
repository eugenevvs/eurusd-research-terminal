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

