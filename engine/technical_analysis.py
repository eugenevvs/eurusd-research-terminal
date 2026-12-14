from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd


VERSION = "1.0"
PERIODS = {
    "sma": [20, 50, 90],
    "bollinger": {"period": 20, "std_dev": 2.0},
    "atr": 14,
    "adx": 14,
    "stochastic": {"k_period": 14, "k_smoothing": 3, "d_period": 3},
}


def _wilder(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def calculate_technical(frame: pd.DataFrame) -> pd.DataFrame:
    """Calculate standard technical indicators using completed OHLC bars only."""
    required = {"open", "high", "low", "close"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing OHLC columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Input OHLC frame is empty")

    df = frame.copy().sort_index()
    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"])
    if len(df) < 200:
        raise ValueError(f"At least 200 completed bars required; received {len(df)}")

    close, high, low = df["close"], df["high"], df["low"]

    # Simple moving averages.
    for period in PERIODS["sma"]:
        df[f"sma{period}"] = close.rolling(period, min_periods=period).mean()

    # Bollinger Bands: 20-period SMA +/- 2 population standard deviations.
    bb_period = PERIODS["bollinger"]["period"]
    bb_mid = close.rolling(bb_period, min_periods=bb_period).mean()
    bb_std = close.rolling(bb_period, min_periods=bb_period).std(ddof=0)
    df["bb_mid"] = bb_mid
    df["bb_upper"] = bb_mid + PERIODS["bollinger"]["std_dev"] * bb_std
    df["bb_lower"] = bb_mid - PERIODS["bollinger"]["std_dev"] * bb_std
    df["bb_width_pct"] = ((df["bb_upper"] - df["bb_lower"]) / bb_mid) * 100
    df["bb_percent_b"] = (close - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"]).replace(0, np.nan)

    # True range and Wilder ATR.
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr_period = PERIODS["atr"]
    df["atr14"] = _wilder(tr, atr_period)
    df["atr14_pct"] = (df["atr14"] / close) * 100

    # Directional movement and ADX (Wilder smoothing).
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=df.index,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=df.index,
    )
    smoothed_tr = _wilder(tr, PERIODS["adx"])
    plus_di = 100 * _wilder(plus_dm, PERIODS["adx"]) / smoothed_tr.replace(0, np.nan)
    minus_di = 100 * _wilder(minus_dm, PERIODS["adx"]) / smoothed_tr.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    df["plus_di14"] = plus_di
    df["minus_di14"] = minus_di
    df["adx14"] = _wilder(dx, PERIODS["adx"])

    # Stochastic (14, 3, 3): raw %K, smoothed %K, then %D.
    stoch = PERIODS["stochastic"]
    lowest = low.rolling(stoch["k_period"], min_periods=stoch["k_period"]).min()
    highest = high.rolling(stoch["k_period"], min_periods=stoch["k_period"]).max()
    raw_k = 100 * (close - lowest) / (highest - lowest).replace(0, np.nan)
    df["stoch_k"] = raw_k.rolling(stoch["k_smoothing"], min_periods=stoch["k_smoothing"]).mean()
    df["stoch_d"] = df["stoch_k"].rolling(stoch["d_period"], min_periods=stoch["d_period"]).mean()

    return df


def _number(row: pd.Series, key: str) -> float | None:
    value = row.get(key)
    if value is None or pd.isna(value):
        return None
    return round(float(value), 6)


def _latest(frame: pd.DataFrame, timeframe: str) -> dict[str, Any]:
    valid = frame.dropna(subset=["sma90", "atr14", "adx14", "stoch_d", "bb_mid"])
    if valid.empty:
        raise ValueError(f"No fully initialized technical observations for {timeframe}")
    row = valid.iloc[-1]
    close = float(row["close"])

    if close > row["sma20"] > row["sma50"] > row["sma90"]:
        sma_structure = "BULLISH_STACK"
    elif close < row["sma20"] < row["sma50"] < row["sma90"]:
        sma_structure = "BEARISH_STACK"
    else:
        sma_structure = "MIXED"

    if row["adx14"] >= 25:
        adx_state = "STRONG_TREND"
    elif row["adx14"] >= 20:
        adx_state = "TRENDING"
    else:
        adx_state = "WEAK_OR_RANGE"

    if row["stoch_k"] >= 80:
        stochastic_zone = "OVERBOUGHT"
    elif row["stoch_k"] <= 20:
        stochastic_zone = "OVERSOLD"
    else:
        stochastic_zone = "MID_RANGE"

    return {
        "timestamp": frame.index[-1].isoformat(),
        "bars_used": int(len(frame)),
        "close": _number(row, "close"),
        "moving_averages": {
            "sma20": _number(row, "sma20"),
            "sma50": _number(row, "sma50"),
            "sma90": _number(row, "sma90"),
            "structure": sma_structure,
        },
        "bollinger": {
            "period": 20,
            "std_dev": 2.0,
            "middle": _number(row, "bb_mid"),
            "upper": _number(row, "bb_upper"),
            "lower": _number(row, "bb_lower"),
            "width_pct": _number(row, "bb_width_pct"),
            "percent_b": _number(row, "bb_percent_b"),
        },
        "atr": {
            "period": 14,
            "value": _number(row, "atr14"),
            "percent": _number(row, "atr14_pct"),
        },
        "adx": {
            "period": 14,
            "value": _number(row, "adx14"),
            "plus_di": _number(row, "plus_di14"),
            "minus_di": _number(row, "minus_di14"),
            "state": adx_state,
        },
        "stochastic": {
            "parameters": "14,3,3",
            "k": _number(row, "stoch_k"),
            "d": _number(row, "stoch_d"),
            "zone": stochastic_zone,
        },
    }


def run_technical_analysis(daily: pd.DataFrame, h4: pd.DataFrame) -> dict[str, Any]:
    d1_calc = calculate_technical(daily)
    h4_calc = calculate_technical(h4)
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "version": VERSION,
        "instrument": "EURUSD",
        "status": "OK",
        "scope": "LATEST_COMPLETED_BARS",
        "timeframes": {
            "D1": _latest(d1_calc, "D1"),
            "H4": _latest(h4_calc, "H4"),
        },
        "rainbow": {
            "status": "NOT_CALCULATED",
            "reason": "The proprietary TK Rainbow calculation has not been specified or validated. No substitute ribbon is presented as TK Rainbow.",
        },
        "methodology": {
            "sma": "Simple moving averages of close: 20, 50 and 90 bars.",
            "bollinger": "20-period simple moving average +/- 2 population standard deviations.",
            "atr": "14-period Wilder-smoothed true range.",
            "adx": "14-period Wilder directional movement; +DI, -DI and ADX.",
            "stochastic": "14,3,3 stochastic oscillator.",
            "bar_policy": "Only completed D1 and H4 bars supplied by the existing data pipeline are used.",
            "interpretation": "Descriptive technical context only; indicators do not generate or execute trading signals.",
        },
    }
