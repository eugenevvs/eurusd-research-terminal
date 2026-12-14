from __future__ import annotations

import json
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REGIME_DIR = ROOT / "data" / "regime_history"
OUT_DIR = ROOT / "data" / "audit"
PUBLIC_DIR = ROOT / "public_data"

TIME_CANDIDATES = ["timestamp", "datetime", "date", "time", "Datetime", "Date"]
REGIME_CANDIDATES = ["trend_regime", "trend", "regime", "trend_state"]


def find_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {str(c).lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    return None


def load_regime_file(path: Path) -> tuple[pd.DataFrame, str, str] | None:
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        print(f"SKIP {path.name}: cannot read CSV: {exc}")
        return None

    if df.empty:
        print(f"SKIP {path.name}: empty file")
        return None

    time_col = find_column(df, TIME_CANDIDATES)
    regime_col = find_column(df, REGIME_CANDIDATES)

    if time_col is None:
        # Some pandas exports store the datetime index in the first unnamed column.
        first_col = df.columns[0]
        parsed = pd.to_datetime(df[first_col], errors="coerce", utc=True)
        if parsed.notna().sum() >= max(3, int(len(df) * 0.5)):
            time_col = first_col

    if regime_col is None:
        print(f"SKIP {path.name}: no recognized regime column")
        return None

    if time_col is None:
        print(f"SKIP {path.name}: no recognized timestamp column")
        return None

    df = df.copy()
    df["_timestamp"] = pd.to_datetime(df[time_col], errors="coerce", utc=True)
    df["_regime"] = df[regime_col].astype("string")
    df = df.dropna(subset=["_timestamp", "_regime"])
    df = df.sort_values("_timestamp").drop_duplicates("_timestamp", keep="last")
    df = df[df["_regime"].str.upper() != "INSUFFICIENT_DATA"]
    if df.empty:
        print(f"SKIP {path.name}: no valid regime observations")
        return None

    return df, "_timestamp", "_regime"


def audit_one(path: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame] | None:
    loaded = load_regime_file(path)
    if loaded is None:
        return None

    df, time_col, regime_col = loaded
    df = df.reset_index(drop=True)
    df["_previous"] = df[regime_col].shift(1)
    df["_changed"] = df[regime_col].ne(df["_previous"])
    df.loc[0, "_changed"] = False

    # Consecutive observations with the same label form one regime episode.
    df["_episode_id"] = df["_changed"].cumsum()
    episodes = (
        df.groupby("_episode_id", as_index=False)
        .agg(
            regime=(regime_col, "first"),
            start=(time_col, "first"),
            end=(time_col, "last"),
            bars=(regime_col, "size"),
        )
    )
    episodes["duration_days"] = (
        episodes["end"] - episodes["start"]
    ).dt.total_seconds() / 86400.0

    transitions = df.loc[df["_changed"], [time_col, "_previous", regime_col]].copy()
    transitions = transitions.rename(
        columns={time_col: "timestamp", "_previous": "previous_regime",
                 regime_col: "new_regime"}
    )
    transitions.insert(0, "source_file", path.name)

    n = len(df)
    transition_count = int(df["_changed"].sum())
    span_days = (
        df[time_col].iloc[-1] - df[time_col].iloc[0]
    ).total_seconds() / 86400.0

    episode_summary = (
        episodes.groupby("regime")
        .agg(
            episodes=("regime", "size"),
            total_bars=("bars", "sum"),
            median_bars=("bars", "median"),
            mean_bars=("bars", "mean"),
            median_duration_days=("duration_days", "median"),
            mean_duration_days=("duration_days", "mean"),
        )
        .reset_index()
    )
    episode_summary.insert(0, "source_file", path.name)

    # A short episode is a descriptive diagnostic, not automatically a false signal.
    short_episodes = episodes[episodes["bars"] <= 2].copy()
    short_episodes.insert(0, "source_file", path.name)

    metrics = {
        "source_file": path.name,
        "observations": n,
        "first_timestamp": df[time_col].iloc[0].isoformat(),
        "last_timestamp": df[time_col].iloc[-1].isoformat(),
        "distinct_regimes": int(df[regime_col].nunique()),
        "transition_count": transition_count,
        "transitions_per_100_bars": round(transition_count / max(n, 1) * 100, 3),
        "average_days_between_observations": (
            round(span_days / max(n - 1, 1), 4) if n > 1 else None
        ),
        "episode_count": int(len(episodes)),
        "episodes_1_to_2_bars": int(len(short_episodes)),
        "share_episodes_1_to_2_bars_pct": round(
            len(short_episodes) / max(len(episodes), 1) * 100, 2
        ),
        "median_episode_bars": float(episodes["bars"].median()),
        "median_episode_days": float(episodes["duration_days"].median()),
        "regime_column": str(find_column(pd.read_csv(path, nrows=2), REGIME_CANDIDATES)),
    }

    return metrics, episode_summary, transitions


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(REGIME_DIR.glob("*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No CSV files found in {REGIME_DIR}. "
            "Expected the workflow's historical regime CSV files there."
        )

    metrics_all = []
    summaries_all = []
    transitions_all = []
    short_all = []

    for path in files:
        result = audit_one(path)
        if result is None:
            continue
        metrics, summary, transitions = result
        metrics_all.append(metrics)
        summaries_all.append(summary)
        transitions_all.append(transitions)

        # Recreate short-episode detail from the already cleaned source.
        loaded = load_regime_file(path)
        if loaded is not None:
            df, time_col, regime_col = loaded
            df = df.reset_index(drop=True)
            df["_changed"] = df[regime_col].ne(df[regime_col].shift(1))
            df.loc[0, "_changed"] = False
            df["_episode_id"] = df["_changed"].cumsum()
            ep = df.groupby("_episode_id", as_index=False).agg(
                regime=(regime_col, "first"),
                start=(time_col, "first"),
                end=(time_col, "last"),
                bars=(regime_col, "size"),
            )
            ep = ep[ep["bars"] <= 2].copy()
            ep.insert(0, "source_file", path.name)
            short_all.append(ep)

    if not metrics_all:
        raise RuntimeError(
            "No usable regime CSV files found. Check their columns and filenames."
        )

    metrics_df = pd.DataFrame(metrics_all)
    summary_df = pd.concat(summaries_all, ignore_index=True) if summaries_all else pd.DataFrame()
    transitions_df = pd.concat(transitions_all, ignore_index=True) if transitions_all else pd.DataFrame()
    short_df = pd.concat(short_all, ignore_index=True) if short_all else pd.DataFrame()

    metrics_df.to_csv(OUT_DIR / "audit_metrics.csv", index=False)
    summary_df.to_csv(OUT_DIR / "regime_duration_summary.csv", index=False)
    transitions_df.to_csv(OUT_DIR / "all_transitions.csv", index=False)
    short_df.to_csv(OUT_DIR / "short_episodes.csv", index=False)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "audit_version": "1.0-descriptive",
        "note": (
            "Descriptive historical audit only. Short episodes are not automatically "
            "false signals; no profitability or predictive validity is inferred."
        ),
        "files_audited": metrics_all,
        "outputs": [
            "data/audit/audit_metrics.csv",
            "data/audit/regime_duration_summary.csv",
            "data/audit/all_transitions.csv",
            "data/audit/short_episodes.csv",
        ],
    }
    (PUBLIC_DIR / "historical_audit.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\nAUDIT COMPLETE")
    print(metrics_df.to_string(index=False))
    print(f"\nResults saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
