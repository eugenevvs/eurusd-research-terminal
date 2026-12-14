from __future__ import annotations
import json
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
REGIME_DIR=ROOT/"data/regime_history"
OUT_DIR=ROOT/"data/audit"
PUBLIC_DIR=ROOT/"public_data"
TIME_CANDIDATES=["timestamp","datetime","date","time"]
REGIME_CANDIDATES=["trend_regime","trend","regime","trend_state"]

def find_column(df, candidates):
    lookup={str(c).lower():c for c in df.columns}
    return next((lookup[c.lower()] for c in candidates if c.lower() in lookup), None)

def load_regime_file(path):
    try: df=pd.read_csv(path)
    except Exception as exc:
        print(f"SKIP {path.name}: {exc}"); return None
    if df.empty: return None
    time_col=find_column(df,TIME_CANDIDATES)
    regime_col=find_column(df,REGIME_CANDIDATES)
    if time_col is None:
        first=df.columns[0]
        parsed=pd.to_datetime(df[first],errors="coerce",utc=True)
        if parsed.notna().sum()>=max(3,int(len(df)*.5)): time_col=first
    if time_col is None or regime_col is None:
        print(f"SKIP {path.name}: timestamp/regime column not found"); return None
    out=pd.DataFrame({"timestamp":pd.to_datetime(df[time_col],errors="coerce",utc=True),
                      "raw_regime":df[regime_col].astype("string").str.upper()})
    out["established_regime"]=(df["established_regime"].astype("string").str.upper()
        if "established_regime" in df else out["raw_regime"])
    out["regime_change"]=(df["regime_change"].astype(str).str.lower().isin(["true","1"])
        if "regime_change" in df else False)
    out=out.dropna(subset=["timestamp","raw_regime"]).sort_values("timestamp").drop_duplicates("timestamp",keep="last")
    out=out[out.raw_regime!="INSUFFICIENT_DATA"].reset_index(drop=True)
    return out if not out.empty else None

def episodes(df, col, source):
    x=df[df[col].notna() & (df[col]!="")].copy().reset_index(drop=True)
    if x.empty: return pd.DataFrame()
    changed=x[col].ne(x[col].shift(1)); changed.iloc[0]=False
    x["episode_id"]=changed.cumsum()
    ep=x.groupby("episode_id",as_index=False).agg(regime=(col,"first"),start=("timestamp","first"),end=("timestamp","last"),bars=(col,"size"))
    ep["duration_days"]=(ep.end-ep.start).dt.total_seconds()/86400
    ep.insert(0,"source_file",source)
    return ep.drop(columns="episode_id")

def summarize(ep, source, layer):
    if ep.empty: return pd.DataFrame()
    out=ep.groupby("regime").agg(episodes=("regime","size"),total_bars=("bars","sum"),
        median_bars=("bars","median"),mean_bars=("bars","mean"),
        median_duration_days=("duration_days","median"),mean_duration_days=("duration_days","mean")).reset_index()
    out.insert(0,"layer",layer); out.insert(0,"source_file",source)
    return out

def audit_one(path):
    df=load_regime_file(path)
    if df is None: return None
    raw_ep=episodes(df,"raw_regime",path.name)
    established_ep=episodes(df,"established_regime",path.name)
    raw_changed=df.raw_regime.ne(df.raw_regime.shift(1)); raw_changed.iloc[0]=False
    raw_count=int(raw_changed.sum())
    confirmed=int(df.regime_change.sum())
    confirmed_rows=df.loc[df.regime_change,["timestamp","established_regime"]].copy()
    confirmed_rows.insert(0,"source_file",path.name)
    confirmed_rows=confirmed_rows.rename(columns={"established_regime":"confirmed_new_regime"})
    metrics={"source_file":path.name,"observations":len(df),
        "first_timestamp":df.timestamp.iloc[0].isoformat(),"last_timestamp":df.timestamp.iloc[-1].isoformat(),
        "raw_label_changes":raw_count,"raw_changes_per_100_bars":round(raw_count/max(len(df),1)*100,3),
        "confirmed_regime_changes":confirmed,"confirmed_changes_per_100_bars":round(confirmed/max(len(df),1)*100,3),
        "raw_label_episode_count":len(raw_ep),"established_regime_episode_count":len(established_ep),
        "short_raw_episodes_1_to_2_bars":int((raw_ep.bars<=2).sum()) if not raw_ep.empty else 0,
        "note":"Descriptive counts only; no predictive or profitability inference."}
    short=raw_ep[raw_ep.bars<=2].copy(); short.insert(1,"layer","raw_label")
    return metrics,summarize(raw_ep,path.name,"raw_label"),summarize(established_ep,path.name,"established_regime"),confirmed_rows,short

def main():
    OUT_DIR.mkdir(parents=True,exist_ok=True); PUBLIC_DIR.mkdir(parents=True,exist_ok=True)
    paths=sorted(REGIME_DIR.glob("*.csv"))
    if not paths: raise FileNotFoundError(f"No CSV files found in {REGIME_DIR}")
    metrics=[]; summaries=[]; transitions=[]; shorts=[]
    for path in paths:
        result=audit_one(path)
        if result is None: continue
        m,s1,s2,t,sh=result; metrics.append(m)
        if not s1.empty: summaries.append(s1)
        if not s2.empty: summaries.append(s2)
        transitions.append(t); shorts.append(sh)
    if not metrics: raise RuntimeError("No usable regime history files found")
    mdf=pd.DataFrame(metrics)
    sdf=pd.concat(summaries,ignore_index=True) if summaries else pd.DataFrame()
    tdf=pd.concat(transitions,ignore_index=True) if transitions else pd.DataFrame()
    shdf=pd.concat(shorts,ignore_index=True) if shorts else pd.DataFrame()
    mdf.to_csv(OUT_DIR/"audit_metrics.csv",index=False)
    sdf.to_csv(OUT_DIR/"regime_duration_summary.csv",index=False)
    tdf.to_csv(OUT_DIR/"confirmed_transitions.csv",index=False)
    shdf.to_csv(OUT_DIR/"short_episodes.csv",index=False)
    payload={"generated_at_utc":datetime.now(timezone.utc).isoformat(),"audit_version":"2.0-dual-layer",
        "note":"Raw label changes and confirmed lifecycle changes are reported separately. Descriptive audit only.",
        "files_audited":metrics,"outputs":["data/audit/audit_metrics.csv","data/audit/regime_duration_summary.csv",
        "data/audit/confirmed_transitions.csv","data/audit/short_episodes.csv"]}
    (PUBLIC_DIR/"historical_audit.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")
    print("\nAUDIT COMPLETE\n",mdf.to_string(index=False),f"\nResults: {OUT_DIR}")

if __name__=="__main__": main()
