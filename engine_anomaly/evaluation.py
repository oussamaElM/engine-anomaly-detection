"""Test-only sample and event evaluation with explicit denominators."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .synthetic import FAULTS, QUALITY_TYPES, TARGETS
from .detectors import validate_recorded_rows

def confusion(truth,pred):
    y=np.asarray(truth)
    p=np.asarray(pred)
    if y.ndim!=1 or p.ndim!=1 or y.shape!=p.shape:
        raise ValueError("truth and prediction must be aligned one-dimensional arrays")
    if pd.isna(y).any() or pd.isna(p).any() or not np.isin(y,[False,True]).all() or not np.isin(p,[False,True]).all():
        raise ValueError("truth and predictions must be binary (boolean or 0/1)")
    y=y.astype(bool)
    p=p.astype(bool)
    tp=int((y&p).sum()); fp=int((~y&p).sum())
    tn=int((~y&~p).sum()); fn=int((y&~p).sum())
    def ratio(a,b): return a/b if b else None
    precision=ratio(tp,tp+fp)
    recall=ratio(tp,tp+fn)
    f1=ratio(2*tp,2*tp+fp+fn)
    return {
        "tp":tp,"fp":fp,"tn":tn,"fn":fn,"samples":len(y),
        "precision":precision,"recall":recall,"f1":f1,"false_positive_rate":ratio(fp,fp+tn),
    }

def validate_event_labels(scored,events):
    """Refuse inconsistent event inventories before computing event statistics."""
    labels={"fault":("fault_event_id","fault_type"),"quality":("quality_event_id","quality_type")}
    required_scored={"run_id","split","sample_index","t_s",*(c for pair in labels.values() for c in pair)}
    required_events={"event_id","run_id","split","kind","event_type","affected_signal",
                     "start_index","end_index","start_s","end_s","severity_tier"}
    missing_scored=required_scored-set(scored.columns)
    missing_events=required_events-set(events.columns)
    if missing_scored or missing_events:
        raise ValueError(f"Missing event-evaluation columns: scored={sorted(missing_scored)}, events={sorted(missing_events)}")
    validate_recorded_rows(scored,("split","t_s"))
    if set(scored["split"])!={"train","calibration","test"}:
        raise ValueError("Event evaluation requires complete train, calibration and test split metadata")
    if not events.columns.is_unique:
        raise ValueError("Event ledger requires unique column names")
    ids=events["event_id"]
    if ids.isna().any() or not ids.map(lambda v:isinstance(v,str) and bool(v.strip())).all() or ids.duplicated().any():
        raise ValueError("Event ledger requires unique non-empty event IDs")
    if not events["kind"].isin(labels).all() or not events["split"].eq("test").fillna(False).all():
        raise ValueError("Injected event ledger must contain only test fault or quality events")
    fault=scored["fault_event_id"].fillna("")
    quality=scored["quality_event_id"].fillna("")
    if (fault.ne("")&quality.ne("")).any():
        raise ValueError("Fault and quality event labels must not overlap")
    for kind,(id_col,type_col) in labels.items():
        row_ids=scored[id_col].fillna("")
        typed=events.loc[events["kind"].eq(kind)]
        declared=set(typed["event_id"])
        recorded=set(row_ids)-{""}
        if declared!=recorded:
            raise ValueError(f"{kind} event ledger does not match recorded label IDs "
                             f"(missing={len(recorded-declared)}, extra={len(declared-recorded)})")
        if (row_ids.eq("")&scored[type_col].fillna("").ne("")).any():
            raise ValueError(f"{kind} type is present without an event ID")
        for e in typed.itertuples(index=False):
            rows=scored.loc[row_ids.eq(e.event_id)]
            if any(not isinstance(v,str) or not v.strip() for v in (e.run_id,e.event_type,e.affected_signal,e.severity_tier)):
                raise ValueError(f"Event ledger metadata is missing for {e.event_id}")
            if (not rows["run_id"].eq(e.run_id).fillna(False).all() or
                not rows["split"].eq("test").fillna(False).all() or
                not rows[type_col].eq(e.event_type).fillna(False).all()):
                raise ValueError(f"Event ledger metadata does not match {e.event_id}")
            if kind=="fault":
                if (e.event_type not in FAULTS or e.affected_signal!=FAULTS[e.event_type][0] or
                    e.severity_tier not in ("mild","moderate","strong")):
                    raise ValueError(f"Unknown fault metadata for event {e.event_id}")
            elif (e.event_type not in QUALITY_TYPES or e.severity_tier!="not_applicable" or
                  (e.event_type=="timestamp_gap" and e.affected_signal!="t_s") or
                  (e.event_type!="timestamp_gap" and e.affected_signal not in TARGETS)):
                raise ValueError(f"Unknown quality metadata for event {e.event_id}")
            try:
                indices=pd.to_numeric(rows["sample_index"],errors="coerce").to_numpy(dtype=float,na_value=np.nan)
                times=pd.to_numeric(rows["t_s"],errors="coerce").to_numpy(dtype=float,na_value=np.nan)
                start,end=float(e.start_index),float(e.end_index)
                start_s,end_s=float(e.start_s),float(e.end_s)
            except (ValueError,TypeError,OverflowError) as exc:
                raise ValueError(f"Invalid event boundaries for {e.event_id}") from exc
            if (not np.isfinite([start,end,start_s,end_s]).all() or start<0 or start!=np.floor(start) or
                end!=np.floor(end) or end<start or len(rows)!=end-start+1 or
                not np.array_equal(indices,start+np.arange(len(rows),dtype=float)) or
                not np.isfinite(times).all() or not np.isclose(times[0],start_s,rtol=0,atol=1e-9) or
                not np.isclose(times[-1],end_s,rtol=0,atol=1e-9)):
                raise ValueError(f"Event ledger boundaries do not match recorded labels for {e.event_id}")

def event_table(scored,events,prediction,kind):
    records=[]
    for e in events.loc[(events["split"]=="test")&(events["kind"]==kind)].itertuples(index=False):
        label_col="fault_event_id" if kind=="fault" else "quality_event_id"
        on_event=scored.loc[(scored["split"]=="test")&(scored["run_id"]==e.run_id)&(scored[label_col]==e.event_id)]
        detected=on_event.loc[on_event[prediction]]
        delay=None if detected.empty else float(detected["t_s"].min()-e.start_s)
        records.append({
            "event_id":e.event_id,"run_id":e.run_id,"kind":kind,"event_type":e.event_type,
            "affected_signal":e.affected_signal,"severity_tier":e.severity_tier,"detector":prediction,
            "event_samples":len(on_event),"alert_samples":len(detected),
            "detected":bool(len(detected)),"delay_s":delay,
        })
    return records

def summarize_events(records):
    delays=[r["delay_s"] for r in records if r["delay_s"] is not None]
    count=len(records)
    hits=len(delays)
    return {"events":count,"detected":hits,"missed":count-hits,"event_recall":hits/count if count else None,
            "median_delay_s":float(np.median(delays)) if delays else None,
            "max_delay_s":max(delays) if delays else None}

def evaluate(scored, events, detectors, seed):
    validate_event_labels(scored,events)
    # Check every split, including calibration where nullable .mean() could
    # otherwise silently shrink the denominator. Normalize valid binary 0/1
    # arrays before event selection, which requires booleans rather than indices.
    scored=scored.copy()
    for col in ("baseline_alert","conditioned_alert","quality_flag"):
        if col not in scored:
            raise ValueError(f"Missing evaluation prediction column: {col}")
        values=scored[col].to_numpy()
        if pd.isna(values).any() or not np.isin(values,[False,True]).all():
            raise ValueError(f"{col} must contain complete binary (boolean or 0/1) predictions")
        scored[col]=values.astype(bool)
    if "conditioned_score" not in scored:
        raise ValueError("Missing evaluation score column: conditioned_score")
    test=scored.loc[scored["split"]=="test"].copy()
    cal=scored.loc[scored["split"]=="calibration"].copy()
    quality_truth=test["quality_event_id"].fillna("").ne("")
    fault_truth=test["fault_event_id"].fillna("").ne("")
    # Ground-truth quality rows are omitted from numeric-fault metrics only:
    # even false quality alerts on otherwise eligible rows remain negative
    # numeric predictions. This avoids scoring only easy/unflagged examples.
    eligible=~quality_truth
    metrics={}
    all_events=[]
    for name,pred in (("global_baseline","baseline_alert"),("conditioned_residual","conditioned_alert")):
        event_rows=event_table(test,events,pred,"fault")
        all_events.extend(event_rows)
        by_type={}
        for typ in sorted(test.loc[fault_truth,"fault_type"].unique()):
            selected=(test["fault_type"]==typ)&eligible
            typed_records=[e for e in event_rows if e["event_type"]==typ]
            hit=int(test.loc[selected,pred].sum())
            count=int(selected.sum())
            by_type[typ]={"fault_samples":count,"alert_samples":hit,"sample_recall":hit/count if count else None,
                          **summarize_events(typed_records)}
        metrics[name]={
            **confusion(fault_truth.loc[eligible],test.loc[eligible,pred]),**summarize_events(event_rows),
            "calibration_alerts":int(cal[pred].sum()),
            "calibration_rows":len(cal),"calibration_alert_rate":float(cal[pred].mean()),
            "by_fault_type":by_type,
            "by_severity":{tier:summarize_events([e for e in event_rows if e["severity_tier"]==tier]) for tier in ("mild","moderate","strong")},
        }
    q_events=event_table(test,events,"quality_flag","quality")
    all_events.extend(q_events)
    qtypes={}
    for typ in sorted(test.loc[quality_truth,"quality_type"].unique()):
        selected=test["quality_type"].eq(typ)
        typed=[e for e in q_events if e["event_type"]==typ]
        count=int(selected.sum()); hit=int(test.loc[selected,"quality_flag"].sum())
        qtypes[typ]={"quality_samples":count,"alert_samples":hit,"sample_recall":hit/count if count else None,
                     **summarize_events(typed)}
    metrics["quality_gate"]={**confusion(quality_truth,test["quality_flag"]),**summarize_events(q_events),"by_quality_type":qtypes}
    metadata={
        "synthetic":True,"seed":int(seed),"run_counts":{str(k):int(v) for k,v in scored.groupby("split")["run_id"].nunique().items()},
        "sample_counts":{str(k):int(v) for k,v in scored.groupby("split").size().items()},
        "test_fault_samples":int(fault_truth.sum()),"test_quality_samples":int(quality_truth.sum()),
        "numeric_metric_eligible_samples":int(eligible.sum()),"test_unscored_rows":int(test["conditioned_score"].isna().sum()),
        "numeric_metrics_scope":"Held-out test rows excluding injected quality-event rows. Quality-gated rows without such labels are treated as no numeric alert.",
        "quality_metrics_scope":"All held-out test rows; injection interval labels, no retroactive freeze detection.",
        "event_definition":"Within-event hit if any alert occurs on an injected interval; delay from first labeled sample to first alert. No detection outside the interval is credited.",
        "calibration_quantile":detectors.quantile,
        "thresholds":{"global_baseline":detectors.baseline_threshold,"conditioned_residual":detectors.conditioned_threshold},
        "detectors":metrics,
    }
    return metadata,pd.DataFrame(all_events)

