"""Test-only sample and event evaluation with explicit denominators."""
from __future__ import annotations
import numpy as np
import pandas as pd

def confusion(truth,pred):
    y=np.asarray(truth,dtype=bool)
    p=np.asarray(pred,dtype=bool)
    if y.shape!=p.shape:
        raise ValueError("truth and prediction shapes differ")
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

