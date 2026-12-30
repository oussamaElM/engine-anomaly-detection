"""Run the complete deterministic synthetic benchmark from a single command."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import pandas as pd
from .synthetic import generate
from .detectors import fit_detectors, score
from .evaluation import evaluate

def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")

def demo(out: Path, seed: int, samples: int):
    requested=out.expanduser()
    if requested.is_symlink():
        raise FileExistsError(f"Output path is an existing symlink: {requested}. Choose a new real directory.")
    out=requested.resolve()
    if out.exists():
        raise FileExistsError(f"Output directory already exists: {out}. Choose a new path; reports are not overwritten.")
    out.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix=".engine-anomaly-",dir=out.parent))
    prior_mpl=os.environ.get("MPLCONFIGDIR")
    try:
        # Keep rendering config/cache local to this temporary staging directory.
        os.environ["MPLCONFIGDIR"]=str(stage/".mpl_cache")
        from .report import make_dashboard,render_report
        data=generate(seed,samples)
        detectors=fit_detectors(data.signals)
        scored=pd.concat([data.signals,score(data.signals,detectors)],axis=1)
        metrics,event_eval=evaluate(scored,data.events,detectors,seed)
        model_meta=detectors.metadata()
        illustration=make_dashboard(scored,data.events,metrics,stage/"dashboard.png")
        metrics["illustrative_run"]=illustration
        metrics["samples_per_run"]=samples
        data.signals.to_csv(stage/"signals.csv",index=False,float_format="%.4f")
        data.runs.to_csv(stage/"runs.csv",index=False)
        data.events.to_csv(stage/"injected_events.csv",index=False)
        scored.to_csv(stage/"scored_signals.csv",index=False,float_format="%.6f")
        event_eval.to_csv(stage/"event_evaluation.csv",index=False)
        scored.loc[scored["run_id"]==illustration].to_csv(stage/"example_run.csv",index=False,float_format="%.6f")
        write_json(stage/"metrics.json",metrics)
        write_json(stage/"model_metadata.json",model_meta)
        render_report(stage/"report.html",metrics,stage/"dashboard.png",illustration,model_meta)
        cache=stage/".mpl_cache"
        if cache.exists():
            shutil.rmtree(cache)
        # Publish the complete fresh directory only after successful generation.
        # Path remains intact on failure; no overwrite is supported.
        if out.exists() or out.is_symlink():
            raise FileExistsError(f"Output directory appeared during generation: {out}")
        stage.rename(out)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
        if prior_mpl is None:
            os.environ.pop("MPLCONFIGDIR",None)
        else:
            os.environ["MPLCONFIGDIR"]=prior_mpl
    return metrics

def main(argv=None):
    parser=argparse.ArgumentParser(prog="engine_anomaly",description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("demo",help="Generate signals, train/calibrate, evaluate and render the report.")
    p.add_argument("--out",type=Path,required=True,help="New output directory (must not already exist)")
    p.add_argument("--seed",type=int,default=2027,help="Deterministic non-negative seed")
    p.add_argument("--samples",type=int,default=600,help="Samples per run (at least 540)")
    args=parser.parse_args(argv)
    try:
        if args.seed<0 or args.samples<540:
            raise ValueError("seed must be non-negative and samples must be at least 540")
        result=demo(args.out,args.seed,args.samples)
    except (ValueError,OSError) as exc:
        print(f"Error: {exc}",file=sys.stderr)
        return 2
    model=result["detectors"]["conditioned_residual"]
    baseline=result["detectors"]["global_baseline"]
    summary={
        "synthetic":True,"seed":result["seed"],"test_runs":result["run_counts"]["test"],
        "conditioned_precision":model["precision"],"conditioned_recall":model["recall"],
        "conditioned_events_detected":model["detected"],"injected_fault_events":model["events"],
        "baseline_events_detected":baseline["detected"],"conditioned_false_positive_rate":model["false_positive_rate"],
    }
    print(json.dumps(summary,sort_keys=True,allow_nan=False))
    print(f"Report saved: {args.out.resolve()/'report.html'}")
    return 0

