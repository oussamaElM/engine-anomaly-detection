"""Independent, deterministic checks for the synthetic demo and its CLI."""
from __future__ import annotations
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from engine_anomaly.synthetic import generate, TARGETS
from engine_anomaly.detectors import check_splits, features, fit_detectors, quality_checks, score, FEATURES
from engine_anomaly.evaluation import confusion, evaluate

ROOT=Path(__file__).resolve().parents[1]

class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=generate()
        cls.model=fit_detectors(cls.data.signals)
        cls.scored=pd.concat([cls.data.signals,score(cls.data.signals,cls.model)],axis=1)
        cls.metrics,cls.events=evaluate(cls.scored,cls.data.events,cls.model,2027)

    def test_seed_and_whole_run_splits(self):
        d=self.data
        assert_frame_equal(d.signals,generate().signals)
        assert_frame_equal(d.events,generate().events)
        self.assertEqual(d.runs.groupby("split").size().to_dict(),{"calibration":8,"test":15,"train":16})
        self.assertEqual(len(d.signals),39*600)
        self.assertFalse(d.signals.groupby("run_id")["split"].nunique().ne(1).any())
        ref=d.signals.loc[d.signals["split"]!="test"]
        self.assertFalse(ref["fault_event_id"].ne("").any())
        self.assertFalse(ref["quality_event_id"].ne("").any())
        self.assertTrue(d.runs["independent_seed"].is_unique)

    def test_injections_and_labels_reconcile(self):
        d=self.data
        self.assertEqual(d.events.groupby("kind").size().to_dict(),{"fault":12,"quality":12})
        self.assertEqual(d.events.loc[d.events["kind"]=="fault"].groupby("severity_tier").size().to_dict(),{"mild":4,"moderate":4,"strong":4})
        self.assertFalse(((d.signals["fault_event_id"]!="")&(d.signals["quality_event_id"]!="")).any())
        for e in d.events.itertuples(index=False):
            col="fault_event_id" if e.kind=="fault" else "quality_event_id"
            rows=d.signals.loc[d.signals[col].eq(e.event_id)]
            self.assertEqual(len(rows),e.end_index-e.start_index+1)
            self.assertEqual(rows["run_id"].unique().tolist(),[e.run_id])
            self.assertEqual(rows["split"].unique().tolist(),["test"])
            self.assertEqual(rows["t_s"].iloc[0],e.start_s)
            self.assertEqual(rows["t_s"].iloc[-1],e.end_s)
        self.assertEqual(d.runs.loc[d.runs["split"]=="test","fault_events"].eq(0).sum(),3)

    def test_reject_cross_split_run_id(self):
        d=self.data.signals.copy()
        d.loc[d.index[0],"split"]="test"
        with self.assertRaisesRegex(ValueError,"straddle splits"):
            check_splits(d)

    def test_features_do_not_use_labels_targets_future_or_run_ids_as_numeric_inputs(self):
        d=self.data.signals
        x=features(d)
        self.assertEqual(tuple(x.columns),FEATURES)
        forbidden={"split","regime","run_id","fault_type","fault_event_id","quality_type","quality_event_id",*TARGETS}
        self.assertFalse(forbidden.intersection(x.columns))
        change=d.copy()
        change.loc[:,list(TARGETS)]=0.0
        change.loc[:,"fault_type"]="different"
        change.loc[:,"quality_type"]="different"
        assert_frame_equal(x,features(change))
        rid=d["run_id"].iat[0]
        same_run=d.loc[d["run_id"]==rid].index
        future=same_run[-1]
        change=d.copy()
        change.loc[future,"rpm"]=9000
        change.loc[future,"load_pct"]=0
        assert_frame_equal(x.loc[same_run[:-1]],features(change).loc[same_run[:-1]])
        self.assertEqual(x.loc[same_run[0],"load_ewm_90"],d.loc[same_run[0],"load_pct"])

    def test_test_data_cannot_change_reference_fit_or_thresholds(self):
        altered=self.data.signals.copy()
        test=altered["split"]=="test"
        altered.loc[test,list(TARGETS)]=1.0e6
        altered.loc[test,"rpm"]=9999
        altered.loc[test,"fault_event_id"]="not_original"
        self.assertEqual(self.model.metadata(),fit_detectors(altered).metadata())
        self.assertGreater(self.model.baseline_threshold,0)
        self.assertGreater(self.model.conditioned_threshold,0)

    def test_quality_gate_is_causal_and_scores_are_suppressed(self):
        d=self.data.signals
        q=quality_checks(d)
        for e in self.data.events.loc[self.data.events["kind"]=="quality"].itertuples(index=False):
            idx=d.loc[d["quality_event_id"]==e.event_id].index
            if e.event_type=="stuck_sensor":
                self.assertFalse(q.loc[idx[:4],"quality_stuck"].any())
                self.assertTrue(q.loc[idx[4:],"quality_stuck"].all())
            if e.event_type=="missing_sensor":
                self.assertTrue(q.loc[idx,"quality_missing"].all())
            if e.event_type=="timestamp_gap":
                self.assertTrue(q.loc[idx,"quality_timestamp"].all())
        self.assertTrue(self.scored.loc[q["quality_flag"],"conditioned_score"].isna().all())
        self.assertFalse(self.scored.loc[q["quality_flag"],"conditioned_alert"].any())

    def test_metric_denominators_and_event_delays(self):
        test=self.scored.loc[self.scored["split"]=="test"]
        eligible=test["quality_event_id"].eq("")
        truth=test["fault_event_id"].ne("")
        m=self.metrics["detectors"]["conditioned_residual"]
        expected=confusion(truth.loc[eligible],test.loc[eligible,"conditioned_alert"])
        self.assertEqual({k:m[k] for k in expected},expected)
        self.assertEqual(m["tp"]+m["tn"]+m["fp"]+m["fn"],int(eligible.sum()))
        self.assertEqual(m["tp"]+m["fn"],self.metrics["test_fault_samples"])
        q=self.metrics["detectors"]["quality_gate"]
        self.assertEqual(q["tp"]+q["tn"]+q["fp"]+q["fn"],len(test))
        for detector in ("conditioned_residual","global_baseline"):
            self.assertEqual(self.metrics["detectors"][detector]["events"],12)
        self.assertTrue((self.events.loc[self.events["detected"],"delay_s"]>=0).all())
        self.assertTrue(self.events.loc[~self.events["detected"],"delay_s"].isna().all())
        self.assertEqual(confusion([True,True,False,False],[True,False,True,False])["f1"],.5)
        self.assertIsNone(confusion([False],[False])["precision"])

class CliTests(unittest.TestCase):
    def test_cli_entrypoint_reproduces_included_metrics_and_protects_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            out=base/"benchmark"
            command=[sys.executable,"-m","engine_anomaly","demo","--out",str(out),"--seed","2027"]
            result=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,timeout=120)
            self.assertEqual(result.returncode,0,result.stderr)
            actual=json.loads((out/"metrics.json").read_text())
            expected=json.loads((ROOT/"examples/metrics.json").read_text())
            self.assertEqual(actual["run_counts"],expected["run_counts"])
            self.assertEqual(actual["sample_counts"],expected["sample_counts"])
            # The tested dependency versions give identical counts; allow
            # tiny floating-point implementation differences across supported
            # library versions while testing the deterministic default.
            for detector in expected["detectors"]:
                for k in ("tp","tn","fp","fn","events","detected"):
                    self.assertEqual(actual["detectors"][detector][k],expected["detectors"][detector][k])
                for k in ("precision","recall","f1","false_positive_rate"):
                    a,b=actual["detectors"][detector][k],expected["detectors"][detector][k]
                    if b is None:
                        self.assertIsNone(a)
                    else:
                        self.assertAlmostEqual(a,b,places=7)
            self.assertEqual(actual["illustrative_run"],"run-025")
            self.assertIn("data:image/png;base64,",(out/"report.html").read_text())
            self.assertTrue((out/"dashboard.png").read_bytes().startswith(b"\x89PNG"))
            self.assertTrue((out/"signals.csv").stat().st_size>1000)
            self.assertTrue((out/"model_metadata.json").is_file())
            self.assertFalse(any(p.name.startswith(".engine-anomaly-") for p in base.iterdir()))
            original=(out/"metrics.json").read_bytes()
            rerun=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,timeout=30)
            self.assertEqual(rerun.returncode,2)
            self.assertIn("already exists",rerun.stderr)
            self.assertEqual((out/"metrics.json").read_bytes(),original)

    def test_reject_invalid_argument_without_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"bad"
            result=subprocess.run([sys.executable,"-m","engine_anomaly","demo","--out",str(out),"--samples","20"],cwd=ROOT,capture_output=True,text=True)
            self.assertEqual(result.returncode,2)
            self.assertFalse(out.exists())

if __name__=="__main__":
    unittest.main()

