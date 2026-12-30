"""Regression reproductions for malformed telemetry and benchmark integrity."""
from __future__ import annotations
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd

from engine_anomaly.synthetic import generate
from engine_anomaly.detectors import check_splits, features, fit_detectors, quality_checks, score
from engine_anomaly.evaluation import confusion, evaluate
from engine_anomaly.cli import demo

ROOT=Path(__file__).resolve().parents[1]

class EdgeCaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=generate()
        cls.model=fit_detectors(cls.data.signals)
        cls.scored=pd.concat([cls.data.signals,score(cls.data.signals,cls.model)],axis=1)

    def first_rows(self,n=12):
        return self.data.signals.iloc[:n].copy()

    def test_text_and_nullable_targets_are_flagged_without_crash(self):
        df=self.first_rows()
        df["coolant_c"]=df["coolant_c"].astype(object)
        df.loc[2,"coolant_c"]="N/A"
        df.loc[3,"coolant_c"]="81.5"
        df["oil_temp_c"]=df["oil_temp_c"].astype("Float64")
        df.loc[4,"oil_temp_c"]=pd.NA
        df.loc[5,"coolant_c"]=True
        df.loc[6,"coolant_c"]=complex(1,2)
        scored=score(df,self.model)
        for i in (2,4,5,6):
            self.assertTrue(scored.loc[i,"quality_missing"])
            self.assertTrue(scored.loc[i,"quality_flag"])
            self.assertIn("nonfinite_reading",scored.loc[i,"quality_reason"])
            self.assertTrue(pd.isna(scored.loc[i,"conditioned_score"]))
            self.assertFalse(scored.loc[i,"conditioned_alert"])
        self.assertFalse(scored.loc[3,"quality_missing"])
        self.assertTrue(np.isfinite(scored.loc[3,"conditioned_score"]))

    def test_nullable_context_does_not_reach_ridge_as_missing(self):
        df=self.data.signals.copy()
        df["rpm"]=df["rpm"].astype("Float64")
        df.loc[2,"rpm"]=pd.NA
        fitted=fit_detectors(df)
        self.assertEqual(fitted.train_rows,self.model.train_rows-1)
        scored=score(df.iloc[:12],fitted)
        self.assertTrue(scored.loc[2,"quality_flag"])
        self.assertTrue(pd.isna(scored.loc[2,"conditioned_score"]))
        self.assertTrue(np.isfinite(scored.loc[3,"conditioned_score"]))

    def test_datetime_timedelta_and_boolean_columns_are_invalid_readings(self):
        df=self.first_rows()
        df["coolant_c"]=pd.date_range("2026-01-01",periods=len(df),freq="D")
        df.loc[1,"coolant_c"]=pd.NaT
        df["oil_temp_c"]=pd.to_timedelta(np.arange(len(df)),unit="s")
        df["intake_c"]=False
        q=quality_checks(df)
        self.assertTrue(q["quality_missing"].all())
        self.assertTrue(score(df,self.model)["conditioned_score"].isna().all())

    def test_scoring_rejects_ambiguous_metadata_and_reverse_order(self):
        df=self.first_rows()
        for invalid in (None,"","   "):
            bad=df.copy()
            bad.loc[0,"run_id"]=invalid
            with self.subTest(run_id=invalid), self.assertRaisesRegex(ValueError,"run_id"):
                score(bad,self.model)
        for invalid in (np.nan,-1,0.5,True):
            bad=df.copy()
            bad["sample_index"]=bad["sample_index"].astype(object)
            bad.loc[0,"sample_index"]=invalid
            with self.subTest(sample_index=invalid), self.assertRaisesRegex(ValueError,"sample_index"):
                score(bad,self.model)
        duplicate=df.copy()
        duplicate["sample_index"]=duplicate["sample_index"].astype(object)
        duplicate.loc[1,"sample_index"]="0"
        with self.assertRaisesRegex(ValueError,"Duplicate sample indices"):
            score(duplicate,self.model)
        with self.assertRaisesRegex(ValueError,"recorded order"):
            score(df.iloc[::-1],self.model)
        with self.assertRaisesRegex(ValueError,"recorded order"):
            features(df.iloc[::-1])
        duplicate_index=df.copy()
        duplicate_index.index=[0,0,*range(2,len(df))]
        with self.assertRaisesRegex(ValueError,"unique"):
            score(duplicate_index,self.model)
        cross_split=self.data.signals.copy()
        cross_split.loc[0,"run_id"]=None
        with self.assertRaisesRegex(ValueError,"run_id"):
            check_splits(cross_split)
        # Subset scoring remains supported without needing all three splits.
        self.assertEqual(len(score(df.drop(columns="split"),self.model)),len(df))

    def test_invalid_timestamp_flags_unknown_successor_interval_and_negative_time(self):
        df=self.first_rows()
        df["t_s"]=df["t_s"].astype("Float64")
        df.loc[0,"t_s"]=-1
        df.loc[3,"t_s"]=pd.NA
        flags=quality_checks(df)
        self.assertTrue(flags.loc[0,"quality_timestamp"])
        self.assertTrue(flags.loc[1,"quality_timestamp"])
        self.assertTrue(flags.loc[3,"quality_missing"])
        self.assertTrue(flags.loc[4,"quality_timestamp"])
        self.assertFalse(flags.loc[2,"quality_timestamp"])
        self.assertFalse(flags.loc[5,"quality_timestamp"])
        scored=score(df,self.model)
        self.assertTrue(scored.loc[[0,1,3,4],"conditioned_score"].isna().all())
        # Checking a new run has no previous sample, not an unknown interval.
        other=self.data.signals.loc[self.data.signals["run_id"].eq("run-002")].iloc[:2]
        self.assertFalse(quality_checks(pd.concat([df,other])).loc[other.index[0],"quality_timestamp"])

    def test_stuck_counter_does_not_bridge_gap(self):
        df=self.first_rows()
        df["coolant_c"]=42.0
        df.loc[5:,"t_s"]+=5.0
        flags=quality_checks(df)
        self.assertTrue(flags.loc[5,"quality_timestamp"])
        self.assertFalse(flags.loc[:9,"quality_stuck"].any())
        self.assertTrue(flags.loc[10:,"quality_stuck"].all())
        with self.assertRaisesRegex(ValueError,"Invalid quality"):
            quality_checks(df,stuck_repeats=2.5)
        with self.assertRaisesRegex(ValueError,"Invalid quality"):
            quality_checks(df,expected_interval=np.nan)

    def test_event_ledger_missing_duplicate_or_wrong_boundaries_refused(self):
        events=self.data.events
        for label,bad in [
            ("missing",events.iloc[1:]),
            ("duplicate",pd.concat([events,events.iloc[:1]],ignore_index=True)),
            ("wrong time",events.assign(start_s=events["start_s"]+1)),
            ("wrong type",events.assign(event_type="different")),
        ]:
            with self.subTest(ledger=label), self.assertRaisesRegex(ValueError,"[Ee]vent"):
                evaluate(self.scored,bad,self.model,2027)
        overlap=self.scored.copy()
        first=overlap.loc[overlap["fault_event_id"]!=""].index[0]
        overlap.loc[first,"quality_event_id"]="inconsistent"
        with self.assertRaisesRegex(ValueError,"overlap"):
            evaluate(overlap,events,self.model,2027)

    def test_nullable_event_metadata_cannot_silently_shrink_denominators(self):
        first=self.scored.loc[self.scored["fault_event_id"]!=""].index[0]
        for name in ("run_id","split","fault_type"):
            corrupt=self.scored.copy()
            corrupt[name]=corrupt[name].astype("string")
            corrupt.loc[first,name]=pd.NA
            with self.subTest(column=name),self.assertRaises(ValueError):
                evaluate(corrupt,self.data.events,self.model,2027)
        for name in ("split","event_type","affected_signal","severity_tier"):
            corrupt=self.data.events.copy()
            corrupt[name]=corrupt[name].astype("string")
            corrupt.loc[0,name]=pd.NA
            with self.subTest(ledger_column=name),self.assertRaises(ValueError):
                evaluate(self.scored,corrupt,self.model,2027)
        wrong_signal=self.data.events.copy()
        wrong_signal.loc[0,"affected_signal"]="oil_temp_c"
        with self.assertRaisesRegex(ValueError,"fault metadata"):
            evaluate(self.scored,wrong_signal,self.model,2027)

    def test_evaluation_prediction_columns_are_complete_binary_in_all_splits(self):
        missing=self.scored.copy()
        first=missing.loc[missing["split"]=="calibration"].index[0]
        missing["conditioned_alert"]=missing["conditioned_alert"].astype("boolean")
        missing.loc[first,"conditioned_alert"]=pd.NA
        with self.assertRaisesRegex(ValueError,"complete binary"):
            evaluate(missing,self.data.events,self.model,2027)
        int_flags=self.scored.copy()
        for col in ("baseline_alert","conditioned_alert","quality_flag"):
            int_flags[col]=int_flags[col].astype("int8")
        expected,_=evaluate(self.scored,self.data.events,self.model,2027)
        actual,_=evaluate(int_flags,self.data.events,self.model,2027)
        self.assertEqual(actual,expected)
        invalid=int_flags.copy()
        invalid.loc[0,"baseline_alert"]=2
        with self.assertRaisesRegex(ValueError,"complete binary"):
            evaluate(invalid,self.data.events,self.model,2027)

    def test_confusion_rejects_invalid_dimensions_and_labels(self):
        for truth,pred in [
            ([[True,False]],[[True,False]]),([pd.NA],[False]),([np.nan],[True]),
            ([2],[True]),(["False"],[True]),
        ]:
            with self.subTest(truth=truth),self.assertRaises(ValueError):
                confusion(truth,pred)
        result=confusion([1,1,0,0],[1,0,1,0])
        self.assertEqual(result["samples"],sum(result[k] for k in ("tp","fp","tn","fn")))

    def test_plot_gap_break_preserves_both_recorded_observations(self):
        from engine_anomaly.report import segmented_values
        t,y=segmented_values([0,1,8,9],[10,11,18,19])
        self.assertEqual(len(t),5)
        self.assertTrue(np.isnan(t[2]) and np.isnan(y[2]))
        np.testing.assert_array_equal(t[~np.isnan(t)],[0,1,8,9])
        np.testing.assert_array_equal(y[~np.isnan(y)],[10,11,18,19])

    def test_minimum_size_and_alternate_seed_injection_integrity(self):
        small=generate(seed=1,samples=540)
        self.assertEqual(len(small.signals),39*540)
        self.assertEqual(len(small.events),24)
        m=fit_detectors(small.signals)
        s=pd.concat([small.signals,score(small.signals,m)],axis=1)
        result,_=evaluate(s,small.events,m,1)
        self.assertEqual(result["detectors"]["conditioned_residual"]["events"],12)
        # We count actual observed misses rather than assume every seed is perfect.
        self.assertLessEqual(result["detectors"]["conditioned_residual"]["detected"],12)

class OutputEdgeTests(unittest.TestCase):
    def test_dangling_output_symlink_is_rejected_without_writing_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            output=base/"already-present"
            target=base/"surprise-target"
            try:
                output.symlink_to(target,target_is_directory=True)
            except (NotImplementedError,OSError):
                self.skipTest("Symlink creation is not supported on this platform")
            result=subprocess.run([sys.executable,"-m","engine_anomaly","demo","--out",str(output)],
                                  cwd=ROOT,capture_output=True,text=True,timeout=30)
            self.assertEqual(result.returncode,2)
            self.assertIn("symlink",result.stderr)
            self.assertTrue(output.is_symlink())
            self.assertFalse(target.exists())

    def test_failed_direct_run_removes_stage_and_does_not_publish(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp); out=base/"bad"
            with self.assertRaisesRegex(ValueError,"non-negative"):
                demo(out,seed=-1,samples=600)
            self.assertFalse(out.exists())
            self.assertEqual(list(base.iterdir()),[])

if __name__=="__main__":
    unittest.main()

