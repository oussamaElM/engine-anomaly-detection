"""Causal feature construction, quality checks and two normal-behavior detectors."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .synthetic import CONTEXT, TARGETS

FEATURES=("rpm","load_pct","ambient_c","elapsed_s","load_ewm_22","load_ewm_90","load_ewm_130","rpm_ewm_22","warmup_90","warmup_130")
Q_COLUMNS=("quality_missing","quality_timestamp","quality_stuck")
CALIBRATION_QUANTILE=0.995

def check_splits(df):
    required={"run_id","split","t_s","sample_index",*CONTEXT,*TARGETS}
    missing=required-set(df.columns)
    if missing:
        raise ValueError("Missing columns: "+", ".join(sorted(missing)))
    if set(df["split"])!={"train","calibration","test"}:
        raise ValueError("Expected non-empty train, calibration and test splits")
    if df.groupby("run_id")["split"].nunique().max()!=1:
        raise ValueError("A run must never straddle splits")
    if df.duplicated(["run_id","sample_index"]).any():
        raise ValueError("Duplicate sample indices within a run")
    if (df.groupby("run_id",sort=False)["sample_index"].diff().dropna()<=0).any():
        raise ValueError("Samples must be in recorded order within each run")

def features(df):
    """Only instantaneous context and causal EWMs. No target or label features."""
    out=pd.DataFrame(index=df.index)
    for c in CONTEXT:
        out[c]=pd.to_numeric(df[c],errors="coerce")
    out["elapsed_s"]=pd.to_numeric(df["t_s"],errors="coerce")
    group=df["run_id"]
    for signal,span,output in (
        ("load_pct",22,"load_ewm_22"),("load_pct",90,"load_ewm_90"),
        ("load_pct",130,"load_ewm_130"),("rpm",22,"rpm_ewm_22"),
    ):
        out[output]=out[signal].groupby(group,sort=False).transform(
            lambda s:s.ewm(alpha=1.0/span,adjust=False,ignore_na=True).mean())
    # Warmup terms know only elapsed time, not the true regime or future data.
    for tau in (90,130):
        out[f"warmup_{tau}"]=np.exp(-out["elapsed_s"].clip(lower=0)/tau)
    return out.loc[:,list(FEATURES)]

def quality_checks(df, stuck_repeats=5, expected_interval=1.0):
    """Flag non-finite readings, irregular timestamps and repeated target values.

    Freeze detection is causal: flag only after at least five equal transitions,
    not retroactively from the beginning of a stuck interval.
    """
    if stuck_repeats<2 or expected_interval<=0:
        raise ValueError("Invalid quality check parameters")
    numeric=df.loc[:,list(CONTEXT+TARGETS)+["t_s"]].apply(pd.to_numeric,errors="coerce")
    missing=~np.isfinite(numeric).all(axis=1)
    dt=numeric["t_s"].groupby(df["run_id"],sort=False).diff()
    timestamp=(dt<=0)|(dt>1.5*expected_interval)|(dt<0.5*expected_interval)
    stuck=pd.Series(False,index=df.index)
    for target in TARGETS:
        repeats=numeric[target].groupby(df["run_id"],sort=False).transform(
            lambda s: s.eq(s.shift()).rolling(stuck_repeats,min_periods=stuck_repeats).sum().ge(stuck_repeats))
        stuck |= repeats
    flags=pd.DataFrame({"quality_missing":missing,"quality_timestamp":timestamp.fillna(False),"quality_stuck":stuck},index=df.index)
    flags["quality_flag"]=flags.any(axis=1)
    reasons={"quality_missing":"nonfinite_reading","quality_timestamp":"timestamp_interval","quality_stuck":"stuck_reading"}
    flags["quality_reason"]=[";".join(reasons[c] for c in Q_COLUMNS if row[c]) for _,row in flags.iterrows()]
    return flags

def robust_center_scale(x):
    median=np.median(x,axis=0)
    mad=np.median(np.abs(x-median),axis=0)
    # Scale floor avoids division by zero in constant reference channels.
    scale=np.maximum(1.4826*mad,1e-6)
    return median,scale

def max_robust_score(x,center,scale):
    standardized=np.abs((x-center)/scale)
    return standardized.max(axis=1),standardized.argmax(axis=1)

@dataclass
class Detectors:
    model: object
    baseline_center: np.ndarray
    baseline_scale: np.ndarray
    residual_center: np.ndarray
    residual_scale: np.ndarray
    baseline_threshold: float
    conditioned_threshold: float
    train_rows: int
    calibration_rows: int
    quantile: float

    def metadata(self):
        return {
            "algorithm":"StandardScaler + multi-output Ridge(alpha=1.0); max absolute robust residual",
            "baseline":"Max absolute global robust marginal deviation",
            "features":list(FEATURES),"targets":list(TARGETS),
            "train_rows":self.train_rows,"calibration_rows":self.calibration_rows,
            "calibration_quantile":self.quantile,
            "baseline_threshold":self.baseline_threshold,"conditioned_threshold":self.conditioned_threshold,
            "baseline_center":self.baseline_center.tolist(),"baseline_scale":self.baseline_scale.tolist(),
            "residual_center":self.residual_center.tolist(),"residual_scale":self.residual_scale.tolist(),
            "model_feature_scaler_mean":self.model.named_steps["standardscaler"].mean_.tolist(),
            "model_feature_scaler_scale":self.model.named_steps["standardscaler"].scale_.tolist(),
            "ridge_coefficients":self.model.named_steps["ridge"].coef_.tolist(),
            "ridge_intercepts":self.model.named_steps["ridge"].intercept_.tolist(),
        }

def fit_detectors(df, quantile=CALIBRATION_QUANTILE):
    """Fit parameters using healthy train rows and healthy calibration rows.

    No test row affects centering, residual scales, regression or thresholds.
    Integrity assertions inspect injection labels for train/calibration membership
    only; labels are never used as estimator inputs.
    """
    check_splits(df)
    if not 0.9<=quantile<1.0:
        raise ValueError("quantile must be in [0.9,1)")
    ref=df.loc[df["split"].isin(["train","calibration"])]
    for label in ("fault_event_id","quality_event_id"):
        if label in ref and ref[label].fillna("").ne("").any():
            raise ValueError("Train/calibration sets must be nominal")
    x=features(ref)
    y=ref.loc[:,list(TARGETS)].to_numpy(float)
    q=quality_checks(ref)
    eligible=~q["quality_flag"].to_numpy() & np.isfinite(x).all(axis=1).to_numpy() & np.isfinite(y).all(axis=1)
    train=(ref["split"].eq("train").to_numpy())&eligible
    cal=(ref["split"].eq("calibration").to_numpy())&eligible
    if train.sum()<50 or cal.sum()<50:
        raise ValueError("Too few usable reference rows")
    model=make_pipeline(StandardScaler(),Ridge(alpha=1.0))
    model.fit(x.loc[train,list(FEATURES)],y[train])
    baseline_center,baseline_scale=robust_center_scale(y[train])
    cal_baseline,_=max_robust_score(y[cal],baseline_center,baseline_scale)
    residuals=y[cal]-model.predict(x.loc[cal,list(FEATURES)])
    residual_center,residual_scale=robust_center_scale(residuals)
    cal_conditioned,_=max_robust_score(residuals,residual_center,residual_scale)
    return Detectors(
        model,baseline_center,baseline_scale,residual_center,residual_scale,
        float(np.quantile(cal_baseline,quantile)),float(np.quantile(cal_conditioned,quantile)),
        int(train.sum()),int(cal.sum()),float(quantile)
    )

def score(df, detectors):
    """Score recorded rows. Flag quality issues separately; never impute targets."""
    x=features(df)
    y=df.loc[:,list(TARGETS)].to_numpy(float)
    quality=quality_checks(df)
    predictable=np.isfinite(x).all(axis=1).to_numpy()
    good=predictable & np.isfinite(y).all(axis=1) & ~quality["quality_flag"].to_numpy()
    expected=np.full_like(y,np.nan,dtype=float)
    if predictable.any():
        expected[predictable]=detectors.model.predict(x.loc[predictable,list(FEATURES)])
    bs=np.full(len(df),np.nan)
    cs=np.full(len(df),np.nan)
    attribution=np.full(len(df),"",dtype=object)
    if good.any():
        bs[good],_=max_robust_score(y[good],detectors.baseline_center,detectors.baseline_scale)
        cs[good],which=max_robust_score(y[good]-expected[good],detectors.residual_center,detectors.residual_scale)
        attribution[good]=np.asarray(TARGETS)[which]
    output=quality.copy()
    output["baseline_score"]=bs
    output["conditioned_score"]=cs
    output["baseline_alert"]=bs>detectors.baseline_threshold
    output["conditioned_alert"]=cs>detectors.conditioned_threshold
    output["largest_residual_channel"]=attribution
    for i,c in enumerate(TARGETS):
        output["expected_"+c]=expected[:,i]
    return output

