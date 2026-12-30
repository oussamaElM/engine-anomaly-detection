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

def numeric_frame(df, columns):
    """Coerce malformed/nullable numeric fields to native float64 with NaN.

    Pandas nullable booleans can otherwise skip NA during an .all() reduction;
    use a native NumPy array before finite checks or estimator calls.
    """
    converted={}
    for c in columns:
        values=df[c]
        # Datetime/timedelta dtypes can otherwise be silently interpreted as
        # nanosecond integers (even NaT), which are not the signal's units.
        if (pd.api.types.is_datetime64_any_dtype(values.dtype) or
            pd.api.types.is_timedelta64_dtype(values.dtype) or
            pd.api.types.is_bool_dtype(values.dtype)):
            converted[c]=np.full(len(df),np.nan,dtype=float)
            continue
        if pd.api.types.is_object_dtype(values.dtype):
            # Normalize mixed boolean/non-real complex values before numeric
            # coercion: pandas may otherwise promote an entire mixed column
            # to complex and mishandle numeric strings.
            def real_object(v):
                if isinstance(v,(bool,np.bool_)):
                    return np.nan
                if isinstance(v,(complex,np.complexfloating)):
                    return v.real if v.imag==0 else np.nan
                return v
            values=values.map(real_object)
        numeric=pd.to_numeric(values,errors="coerce")
        # For a native complex column, retain only mathematically real values.
        if pd.api.types.is_complex_dtype(numeric.dtype):
            vals=numeric.to_numpy(complex,na_value=np.nan)
            converted[c]=np.where(np.imag(vals)==0,np.real(vals),np.nan)
        else:
            converted[c]=numeric.to_numpy(dtype=np.float64,na_value=np.nan)
    return pd.DataFrame(converted,index=df.index)

def validate_recorded_rows(df, value_columns=()):
    """Reject ambiguous run identity/order before using any causal features."""
    if not isinstance(df,pd.DataFrame) or df.empty:
        raise ValueError("Expected a non-empty DataFrame of recorded samples")
    if not df.columns.is_unique or not df.index.is_unique:
        raise ValueError("Recorded rows require unique column names and DataFrame index")
    missing={"run_id","sample_index",*value_columns}-set(df.columns)
    if missing:
        raise ValueError("Missing columns: "+", ".join(sorted(missing)))
    ids=df["run_id"]
    if ids.isna().any() or not ids.map(lambda v:isinstance(v,str) and bool(v.strip())).all():
        raise ValueError("run_id must be a non-empty string")
    indices=numeric_frame(df,["sample_index"])["sample_index"].to_numpy()
    if (not np.isfinite(indices).all() or (indices<0).any() or
        (indices>2**53-1).any() or (indices!=np.floor(indices)).any()):
        raise ValueError("sample_index must be a finite non-negative integer")
    metadata=pd.DataFrame({"run_id":ids,"sample_index":indices},index=df.index)
    if metadata.duplicated(["run_id","sample_index"]).any():
        raise ValueError("Duplicate sample indices within a run")
    if (metadata.groupby("run_id",sort=False)["sample_index"].diff().dropna()<=0).any():
        raise ValueError("Samples must be in recorded order within each run")
    if "split" in df:
        if df["split"].isna().any() or df.groupby("run_id",sort=False)["split"].nunique().max()!=1:
            raise ValueError("A run must never straddle splits or have a missing split")

def check_splits(df):
    validate_recorded_rows(df,("split","t_s",*CONTEXT,*TARGETS))
    if set(df["split"])!={"train","calibration","test"}:
        raise ValueError("Expected non-empty train, calibration and test splits")

def features(df):
    """Only instantaneous context and causal EWMs. No target or label features."""
    validate_recorded_rows(df,("t_s",*CONTEXT))
    out=numeric_frame(df,CONTEXT+("t_s",)).rename(columns={"t_s":"elapsed_s"})
    group=df["run_id"]
    for signal,span,output in (
        ("load_pct",22,"load_ewm_22"),("load_pct",90,"load_ewm_90"),
        ("load_pct",130,"load_ewm_130"),("rpm",22,"rpm_ewm_22"),
    ):
        # Missing/nonfinite context is not imputed; a later valid observation
        # resumes the observed-history EWM, and invalid current rows are gated.
        values=out[signal].where(np.isfinite(out[signal]))
        out[output]=values.groupby(group,sort=False).transform(
            lambda s:s.ewm(alpha=1.0/span,adjust=False,ignore_na=True).mean())
    # Warmup terms know only elapsed time, not the true regime or future data.
    for tau in (90,130):
        out[f"warmup_{tau}"]=np.exp(-out["elapsed_s"].clip(lower=0)/tau)
    return out.loc[:,list(FEATURES)]

def quality_checks(df, stuck_repeats=5, expected_interval=1.0):
    """Flag non-finite readings, irregular timestamps and repeated target values.

    Freeze detection is causal and uses verified adjacent intervals: flag only
    after at least five equal transitions, never across a bad timestamp or gap.
    A missing/invalid predecessor means the next interval cannot be verified.
    """
    validate_recorded_rows(df,("t_s",*CONTEXT,*TARGETS))
    if (isinstance(stuck_repeats,(bool,np.bool_)) or not isinstance(stuck_repeats,(int,np.integer)) or
        stuck_repeats<2 or isinstance(expected_interval,(bool,np.bool_)) or
        not isinstance(expected_interval,(int,float,np.integer,np.floating)) or
        not np.isfinite(expected_interval) or expected_interval<=0):
        raise ValueError("Invalid quality check parameters")
    numeric=numeric_frame(df,CONTEXT+TARGETS+("t_s",))
    missing=pd.Series(~np.isfinite(numeric.to_numpy()).all(axis=1),index=df.index)
    group=df["run_id"]
    t=numeric["t_s"]
    prev=t.groupby(group,sort=False).shift()
    has_prev=df.groupby("run_id",sort=False).cumcount().gt(0)
    dt=t-prev
    valid_interval=(has_prev & np.isfinite(t) & np.isfinite(prev) & t.ge(0) & prev.ge(0) &
                    dt.ge(.5*expected_interval) & dt.le(1.5*expected_interval))
    timestamp=t.lt(0)|(has_prev & ~valid_interval)
    stuck=pd.Series(False,index=df.index)
    for target in TARGETS:
        current=numeric[target]
        previous=current.groupby(group,sort=False).shift()
        equal=current.eq(previous)&np.isfinite(current)&np.isfinite(previous)&valid_interval
        repeats=equal.groupby(group,sort=False).transform(
            lambda s:s.rolling(stuck_repeats,min_periods=stuck_repeats).sum().ge(stuck_repeats))
        stuck |= repeats
    flags=pd.DataFrame({"quality_missing":missing,"quality_timestamp":timestamp,"quality_stuck":stuck},index=df.index)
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
    y=numeric_frame(ref,TARGETS).to_numpy()
    q=quality_checks(ref)
    eligible=~q["quality_flag"].to_numpy() & np.isfinite(x.to_numpy()).all(axis=1) & np.isfinite(y).all(axis=1)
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
    validate_recorded_rows(df,("t_s",*CONTEXT,*TARGETS))
    x=features(df)
    y=numeric_frame(df,TARGETS).to_numpy()
    quality=quality_checks(df)
    predictable=np.isfinite(x.to_numpy()).all(axis=1)&x["elapsed_s"].ge(0).to_numpy()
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

