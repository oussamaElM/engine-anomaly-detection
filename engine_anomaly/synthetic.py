"""Deterministic, wholly invented engine-like bench telemetry and benchmark labels."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd

TARGETS = ("coolant_c", "oil_temp_c", "intake_c", "manifold_kpa", "oil_pressure_kpa", "fuel_rate_lph")
CONTEXT = ("rpm", "load_pct", "ambient_c")
FAULTS = {
    "cooling_offset": ("coolant_c", 16.0),
    "manifold_bias": ("manifold_kpa", -19.0),
    "oil_pressure_drop": ("oil_pressure_kpa", -44.0),
    "fuel_rate_drift": ("fuel_rate_lph", 3.8),
}
QUALITY_TYPES = ("missing_sensor", "stuck_sensor", "timestamp_gap")
REGIMES = {
    "idle": (820.0, 9.0),
    "low_load": (1450.0, 27.0),
    "cruise": (2100.0, 49.0),
    "high_load": (2850.0, 78.0),
}
EVENT_COLUMNS = ("event_id","run_id","split","kind","event_type","affected_signal","start_index","end_index","start_s","end_s","injected_amplitude","severity_tier")

@dataclass(frozen=True)
class Dataset:
    signals: pd.DataFrame
    runs: pd.DataFrame
    events: pd.DataFrame

def smooth(values, initial, alpha):
    """Causal first-order lag; y[t] is based on x[t] and y[t-1]."""
    out=np.empty(len(values),float)
    current=initial
    for i,v in enumerate(values):
        current+=alpha*(float(v)-current)
        out[i]=current
    return out

def operating_profile(rng, n):
    """Generate regimes with randomized durations and gradual transitions."""
    names=np.empty(n,dtype=object)
    target_rpm=np.empty(n)
    target_load=np.empty(n)
    cursor=0
    # Every run has an initial idle segment followed by a randomized full cycle.
    sequence=["idle"]+list(rng.permutation(["low_load","cruise","high_load"]))
    while cursor<n:
        if not sequence:
            sequence=list(rng.permutation(list(REGIMES)))
        name=sequence.pop(0)
        length=int(rng.integers(65,110))
        end=min(n,cursor+length)
        base_rpm,base_load=REGIMES[name]
        names[cursor:end]=name
        target_rpm[cursor:end]=base_rpm+rng.normal(0,65)
        target_load[cursor:end]=base_load+rng.normal(0,3)
        cursor=end
    phase=np.linspace(0,12*np.pi,n)
    rpm=smooth(target_rpm,target_rpm[0],0.12)+30*np.sin(phase)+rng.normal(0,18,n)
    load=smooth(target_load,target_load[0],0.09)+1.7*np.sin(phase/2)+rng.normal(0,0.75,n)
    return names,np.clip(rpm,650,3350),np.clip(load,4,95)

def nominal_run(rng, run_id, split, n):
    """Simple heuristic synthetic dynamics, not a physical engine model."""
    regime,rpm,load=operating_profile(rng,n)
    ambient=float(rng.uniform(5,30))
    warm_target=ambient+55+0.37*load
    coolant=smooth(warm_target,ambient+14,1/90)+rng.normal(0,0.55,n)+rng.normal(0,0.45)
    oil_target=ambient+48+0.56*load
    oil_temp=smooth(oil_target,ambient+10,1/130)+rng.normal(0,0.65,n)+rng.normal(0,0.55)
    intake=ambient+6+0.16*smooth(load,load[0],0.045)+rng.normal(0,0.5,n)+rng.normal(0,0.35)
    manifold=28+0.76*load+0.0105*rpm+rng.normal(0,1.4,n)+rng.normal(0,0.6)
    oil_pressure=115+0.082*rpm-0.43*(oil_temp-45)+rng.normal(0,2.2,n)+rng.normal(0,0.8)
    fuel=0.7+0.083*load+0.0027*rpm+rng.normal(0,0.22,n)+rng.normal(0,0.12)
    return pd.DataFrame({
        "run_id":run_id,"split":split,"sample_index":np.arange(n,dtype=int),"t_s":np.arange(n,dtype=float),
        "regime":regime,"rpm":rpm,"load_pct":load,"ambient_c":ambient,
        "coolant_c":coolant,"oil_temp_c":oil_temp,"intake_c":intake,"manifold_kpa":manifold,
        "oil_pressure_kpa":oil_pressure,"fuel_rate_lph":fuel,
        "fault_type":"","fault_event_id":"","quality_type":"","quality_event_id":"",
    })

def event_record(df,event_id,kind,typ,signal,start,end,amp,severity="not_applicable"):
    return {
        "event_id":event_id,"run_id":df["run_id"].iat[0],"split":df["split"].iat[0],
        "kind":kind,"event_type":typ,"affected_signal":signal,"start_index":int(start),
        "end_index":int(end),"start_s":float(df["t_s"].iat[start]),
        "end_s":float(df["t_s"].iat[end]),"injected_amplitude":float(amp),"severity_tier":severity,
    }

def inject_fault(df,rng,typ,severity):
    signal,amplitude=FAULTS[typ]
    start=int(rng.integers(215,310))
    length=int(rng.integers(75,115))
    end=start+length-1
    # Random severity with a gradual onset; this is an observational perturbation.
    amplitude*={"mild":0.15,"moderate":0.5,"strong":1.0}[severity]*float(rng.uniform(0.87,1.13))
    envelope=np.minimum(1.0,np.arange(1,length+1)/12.0)
    event_id=df["run_id"].iat[0]+"-fault"
    df.loc[start:end,signal]+=amplitude*envelope
    df.loc[start:end,"fault_type"]=typ
    df.loc[start:end,"fault_event_id"]=event_id
    return event_record(df,event_id,"fault",typ,signal,start,end,amplitude,severity)

def inject_quality(df,rng,typ):
    # Quality injections use a separate time window and event label. No overlap
    # with fault interventions, which makes benchmark attribution unambiguous.
    start=int(rng.integers(445,485)) if rng.random()<0.5 else int(rng.integers(90,140))
    signal=str(rng.choice(TARGETS))
    event_id=df["run_id"].iat[0]+"-quality"
    if typ=="missing_sensor":
        end=start+int(rng.integers(5,12))-1
        df.loc[start:end,signal]=np.nan
        amp=0.0
    elif typ=="stuck_sensor":
        end=start+int(rng.integers(19,32))-1
        df.loc[start:end,signal]=df.loc[start-1,signal]
        amp=0.0
    elif typ=="timestamp_gap":
        end=start
        signal="t_s"
        amp=float(rng.integers(5,11))
        df.loc[start:,"t_s"]+=amp
    else:
        raise ValueError(f"Unknown quality type: {typ}")
    df.loc[start:end,"quality_type"]=typ
    df.loc[start:end,"quality_event_id"]=event_id
    return event_record(df,event_id,"quality",typ,signal,start,end,amp)

def generate(seed: int=2027, samples: int=600) -> Dataset:
    if seed<0:
        raise ValueError("seed must be non-negative")
    if samples<540:
        raise ValueError("samples per run must be at least 540")
    # The split is specified BEFORE generation and intervention. Every run has
    # its own independent RNG stream, not a random row-level partition.
    split_plan=[("train",16),("calibration",8),("test",15)]
    rng=np.random.default_rng(seed)
    frames=[]; run_meta=[]; events=[]; counter=0
    for split,n_runs in split_plan:
        for i in range(n_runs):
            counter+=1
            rid=f"run-{counter:03d}"
            run_seed=int(rng.integers(0,2**32-1))
            run_rng=np.random.default_rng(run_seed)
            df=nominal_run(run_rng,rid,split,samples)
            this_events=[]
            if split=="test" and i<12:
                ftype=list(FAULTS)[i%len(FAULTS)]
                qtype=QUALITY_TYPES[i%len(QUALITY_TYPES)]
                # Use independent child streams for fault/quality choices.
                frng=np.random.default_rng(int(run_rng.integers(0,2**32-1)))
                qrng=np.random.default_rng(int(run_rng.integers(0,2**32-1)))
                severity=("mild","moderate","strong")[i//len(FAULTS)]
                this_events=[inject_fault(df,frng,ftype,severity),inject_quality(df,qrng,qtype)]
                # A preceding timestamp gap shifts elapsed time for later events.
                # Recompute all event times from the final signal timeline.
                for e in this_events:
                    e["start_s"]=float(df["t_s"].iat[e["start_index"]])
                    e["end_s"]=float(df["t_s"].iat[e["end_index"]])
            for c in CONTEXT+TARGETS:
                df[c]=df[c].round(4)
            assert not ((df["fault_event_id"]!="") & (df["quality_event_id"]!="")).any()
            frames.append(df)
            events.extend(this_events)
            run_meta.append({
                "run_id":rid,"split":split,"independent_seed":run_seed,"sample_count":len(df),
                "ambient_c":round(float(df["ambient_c"].iat[0]),4),
                "fault_events":sum(e["kind"]=="fault" for e in this_events),
                "quality_events":sum(e["kind"]=="quality" for e in this_events),
            })
    return Dataset(pd.concat(frames,ignore_index=True),pd.DataFrame(run_meta),pd.DataFrame(events,columns=EVENT_COLUMNS))

