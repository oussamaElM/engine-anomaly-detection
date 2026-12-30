"""Render local, self-contained benchmark visualizations and an HTML report."""
from __future__ import annotations
import base64
from html import escape
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAVY="#15374a"
TEAL="#117c83"
ORANGE="#d96a3c"
BLUE="#4c66af"
MUTED="#58707d"
BG="#f2f6f7"
RED="#b94b48"

def pct(value):
    return "—" if value is None else f"{100*value:.1f}%"

def show(value):
    if value is None:
        return "—"
    if isinstance(value,float):
        return f"{value:.2f}"
    return str(value)

def segmented_values(times,values):
    """Insert a plot break at irregular intervals without discarding observations."""
    t=np.asarray(times,dtype=float)
    y=np.asarray(values,dtype=float)
    if t.ndim!=1 or y.ndim!=1 or t.shape!=y.shape:
        raise ValueError("times and values must be aligned one-dimensional arrays")
    steps=np.diff(t)
    gaps=np.flatnonzero(~np.isfinite(steps)|(steps<.5)|(steps>1.5))+1
    return np.insert(t,gaps,np.nan),np.insert(y,gaps,np.nan)

def make_dashboard(scored,events,metrics,path):
    # Fixed illustrative run: first held-out run by recorded run order.
    run_id=str(scored.loc[scored["split"]=="test","run_id"].iat[0])
    run=scored.loc[scored["run_id"]==run_id]
    run_events=events.loc[events["run_id"]==run_id]
    fault=run_events.loc[run_events["kind"]=="fault"].iloc[0]
    channel=str(fault["affected_signal"])
    thresholds=metrics["thresholds"]
    flags=metrics["detectors"]
    model=flags["conditioned_residual"]; baseline=flags["global_baseline"]
    fig=plt.figure(figsize=(14,9.5),facecolor=BG,dpi=130)
    grid=fig.add_gridspec(4,2,width_ratios=[3.9,1.5],height_ratios=[1.0,1.0,1.1,0.5],
                          left=.07,right=.97,top=.82,bottom=.09,wspace=.29,hspace=.36)
    fig.text(.07,.95,"ENGINE ANOMALY DETECTION",fontsize=27,weight="bold",color=NAVY)
    fig.text(.07,.913,"SYNTHETIC BENCHMARK / HELD-OUT RUNS",fontsize=13,weight="bold",color=TEAL)
    fig.text(.07,.865,f"Illustrative run: {run_id}  •  {fault['severity_tier']} {fault['event_type'].replace('_',' ')}  •  1 Hz nominal",fontsize=12,color=MUTED)

    ax1=fig.add_subplot(grid[0,0])
    ax2=fig.add_subplot(grid[1,0],sharex=ax1)
    ax3=fig.add_subplot(grid[2,0],sharex=ax1)
    ax4=fig.add_subplot(grid[3,0],sharex=ax1)
    axes=[ax1,ax2,ax3,ax4]
    t=run["t_s"].to_numpy()
    def segmented_curve(ax,column,**kwargs):
        # Break lines across irregular timestamps as well as missing data.
        times,vals=segmented_values(t,run[column])
        return ax.plot(times,vals,**kwargs)
    segmented_curve(ax1,"rpm",color=TEAL,lw=1.2,label="RPM")
    ax1.set_ylabel("RPM",color=TEAL)
    twin=ax1.twinx()
    segmented_curve(twin,"load_pct",color=BLUE,lw=1.0,alpha=.8,label="Load")
    twin.set_ylabel("Load (%)",color=BLUE)
    twin.spines["top"].set_visible(False)
    ax1.set_title("Recorded operating context",loc="left",color=NAVY,fontsize=11,weight="bold")
    segmented_curve(ax2,channel,color=ORANGE,lw=1.2,label="Observed")
    segmented_curve(ax2,"expected_"+channel,color=TEAL,lw=1.3,label="Healthy model")
    ax2.set_ylabel(channel)
    ax2.set_title("Observed signal vs. operating-state expectation",loc="left",color=NAVY,fontsize=11,weight="bold")
    ax2.legend(loc="upper left",ncol=2,frameon=True,fontsize=8)
    for key,threshold,color,label in (
        ("baseline_score",thresholds["global_baseline"],MUTED,"Global baseline"),
        ("conditioned_score",thresholds["conditioned_residual"],TEAL,"Conditioned residual"),
    ):
        times,vals=segmented_values(t,run[key].to_numpy(float)/max(threshold,1e-12))
        ax3.plot(times,vals,color=color,lw=1.1,label=label)
    ax3.axhline(1,color=RED,lw=1.0,ls="--",label="Threshold")
    ax3.set_ylabel("Score / threshold")
    ax3.set_title("Numeric anomaly scores (shared threshold scale)",loc="left",color=NAVY,fontsize=11,weight="bold")
    ax3.legend(loc="upper left",ncol=3,frameon=True,fontsize=8)
    ax4.scatter(t[run["conditioned_alert"]],np.full(int(run["conditioned_alert"].sum()),1),s=9,c=TEAL,marker="|",label="Numeric alerts")
    ax4.scatter(t[run["quality_flag"]],np.full(int(run["quality_flag"].sum()),0),s=18,c=RED,marker="|",label="Quality flags")
    ax4.set_yticks([0,1],["Quality","Numeric"])
    ax4.set_ylim(-.5,1.5)
    ax4.set_xlabel("Elapsed time (s)")
    ax4.set_title("Alert timeline",loc="left",color=NAVY,fontsize=11,weight="bold")
    for ax in axes:
        ax.set_facecolor("white")
        ax.grid(axis="y",color="#dce7e9",lw=.6)
        for s in ("top","right"): ax.spines[s].set_visible(False)
        for s in ("left","bottom"): ax.spines[s].set_color("#c7d6da")
        ax.tick_params(labelsize=9,colors=NAVY)
        for e in run_events.itertuples(index=False):
            color=ORANGE if e.kind=="fault" else BLUE
            # A single timestamp event gets a narrow readable band.
            ax.axvspan(e.start_s-.5,e.end_s+.5,color=color,alpha=.12,zorder=0)
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    ax1.set_xlim(float(t.min()),float(t.max()))
    # Right panel explains the actual benchmark outcome.
    panel=fig.add_subplot(grid[:,1])
    panel.set_axis_off()
    panel.add_patch(plt.Rectangle((0,0),1,1,transform=panel.transAxes,color="white",zorder=-2))
    def ptxt(y,text,size=11,c=NAVY,bold=False):
        panel.text(.055,y,text,transform=panel.transAxes,va="top",ha="left",fontsize=size,color=c,weight="bold" if bold else "normal")
    ptxt(.96,"Test-set benchmark",13,bold=True)
    ptxt(.904,"Conditioned residual",11,TEAL,True)
    ptxt(.854,pct(model["precision"]),25,TEAL,True)
    ptxt(.795,"Precision (per sample)",10,MUTED)
    ptxt(.744,pct(model["recall"]),25,TEAL,True)
    ptxt(.685,"Recall (per sample)",10,MUTED)
    ptxt(.633,f"{model['detected']} / {model['events']}",25,TEAL,True)
    ptxt(.574,"Injected fault events hit",10,MUTED)
    ptxt(.525,f"{pct(model['false_positive_rate'])} false positive rate",10)
    ptxt(.48,f"{show(model['median_delay_s'])} s median event delay",10)
    panel.plot([.055,.95],[.438,.438],transform=panel.transAxes,color="#dce7e9",lw=1)
    ptxt(.412,"Global baseline",11,bold=True)
    ptxt(.364,f"{baseline['detected']} / {baseline['events']} events hit",14,MUTED,True)
    ptxt(.31,f"{pct(baseline['recall'])} sample recall",10,MUTED)
    panel.plot([.055,.95],[.267,.267],transform=panel.transAxes,color="#dce7e9",lw=1)
    ptxt(.241,"Quality gate",11,bold=True)
    q=flags["quality_gate"]
    ptxt(.193,f"{q['detected']} / {q['events']} events hit",14,BLUE,True)
    ptxt(.139,f"{pct(q['recall'])} sample recall",10,MUTED)
    ptxt(.074,"Orange bands: injected fault",9,ORANGE,True)
    ptxt(.035,"Blue bands: data-quality event",9,BLUE,True)
    fig.text(.07,.028,"Self-directed AI-assisted demo  •  Synthetic data  •  Not a diagnostic or safety system",fontsize=11,color=MUTED,weight="bold")
    fig.savefig(path,dpi=130,facecolor=BG)
    plt.close(fig)
    return run_id

def table(headers,rows):
    h="".join("<th scope='col'>"+escape(str(c))+"</th>" for c in headers)
    b="".join("<tr>"+"".join("<td>"+escape(show(c))+"</td>" for c in row)+"</tr>" for row in rows)
    return "<div class='table-wrap'><table><thead><tr>"+h+"</tr></thead><tbody>"+b+"</tbody></table></div>"

def render_report(path,metrics,image_path,illustration,model_metadata):
    m=metrics["detectors"]["conditioned_residual"]
    b=metrics["detectors"]["global_baseline"]
    q=metrics["detectors"]["quality_gate"]
    cards=[("Test runs",metrics["run_counts"]["test"]),("Precision",pct(m["precision"])),("Sample recall",pct(m["recall"])),("Fault events hit",f"{m['detected']}/{m['events']}"),("False positive rate",pct(m["false_positive_rate"]))]
    card_html="".join(f"<article><span>{escape(str(k))}</span><strong>{escape(str(v))}</strong></article>" for k,v in cards)
    names=[("Global robust baseline",b),("Conditioned residual",m),("Quality gate",q)]
    comparison=table(["Detector","TP","FP","TN","FN","Precision","Recall","F1","FPR","Event hits","Median delay (s)"],
        [[name,d["tp"],d["fp"],d["tn"],d["fn"],pct(d["precision"]),pct(d["recall"]),pct(d["f1"]),pct(d["false_positive_rate"]),f"{d['detected']}/{d['events']}",d["median_delay_s"]] for name,d in names])
    fault_rows=[]
    for typ,v in m["by_fault_type"].items():
        fault_rows.append([typ.replace("_"," "),v["fault_samples"],v["alert_samples"],pct(v["sample_recall"]),f"{v['detected']}/{v['events']}",v["median_delay_s"]])
    severity_rows=[[tier.title(),v["events"],v["detected"],v["missed"],v["median_delay_s"],v["max_delay_s"]] for tier,v in m["by_severity"].items()]
    quality_rows=[[typ.replace("_"," "),v["quality_samples"],v["alert_samples"],pct(v["sample_recall"]),f"{v['detected']}/{v['events']}",v["median_delay_s"]] for typ,v in q["by_quality_type"].items()]
    split_rows=[[k.title(),metrics["run_counts"][k],metrics["sample_counts"][k],use] for k,use in (("train","Fit healthy reference"),("calibration","Scale residuals and choose thresholds; known healthy"),("test","Untouched test benchmark; fault and quality injections"))]
    image=base64.b64encode(Path(image_path).read_bytes()).decode()
    html=f"""<!doctype html><html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Engine anomaly detection · Synthetic benchmark</title><style>
:root{{--navy:#15374a;--teal:#117c83;--text:#17394a;--muted:#58707d;--line:#dce7e9;--bg:#f2f6f7}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--text);font:16px/1.58 system-ui,sans-serif}}header{{background:var(--navy);color:#fff;padding:3rem max(4vw,1.4rem) 4rem}}header h1{{font-size:clamp(2rem,4.4vw,3.6rem);margin:.35rem 0;line-height:1.1}}header p{{color:#dbebed;max-width:72ch}}.eyebrow{{font-weight:750;letter-spacing:.12em;color:#b9e3e5;font-size:.8rem}}
main{{max-width:1350px;width:94%;margin:-2rem auto 3rem}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:1rem}}article,section{{background:#fff;border:1px solid var(--line);border-radius:14px;box-shadow:0 4px 14px #15374a0c}}article{{padding:1rem 1.25rem}}article span{{color:var(--muted);font-size:.86rem}}article strong{{display:block;color:var(--teal);font-size:2rem}}section{{margin-top:1.1rem;padding:1.5rem}}h2{{color:var(--navy);font-size:1.4rem;margin:0 0 .7rem}}h3{{font-size:1.05rem;margin:1.4rem 0 .5rem}}p{{margin:.45rem 0 .9rem}}img{{max-width:100%;border-radius:9px;border:1px solid var(--line)}}.table-wrap{{overflow-x:auto}}table{{width:100%;border-collapse:collapse;font-size:.89rem}}td,th{{padding:.7rem;text-align:left;border-bottom:1px solid var(--line)}}th{{background:#eaf2f3}}.note{{color:var(--muted);font-size:.87rem}}.warning{{border-left:4px solid #d96a3c;padding-left:1rem}}code{{font: .9em ui-monospace,monospace;color:#145f66}}footer{{text-align:center;color:var(--muted);font-size:.86rem;padding:1rem}}
</style></head><body><header><div class="eyebrow">PYTHON PORTFOLIO / SYNTHETIC BENCHMARK</div><h1>Engine anomaly detection</h1><p>A reproducible experiment in operating-state-conditioned residual detection and independent data-quality rules. The telemetry, faults and labels are invented, not measured engine behavior.</p></header>
<main><div class="cards">{card_html}</div>
<section><h2>Held-out test results</h2><p>Each injected fault event is a synthetic change in a target signal, not a confirmed mechanical diagnosis. Event inventory entries are reconciled against row labels and recorded interval boundaries before evaluation. The global baseline and conditioned detector use the same healthy calibration quantile ({metrics['calibration_quantile']:.3f}) and quality gate.</p>{comparison}
<p class="note">{escape(metrics['numeric_metrics_scope'])} {escape(metrics['quality_metrics_scope'])} {escape(metrics['event_definition'])}</p>
<p class="warning">An event hit means at least one alert inside its labeled interval, not continuous detection. Compare event recall with per-sample recall and delay. The simple global baseline may miss context-dependent shifts.</p>
<h3>Calibration alert rates</h3>{table(["Detector","Alerts","Reference samples","Calibration alert rate","Threshold"],[["Global baseline",b["calibration_alerts"],b["calibration_rows"],pct(b["calibration_alert_rate"]),metrics["thresholds"]["global_baseline"]],["Conditioned residual",m["calibration_alerts"],m["calibration_rows"],pct(m["calibration_alert_rate"]),metrics["thresholds"]["conditioned_residual"]]])}</section>
<section><h2>Recorded run visualization</h2><p>The first held-out run ({escape(illustration)}) is displayed by fixed rule, not chosen for performance. Orange bands are injected fault intervals; blue bands indicate independent data-quality events.</p><img alt="Observed and expected signals, anomaly scores, and alert timeline for the first test run" src="data:image/png;base64,{image}"></section>
<section><h2>Fault and severity breakdown</h2>{table(["Synthetic fault type","Labeled samples","Alert samples","Sample recall","Event hits","Median delay (s)"],fault_rows)}
<h3>Detection by injected severity</h3>{table(["Severity","Events","Detected","Missed","Median delay (s)","Max delay (s)"],severity_rows)}</section>
<section><h2>Data quality gate</h2><p>Missing, malformed or non-finite readings and irregular or unverified timestamp intervals are flagged separately. Stuck-sensor detection requires five repeated transitions across verified adjacent intervals and neither crosses a timestamp gap nor retroactively flags earlier samples.</p>{table(["Quality event type","Labeled samples","Flagged samples","Sample recall","Event hits","Median delay (s)"],quality_rows)}</section>
<section><h2>Experimental design</h2>{table(["Split","Whole runs","Samples","Purpose"],split_rows)}<p>Seed: <code>{metrics['seed']}</code>. Numeric evaluation includes {metrics['numeric_metric_eligible_samples']:,} test samples, excluding only independently injected quality-event rows. {metrics['test_unscored_rows']:,} test rows have no numeric score because of the quality gate.</p>
<p>The conditioned model uses <code>StandardScaler → Ridge</code> to estimate six target channels from RPM, load, ambient temperature, elapsed time and causal exponentially weighted context. Max standardized absolute residuals are scored with healthy calibration median/MAD scales. No injected labels, future samples, target lags or run IDs are passed as model features.</p></section>
<section><h2>Limitations</h2><p>All signals are heuristic, synthetic time-series. Fixed fault structures and the similar simulation/model assumptions favor the conditioned detector. This is not evidence of field performance. The baseline is intentionally simple but calibrated under the same held-out-normal rule. Sparse false alerts and missed portions of mild events remain possible. Data gaps, environmental extremes, different real hardware, sensor resolution, drift and operating profiles would require independent validation and a different data contract. No deployment, diagnostic decisions or safety-related action is implied.</p></section>
</main><footer>Self-directed AI-assisted demo • Synthetic data • Local reproducible report</footer></body></html>"""
    Path(path).write_text(html,encoding="utf-8")

