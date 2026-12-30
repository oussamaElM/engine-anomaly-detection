# Engine Anomaly Detection — Synthetic Benchmark

A self-directed, AI-assisted Python portfolio project exploring **operating-state-conditioned anomaly detection** on invented multi-sensor engine-like time-series. It compares a transparent global baseline with a healthy-behavior regression residual detector and an independent data-quality gate.

> All signals, regimes, perturbations and labels are generated from scratch. This is a synthetic benchmark, not a validated physical engine model or a diagnostic/safety system. No field performance or real-world fault identification is claimed.

![Actual dashboard generated for the default seed: context, observed and expected sensor signals, alert scores, and test-set metrics](examples/dashboard.png)

## Quick start

Tested with Python 3.12.16 and the versions in `requirements-tested.txt`. Python 3.12 is recommended for reproducing the example.

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell alternative: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-tested.txt
python -m engine_anomaly demo --out outputs/demo --seed 2027
```

Alternatively, install the bounded dependencies in `requirements.txt` if exact versions are not available on your platform.

The CLI generates a fresh dataset, fits only the normal reference runs, calibrates thresholds on separate normal runs, scores the held-out test runs and creates `outputs/demo/report.html` and `dashboard.png`. Open the HTML report locally in a browser; it is self-contained and needs no internet, credentials, hosting or paid service.

```bash
python -m unittest discover -s tests -v
```

The output directory **must not already exist**, including a dangling output symlink. Re-running with a different seed or output directory preserves prior results. Use a fresh path for each run; concurrent external changes to an output path are not supported:

```bash
python -m engine_anomaly demo --out outputs/another-run --seed 731 --samples 600
```

`--samples` selects samples per run (minimum 540 to leave safe room for non-overlapping event windows). The default is 600 nominal one-second samples. The exact visual and numerical results below use seed 2027. Test on the pinned dependency versions if strict reproducibility matters.

## Benchmark dataset

The generator defines groups before generating samples; the split is by **entire run**, never by random rows. Each run uses its own deterministic RNG stream and includes randomized idle, low-load, cruise and high-load phases with smooth transitions, a temperature warm-up, lagged dependencies, and sensor noise. The regime names are synthetic labels for visualization only.

| Split | Whole runs | Samples | Use |
|---|---:|---:|---|
| Train | 16 | 9,600 | Nominal data; fit regression and baseline center/scale |
| Calibration | 8 | 4,800 | Separate nominal data; residual center/scale and alert thresholds |
| Test | 15 | 9,000 | Untouched, 12 perturbed runs and three normal controls |
| **Total** | **39** | **23,400** | |

### Signal dictionary

| Channel | Unit | Role |
|---|---|---|
| `rpm` | rev/min | Instantaneous synthetic operating context |
| `load_pct` | % | Operating context |
| `ambient_c` | °C | Run-level operating context |
| `coolant_c` | °C | Predicted target |
| `oil_temp_c` | °C | Predicted target |
| `intake_c` | °C | Predicted target |
| `manifold_kpa` | kPa | Predicted target |
| `oil_pressure_kpa` | kPa | Predicted target |
| `fuel_rate_lph` | L/h | Predicted target |

Additional metadata: `run_id`, `split`, `sample_index`, `t_s` (elapsed recorded seconds), `regime`, `fault_type`, `fault_event_id`, `quality_type`, `quality_event_id`. Event labels are retained for benchmark evaluation, not estimator training features.

### Independent interventions

Only the 12 designated test runs contain interventions. Each has one injected target perturbation and one independently randomized data-quality event at a separate, non-overlapping time interval. The three remaining test runs have no interventions.

The four perturbation types modify one target: coolant offset, manifold bias, oil-pressure drop, and fuel-rate drift. Each is exercised once at each of three predefined severity tiers (mild/moderate/strong), with randomized magnitude and gradual onset. These simplified perturbations do **not** model causal mechanical propagation; the names describe the changed signal, not the cause of an actual fault.

Data-quality events are distinct: a missing target interval, a repeated/stuck target interval, or a timestamp gap. A gap is labeled on the first recorded sample after the gap; missing actual samples are represented by an elapsed-time discontinuity rather than a filled timeline. No latent gap rows are inserted.

Every event has a recorded ID, run, signal, start/end indices and times, severity tier and amplitude in `injected_events.csv`. Quality interventions use separate RNG streams and windows. The generator asserts that fault and quality injection labels never overlap.

## How detection works

```text
Synthetic run generator ─────┬─ Train: healthy whole runs ── Fit reference model
                             ├─ Calibration: healthy runs ── Set score scales + thresholds
                             └─ Test: whole held-out runs ── Quality gate ── Numeric scores
                                                         │                  │
                                            Independent quality metrics    │
                                          Injection labels (evaluation only)
                                                         └─ Sample & event metrics ── Report
```

### 1. Data-quality gate

Flag missing, malformed and non-finite readings, timestamp steps outside 0.5–1.5 seconds (including negative elapsed time or an interval with a missing/invalid predecessor), and stuck target values after five consecutive equal transitions across verified adjacent intervals. Real numeric strings are parsed; nullable missing values, booleans and datetime/timedelta readings are not silently interpreted as sensor numbers. Flagged samples do not receive a numeric anomaly score; they are separately evaluated. Stuck readings are flagged only after evidence accumulates, without backdating or counting across a timestamp gap. Missing values are not interpolated or imputed. The gate is deliberately simple and would require tuning for a real sensor contract.

Causal feature construction additionally rejects ambiguous run metadata, including missing/blank run IDs, non-integral/negative/missing sample indices, duplicate indices, or reversed recorded order. Scoring may be called on a subset without split metadata; it starts its causal state at the first supplied observation, so supply the full run history to reproduce reference scores.

### 2. Global robust baseline

For each target channel, estimate its median and robust scale (1.4826 × median absolute deviation, with a small floor) on the normal **training runs**. For a usable row, compute the maximum channel-wise absolute standardized marginal deviation:

```text
baseline_score = max_j |(y_j - train_median_j) / train_scale_j|
```

Fit the decision threshold at the 99.5th percentile of global baseline scores on the separate normal calibration runs. This baseline does not know the operating state.

### 3. Operating-state-conditioned residual

Fit a `StandardScaler → Ridge(alpha=1.0)` multi-output regression on nominal training data. The inputs are only current RPM, load, ambient temperature, elapsed time, causal exponentially weighted RPM/load context and elapsed-time warm-up terms. Averages use current and past values within a run; they reset with each run. No fault labels, quality labels, true regime labels, test rows, target lags, future samples or run-ID numeric features are used.

The model estimates nominal target values `y_hat_j` from these inputs. Compute residual median and scale from the independent healthy calibration runs, then estimate the same 99.5th percentile threshold from calibration residual scores:

```text
residual_j      = observed_j - expected_j
standardized_j  = |(residual_j - calibration_median_j) / calibration_scale_j|
conditioned_score = max_j standardized_j
alert = conditioned_score > conditioned_threshold
```

The largest residual channel is included as a **review hint**, not a root-cause diagnosis. Scores are compared at the same calibration quantile but not the same raw units. The regression, scaling and threshold fitting never accesses test rows. Hyperparameters and quantile are fixed rather than selected by test performance.

### 4. Evaluation definitions

- **Numeric sample metrics:** test samples excluding only the independently injected quality-event rows. A false quality flag on an otherwise eligible row still counts as no numeric prediction. Precision = TP/(TP+FP); recall = TP/(TP+FN); F1 = 2TP/(2TP+FP+FN); FPR = FP/(FP+TN). Undefined ratios are written as JSON null, not fabricated zeros.
- **Quality sample metrics:** all held-out test rows; the true positive label is membership in an injected quality interval.
- **Event hit:** any alert within a given ground-truth interval. Alerts outside the interval do not receive credit. Detection delay is first alert time minus first labeled sample time, in recorded elapsed seconds. An event hit is not continuous detection. Missed events have null delay.
- The report separately shows results by perturbation type, severity, and quality-event type. Before evaluation, the event ledger is reconciled against row labels, run IDs, recognized event types/signals/severity and exact interval boundaries; missing, duplicate or inconsistent event entries are rejected instead of silently changing the event denominator. All scored alert columns must contain complete binary values across all splits so nullable flags cannot silently change the calibration denominator. The illustrative time-series is always the first test run, not the best-performing run. Plots break the line across an irregular timestamp without deleting the first recorded observation after the gap.

## Example results — seed 2027

The frozen example compares both numeric detectors under the same 0.995 healthy-calibration score quantile. Results are computed on the held-out synthetic benchmark.

| Detector | TP | FP | TN | FN | Precision | Recall | F1 | FPR | Event hits | Median hit delay |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Global robust baseline | 0 | 99 | 7,648 | 1,108 | 0.0% | 0.0% | 0.0% | 1.28% | 0/12 | — |
| Conditioned residual | 771 | 26 | 7,721 | 337 | 96.7% | 69.6% | 80.9% | 0.34% | 12/12 | 5.5 s |
| Data-quality gate¹ | 129 | 0 | 8,855 | 16 | 100% | 89.0% | 94.2% | 0.0% | 12/12 | 0 s |

¹ The quality gate has a different target and includes all 9,000 test samples; numeric metrics exclude the 145 labeled quality-event rows, leaving 8,855 eligible samples. All four metric columns are per-sample, not per-event. Both numeric methods yielded 24 alerts out of 4,800 nominal calibration samples (0.5%).

The global baseline misses these relative perturbations under wide normal operating range. The conditioned model hits every event for this seed, but misses 337 individual fault-labeled samples and generates 26 false positives. Mild perturbations are less consistently flagged, with a median event delay of 13.5 s, versus 2.5 s for strong ones. The stuck-sensor gate misses the first four labeled samples by design. These observed failure modes are part of the benchmark, not hidden from the report.

An alternate seed is not guaranteed to hit every event: in a stress run with seed 1 and 540 samples per run, the conditioned model hit 11/12 fault events. No thresholds or hyperparameters were changed for that check.

**Do not interpret the table as evidence of real hardware performance.** The simulation equations are intentionally smooth and the feature design reflects those assumptions. The benchmark evaluates a proof of concept under these chosen synthetic conditions only.

## Generated artifacts

| File | Contents |
|---|---|
| `signals.csv` | Full synthetic source data, metadata and truth labels |
| `runs.csv` | Run-level group and seed inventory |
| `injected_events.csv` | Ground-truth intervention inventory |
| `scored_signals.csv` | Observed values, expectations, quality flags, scores and alerts |
| `event_evaluation.csv` | Explicit hit/miss and time-to-detection for every event/detector |
| `example_run.csv` | First held-out run with predictions |
| `metrics.json` | Machine-readable benchmark metrics and scope |
| `model_metadata.json` | Features, fitted coefficients, scales and thresholds |
| `dashboard.png` | Actual generated summary chart |
| `report.html` | Standalone visual/text report; image embedded |

The complete dataset and scores are generated on demand and are not committed. The `examples/` folder contains the small reference report, visualization, metrics and representative event/run evidence.

## Project structure

```text
engine_anomaly/
  synthetic.py     deterministic multi-regime signals and labels
  detectors.py     causal features, quality rules, reference models
  evaluation.py    confusion counts, per-type and per-event metrics
  report.py        plots and self-contained HTML output
  cli.py           orchestration and safe output publication
  __main__.py      module entry point
tests/
  test_benchmark.py
  test_edge_cases.py
examples/
  report.html / dashboard.png / metrics.json / event and run CSVs
requirements.txt / requirements-tested.txt
```

## Reliability regressions

The test suite covers the original deterministic benchmark plus malformed numeric/nullable values, ambiguous recorded identity/order, invalid and missing timestamp intervals, stuck detection across gaps, inconsistent event ledgers, invalid metric arrays, plot continuity, the minimum supported sample count, output symlinks and cleanup after a failed run. These checks harden the synthetic benchmark interface; they do not claim general-purpose real telemetry import support. The fixed seed-2027 confusion counts and thresholds are unchanged by this maintenance pass.

## Limitations and next steps

- Not a physics-grade simulation, calibration dataset, fault classifier or safety system. A target offset can stand in for a sensor or process change but does not identify mechanical causes.
- Synthetic trajectories and fault shapes are simple; real sensor noise, quantization, benign drift, environmental extremes, transient conditions, multi-fault overlap and missing-not-at-random data may differ substantially.
- Reference coverage is limited to the generator's behavior. Model assumptions reflect the invented data-generating process. Performance could degrade sharply on shifted regimes, different equipment or unobserved operating variables.
- The baseline is deliberately simple. More robust baselines (e.g., state-binned thresholds or forecasting) should be compared on new reference and test data—not tuned on this test set.
- EWM features use observed sample order rather than interpolation and assume approximately one-second spacing. Timestamp gaps are flagged; a production pipeline would specify gap-reset and time-weighted state semantics.
- Event-level hit rate can look high even with misses within an interval. Use per-sample metrics, false alarms, delay, severity breakdown and independent real-world validation before making any operational conclusion.
- No actual fault prediction, control, real-time integration or automated action is implemented.

**Self-directed AI-assisted demo • Synthetic data.**

