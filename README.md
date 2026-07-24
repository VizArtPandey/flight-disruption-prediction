# Flight Disruption Prediction and Recovery Intelligence

## A Multi-Task Machine Learning Framework for Airline Operations

This repository contains the reproducible artifacts for an IEEE-format study of
flight-disruption early warning using the U.S. Bureau of Transportation
Statistics On-Time Performance data for January-June 2024.

## Validated scope

- Population: 3,461,319 real U.S. domestic flight records.
- Modeling sample: 300,000 flights, sampled deterministically at 50,000 per
  month.
- Training: January-April (200,000 flights).
- Calibration and threshold selection: May (50,000 flights).
- Held-out test: June (50,000 flights).
- Inputs: 12 schedule-derived and historical-rate features.
- Models: a three-boundary calibrated ordinal cascade, weighted and
  fixed-threshold ordinal ablations, a multiclass histogram-gradient-boosting
  comparator, and a majority-class baseline.

The multi-task framework defines outputs for ordinal risk, delay and
cancellation, passenger and crew impact, aircraft and revenue exposure,
uncertainty, and recovery support. The public BTS experiment validates the
ordinal-risk head only. The paper does not claim that schedule data alone
provide a production OCC recovery system; the measured recall/precision
trade-off identifies the additional airline feeds and task-specific labels
required for deployment.

## Reproduce the results

The original monthly BTS CSV files must be present under
`data/bts_raw/bts_2024_MM/`.

```bash
python3 -m venv venv
venv/bin/pip install -r requirements.txt
MPLCONFIGDIR=tmp/matplotlib venv/bin/python real_bts_experiment.py
MPLCONFIGDIR=tmp/matplotlib venv/bin/python generate_additional_figures.py
```

The experiment writes:

- `results/real_bts_metrics.json`: machine-readable reported results;
- `results/june_predictions.parquet`: held-out predictions;
- `figures/real_*.pdf`: figures generated directly from data and predictions.

## Build the paper

Compile `Flight Disruption Prediction and Recovery Intelligence.tex` with an
IEEEtran-compatible LaTeX engine. The verified PDF is available at:

`output/pdf/Flight_Disruption_Prediction_and_Recovery_Intelligence_IEEE.pdf`

## Principal held-out result

The multiclass comparator obtains 73.8% accuracy but only 0.08% Critical
recall. The May-tuned ordinal early-warning operating point obtains 89.1%
Critical recall and 93.4% High-or-Critical recall, but only 5.5% Critical
precision.
This demonstrates both the weakness of accuracy under imbalance and the
limitations of schedule-only predictors.
