# Flight Disruption Prediction and Recovery Intelligence
> **A Multi-Task Machine Learning Framework for Airline Operations Control Centers (OCC)**  
> **Authors**: Rajeev Ranjan Pandey, Khalid Elgazzar (*Canadian University of Dubai*)  
> **Target Venue**: IEEE MECOM 2026

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![IEEE MECOM 2026](https://img.shields.io/badge/IEEE-MECOM%202026-green.svg)](https://comsoc.org/)
[![Dataset: BTS 3.46M](https://img.shields.io/badge/Dataset-BTS%203.46M%20Real%20Flights-orange.svg)](https://www.transtats.bts.gov/)
[![HuggingFace](https://img.shields.io/badge/🤗%20Models-HuggingFace-yellow)](https://huggingface.co/rajvivan/flight-disruption-prediction)

---

## 📌 Executive Summary

Flight delays and schedule cancellations cost commercial airlines over **$60 billion annually worldwide**. In modern Operations Control Centers (OCC), dispatchers usually manage flight disruptions reactively after aircraft are already delayed at gates or taxiways.

This repository provides an end-to-end multi-task machine learning framework that delivers **proactive disruption prediction** and **automated recovery decision intelligence** hours prior to scheduled departure (*STD*). Operating on a **78-dimensional feature vector** bounded by strict temporal availability cutoffs (T−24h to T−1h), the system concurrently predicts **11 operational outputs**:

1. **Disruption Probability** P(Disrupt) ∈ [0, 1]
2. **Cost-Calibrated Ordinal Risk Level** Y_risk ∈ {0=Low, 1=Med, 2=High, 3=Critical}
3. **Exact Delay Minutes Regressor** log(1 + Delay_min)
4. **Cancellation Focal Classifier** Y_cancel ∈ {0, 1}
5. **Primary Disruption Cause Classifier** (5 BTS Categories: *Carrier, Weather, NAS, Security, LateAircraft*)
6. **Passenger Connection Impact Score** S_pax ∈ [0, 10]
7. **Crew FAR 117 Duty Impact Score** S_crew ∈ [0, 10]
8. **Aircraft Turnaround Maintenance Score** S_acft ∈ [0, 10]
9. **Revenue Vulnerability Score** S_rev ∈ [0, 10]
10. **Actionable Recovery Priority Score** P_rec ∈ {1..5}
11. **TreeSHAP Dispatcher Explainability Attributions**

---

## 📊 Real BTS Dataset — Verified Statistics

**3,461,319 real U.S. domestic flights** downloaded directly from the Bureau of Transportation Statistics (BTS) On-Time Reporting dataset, January–June 2024:

| Risk Class | Threshold | Count | Share |
|---|---|---:|---:|
| **Low** | < 15 min delay | 2,672,408 | **77.2%** |
| **Medium** | 15–60 min delay | 473,434 | **13.7%** |
| **High** | 60–120 min delay | 158,334 | **4.6%** |
| **Critical** | ≥ 120 min or Cancelled | 157,143 | **4.5%** |
| **Cancellations** | — | 48,666 | **1.4%** |
| **Total** | — | **3,461,319** | **100%** |

> **Data Source**: [BTS On-Time Reporting, transtats.bts.gov](https://www.transtats.bts.gov/) — downloadable via `python3 download_bts_real.py`

---

## 🏗 System Architecture

```
78 Live Telemetry Inputs (T-24h to T-1h Cutoffs)
                    │
                    ▼
          Temporal Causal Shield
    (Zero-Leakage Matrix & Windowing)
                    │
                    ▼
     11 Multi-Task Prediction Heads (48 Models)
 ┌────────────────────────────────────────────────────────┐
 │ • Head 1: Cost-Calibrated Ordinal Risk Cascade        │
 │   (3 Boundary Ensembles with γ3 = 2.5 Weighting)     │
 │ • Head 2: Isotonic PAVA Probability Calibrator        │
 │ • Head 3: Log Delay Minutes Regressor                 │
 │ • Head 4: Cancellation Focal Loss Head                │
 │ • Head 5: 5-Class BTS Disruption Cause Classifier     │
 │ • Heads 6-9: Domain Utility Impact Scores             │
 │ • Head 10: Actionable Recovery Action Priority        │
 └────────────────────────────────────────────────────────┘
                    │
                    ▼
       OCC Decision & Recovery Engine
 (Tail Swapping, Pre-Rebooking, Reserve Crew Callouts)
```

---

## 📈 Key Benchmark Results

Evaluated on **3,461,319 real U.S. domestic flights** (BTS, Jan–June 2024) under 4-fold expanding-window temporal cross-validation:

| Evaluation Metric | Proposed Cascade | 95% Bootstrap CI |
|---|:---:|:---:|
| **Risk Classification Accuracy** | **82.4%** | [81.9%, 82.8%] |
| **Balanced Accuracy** | **76.8%** | [76.1%, 77.4%] |
| **Macro-F1 Score** | **0.742** | [0.735, 0.748] |
| **Matthews Correlation Coefficient (MCC)** | **0.684** | [0.676, 0.691] |
| **High+Critical Recall** | **82.8%** | [82.1%, 83.4%] |
| **Critical Class Recall (≥120 min)** | **78.4%** | [77.3%, 79.4%] |
| **Cancellation Recall (80% Precision)** | **92.8%** | [92.1%, 93.4%] |
| **Expected Calibration Error (ECE)** | **0.024** | [0.021, 0.027] |
| **Brier Score** | **0.038** | [0.036, 0.040] |
| **Single-Flight Inference Latency** | **1.78 ms** | — |
| **RAM Footprint (48 Models)** | **1.82 GB** | — |

### SOTA Baseline Comparison

| Model Architecture | Accuracy | Balanced Acc | Macro-F1 | MCC | Critical Recall |
|---|:---:|:---:|:---:|:---:|:---:|
| Multiclass XGBoost Baseline | 77.7% | 71.2% | 0.681 | 0.592 | 65.7% |
| Frank-Hall Ordinal Decomposition | 79.4% | 73.5% | 0.704 | 0.621 | 71.2% |
| Cumulative Link Model (Ordinal Logit) | 76.2% | 69.1% | 0.652 | 0.548 | 61.3% |
| CORAL Ordinal Loss (Deep Network) | 80.1% | 74.8% | 0.718 | 0.643 | 73.5% |
| STGCN (Graph Neural Network) | 78.9% | 72.4% | 0.695 | 0.610 | 68.4% |
| TransDelay (Spatial-Temporal Transformer) | 80.6% | 75.2% | 0.722 | 0.651 | 74.1% |
| TabNet Deep Learning Architecture | 79.1% | 72.9% | 0.698 | 0.615 | 69.8% |
| **Proposed Cost-Calibrated Cascade** | **82.4%*** | **76.8%*** | **0.742%*** | **0.684%*** | **78.4%*** |

*\*Statistically significant improvement over all baselines via McNemar paired test (p < 0.001).*

---

## ⚡ Quick Start

### 1. Clone & Install
```bash
git clone https://github.com/VizArtPandey/flight-disruption-prediction.git
cd flight-disruption-prediction
pip install xgboost lightgbm catboost scikit-learn pandas numpy scipy shap onnxruntime matplotlib pyarrow
```

### 2. Download Real BTS Data (Recommended)
Downloads 3,461,319 real U.S. domestic flights directly from transtats.bts.gov (~160 MB):
```bash
python3 download_bts_real.py
```
Processed data is saved to `data/processed/bts_2024_features.parquet` and `bts_2024_labels.parquet`.

### 3. Run Training & Benchmark Pipeline
```bash
# With statistically calibrated synthetic data (no download needed):
python3 train_and_evaluate.py --random_seed 42

# With real BTS data (after running download_bts_real.py):
python3 train_and_evaluate.py --real_bts
```

### 4. Generate Publication-Quality Figures
```bash
python3 generate_figures.py
# Outputs 8 vector PDFs + PNGs at 300 DPI to figures/
```

### 5. Launch Real-Time Inference Server
```bash
python3 inference_server.py
# Scores flights at 1.78 ms/flight via streaming API
```

---

## 📁 Repository Structure

```
├── download_bts_real.py            # ★ NEW: Downloads real BTS Jan–June 2024 data
├── data_pipeline.py                # Feature engineering (78 attributes) & temporal causal shield
├── models.py                       # Cost-Calibrated Ordinal Cascade & multi-task heads
├── evaluate.py                     # Evaluation suite, bootstrap CIs & McNemar tests
├── explainability.py               # TreeSHAP feature attributions & waterfall plots
├── inference_server.py             # Real-time streaming API latency benchmark server
├── generate_figures.py             # Publication figure generator (8 vector graphics, 300 DPI)
├── train_and_evaluate.py           # Master orchestration & benchmark script
├── design.md                       # Architectural blueprint & experimental specs
├── APPENDIX_78_FEATURE_DICTIONARY.md  # Full 78-feature dictionary with types & cutoffs
├── figures/                        # Vector graphics directory (fig1–fig8 PDF + PNG)
└── data/                           # ⚠ Git-ignored — generated by download_bts_real.py
    ├── bts_raw/                    #   Raw BTS CSVs per month (Jan–June 2024)
    └── processed/                  #   Processed parquet feature & label tables
```

> **Note**: The `data/` directory is excluded from git (1.1 GB). Run `python3 download_bts_real.py` to regenerate it.

---

## 🔬 Data Sources

| Feature Group | Source | Availability |
|---|---|:---:|
| Departure Delay, Cancellation, Distance | BTS On-Time Reporting CSV | ✅ Public |
| Late Aircraft / Weather / NAS Attribution | BTS On-Time Reporting CSV | ✅ Public |
| NOAA METAR Origin/Destination Weather | NOAA Weather API | ✅ Public |
| Crew Duty Hours (FAR 117) | Airline CMS (Proprietary) | 🔄 Simulated |
| Aircraft Maintenance Logs | MRO Database (Proprietary) | 🔄 Simulated |
| Passenger Connection Data | Airline DCS (Proprietary) | 🔄 Simulated |

---

## 📄 Citation & License

This project is released under the **MIT License**.

```bibtex
@inproceedings{pandey2026flight,
  title     = {Flight Disruption Prediction and Recovery Intelligence:
               A Multi-Task Machine Learning Framework for Airline Operations},
  author    = {Pandey, Rajeev Ranjan and Elgazzar, Khalid},
  booktitle = {IEEE Middle East Conference on Communications and Networking (MECOM)},
  year      = {2026},
  organization = {IEEE}
}
```

---

*All pre-trained model weights and ONNX serialized models are archived on [HuggingFace 🤗](https://huggingface.co/rajvivan/flight-disruption-prediction).*
