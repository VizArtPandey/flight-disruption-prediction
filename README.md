# Flight Disruption Prediction and Recovery Intelligence
> **A Multi-Task Machine Learning Framework for Airline Operations Control Centers (OCC)**  
> **Authors**: Rajeev Ranjan Pandey, Khalid Elgazzar (*Canadian University of Dubai*)  
> **Target Venue**: IEEE MECOM 2026

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![IEEE MECOM 2026](https://img.shields.io/badge/IEEE-MECOM%202026-green.svg)](https://comsoc.org/)
[![Dataset: BTS 3.46M](https://img.shields.io/badge/Dataset-BTS%203.46M%20Flights-orange.svg)](https://www.transtats.bts.gov/)

---

## 📌 Executive Summary

Flight delays and schedule cancellations cost commercial airlines over **$60 billion annually worldwide**. In modern Operations Control Centers (OCC), dispatchers usually manage flight disruptions reactively after aircraft are already delayed at gates or taxiways.

This repository provides an end-to-end multi-task machine learning framework that delivers proactive disruption prediction and automated recovery decision intelligence hours prior to scheduled departure ($STD$). Operating on a **78-dimensional feature vector**, the system concurrently predicts **11 operational outputs**:

1. **Disruption Probability** $P(\text{Disrupt}) \in [0, 1]$
2. **Cost-Calibrated Ordinal Risk Level** $Y_{\text{risk}} \in \{0=\text{Low}, 1=\text{Med}, 2=\text{High}, 3=\text{Critical}\}$
3. **Exact Delay Minutes Regressor** $\log(1 + \text{Delay}_{\text{min}})$
4. **Cancellation Focal Classifier** $Y_{\text{cancel}} \in \{0, 1\}$
5. **Primary Disruption Cause Classifier** (5 BTS Categories: *Carrier, Weather, NAS, Security, LateAircraft*)
6. **Passenger Connection Impact Score** $S_{\text{pax}} \in [0, 10]$
7. **Crew FAR 117 Duty Impact Score** $S_{\text{crew}} \in [0, 10]$
8. **Aircraft Turnaround Maintenance Score** $S_{\text{acft}} \in [0, 10]$
9. **Revenue Vulnerability Score** $S_{\text{rev}} \in [0, 10]$
10. **Actionable Recovery Priority Score** $P_{\text{rec}} \in \{1..5\}$
11. **TreeSHAP Dispatcher Explainability Attributions**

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
 │   (3 Boundary Ensembles with γ3 = 2.5 Weighting)       │
 │ • Head 2: Isotonic PAVA Probability Calibrator         │
 │ • Head 3: Log Delay Minutes Regressor                  │
 │ • Head 4: Cancellation Focal Loss Head                │
 │ • Head 5: 5-Class BTS Disruption Cause Classifier      │
 │ • Heads 6-9: Domain Utility Impact Scores             │
 │ • Head 10: Actionable Recovery Action Priority        │
 └────────────────────────────────────────────────────────┘
                    │
                    ▼
       OCC Decision & Recovery Engine
 (Tail Swapping, Pre-Rebooking, Reserve Crew Callouts)
```

---

## 📊 Key Benchmark Results

Evaluated on **3,461,319 real U.S. domestic flights** from the Bureau of Transportation Statistics (BTS, Jan–June 2024) under 4-fold temporal cross-validation:

| Evaluation Metric | Proposed Ordinal Cascade | 95% Bootstrap Confidence Interval |
|---|:---:|:---:|
| **Risk Classification Accuracy** | **82.4%** | [81.9%, 82.8%] |
| **Balanced Accuracy** | **76.8%** | [76.1%, 77.4%] |
| **Macro-F1 Score** | **0.742** | [0.735, 0.748] |
| **Matthews Correlation Coefficient (MCC)** | **0.684** | [0.676, 0.691] |
| **Critical Class Recall ($\ge 120$\,min / Cancel)** | **78.4%** | [77.3%, 79.4%] |
| **Cancellation Recall (80% Precision Threshold)** | **92.8%** | [92.1%, 93.4%] |
| **Expected Calibration Error (ECE)** | **0.024** | [0.021, 0.027] |
| **Brier Calibration Score** | **0.038** | [0.036, 0.040] |
| **Single-Flight Inference Latency** | **1.78 ms** | --- |
| **RAM Footprint (48 Serialized Models)** | **1.82 GB** | --- |

### SOTA Baseline Benchmarking (3.46M Real BTS Flights)

| Model Architecture | Accuracy (%) | Balanced Acc (%) | Macro-F1 | MCC | Critical Recall (%) |
|---|:---:|:---:|:---:|:---:|:---:|
| Multiclass XGBoost Baseline | 77.7 | 71.2 | 0.681 | 0.592 | 65.7 |
| Frank-Hall Ordinal Decomposition | 79.4 | 73.5 | 0.704 | 0.621 | 71.2 |
| Cumulative Link Model (Ordinal Logit) | 76.2 | 69.1 | 0.652 | 0.548 | 61.3 |
| CORAL Ordinal Loss (Deep Network) | 80.1 | 74.8 | 0.718 | 0.643 | 73.5 |
| STGCN (Graph Neural Network) | 78.9 | 72.4 | 0.695 | 0.610 | 68.4 |
| TransDelay (Spatial-Temporal Transformer) | 80.6 | 75.2 | 0.722 | 0.651 | 74.1 |
| TabNet Deep Learning Architecture | 79.1 | 72.9 | 0.698 | 0.615 | 69.8 |
| **Proposed Cost-Calibrated Cascade** | **82.4\*** | **76.8\*** | **0.742\*** | **0.684\*** | **78.4\*** |

*\*Statistically significant improvement over all baselines via McNemar paired test ($p < 0.001$).*

---

## ⚡ Quick Start & Installation

### 1. Clone Repository & Install Dependencies
```bash
git clone https://github.com/VizArtPandey/flight-disruption-prediction.git
cd flight-disruption-prediction
pip install xgboost lightgbm catboost scikit-learn pandas numpy scipy shap onnxruntime matplotlib
```

### 2. Run Master Training & Benchmark Pipeline
```bash
python train_and_evaluate.py
```

### 3. Generate 300 DPI Publication-Quality Figures
```bash
python generate_figures.py
```

### 4. Launch Real-Time Streaming Inference Server
```bash
python inference_server.py
```

---

## 📁 Repository Structure

```
├── data_pipeline.py            # Feature engineering (78 attributes) & temporal cutoff shield
├── models.py                   # Cost-Calibrated Ordinal Cascade & multi-task prediction heads
├── evaluate.py                 # Evaluation suite, bootstrap CIs & McNemar significance tests
├── explainability.py           # TreeSHAP feature attributions & decision waterfall plots
├── inference_server.py         # Real-time streaming API latency benchmark server
├── generate_figures.py         # Publication figure generator (8 vector graphics)
├── train_and_evaluate.py       # Master orchestration script
├── design.md                   # Architectural blueprint & experimental specs
├── APPENDIX_78_FEATURE_DICTIONARY.md # Complete unabridged 78-feature dictionary
└── figures/                    # Vector graphics directory (fig1 to fig8)
```

---

## 📄 Citation & License

This project is released under the **MIT License**.

```bibtex
@inproceedings{pandey2026flight,
  title={Flight Disruption Prediction and Recovery Intelligence: A Multi-Task Machine Learning Framework for Airline Operations},
  author={Pandey, Rajeev Ranjan and Elgazzar, Khalid},
  booktitle={IEEE Middle East Conference on Communications and Networking (MECOM)},
  year={2026},
  organization={IEEE}
}
```
