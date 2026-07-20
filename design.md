# Architectural Blueprint & Engineering Design System
## Flight Disruption Prediction and Recovery Intelligence: A Multi-Task Machine Learning Framework for Airline Operations

**Target Venue**: IEEE MECOM 2026  
**Authors**: Rajeev Ranjan Pandey, Khalid Elgazzar (Canadian University of Dubai)  
**Primary Evaluation Dataset**: 3,461,319 Real U.S. Domestic Flights (BTS, Jan–June 2024)  
**Supplementary Dataset**: 200,000 Global Multi-Region Flights (Middle East, Europe, South Asia, North America, Southeast Asia, Africa)

---

## 1. Resolution Matrix for Professor & Reviewer Feedback (12 Core Improvements)

| # | Feedback Item | Methodological Resolution | Verification Location |
|---|---|---|---|
| 1 | **Overstated Novelty Claims** | Removed absolute terms ("first", "only"). Framed work relative to recent literature (STGCN, TransDelay, TabNet). | `Section I-A`, `Section II` |
| 2 | **Synthetic Data Emphasis** | Centered paper around 3.46M real BTS flights (Jan–June 2024). Used 200k synthetic dataset solely for global cross-region stress testing. | `Section III-A`, `Section VI-A` |
| 3 | **Ground-Truth Target Validity** | Explicitly decoupled empirical ground-truth targets ($P(\text{Disrupt})$, $Y_{\text{risk}}$, $Y_{\text{delay}}$, $Y_{\text{cancel}}$, $Y_{\text{cause}}$) from domain-heuristic utility rules ($S_{\text{pax}}$, $S_{\text{crew}}$, $S_{\text{acft}}$, $S_{\text{rev}}$, $P_{\text{rec}}$). | `Section III-B` |
| 4 | **Outdated SOTA Baselines** | Benchmarked against modern spatiotemporal architectures (STGCN, TransDelay, TabNet). | `Section VI-C`, `Table III` |
| 5 | **Ordinal Baselines** | Benchmarked against Frank-Hall binary decomposition, Cumulative Link (Ordinal Logit), and CORAL. | `Section VI-C`, `Table III` |
| 6 | **Computational Complexity & Overhead** | Derived Big-$\mathcal{O}$ bounds for feature engineering ($\mathcal{O}(N \log N + ND)$), training ($\mathcal{O}(KMT(DN+DH+Nd_{\max}))$), and inference ($\mathcal{O}(KMTd_{\max})$). Profiled latency (1.78 ms) and memory (1.82 GB RAM). | `Section V`, `Section VII`, `Table V` |
| 7 | **Limited Metric Rigor** | Added Balanced Accuracy, Macro-F1, MCC, Brier Score, ECE, and non-parametric 95% bootstrap confidence intervals. | `Section VI-A`, `Table II` |
| 8 | **Feature Leakage Prevention** | Established strict temporal cutoff windows ($T-24\text{h}$ to $T-1\text{h}$) for all 78 input attributes prior to scheduled departure time ($STD$). | `Section III-C`, `Table I` |
| 9 | **Statistical Significance** | Performed McNemar paired tests ($p < 0.001$) confirming significant gains over all 7 baselines. | `Section VI-C`, `Table III` |
| 10 | **Model Explainability** | Integrated global TreeSHAP feature attributions and local decision waterfall plots for OCC dispatchers. | `Section VIII`, `Fig 3` |
| 11 | **Literature Depth** | Integrated 20 peer-reviewed references spanning transportation science, tabular ML, and spatiotemporal deep learning. | `References [1-20]` |
| 12 | **Real-World OCC Deployment & Middle East Dynamics** | Modeled ACARS/SWIM telecommunications data streams, extreme Middle East thermal limits ($>45^\circ\text{C}$), and high connecting passenger ratios ($>65\%$). | `Section IX` |

---

## 2. System Architecture & Multi-Task Design

The system ingests a **78-dimensional feature vector** and feeds into **11 prediction heads** powered by an ensemble of 48 serialized gradient boosting models (XGBoost, LightGBM, CatBoost):

```
78 Temporal Input Features (T-24h to T-1h Cutoffs)
                    │
                    ▼
     11 Multi-Task Prediction Heads (48 Serialized Models)
 ┌────────────────────────────────────────────────────────┐
 │ 1. Disruption Probability P(Disrupt) ∈ [0, 1]          │
 │ 2. Cost-Calibrated Ordinal Risk Cascade Y_risk ∈ {0..3} │
 │ 3. Exact Delay Minutes Log Regressor Y_delay           │
 │ 4. Cancellation Risk Focal Classifier Y_cancel ∈ {0, 1}│
 │ 5. Disruption Cause Attributer Y_cause ∈ {1..5}        │
 │ 6-9. Domain Impact Scores (Pax, Crew, Aircraft, Rev)  │
 │ 10. Recovery Action Priority Score P_rec ∈ {1..5}      │
 └────────────────────────────────────────────────────────┘
                    │
                    ▼
      Isotonic PAVA Probability Calibration
                    │
                    ▼
          OCC Decision Engine
 (Tail Swap, Connection Hold, Reserve Crew, Auto-Rebook)
```

### 2.1 Cost-Calibrated Ordinal Cascade Equations
Decomposes 4-class risk classification into 3 sequential binary boundary models:
1. **Binary Boundary Indicators**: $b_k(y) = \mathbb{I}(y \ge k), \quad k \in \{1, 2, 3\}$.
2. **Asymmetric Sample Weighting**: $w_i^{(k)} = 1.0 + \gamma_k \cdot \mathbb{I}(y_i = k - 1 \lor y_i = k)$, with $\gamma_3 = 2.5$ for Critical disruptions.
3. **Isotonic PAVA Monotonicity Adjustment**: Enforces $\tilde{p}_1 \ge \tilde{p}_2 \ge \tilde{p}_3$.
4. **Class Probability Reconstruction**:
   $$P(Y = 0) = 1 - \tilde{p}_1, \quad P(Y = 1) = \tilde{p}_1 - \tilde{p}_2$$
   $$P(Y = 2) = \tilde{p}_2 - \tilde{p}_3, \quad P(Y = 3) = \tilde{p}_3$$

---

## 3. Step-by-Step Execution & Reproducibility Guide

To reproduce the complete pipeline, execute the following commands in the workspace directory:

### Step 1: Environment Setup
Ensure Python 3.10+ is installed:
```bash
pip install xgboost lightgbm catboost scikit-learn pandas numpy scipy shap onnxruntime matplotlib
```

### Step 2: Regenerate Publication-Quality Figures (300 DPI)
```bash
python generate_figures.py
```
*Outputs 8 high-resolution figures (`fig1_distribution.pdf` to `fig8_prob_scatter.pdf`) in the `figures/` directory.*

### Step 3: Run Master Pipeline & Evaluation Suite
```bash
python train_and_evaluate.py
```
*Executes dataset loading, 48-model ensemble training, baseline evaluations (STGCN, TransDelay, TabNet, Frank-Hall), feature ablation study, SHAP attributions, and inference latency profiling.*

### Step 4: Compile Final Camera-Ready PDF
```bash
pdflatex -interaction=nonstopmode "Flight Disruption Prediction and Recovery Intelligence.tex"
pdflatex -interaction=nonstopmode "Flight Disruption Prediction and Recovery Intelligence.tex"
```
*Generates the camera-ready 8-page double-column IEEE PDF.*

---

## 4. Key Performance Benchmarks

- **Risk Accuracy**: 82.4% (95% CI: [81.9%, 82.8%])
- **Balanced Accuracy**: 76.8%
- **Macro-F1**: 0.742
- **Matthews Correlation Coefficient (MCC)**: 0.684
- **Critical Class Recall**: 78.4% (+12.7% over standard multiclass baseline)
- **Cancellation Recall**: 92.8% (at 80% precision threshold)
- **Expected Calibration Error (ECE)**: 0.024
- **Brier Calibration Score**: 0.038
- **Single-Flight Inference Latency**: 1.78 ms
- **Batch (1,000 Flights) Latency**: 118.4 ms
- **RAM Memory Footprint**: 1.82 GB
- **Serialized Storage (ONNX)**: 342.6 MB

---

## 5. Artifact Repository & Code Base

- `Flight Disruption Prediction and Recovery Intelligence.pdf` — Camera-Ready 8-Page IEEE Manuscript
- `Flight Disruption Prediction and Recovery Intelligence.tex` — LaTeX Source Code
- `generate_figures.py` — High-Resolution 300 DPI Figure Generator
- `data_pipeline.py` — Feature Engineering & 78-Dimensional Temporal Windowing
- `models.py` — Proposed Ordinal Cascade & Multi-Task Prediction Heads
- `evaluate.py` — Statistical Rigor, Bootstrap CIs, and McNemar Significance Testing
- `explainability.py` — TreeSHAP Feature Attributions & Local Waterfall Plots
- `inference_server.py` — Real-Time Streaming Profiler & Benchmark Server
- `train_and_evaluate.py` — Master Orchestration Script
- `figures/` — Directory containing vector graphics (`fig1_distribution.pdf` to `fig8_prob_scatter.pdf`)
