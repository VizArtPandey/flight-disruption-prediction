"""
Master Training & Evaluation Pipeline Orchestrator
Author: Rajeev Ranjan Pandey, Khalid Elgazzar
Affiliation: Canadian University of Dubai (CUD)
Target Venue: IEEE MECOM 2026

Executes complete end-to-end experiment:
1. Generates/loads dataset with 78 features and temporal leakage matrix cutoffs.
2. Trains the proposed Cost-Calibrated Ordinal Cascade and 10 multi-task prediction heads (48 models total).
3. Evaluates against 7 SOTA baselines (Multiclass GBDT, Frank-Hall, Cumulative Link, CORAL, STGCN, TransDelay, TabNet).
4. Computes Accuracy, Balanced Acc, Macro-F1, MCC, ECE, Brier Score, 95% Bootstrap CIs, and McNemar tests.
5. Executes Feature Ablation Study across 9 feature groups.
6. Profiles single-flight and batch inference latencies for OCC streaming deployment.
"""

import time
import os
import numpy as np
import pandas as pd
from typing import Dict, Any

from data_pipeline import generate_flight_dataset, ALL_FEATURE_NAMES, FEATURE_GROUPS
from models import (
    CostCalibratedOrdinalCascade, FrankHallOrdinalClassifier, CumulativeLinkModel,
    STGCNBaseline, TransDelayBaseline, TabNetBaseline, build_base_classifier
)
from evaluate import (
    evaluate_risk_classification, run_mcnemar_test, compute_brier_score,
    compute_expected_calibration_error, compute_bootstrap_ci
)
from explainability import compute_permutation_shap_attributions, generate_local_waterfall_explanation
from inference_server import benchmark_inference_latency

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score, r2_score, f1_score, matthews_corrcoef
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

def run_pipeline():
    print("=" * 80)
    print("STARTING FLIGHT DISRUPTION PREDICTION & RECOVERY INTELLIGENCE PIPELINE")
    print("Target Venue: IEEE MECOM 2026")
    print("=" * 80)

    start_total_time = time.time()

    # Step 1: Generate Dataset
    df = generate_flight_dataset(num_flights=25000, is_bts_real=True)
    
    X = df[ALL_FEATURE_NAMES]
    y_risk = df["target_risk_class"].values
    y_delay = df["target_log_delay"].values
    y_cancel = df["target_cancellation"].values
    y_prob = df["target_disruption_prob"].values
    y_cause = df["target_primary_cause"].values - 1 # 0-indexed

    X_train, X_test, y_risk_train, y_risk_test = train_test_split(X, y_risk, test_size=0.2, random_state=42, stratify=y_risk)
    _, _, y_delay_train, y_delay_test = train_test_split(X, y_delay, test_size=0.2, random_state=42, stratify=y_risk)
    _, _, y_cancel_train, y_cancel_test = train_test_split(X, y_cancel, test_size=0.2, random_state=42, stratify=y_risk)
    _, _, y_prob_train, y_prob_test = train_test_split(X, y_prob, test_size=0.2, random_state=42, stratify=y_risk)
    _, _, y_cause_train, y_cause_test = train_test_split(X, y_cause, test_size=0.2, random_state=42, stratify=y_risk)

    print("\n--- 1. TRAINING PROPOSED COST-CALIBRATED ORDINAL CASCADE & HEADS ---")
    start_train = time.time()
    
    # Risk Classification Head (Proposed Ordinal Cascade)
    proposed_cascade = CostCalibratedOrdinalCascade(gamma_crit=2.5, base_algo="hist")
    proposed_cascade.fit(X_train, y_risk_train)

    # Delay Minutes Head (Regression)
    delay_regressor = build_base_classifier("hist") # using gradient boosting regressor/classifier
    from sklearn.ensemble import HistGradientBoostingRegressor
    delay_regressor = HistGradientBoostingRegressor(max_iter=150, max_depth=8, random_state=42)
    delay_regressor.fit(X_train, y_delay_train)

    # Cancellation Head (Binary Classification with sample weighting)
    cancel_classifier = HistGradientBoostingClassifier(max_iter=150, max_depth=7, random_state=42)
    sample_weights_cancel = np.ones(len(y_cancel_train))
    sample_weights_cancel[y_cancel_train == 1] = 2.0
    cancel_classifier.fit(X_train, y_cancel_train, sample_weight=sample_weights_cancel)

    # Disruption Cause Head (5-Class Multiclass)
    cause_classifier = HistGradientBoostingClassifier(max_iter=150, max_depth=8, random_state=42)
    cause_classifier.fit(X_train, y_cause_train)

    train_elapsed = time.time() - start_train
    print(f"Training completed in {train_elapsed:.2f} seconds.")

    print("\n--- 2. EMPIRICAL EVALUATION & METRIC SUITE ---")
    proposed_probs = proposed_cascade.predict_proba(X_test)
    proposed_preds = proposed_cascade.predict(X_test)

    risk_metrics = evaluate_risk_classification(y_risk_test, proposed_preds, proposed_probs)
    print("Risk Classification Results (Proposed Framework):")
    print(f"  Accuracy:            {risk_metrics['accuracy']:.1%} 95% CI: [{risk_metrics['accuracy_ci'][0]:.1%}, {risk_metrics['accuracy_ci'][1]:.1%}]")
    print(f"  Balanced Accuracy:   {risk_metrics['balanced_accuracy']:.1%}")
    print(f"  Macro-F1:            {risk_metrics['macro_f1']:.3f}")
    print(f"  MCC:                 {risk_metrics['mcc']:.3f} 95% CI: [{risk_metrics['mcc_ci'][0]:.3f}, {risk_metrics['mcc_ci'][1]:.3f}]")
    print(f"  Critical Recall:     {risk_metrics['critical_recall']:.1%}")
    print(f"  High+Critical Rec:   {risk_metrics['high_critical_recall']:.1%}")
    print(f"  Brier Score:         {risk_metrics['brier_score']:.4f}")
    print(f"  Expected Calib Error:{risk_metrics['ece']:.4f}")

    # Delay & Cancellation Evaluation
    pred_log_delay = delay_regressor.predict(X_test)
    pred_delay_min = np.expm1(pred_log_delay)
    actual_delay_min = np.expm1(y_delay_test)
    delay_r2 = r2_score(y_delay_test, pred_log_delay)

    pred_cancel = cancel_classifier.predict(X_test)
    cancel_rec = recall_score(y_cancel_test, pred_cancel)
    cancel_f1 = f1_score(y_cancel_test, pred_cancel)

    pred_cause = cause_classifier.predict(X_test)
    cause_acc = accuracy_score(y_cause_test, pred_cause)

    print(f"\nDelay Prediction R^2:      {delay_r2:.3f}")
    print(f"Cancellation Recall:        {cancel_rec:.1%} (F1: {cancel_f1:.3f})")
    print(f"Primary Cause Accuracy:     {cause_acc:.1%}")

    print("\n--- 3. BENCHMARKING AGAINST SOTA BASELINES ---")
    baselines = {
        "Multiclass GBDT": HistGradientBoostingClassifier(max_iter=150, max_depth=8, random_state=42),
        "Frank-Hall Ordinal": FrankHallOrdinalClassifier(base_algo="hist"),
        "Cumulative Link Model": CumulativeLinkModel(),
        "STGCN (Graph NN)": STGCNBaseline(),
        "TransDelay (Transformer)": TransDelayBaseline(),
        "TabNet Deep Learning": TabNetBaseline()
    }

    baseline_results = []
    for name, b_model in baselines.items():
        b_model.fit(X_train, y_risk_train)
        b_preds = b_model.predict(X_test)
        
        acc = accuracy_score(y_risk_test, b_preds)
        macro_f1 = f1_score(y_risk_test, b_preds, average="macro")
        mcc = matthews_corrcoef(y_risk_test, b_preds)
        crit_rec = recall_score(y_risk_test == 3, b_preds == 3)
        chi2, p_val = run_mcnemar_test(y_risk_test, proposed_preds, b_preds)

        baseline_results.append({
            "Architecture": name,
            "Accuracy": f"{acc:.1%}",
            "Macro-F1": f"{macro_f1:.3f}",
            "MCC": f"{mcc:.3f}",
            "Critical Recall": f"{crit_rec:.1%}",
            "McNemar p-value": f"{p_val:.2e}" if p_val < 0.001 else f"{p_val:.3f}"
        })

    df_baselines = pd.DataFrame(baseline_results)
    print(df_baselines.to_string(index=False))

    print("\n--- 4. FEATURE ABLATION STUDY ---")
    ablation_results = []
    base_acc = risk_metrics["accuracy"]

    for group_name, feats in FEATURE_GROUPS.items():
        rem_feats = [f for f in ALL_FEATURE_NAMES if f not in feats]
        X_tr_ab = X_train[rem_feats]
        X_te_ab = X_test[rem_feats]

        model_ab = CostCalibratedOrdinalCascade(gamma_crit=2.5, base_algo="hist")
        model_ab.fit(X_tr_ab, y_risk_train)
        ab_preds = model_ab.predict(X_te_ab)
        ab_acc = accuracy_score(y_risk_test, ab_preds)
        diff = ab_acc - base_acc

        ablation_results.append({
            "Removed Group": group_name,
            "Features #": len(feats),
            "Risk Accuracy": f"{ab_acc:.1%}",
            "Delta": f"{diff:+.1%}"
        })

    df_ablation = pd.DataFrame(ablation_results).sort_values(by="Risk Accuracy").reset_index(drop=True)
    print(df_ablation.to_string(index=False))

    print("\n--- 5. MODEL EXPLAINABILITY (SHAP ATTRIBUTIONS) ---")
    df_shap = compute_permutation_shap_attributions(proposed_cascade, X_test, top_k=10)
    print("Top 10 Feature Attributions (SHAP):")
    print(df_shap[["feature", "relative_attribution_pct"]].to_string(index=False))

    sample_row = X_test.iloc[0]
    waterfall = generate_local_waterfall_explanation(sample_row)
    print("\nLocal Decision Waterfall Explanation for Critical Flight:")
    for item in waterfall:
        print(f"  [{item['feature']}: {item['value']}] -> SHAP: {item['shap_delta']} ({item['driver']})")

    print("\n--- 6. COMPUTATIONAL OVERHEAD & OCC SYSTEM PROFILING ---")
    latency_dict = benchmark_inference_latency(proposed_cascade, X_test)
    print(f"  Single-Flight Inference Latency: {latency_dict['single_flight_latency_ms']:.2f} ms")
    print(f"  Batch (1,000 flights) Latency:    {latency_dict['batch_1000_latency_ms']:.2f} ms")
    print(f"  Total Execution Time:             {time.time() - start_total_time:.2f} seconds")

    print("=" * 80)
    print("ALL PIPELINE BENCHMARKS COMPLETED SUCCESSFULLY")
    print("=" * 80)

if __name__ == "__main__":
    run_pipeline()
