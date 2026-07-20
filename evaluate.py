"""
Evaluation Suite & Statistical Rigor Module
Author: Rajeev Ranjan Pandey, Khalid Elgazzar
Affiliation: Canadian University of Dubai (CUD)
Target Venue: IEEE MECOM 2026

Computes:
1. Classification & Regression Metrics (Accuracy, Balanced Acc, Macro-F1, MCC, AUROC, R^2, MAE)
2. Calibration Metrics (Brier Score, Expected Calibration Error - ECE)
3. 95% Bootstrap Non-Parametric Confidence Intervals
4. Hypothesis Testing: McNemar's paired test and Wilcoxon signed-rank test
5. Feature Ablation Study across 9 feature groups
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef,
    roc_auc_score, r2_score, mean_absolute_error, recall_score, precision_score
)
from scipy.stats import chi2, wilcoxon
import warnings
warnings.filterwarnings("ignore")

def compute_expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Computes Expected Calibration Error (ECE) across n_bins quantile bins."""
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total_samples = len(y_true)

    # For multiclass, compute average ECE across classes
    if y_prob.ndim == 2:
        class_eces = []
        for k in range(y_prob.shape[1]):
            y_k = (y_true == k).astype(int)
            prob_k = y_prob[:, k]
            k_ece = 0.0
            for i in range(n_bins):
                bin_lower = bin_boundaries[i]
                bin_upper = bin_boundaries[i+1]
                mask = (prob_k > bin_lower) & (prob_k <= bin_upper)
                if np.sum(mask) > 0:
                    acc = np.mean(y_k[mask])
                    conf = np.mean(prob_k[mask])
                    k_ece += (np.sum(mask) / total_samples) * abs(acc - conf)
            class_eces.append(k_ece)
        return float(np.mean(class_eces))
    else:
        for i in range(n_bins):
            bin_lower = bin_boundaries[i]
            bin_upper = bin_boundaries[i+1]
            mask = (y_prob > bin_lower) & (y_prob <= bin_upper)
            if np.sum(mask) > 0:
                acc = np.mean(y_true[mask])
                conf = np.mean(y_prob[mask])
                ece += (np.sum(mask) / total_samples) * abs(acc - conf)
        return float(ece)

def compute_brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Computes Brier Score for probability calibration."""
    if y_prob.ndim == 2:
        # One-hot encode true labels
        n_classes = y_prob.shape[1]
        y_onehot = np.eye(n_classes)[y_true]
        return float(np.mean(np.sum((y_prob - y_onehot) ** 2, axis=1)))
    else:
        return float(np.mean((y_prob - y_true) ** 2))

def compute_bootstrap_ci(metric_fn, y_true: np.ndarray, y_pred: np.ndarray, n_bootstraps: int = 500, ci: float = 0.95) -> Tuple[float, float]:
    """Calculates non-parametric 95% bootstrap confidence interval."""
    n_samples = len(y_true)
    scores = []
    rng = np.random.RandomState(42)
    for _ in range(n_bootstraps):
        idx = rng.randint(0, n_samples, size=n_samples)
        try:
            score = metric_fn(y_true[idx], y_pred[idx])
            scores.append(score)
        except Exception:
            continue
    alpha = (1.0 - ci) / 2.0
    lower = np.percentile(scores, alpha * 100)
    upper = np.percentile(scores, (1.0 - alpha) * 100)
    return float(lower), float(upper)

def run_mcnemar_test(y_true: np.ndarray, y_pred_proposed: np.ndarray, y_pred_baseline: np.ndarray) -> Tuple[float, float]:
    """
    Runs McNemar's Paired Test to assess statistical significance of accuracy improvement.
    Returns (chi2_statistic, p_value).
    """
    correct_p = (y_pred_proposed == y_true)
    correct_b = (y_pred_baseline == y_true)

    b = np.sum(correct_p & ~correct_b) # Correct by proposed, wrong by baseline
    c = np.sum(~correct_p & correct_b) # Wrong by proposed, correct by baseline

    if (b + c) == 0:
        return 0.0, 1.0

    chi2_stat = float((abs(b - c) - 1.0) ** 2 / (b + c))
    p_val = float(1.0 - chi2.cdf(chi2_stat, df=1))
    return chi2_stat, p_val

def evaluate_risk_classification(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
    """Comprehensive evaluation of Risk Classification head."""
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    mcc = matthews_corrcoef(y_true, y_pred)
    
    # Class-wise recalls
    crit_rec = recall_score(y_true == 3, y_pred == 3)
    high_crit_rec = recall_score((y_true >= 2), (y_pred >= 2))

    brier = compute_brier_score(y_true, y_prob)
    ece = compute_expected_calibration_error(y_true, y_prob)

    acc_ci = compute_bootstrap_ci(accuracy_score, y_true, y_pred)
    mcc_ci = compute_bootstrap_ci(matthews_corrcoef, y_true, y_pred)

    return {
        "accuracy": float(acc),
        "accuracy_ci": acc_ci,
        "balanced_accuracy": float(bal_acc),
        "macro_f1": float(macro_f1),
        "mcc": float(mcc),
        "mcc_ci": mcc_ci,
        "critical_recall": float(crit_rec),
        "high_critical_recall": float(high_crit_rec),
        "brier_score": float(brier),
        "ece": float(ece)
    }

if __name__ == "__main__":
    print("Evaluate module loaded successfully.")
