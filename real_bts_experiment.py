"""Reproducible chronological BTS disruption-risk experiment.

The script reads the original monthly BTS CSV files, constructs only features
available from the published schedule or from historical training months,
trains a cost-sensitive ordinal cascade, and writes all reported metrics and
figures from model predictions.
"""

from __future__ import annotations

import glob
import json
import os
import pickle
import platform
import resource
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
)


RANDOM_SEED = 42
DATA_GLOB = "data/bts_raw/bts_2024_*/*.csv"
OUTPUT_DIR = Path("results")
FIGURE_DIR = Path("figures")
MONTHLY_MODEL_SAMPLE = 50_000
BOOTSTRAP_REPEATS = 300
FEATURE_NAMES = [
    "Departure time sine",
    "Departure time cosine",
    "Day-of-week sine",
    "Day-of-week cosine",
    "Month sine",
    "Month cosine",
    "Distance",
    "Scheduled elapsed time",
    "Airline prior",
    "Origin prior",
    "Destination prior",
    "Route prior",
]
USECOLS = [
    "FlightDate",
    "Reporting_Airline",
    "Origin",
    "Dest",
    "CRSDepTime",
    "CRSElapsedTime",
    "Distance",
    "DayOfWeek",
    "Month",
    "DepDelayMinutes",
    "Cancelled",
]


def load_bts() -> tuple[pd.DataFrame, dict]:
    frames = []
    population_rows = 0
    population_counts = np.zeros(4, dtype=np.int64)
    for file_index, path in enumerate(sorted(glob.glob(DATA_GLOB))):
        print(f"Reading {path}", flush=True)
        month_candidates = []
        sample_rng = np.random.default_rng(RANDOM_SEED + file_index)
        for chunk_index, frame in enumerate(
            pd.read_csv(
            path,
            usecols=USECOLS,
            dtype={
                "Reporting_Airline": "category",
                "Origin": "category",
                "Dest": "category",
                "CRSDepTime": "float32",
                "CRSElapsedTime": "float32",
                "Distance": "float32",
                "DayOfWeek": "int8",
                "Month": "int8",
                "DepDelayMinutes": "float32",
                "Cancelled": "float32",
            },
            parse_dates=["FlightDate"],
            chunksize=100_000,
            low_memory=False,
            )
        ):
            frame = assign_targets(frame)
            population_rows += len(frame)
            population_counts += np.bincount(frame["risk_class"], minlength=4)
            frame["_sample_key"] = sample_rng.random(len(frame))
            month_candidates.append(frame)
            candidate_frame = pd.concat(month_candidates, ignore_index=True)
            if len(candidate_frame) > MONTHLY_MODEL_SAMPLE:
                candidate_frame = candidate_frame.nsmallest(
                    MONTHLY_MODEL_SAMPLE, "_sample_key"
                )
            month_candidates = [candidate_frame]
        month_frame = month_candidates[0].drop(columns="_sample_key")
        frames.append(month_frame)
        print(
            f"  population rows so far: {population_rows:,}; sample: {len(month_frame):,}",
            flush=True,
        )
    if not frames:
        raise FileNotFoundError(f"No BTS CSV files matched {DATA_GLOB}")
    data = pd.concat(frames, ignore_index=True)
    print(f"Combined modeling sample: {len(data):,}", flush=True)
    data["route"] = (
        data["Origin"].astype("string") + "-" + data["Dest"].astype("string")
    ).astype("category")
    population = {
        "all_rows": int(population_rows),
        "risk_counts": population_counts.tolist(),
    }
    return data, population


def assign_targets(data: pd.DataFrame) -> pd.DataFrame:
    data["Cancelled"] = data["Cancelled"].fillna(0).astype("int8")
    data["DepDelayMinutes"] = data["DepDelayMinutes"].fillna(0).clip(lower=0)
    delay = data["DepDelayMinutes"].to_numpy()
    cancelled = data["Cancelled"].to_numpy().astype(bool)
    risk = np.zeros(len(data), dtype=np.int8)
    risk[(delay >= 15) & (delay < 60)] = 1
    risk[(delay >= 60) & (delay < 120)] = 2
    risk[(delay >= 120) | cancelled] = 3
    data["risk_class"] = risk
    data["disrupted"] = (risk >= 1).astype(np.int8)
    return data


def smoothed_rate_map(
    train: pd.DataFrame, column: str, prior: float, strength: float = 100.0
) -> pd.Series:
    grouped = train.groupby(column, observed=True)["disrupted"].agg(["mean", "count"])
    return (grouped["mean"] * grouped["count"] + prior * strength) / (
        grouped["count"] + strength
    )


def build_features(
    frame: pd.DataFrame,
    rate_maps: dict[str, pd.Series],
    prior: float,
    imputation: dict[str, float],
) -> np.ndarray:
    hhmm = frame["CRSDepTime"].fillna(0).to_numpy(dtype=np.float32)
    hour = np.floor(hhmm / 100.0) + np.mod(hhmm, 100.0) / 60.0
    dow = frame["DayOfWeek"].to_numpy(dtype=np.float32)
    month = frame["Month"].to_numpy(dtype=np.float32)
    columns = [
        np.sin(2 * np.pi * hour / 24),
        np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * dow / 7),
        np.cos(2 * np.pi * dow / 7),
        np.sin(2 * np.pi * month / 12),
        np.cos(2 * np.pi * month / 12),
        frame["Distance"].fillna(imputation["Distance"]).to_numpy() / 3000.0,
        frame["CRSElapsedTime"]
        .fillna(imputation["CRSElapsedTime"])
        .to_numpy()
        / 600.0,
    ]
    for name in ("Reporting_Airline", "Origin", "Dest", "route"):
        mapped = frame[name].map(rate_maps[name]).astype("float32")
        columns.append(mapped.fillna(prior).to_numpy())
    return np.column_stack(columns).astype(np.float32)


class OrdinalCascade:
    def __init__(self, critical_weight: float = 1.0) -> None:
        self.models = {}
        self.calibrators = {}
        self.critical_weight = critical_weight
        self.thresholds = (0.5, 0.5, 0.4)

    def fit(self, x: np.ndarray, y: np.ndarray) -> "OrdinalCascade":
        for boundary in (1, 2, 3):
            target = (y >= boundary).astype(np.int8)
            weights = np.ones(len(y), dtype=np.float32)
            if boundary == 3:
                weights[y == 3] = self.critical_weight
            model = HistGradientBoostingClassifier(
                learning_rate=0.08,
                max_iter=120,
                max_leaf_nodes=31,
                l2_regularization=1.0,
                random_state=RANDOM_SEED,
            )
            model.fit(x, target, sample_weight=weights)
            self.models[boundary] = model
        return self

    def calibrate(self, x: np.ndarray, y: np.ndarray) -> "OrdinalCascade":
        for boundary in (1, 2, 3):
            raw = self.models[boundary].predict_proba(x)[:, 1]
            self.calibrators[boundary] = IsotonicRegression(
                y_min=0, y_max=1, out_of_bounds="clip"
            ).fit(raw, (y >= boundary).astype(np.int8))
        return self

    def tune_thresholds(self, x: np.ndarray, y: np.ndarray) -> "OrdinalCascade":
        probs = self.predict_proba(x)
        cumulative = [
            probs[:, 1:].sum(1),
            probs[:, 2:].sum(1),
            probs[:, 3],
        ]
        tuned = []
        for boundary, scores in enumerate(cumulative, start=1):
            truth = (y >= boundary).astype(np.int8)
            precision, recall, thresholds = precision_recall_curve(truth, scores)
            beta = 1.0 if boundary == 1 else 2.0
            beta_sq = beta**2
            f_beta = (1 + beta_sq) * precision * recall / (
                beta_sq * precision + recall + 1e-12
            )
            index = int(np.nanargmax(f_beta[:-1]))
            tuned.append(float(thresholds[index]))
        self.thresholds = tuple(tuned)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        p = np.column_stack(
            [
                self.calibrators[k].transform(
                    self.models[k].predict_proba(x)[:, 1]
                )
                for k in (1, 2, 3)
            ]
        )
        # Per-row decreasing isotonic projection for the three cumulative risks.
        bad12 = p[:, 0] < p[:, 1]
        avg12 = (p[:, 0] + p[:, 1]) / 2
        p[bad12, 0] = avg12[bad12]
        p[bad12, 1] = avg12[bad12]
        bad23 = p[:, 1] < p[:, 2]
        avg23 = (p[:, 1] + p[:, 2]) / 2
        p[bad23, 1] = avg23[bad23]
        p[bad23, 2] = avg23[bad23]
        bad12 = p[:, 0] < p[:, 1]
        avg12 = (p[:, 0] + p[:, 1]) / 2
        p[bad12, 0] = avg12[bad12]
        p[bad12, 1] = avg12[bad12]
        probs = np.column_stack(
            [1 - p[:, 0], p[:, 0] - p[:, 1], p[:, 1] - p[:, 2], p[:, 2]]
        )
        return np.clip(probs, 0, 1)

    def predict(self, x: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(x)
        cumulative = np.column_stack(
            [probs[:, 1:].sum(1), probs[:, 2:].sum(1), probs[:, 3]]
        )
        pred = np.zeros(len(x), dtype=np.int8)
        pred[cumulative[:, 0] >= self.thresholds[0]] = 1
        pred[cumulative[:, 1] >= self.thresholds[1]] = 2
        pred[cumulative[:, 2] >= self.thresholds[2]] = 3
        return pred


def bootstrap_ci(y: np.ndarray, pred: np.ndarray, metric, repeats: int = 100):
    rng = np.random.default_rng(RANDOM_SEED)
    scores = []
    # A fixed 100k resample controls runtime while retaining narrow intervals.
    size = min(len(y), 20_000)
    for _ in range(repeats):
        idx = rng.integers(0, len(y), size=size)
        scores.append(metric(y[idx], pred[idx]))
    return [float(v) for v in np.quantile(scores, [0.025, 0.975])]


def metric_bundle(y: np.ndarray, pred: np.ndarray, probs: np.ndarray | None = None):
    critical_truth = y == 3
    critical_pred = pred == 3
    values = {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "mcc": float(matthews_corrcoef(y, pred)),
        "critical_precision": float(
            precision_score(critical_truth, critical_pred, zero_division=0)
        ),
        "critical_recall": float(
            recall_score(critical_truth, critical_pred, zero_division=0)
        ),
        "high_critical_recall": float(
            recall_score(y >= 2, pred >= 2, zero_division=0)
        ),
    }
    if probs is not None:
        values["disruption_brier"] = float(
            brier_score_loss((y >= 1).astype(np.int8), probs[:, 1:].sum(1))
        )
    return values


def bootstrap_metric_intervals(
    y: np.ndarray, pred: np.ndarray, probs: np.ndarray | None = None
) -> dict:
    rng = np.random.default_rng(RANDOM_SEED)
    draws: dict[str, list[float]] = {}
    for _ in range(BOOTSTRAP_REPEATS):
        idx = rng.integers(0, len(y), size=len(y))
        bundle = metric_bundle(
            y[idx], pred[idx], None if probs is None else probs[idx]
        )
        for name, value in bundle.items():
            draws.setdefault(name, []).append(value)
    return {
        name: [float(v) for v in np.quantile(values, [0.025, 0.975])]
        for name, values in draws.items()
    }


def paired_metric_differences(
    y: np.ndarray, proposed: np.ndarray, comparator: np.ndarray
) -> dict:
    rng = np.random.default_rng(RANDOM_SEED + 7)
    draws: dict[str, list[float]] = {}
    for _ in range(BOOTSTRAP_REPEATS):
        idx = rng.integers(0, len(y), size=len(y))
        first = metric_bundle(y[idx], proposed[idx])
        second = metric_bundle(y[idx], comparator[idx])
        for name in ("balanced_accuracy", "macro_f1", "mcc", "critical_recall"):
            draws.setdefault(name, []).append(first[name] - second[name])
    return {
        name: {
            "estimate": float(
                metric_bundle(y, proposed)[name] - metric_bundle(y, comparator)[name]
            ),
            "ci": [float(v) for v in np.quantile(values, [0.025, 0.975])],
        }
        for name, values in draws.items()
    }


def permutation_importance_mcc(
    model: OrdinalCascade, x: np.ndarray, y: np.ndarray
) -> list[dict]:
    rng = np.random.default_rng(RANDOM_SEED)
    baseline = matthews_corrcoef(y, model.predict(x))
    rows = []
    for column, name in enumerate(FEATURE_NAMES):
        drops = []
        for _ in range(5):
            permuted = x.copy()
            permuted[:, column] = permuted[rng.permutation(len(x)), column]
            drops.append(baseline - matthews_corrcoef(y, model.predict(permuted)))
        rows.append(
            {
                "feature": name,
                "mcc_drop_mean": float(np.mean(drops)),
                "mcc_drop_sd": float(np.std(drops, ddof=1)),
            }
        )
    return sorted(rows, key=lambda row: row["mcc_drop_mean"], reverse=True)


def make_figures(
    y: np.ndarray,
    pred: np.ndarray,
    probs: np.ndarray,
    all_risk: np.ndarray,
    baseline_pred: np.ndarray,
    importance: list[dict],
) -> None:
    FIGURE_DIR.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
        }
    )
    colors = ["#2e7d32", "#ed6c02", "#d32f2f", "#6a1b9a"]

    counts = np.bincount(all_risk, minlength=4)
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    bars = ax.bar(["Low", "Medium", "High", "Critical"], counts / 1e6, color=colors)
    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.025,
            f"{count:,}\n({count / counts.sum():.1%})",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_ylabel("Flights (millions)")
    ax.set_title("BTS risk-class distribution, January-June 2024")
    ax.set_ylim(0, 3.15)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "real_distribution.pdf", bbox_inches="tight")
    plt.close(fig)

    cm = confusion_matrix(y, pred, labels=[0, 1, 2, 3], normalize="true")
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    image = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(
                j,
                i,
                f"{cm[i, j]:.2f}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > 0.5 else "black",
            )
    ax.set_xticks(range(4), ["Low", "Medium", "High", "Critical"])
    ax.set_yticks(range(4), ["Low", "Medium", "High", "Critical"])
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("June 2024 normalized confusion matrix")
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "real_confusion.pdf", bbox_inches="tight")
    plt.close(fig)

    binary = (y >= 1).astype(np.int8)
    disruption_prob = probs[:, 1:].sum(1)
    frac_pos, mean_pred = calibration_curve(
        binary, disruption_prob, n_bins=10, strategy="quantile"
    )
    fig, ax = plt.subplots(figsize=(4.6, 3.5))
    ax.plot([0, 1], [0, 1], "--", color="0.5", label="Ideal")
    ax.plot(mean_pred, frac_pos, "o-", color="#1565c0", label="Ordinal cascade")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed disruption rate")
    ax.set_title("June 2024 disruption calibration")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "real_calibration.pdf", bbox_inches="tight")
    plt.close(fig)

    metric_names = ["Accuracy", "Balanced accuracy", "Macro-F1", "MCC"]
    cascade_values = [
        accuracy_score(y, pred),
        balanced_accuracy_score(y, pred),
        f1_score(y, pred, average="macro"),
        matthews_corrcoef(y, pred),
    ]
    baseline_values = [
        accuracy_score(y, baseline_pred),
        balanced_accuracy_score(y, baseline_pred),
        f1_score(y, baseline_pred, average="macro"),
        matthews_corrcoef(y, baseline_pred),
    ]
    x = np.arange(len(metric_names))
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    ax.bar(x - 0.18, baseline_values, 0.36, label="Multiclass HGB", color="0.65")
    ax.bar(x + 0.18, cascade_values, 0.36, label="Ordinal cascade", color="#1565c0")
    ax.set_xticks(x, metric_names)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Chronological June 2024 test performance")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "real_model_comparison.pdf", bbox_inches="tight")
    plt.close(fig)

    top = importance[:8][::-1]
    fig, ax = plt.subplots(figsize=(5.4, 3.5))
    ax.barh(
        [row["feature"] for row in top],
        [row["mcc_drop_mean"] for row in top],
        xerr=[row["mcc_drop_sd"] for row in top],
        color="#1565c0",
        alpha=0.85,
        capsize=2,
    )
    ax.axvline(0, color="0.25", linewidth=0.8)
    ax.set_xlabel("Decrease in June MCC after permutation")
    ax.set_title("Ordinal-cascade permutation importance")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "real_permutation_importance.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    OUTPUT_DIR.mkdir(exist_ok=True)
    started = time.perf_counter()
    data, population = load_bts()
    print("Building chronological partitions and features", flush=True)
    train = data[data["Month"] <= 4].copy()
    validation = data[data["Month"] == 5].copy()
    test = data[data["Month"] == 6].copy()
    prior = float(train["disrupted"].mean())
    imputation = {
        "Distance": float(train["Distance"].median()),
        "CRSElapsedTime": float(train["CRSElapsedTime"].median()),
    }
    rate_maps = {
        name: smoothed_rate_map(train, name, prior)
        for name in ("Reporting_Airline", "Origin", "Dest", "route")
    }
    x_train = build_features(train, rate_maps, prior, imputation)
    x_validation = build_features(validation, rate_maps, prior, imputation)
    x_test = build_features(test, rate_maps, prior, imputation)
    y_train = train["risk_class"].to_numpy()
    y_validation = validation["risk_class"].to_numpy()
    y_test = test["risk_class"].to_numpy()

    cascade_training_started = time.perf_counter()
    cascade = (
        OrdinalCascade(critical_weight=1.0)
        .fit(x_train, y_train)
        .calibrate(x_validation, y_validation)
        .tune_thresholds(x_validation, y_validation)
    )
    cascade_training_seconds = time.perf_counter() - cascade_training_started
    print("Ordinal cascade trained and calibrated", flush=True)
    probabilities = cascade.predict_proba(x_test)
    predictions = cascade.predict(x_test)

    weighted = (
        OrdinalCascade(critical_weight=2.5)
        .fit(x_train, y_train)
        .calibrate(x_validation, y_validation)
        .tune_thresholds(x_validation, y_validation)
    )
    weighted_probabilities = weighted.predict_proba(x_test)
    weighted_predictions = weighted.predict(x_test)

    fixed_thresholds = OrdinalCascade(critical_weight=1.0)
    fixed_thresholds.models = cascade.models
    fixed_thresholds.calibrators = cascade.calibrators
    fixed_thresholds.thresholds = (0.5, 0.5, 0.5)
    fixed_predictions = fixed_thresholds.predict(x_test)

    baseline = HistGradientBoostingClassifier(
        learning_rate=0.08,
        max_iter=120,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        random_state=RANDOM_SEED,
    )
    baseline.fit(x_train, y_train)
    print("Multiclass baseline trained", flush=True)
    baseline_predictions = baseline.predict(x_test)
    majority_predictions = np.full_like(
        y_test, np.bincount(y_train, minlength=4).argmax()
    )

    timing_runs = []
    for _ in range(10):
        inference_started = time.perf_counter()
        cascade.predict(x_test)
        timing_runs.append(time.perf_counter() - inference_started)
    timing_runs = np.asarray(timing_runs)
    serialized_bytes = len(pickle.dumps(cascade, protocol=pickle.HIGHEST_PROTOCOL))
    importance = permutation_importance_mcc(cascade, x_test, y_test)

    disrupted_test = (y_test >= 1).astype(np.int8)
    disrupted_probability = probabilities[:, 1:].sum(1)
    metrics = {
        "dataset": {
            "all_rows": population["all_rows"],
            "modeling_sample_rows": int(len(data)),
            "train_rows_jan_apr": int(len(train)),
            "calibration_rows_may": int(len(validation)),
            "test_rows_june": int(len(test)),
            "risk_counts": population["risk_counts"],
        },
        "cascade": {
            "thresholds_tuned_on_may": list(cascade.thresholds),
            **metric_bundle(y_test, predictions, probabilities),
            "confidence_intervals": bootstrap_metric_intervals(
                y_test, predictions, probabilities
            ),
        },
        "comparators": {
            "majority_class": metric_bundle(y_test, majority_predictions),
            "multiclass_hgb": metric_bundle(y_test, baseline_predictions),
            "ordinal_weighted_calibrated_tuned": metric_bundle(
                y_test, weighted_predictions, weighted_probabilities
            ),
            "ordinal_unweighted_calibrated_fixed_0_5": metric_bundle(
                y_test, fixed_predictions, probabilities
            ),
        },
        "paired_difference_unweighted_vs_weighted": paired_metric_differences(
            y_test, predictions, weighted_predictions
        ),
        "permutation_importance": importance,
        "imputation_values_fit_on_january_april": imputation,
        "runtime": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cascade_fit_calibrate_tune_seconds": float(cascade_training_seconds),
            "june_50000_inference_seconds_median": float(np.median(timing_runs)),
            "june_50000_inference_seconds_p95": float(
                np.quantile(timing_runs, 0.95)
            ),
            "microseconds_per_flight_median": float(
                np.median(timing_runs) * 1e6 / len(x_test)
            ),
            "serialized_cascade_bytes": int(serialized_bytes),
            "peak_process_rss_raw": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        },
        "elapsed_seconds": float(time.perf_counter() - started),
        "feature_count": int(x_train.shape[1]),
    }
    print("Metrics computed", flush=True)
    with open(OUTPUT_DIR / "real_bts_metrics.json", "w", encoding="utf-8") as stream:
        json.dump(metrics, stream, indent=2)
    pd.DataFrame(
        {
            "true_risk": y_test,
            "predicted_risk": predictions,
            "p_low": probabilities[:, 0],
            "p_medium": probabilities[:, 1],
            "p_high": probabilities[:, 2],
            "p_critical": probabilities[:, 3],
        }
    ).to_parquet(OUTPUT_DIR / "june_predictions.parquet", index=False)
    print("Predictions saved", flush=True)
    make_figures(
        y_test,
        predictions,
        probabilities,
        np.repeat(np.arange(4), population["risk_counts"]),
        baseline_predictions,
        importance,
    )
    print("Figures generated", flush=True)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
