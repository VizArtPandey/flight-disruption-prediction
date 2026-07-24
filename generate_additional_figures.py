"""Generate additional paper figures from saved June predictions.

No metric values are hard-coded. The script reads the experiment artifact
written by real_bts_experiment.py.
"""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import precision_recall_curve


FIGURE_DIR = Path("figures")
PREDICTION_FILE = Path("results/june_predictions.parquet")
METRICS_FILE = Path("results/real_bts_metrics.json")


def selected_critical_threshold() -> float:
    with METRICS_FILE.open(encoding="utf-8") as stream:
        return float(json.load(stream)["cascade"]["thresholds_tuned_on_may"][2])


def critical_precision_recall(predictions: pd.DataFrame) -> None:
    truth = (predictions["true_risk"].to_numpy() == 3).astype(int)
    score = predictions["p_critical"].to_numpy()
    precision, recall, thresholds = precision_recall_curve(truth, score)

    fig, ax = plt.subplots(figsize=(4.8, 3.5))
    ax.plot(recall, precision, color="#1565c0", linewidth=1.8)
    selected = selected_critical_threshold()
    selected_prediction = score >= selected
    selected_recall = (selected_prediction & (truth == 1)).sum() / (truth == 1).sum()
    selected_precision = (selected_prediction & (truth == 1)).sum() / max(
        selected_prediction.sum(), 1
    )
    ax.scatter(
        [selected_recall],
        [selected_precision],
        color="#c62828",
        s=40,
        zorder=3,
        label=f"May-selected threshold ({selected:.3f})",
    )
    ax.axhline(truth.mean(), color="0.5", linestyle="--", label="June prevalence")
    ax.set(
        xlabel="Critical recall",
        ylabel="Critical precision",
        title="June Critical-class precision-recall curve",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "real_critical_pr.pdf", bbox_inches="tight")
    plt.close(fig)


def threshold_tradeoff(predictions: pd.DataFrame) -> None:
    truth = predictions["true_risk"].to_numpy() == 3
    score = predictions["p_critical"].to_numpy()
    thresholds = np.linspace(float(score.min()), float(score.max()), 120)
    precision_values = []
    recall_values = []
    alert_rates = []
    for threshold in thresholds:
        predicted = score >= threshold
        true_positive = np.sum(predicted & truth)
        precision_values.append(true_positive / max(np.sum(predicted), 1))
        recall_values.append(true_positive / max(np.sum(truth), 1))
        alert_rates.append(np.mean(predicted))

    fig, ax = plt.subplots(figsize=(5.0, 3.5))
    ax.plot(thresholds, recall_values, label="Critical recall", color="#1565c0")
    ax.plot(thresholds, precision_values, label="Critical precision", color="#2e7d32")
    ax.plot(thresholds, alert_rates, label="Alert rate", color="#ed6c02")
    ax.axvline(
        selected_critical_threshold(),
        color="#c62828",
        linestyle="--",
        label="May-selected",
    )
    ax.set(
        xlabel="Critical probability threshold",
        ylabel="Rate",
        title="June threshold sensitivity",
        ylim=(0, 1),
    )
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "real_threshold_sensitivity.pdf", bbox_inches="tight")
    plt.close(fig)


def experiment_flow() -> None:
    fig, ax = plt.subplots(figsize=(10.8, 2.9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    boxes = [
        (0.025, "1", "SOURCE", "BTS monthly CSVs\n3,461,319 population rows"),
        (0.225, "2", "SAMPLE", "Seeded monthly sample\n300,000 modeling rows"),
        (0.425, "3", "TRAIN", "January-April\n200,000 flights"),
        (0.625, "4", "DEVELOP", "May calibration and\nthreshold selection"),
        (0.825, "5", "TEST", "June held-out test\nmetrics and figures"),
    ]
    for x, step, heading, body in boxes:
        ax.add_patch(
            plt.Rectangle(
                (x, 0.30),
                0.15,
                0.42,
                facecolor="#f7f9fa",
                edgecolor="#263238",
                linewidth=1.1,
            )
        )
        ax.add_patch(
            plt.Rectangle(
                (x, 0.62),
                0.15,
                0.10,
                facecolor="#dde6ea",
                edgecolor="#263238",
                linewidth=1.1,
            )
        )
        ax.text(x + 0.017, 0.67, step, ha="center", va="center", fontsize=8, fontweight="bold")
        ax.text(x + 0.082, 0.67, heading, ha="center", va="center", fontsize=8, fontweight="bold")
        ax.text(x + 0.075, 0.45, body, ha="center", va="center", fontsize=8.3)
    for x in (0.175, 0.375, 0.575, 0.775):
        ax.annotate(
            "",
            xy=(x + 0.045, 0.51),
            xytext=(x + 0.005, 0.51),
            arrowprops=dict(arrowstyle="-|>", color="#263238", linewidth=1.2),
        )
    ax.text(
        0.5,
        0.13,
        "Temporal control: historical priors stop at April; May selects calibration/thresholds; June labels are opened after scoring.",
        ha="center",
        fontsize=8.5,
        color="#37474f",
    )
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "experiment_flow.pdf", bbox_inches="tight")
    plt.close(fig)


def multitask_occ_architecture() -> None:
    fig, ax = plt.subplots(figsize=(11.4, 5.9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    def box(x, y, w, h, text, color="#f7f9fa", edge="#263238", fontsize=8.2):
        patch = plt.Rectangle(
            (x, y), w, h, facecolor=color, edgecolor=edge, linewidth=1.15
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize)

    # Four aligned engineering stages. One connector per stage prevents crossings.
    stage_x = [0.025, 0.235, 0.455, 0.815]
    stage_w = [0.165, 0.175, 0.305, 0.16]
    headings = ["A. INPUT CONTRACT", "B. TEMPORAL CONTROL", "C. MULTI-TASK OUTPUT CONTRACT", "D. RECOVERY CONTROL"]
    for x, w, heading in zip(stage_x, stage_w, headings):
        ax.add_patch(plt.Rectangle((x, 0.85), w, 0.08, facecolor="#dde6ea",
                                   edgecolor="#263238", linewidth=1.15))
        ax.text(x + w / 2, 0.89, heading, ha="center", va="center",
                fontsize=8, fontweight="bold")

    box(0.025, 0.22, 0.165, 0.60,
        "Validated public inputs\nSchedule\nHistorical priors\n\nDeployment inputs\nAircraft rotation\nWeather / airport state\nCrew / maintenance\nPassenger connections")
    box(0.235, 0.22, 0.175, 0.60,
        "As-of timestamp joins\n\nPrediction horizons\n$T-24$ h / $T-6$ h\n$T-2$ h / $T-1$ h\n\nFreshness checks\nMissing-feed mask\nFeature versioning")

    # Task container and non-overlapping internal rows.
    ax.add_patch(plt.Rectangle((0.455, 0.22), 0.305, 0.60, facecolor="#ffffff",
                               edgecolor="#263238", linewidth=1.15))
    task_rows = [
        (0.690, "TASK 1  Ordinal disruption risk", "#e2f0d9", "#2e7d32"),
        (0.582, "TASK 2  Delay minutes and cancellation", "#fce4d6", "#c65911"),
        (0.474, "TASK 3  Passenger and crew impact", "#fce4d6", "#c65911"),
        (0.366, "TASK 4  Aircraft and revenue exposure", "#fce4d6", "#c65911"),
        (0.258, "SUPPORT  Calibration and explanations", "#edf0f2", "#607d8b"),
    ]
    for y, text, color, edge in task_rows:
        box(0.475, y, 0.265, 0.085, text, color=color, edge=edge, fontsize=7.8)

    box(0.815, 0.22, 0.16, 0.60,
        "Ranked operational attention\n\nResource-feasibility checks\n\nConstrained recovery optimizer\n\nHuman authorization\n\nOutcome and override logging",
        fontsize=7.5)

    for left, right in ((0.190, 0.235), (0.410, 0.455), (0.760, 0.815)):
        ax.annotate("", xy=(right - 0.004, 0.52), xytext=(left + 0.004, 0.52),
                    arrowprops=dict(arrowstyle="-|>", linewidth=1.3, color="#263238"))

    # Evidence legend uses the exact terminology adopted in the manuscript.
    ax.add_patch(plt.Rectangle((0.285, 0.075), 0.018, 0.025, facecolor="#e2f0d9",
                               edgecolor="#2e7d32", linewidth=1))
    ax.text(0.310, 0.087, "Green = validated in this study", va="center", fontsize=8)
    ax.add_patch(plt.Rectangle((0.535, 0.075), 0.018, 0.025, facecolor="#fce4d6",
                               edgecolor="#c65911", linewidth=1))
    ax.text(
        0.560, 0.087,
        "Orange = multi-task extensions requiring task-specific airline ground truth",
        va="center", fontsize=8,
    )
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "multitask_occ_architecture.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURE_DIR.mkdir(exist_ok=True)
    predictions = pd.read_parquet(PREDICTION_FILE)
    critical_precision_recall(predictions)
    threshold_tradeoff(predictions)
    experiment_flow()
    multitask_occ_architecture()


if __name__ == "__main__":
    main()
