"""Figures drawn only from fields written in results.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODEL_ORDER = ("origin_hour_rate", "logistic_schedule", "hgb_schedule", "hgb_inbound")
MODEL_LABELS = {
    "origin_hour_rate": "Origin-hour rate",
    "logistic_schedule": "Logistic schedule",
    "hgb_schedule": "Boosting, schedule",
    "hgb_inbound": "Boosting, inbound",
}
COLORS = {
    "origin_hour_rate": "#4C78A8",
    "logistic_schedule": "#F58518",
    "hgb_schedule": "#54A24B",
    "hgb_inbound": "#E45756",
}


def _err(point: float | None, interval: list[float] | None) -> list[float] | None:
    if point is None or not interval or interval[0] is None or interval[1] is None:
        return None
    low = max(0.0, point - interval[0])
    high = max(0.0, interval[1] - point)
    return [low, high]


def _grouped_bars(ax, labels, series, ylabel, title, ylim):
    x = np.arange(len(labels))
    width = 0.18
    for index, (name, values, errors) in enumerate(series):
        offset = (index - (len(series) - 1) / 2) * width
        ax.bar(
            x + offset,
            values,
            width=width,
            color=COLORS[name],
            label=MODEL_LABELS[name],
            yerr=errors,
            capsize=3,
        )
    ax.set_xticks(x, labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(*ylim)
    ax.legend(frameon=False, fontsize=8)


def plot_results(results_path: Path, fig_dir: Path) -> None:
    results = json.loads(Path(results_path).read_text(encoding="utf-8"))
    fig_dir.mkdir(parents=True, exist_ok=True)
    _mechanism(results, fig_dir / "fig1_inbound_delay_bins.png")
    _flight_auc(results, fig_dir / "fig2_flight_level_auc.png")
    _airport_ap(results, fig_dir / "fig3_airport_day_ap.png")
    _calibration(results, fig_dir / "fig4_airport_day_calibration.png")


def _mechanism(results: dict, path: Path) -> None:
    months = ("2023-01", "2023-07")
    bins = [row["bin"] for row in results["mechanism"]["2023-01"]["inbound_delay_bins"]]
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    x = np.arange(len(bins))
    width = 0.36
    for index, month in enumerate(months):
        rows = results["mechanism"][month]["inbound_delay_bins"]
        rates = [0 if row["outbound_delay_rate"] is None else row["outbound_delay_rate"] for row in rows]
        ax.bar(x + (index - 0.5) * width, rates, width=width, label=month)
    ax.set_xticks(x, bins, rotation=15)
    ax.set_ylabel("Outbound departure-delay rate")
    ax.set_xlabel("Observed inbound arrival delay (minutes)")
    ax.set_title("Operated turns: outbound delay rate by inbound delay")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _panel_values(block: dict, key: str, ci_key: str):
    values = []
    errors = [[], []]
    for name in MODEL_ORDER:
        point = block["flight"][name][key]
        values.append(0.0 if point is None else point)
        interval = _err(point, block["flight"][name].get(ci_key))
        if interval is None:
            errors[0].append(0.0)
            errors[1].append(0.0)
        else:
            errors[0].append(interval[0])
            errors[1].append(interval[1])
    return values, errors


def _flight_auc(results: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.2), sharey=True)
    panels = (
        (axes[0], results["temporal_holdout_january"], "Late January holdout"),
        (axes[1], results["external_july"], "July, trained on January"),
    )
    for ax, block, title in panels:
        values, errors = _panel_values(block, "roc_auc", "roc_auc_ci95")
        ax.bar(np.arange(len(MODEL_ORDER)), values, color=[COLORS[name] for name in MODEL_ORDER], yerr=errors, capsize=3)
        ax.axhline(0.5, color="#888888", linewidth=0.8, linestyle="--")
        ax.set_xticks(np.arange(len(MODEL_ORDER)), [MODEL_LABELS[name] for name in MODEL_ORDER], rotation=20, ha="right")
        ax.set_title(title)
        ax.set_ylim(0.45, max(0.85, max(values) + 0.05))
    axes[0].set_ylabel("ROC-AUC")
    fig.suptitle("Flight-level ranking, day-cluster 95% intervals")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _airport_ap(results: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.2), sharey=True)
    panels = (
        (axes[0], results["temporal_holdout_january"], "Late January holdout"),
        (axes[1], results["external_july"], "July, trained on January"),
    )
    for ax, block, title in panels:
        values = []
        errors = [[], []]
        for name in MODEL_ORDER:
            point = block["airport_day"][name]["average_precision_event_0_25"]
            values.append(0.0 if point is None else point)
            interval = _err(point, block["airport_day"][name].get("average_precision_event_0_25_ci95"))
            if interval is None:
                errors[0].append(0.0)
                errors[1].append(0.0)
            else:
                errors[0].append(interval[0])
                errors[1].append(interval[1])
        prevalence = block["airport_day"]["origin_hour_rate"]["event_rate_at_0_25"] or 0
        ax.bar(np.arange(len(MODEL_ORDER)), values, color=[COLORS[name] for name in MODEL_ORDER], yerr=errors, capsize=3)
        ax.axhline(prevalence, color="#888888", linewidth=0.8, linestyle="--")
        ax.set_xticks(np.arange(len(MODEL_ORDER)), [MODEL_LABELS[name] for name in MODEL_ORDER], rotation=20, ha="right")
        ax.set_title(title)
        ax.set_ylim(0, max(0.6, max(values) + 0.08))
    axes[0].set_ylabel("Average precision for a delay rate ≥ 0.25")
    fig.suptitle("Airport-day alert ranking")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _calibration(results: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.2), sharey=True)
    panels = (
        (axes[0], results["temporal_holdout_january"], "Late January holdout"),
        (axes[1], results["external_july"], "July, trained on January"),
    )
    for ax, block, title in panels:
        bins = block["airport_day"]["hgb_inbound"]["calibration_bins"]
        if not bins:
            ax.set_title(title + " (no bins)")
            continue
        pred = [row["predicted_mean"] for row in bins]
        real = [row["realized_mean"] for row in bins]
        ax.plot(pred, real, marker="o", color=COLORS["hgb_inbound"], label="Inbound model")
        sched = block["airport_day"]["hgb_schedule"]["calibration_bins"]
        if sched:
            ax.plot(
                [row["predicted_mean"] for row in sched],
                [row["realized_mean"] for row in sched],
                marker="s",
                color=COLORS["hgb_schedule"],
                label="Schedule model",
            )
        limit = max(pred + real + [0.2])
        ax.plot([0, limit], [0, limit], color="#888888", linewidth=0.8, linestyle="--")
        ax.set_title(title)
        ax.set_xlabel("Mean predicted delay rate")
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Mean realized delay rate")
    fig.suptitle("Airport-day calibration")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
