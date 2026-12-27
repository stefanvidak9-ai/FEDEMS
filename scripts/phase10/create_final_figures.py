"""Create final Phase 10 figures from tracked Phase 9 result tables and logs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import TypedDict, cast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
PHASE9 = ROOT / "docs" / "phase9"
BLOCK3 = PHASE9 / "block3"
FORECASTING = PHASE9 / "forecasting"
PHYSICAL = BLOCK3 / "physical_campaign_20261221"
FIGURES = ROOT / "docs" / "phase10" / "figures"

SEED_RUNS = {
    42: "block3-b5-extension-50round-seed42",
    43: "block3-b7-seed43",
    44: "block3-b7-seed44",
}
SEED_COLORS = {42: "#2563eb", 43: "#059669", 44: "#d97706"}


class BuildingMetric(TypedDict):
    building_id: int
    mae_kwh_day: float


class SeedMetric(TypedDict):
    seed: int
    mae_kwh_day: float
    rmse_kwh_day: float
    r2: float
    per_building: list[BuildingMetric]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def read_round_metrics(path: Path) -> dict[int, dict[str, float]]:
    with path.open(encoding="utf-8") as source:
        return {
            int(record["round"]): {
                key: float(record["global_validation"][key])
                for key in (
                    "global_val_mae_kwh_day",
                    "global_val_rmse_kwh_day",
                )
            }
            for record in map(json.loads, source)
        }


def load_seed_metrics() -> list[SeedMetric]:
    path = BLOCK3 / "fedavg_three_seed_test_metrics.json"
    return cast(list[SeedMetric], json.loads(path.read_text(encoding="utf-8")))


def save_figure(figure: plt.Figure, filename: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / filename, dpi=220, bbox_inches="tight")
    plt.close(figure)


def create_pooled_comparison() -> None:
    rows = {
        row["method"]: row
        for row in read_csv(PHYSICAL / "prediction_accuracy_comparison.csv")
    }
    methods = (
        ("persistence", "Persistence", "#64748b"),
        ("centralized_cnn", "Centralized CNN", "#94a3b8"),
        ("local_only_cnn", "Local-only CNN", "#94a3b8"),
        ("local_fedavg", "Local FedAvg", "#2563eb"),
        ("physical_fedavg", "Physical FedAvg", "#059669"),
    )
    metrics = (
        ("mae_kwh_day", "MAE (kWh/day)"),
        ("rmse_kwh_day", "RMSE (kWh/day)"),
        ("r2", "R²"),
    )
    figure, axes = plt.subplots(1, 3, figsize=(14, 5))
    labels = [label for _, label, _ in methods]

    for axis, (metric, title) in zip(axes, metrics, strict=True):
        values = [float(rows[key][metric]) for key, _, _ in methods]
        colors = [color for _, _, color in methods]
        bars = axis.barh(labels, values, color=colors)
        axis.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
        axis.set_title(title)
        axis.grid(axis="x", alpha=0.2)
        axis.set_axisbelow(True)

    axes[0].invert_yaxis()
    figure.suptitle("Four-building frozen-test prediction performance")
    figure.text(
        0.5,
        0.01,
        "180 targets, 2022-11-07 to 2022-12-21. "
        "FedAvg values are three-seed means; historical single-run "
        "comparisons use unequal training budgets.",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.06, 1, 0.94))
    save_figure(figure, "four_building_prediction_metrics.png")


def create_per_building_comparison(seed_metrics: list[SeedMetric]) -> None:
    rows = read_csv(FORECASTING / "per_building_metrics_complete.csv")
    method_labels = {
        "persistence": "Persistence",
        "weekly_seasonal_naive": "Weekly seasonal naive",
        "centralized_cnn": "Centralized CNN",
        "local_only_cnn": "Local-only CNN",
    }
    values = {
        label: {
            int(row["building_id"]): float(row["mae_kwh_day"])
            for row in rows
            if row["method"] == method
        }
        for method, label in method_labels.items()
    }

    by_building = {
        record["building_id"]: []
        for record in seed_metrics[0]["per_building"]
    }
    for seed in seed_metrics:
        for record in seed["per_building"]:
            by_building[record["building_id"]].append(record["mae_kwh_day"])
    values["Local FedAvg, 3-seed mean"] = {
        building_id: float(np.mean(seed_values))
        for building_id, seed_values in by_building.items()
    }

    buildings = (6479, 6480, 6481, 6482)
    labels = list(values)
    positions = np.arange(len(buildings))
    width = 0.15
    figure, axis = plt.subplots(figsize=(12, 6))
    palette = ("#64748b", "#cbd5e1", "#94a3b8", "#475569", "#2563eb")

    for index, label in enumerate(labels):
        axis.bar(
            positions + (index - (len(labels) - 1) / 2) * width,
            [values[label][building_id] for building_id in buildings],
            width,
            label=label,
            color=palette[index],
        )

    axis.set_xticks(positions, [str(building_id) for building_id in buildings])
    axis.set_xlabel("Building ID")
    axis.set_ylabel("Test MAE (kWh/day)")
    axis.set_title("Per-building test MAE by forecasting method")
    axis.legend(ncols=2)
    axis.grid(axis="y", alpha=0.2)
    axis.set_axisbelow(True)
    figure.text(
        0.5,
        0.01,
        "FedAvg bars are the mean of seeds 42, 43, and 44. "
        "All methods use the same 45 test dates per building.",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    save_figure(figure, "per_building_test_mae.png")


def create_seed_variability(seed_metrics: list[SeedMetric]) -> None:
    metrics = (
        ("mae_kwh_day", "Test MAE (kWh/day)"),
        ("rmse_kwh_day", "Test RMSE (kWh/day)"),
        ("r2", "Test R²"),
    )
    seeds = [int(record["seed"]) for record in seed_metrics]
    figure, axes = plt.subplots(1, 3, figsize=(12, 4))

    for axis, (metric, title) in zip(axes, metrics, strict=True):
        values = np.asarray(
            [float(record[metric]) for record in seed_metrics], dtype=float
        )
        mean = float(values.mean())
        standard_deviation = float(values.std(ddof=0))
        axis.bar(
            [str(seed) for seed in seeds],
            values,
            color=[SEED_COLORS[seed] for seed in seeds],
        )
        axis.axhline(mean, color="#111827", linewidth=1.2, label="Mean")
        axis.fill_between(
            [-0.5, len(seeds) - 0.5],
            [mean - standard_deviation] * 2,
            [mean + standard_deviation] * 2,
            color="#94a3b8",
            alpha=0.25,
            label="Mean ± population SD",
        )
        axis.set_title(title)
        axis.set_xlabel("Random seed")
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
        axis.legend(fontsize=7)

    figure.suptitle("Local FedAvg test performance across three seeds")
    figure.text(
        0.5,
        0.01,
        "Source: tracked validation-selected local FedAvg checkpoints; "
        "180 frozen-test targets per seed.",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.05, 1, 0.92))
    save_figure(figure, "fedavg_seed_variability.png")


def create_validation_convergence() -> None:
    figure, axes = plt.subplots(1, 2, figsize=(14, 5))
    for seed, run_name in SEED_RUNS.items():
        local_path = (
            BLOCK3 / "evidence" / "local_runs" / run_name / "round_metrics.jsonl"
        )
        physical_path = (
            PHYSICAL
            / "evidence"
            / f"block3-b7-physical-seed{seed}"
            / "round_metrics.jsonl"
        )
        series = (
            ("Local", read_round_metrics(local_path), "--"),
            ("Physical", read_round_metrics(physical_path), "-"),
        )

        for deployment, records, line_style in series:
            rounds = sorted(records)
            for axis, metric, ylabel in zip(
                axes,
                ("global_val_mae_kwh_day", "global_val_rmse_kwh_day"),
                ("Validation MAE (kWh/day)", "Validation RMSE (kWh/day)"),
                strict=True,
            ):
                scores = [records[round_number][metric] for round_number in rounds]
                axis.plot(
                    rounds,
                    scores,
                    color=SEED_COLORS[seed],
                    linestyle=line_style,
                    label=f"{deployment}, seed {seed}",
                )
                best_index = int(np.argmin(scores))
                axis.scatter(
                    rounds[best_index],
                    scores[best_index],
                    color=SEED_COLORS[seed],
                    marker="o",
                    s=20,
                    zorder=3,
                )
                axis.set_xlabel("Communication round")
                axis.set_ylabel(ylabel)
                axis.grid(alpha=0.2)
                axis.set_axisbelow(True)
                axis.legend(fontsize=7, ncols=2)

    axes[0].set_title("Validation MAE by round")
    axes[1].set_title("Validation RMSE by round")
    figure.suptitle("Local and physical FedAvg validation convergence")
    figure.text(
        0.5,
        0.01,
        "Solid lines: physical Pi runs; dashed lines: local runs. "
        "Markers indicate each run's minimum observed validation score. "
        "Source: tracked round_metrics.jsonl.",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.06, 1, 0.92))
    save_figure(figure, "fedavg_validation_convergence.png")


def main() -> None:
    seed_metrics = load_seed_metrics()
    create_pooled_comparison()
    create_per_building_comparison(seed_metrics)
    create_seed_variability(seed_metrics)
    create_validation_convergence()
    print(f"Generated final figures under {FIGURES.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
