"""Generate Block 3 FedAvg convergence and test-comparison figures."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "phase8" / "block1"
OUTPUT = ROOT / "docs" / "phase9" / "block3" / "figures"
LOCAL_OUTPUT = ROOT / "results" / "phase9" / "block3" / "figures"
RUNS = {
    42: RESULTS / "block3-b5-extension-50round-seed42",
    43: RESULTS / "block3-b7-seed43",
    44: RESULTS / "block3-b7-seed44",
}


def read_rounds(run_dir: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in (run_dir / "round_metrics.jsonl").read_text().splitlines()
    ]


def read_test_rows(seed: int) -> list[dict]:
    path = (
        ROOT
        / "results"
        / "phase9"
        / "block3"
        / "predictions"
        / f"fedavg_cnn_seed{seed}_test.csv"
    )
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    LOCAL_OUTPUT.mkdir(parents=True, exist_ok=True)
    histories = {seed: read_rounds(run_dir) for seed, run_dir in RUNS.items()}

    fig, ax = plt.subplots(figsize=(8, 5))
    for seed, rows in histories.items():
        ax.plot(
            [row["round"] for row in rows],
            [row["global_validation"]["global_val_rmse_kwh_day"] for row in rows],
            marker="o",
            markersize=3,
            label=f"Seed {seed}",
        )
    ax.set_title("FedAvg pooled validation RMSE")
    ax.set_xlabel("Communication round")
    ax.set_ylabel("Validation RMSE (kWh/day)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT / "fedavg_multiseed_convergence.png", dpi=180)
    plt.close(fig)

    test_summary = json.loads(
        (ROOT / "docs" / "phase9" / "block3" / "fedavg_three_seed_test_summary.json").read_text()
    )
    test_seed_metrics = json.loads(
        (ROOT / "docs" / "phase9" / "block3" / "fedavg_three_seed_test_metrics.json").read_text()
    )

    methods = ["Persistence", "Centralized CNN", "Local-only CNN", "FedAvg 4-client (historical)", "FedAvg 3-seed mean"]
    mae = [53.583, 142.569, 163.782, 742.993, test_summary["mean_mae_kwh_day"]]
    rmse = [80.126, 181.910, 202.620, 806.156, test_summary["mean_rmse_kwh_day"]]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(methods, mae, color=["#5a7d9a", "#7a9e7e", "#a38a58", "#b26a62", "#4b5d67"])
    ax.set_title("Four-building test MAE comparison")
    ax.set_ylabel("MAE (kWh/day)")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT / "block3_test_mae_comparison.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(methods, rmse, color=["#5a7d9a", "#7a9e7e", "#a38a58", "#b26a62", "#4b5d67"])
    ax.set_title("Four-building test RMSE comparison")
    ax.set_ylabel("RMSE (kWh/day)")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT / "block3_test_rmse_comparison.png", dpi=180)
    plt.close(fig)

    seed44 = next(row for row in test_seed_metrics if row["seed"] == 44)
    building_ids = [row["building_id"] for row in seed44["per_building"]]
    building_mae = [row["mae_kwh_day"] for row in seed44["per_building"]]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar([str(building_id) for building_id in building_ids], building_mae, color="#4b5d67")
    ax.set_title("Seed-44 FedAvg test MAE by building")
    ax.set_xlabel("Building ID")
    ax.set_ylabel("MAE (kWh/day)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT / "block3_seed44_per_building_mae.png", dpi=180)
    plt.close(fig)

    seed44_rows = read_test_rows(44)
    actual = [float(row["actual_kwh"]) for row in seed44_rows]
    predicted = [float(row["predicted_kwh"]) for row in seed44_rows]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(actual, predicted, s=12, alpha=0.55, color="#4b5d67")
    limit = max(max(actual), max(predicted))
    ax.plot([0, limit], [0, limit], linestyle="--", color="#b26a62", label="Ideal")
    ax.set_title("Seed-44 FedAvg actual vs predicted test demand")
    ax.set_xlabel("Actual heating demand (kWh/day)")
    ax.set_ylabel("Predicted heating demand (kWh/day)")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(LOCAL_OUTPUT / "block3_seed44_actual_vs_predicted.png", dpi=180)
    plt.close(fig)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
