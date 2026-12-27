"""Evaluate Block 3 FedAvg validation-selected checkpoints on frozen test data."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from src.models.cnn import DailyHeatingCNN
from src.training.data import load_buildings


ROOT = Path(__file__).resolve().parents[2]
BUILDINGS = (6479, 6480, 6481, 6482)
EXPECTED_FEATURES = [
    "HtSpace_kWh_day",
    "Tout_mean_C",
    "SolGlob_kWh_m2_day",
    "WindSpd_mean_m_s",
]
RUNS = (
    ("42", "block3-b5-extension-50round-seed42"),
    ("43", "block3-b7-seed43"),
    ("44", "block3-b7-seed44"),
)


def pooled_metrics(rows: list[dict[str, object]]) -> dict[str, float | int]:
    actual = np.asarray([float(row["actual_kwh"]) for row in rows])
    predicted = np.asarray([float(row["predicted_kwh"]) for row in rows])
    errors = predicted - actual
    sse = float(np.square(errors).sum())
    sst = float(np.square(actual - actual.mean()).sum())
    return {
        "n_test": len(rows),
        "mae_kwh_day": float(np.abs(errors).mean()),
        "rmse_kwh_day": float(np.sqrt(sse / len(rows))),
        "r2": float(1.0 - sse / sst) if sst > 0.0 else math.nan,
    }


def per_building_metrics(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    records = []
    for building_id in BUILDINGS:
        subset = [row for row in rows if int(row["building_id"]) == building_id]
        metrics = pooled_metrics(subset)
        records.append({
            "building_id": building_id,
            "n_test": metrics["n_test"],
            "mae_kwh_day": metrics["mae_kwh_day"],
            "rmse_kwh_day": metrics["rmse_kwh_day"],
            "r2": metrics["r2"],
        })
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical-campaign", type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Write predictions and metrics to this new evaluation directory.",
    )
    args = parser.parse_args()

    scaler, buildings = load_buildings(
        ROOT / "Dataset" / "processed",
        ROOT / "docs" / "data_reports" / "step21_temporal_split.csv",
        list(BUILDINGS),
    )
    if args.physical_campaign is None:
        runs = RUNS
        run_root = ROOT / "docs" / "phase9" / "block3" / "evidence" / "local_runs"
        evidence_root = Path("docs") / "phase9" / "block3" / "evidence" / "local_runs"
        output_dir = (
            args.output_dir.resolve()
            if args.output_dir is not None
            else ROOT / "docs" / "phase9" / "block3"
        )
        prediction_dir = (
            output_dir / "predictions"
            if args.output_dir is not None
            else ROOT / "results" / "phase9" / "block3" / "predictions"
        )
    else:
        campaign = args.physical_campaign.resolve()
        runs = tuple(
            (seed, f"block3-b7-physical-seed{seed}")
            for seed, _ in RUNS
        )
        run_root = campaign / "app" / "results" / "phase9" / "block3"
        evidence_root = (
            run_root.relative_to(ROOT)
            if run_root.is_relative_to(ROOT)
            else run_root
        )
        output_dir = (
            args.output_dir.resolve()
            if args.output_dir is not None
            else campaign / "test_evaluation"
        )
        prediction_dir = output_dir / "predictions"

        for seed, run_name in runs:
            checkpoint = run_root / run_name / "checkpoints" / "global_best.pt"
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)

        if output_dir.exists():
            raise FileExistsError(
                f"Physical evaluation output already exists: {output_dir}"
            )

    output_dir.mkdir(parents=True, exist_ok=args.physical_campaign is None)
    prediction_dir.mkdir(parents=True, exist_ok=True)

    seed_results = []

    for seed, run_name in runs:
        checkpoint_path = (
            run_root / run_name / "checkpoints" / "global_best.pt"
        )
        evidence_checkpoint = (
            evidence_root / run_name / "checkpoints" / "global_best.pt"
        )
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        feature_names = checkpoint.get("feature_names", checkpoint.get("feature_order"))
        if list(feature_names) != EXPECTED_FEATURES:
            raise ValueError(f"Unexpected feature order in {checkpoint_path}")
        if checkpoint["window_days"] != 7:
            raise ValueError(f"Unexpected window length in {checkpoint_path}")

        model = DailyHeatingCNN(num_features=4)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.eval()

        rows = []
        for building_id in BUILDINGS:
            test = buildings[building_id].splits["test"]
            with torch.inference_mode():
                normalized = model(torch.from_numpy(test.X)).cpu().numpy().reshape(-1)
            actual = scaler.inverse_target(test.y).reshape(-1)
            predicted = scaler.inverse_target(normalized).reshape(-1)
            if len(actual) != len(predicted) or len(actual) != len(test.dates):
                raise RuntimeError(f"Test alignment failed for seed {seed}, building {building_id}")
            if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
                raise RuntimeError(f"Non-finite test result for seed {seed}, building {building_id}")

            for target_date, observed, forecast in zip(test.dates, actual, predicted, strict=True):
                rows.append({
                    "method": "fedavg_cnn",
                    "seed": int(seed),
                    "num_buildings": 4,
                    "building_id": building_id,
                    "split": "test",
                    "target_date": str(target_date),
                    "actual_kwh": float(observed),
                    "predicted_kwh": float(forecast),
                })

        if len(rows) != 180:
            raise RuntimeError(f"Expected 180 test rows for seed {seed}, got {len(rows)}")

        prediction_path = prediction_dir / f"fedavg_cnn_seed{seed}_test.csv"
        with prediction_path.open("x", newline="", encoding="utf-8") as file:
            fieldnames = list(rows[0])
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        metrics = pooled_metrics(rows)
        building_metrics = per_building_metrics(rows)
        seed_results.append({
            "seed": int(seed),
            "run_name": run_name,
            "checkpoint": evidence_checkpoint.as_posix(),
            "communication_round": int(checkpoint["communication_round"]),
            **metrics,
            "per_building": building_metrics,
        })

    aggregate_path = output_dir / "fedavg_three_seed_test_metrics.json"
    aggregate_path.write_text(
        json.dumps(seed_results, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    summary = {
        "method": "fedavg_cnn",
        "num_buildings": 4,
        "n_test": 180,
        "mean_mae_kwh_day": float(np.mean([row["mae_kwh_day"] for row in seed_results])),
        "std_mae_kwh_day": float(np.std([row["mae_kwh_day"] for row in seed_results])),
        "mean_rmse_kwh_day": float(np.mean([row["rmse_kwh_day"] for row in seed_results])),
        "std_rmse_kwh_day": float(np.std([row["rmse_kwh_day"] for row in seed_results])),
        "mean_r2": float(np.mean([row["r2"] for row in seed_results])),
    }
    (output_dir / "fedavg_three_seed_test_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"seeds": seed_results, "summary": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
