"""Verify or explicitly regenerate archived FEDEMS test predictions.

Test predictions are frozen reporting artifacts. Regeneration requires an
explicit --allow-test-regeneration flag and is never performed by default.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.cnn import DailyHeatingCNN
from src.training.data import load_buildings


EXPECTED_FEATURES = [
    "HtSpace_kWh_day",
    "Tout_mean_C",
    "SolGlob_kWh_m2_day",
    "WindSpd_mean_m_s",
]
FIELDNAMES = [
    "method",
    "num_buildings",
    "building_id",
    "split",
    "target_date",
    "actual_kwh",
    "predicted_kwh",
]


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase6-checkpoints-dir",
        type=Path,
        default=ROOT / "results" / "phase6",
    )
    parser.add_argument(
        "--fedavg-checkpoints-dir",
        type=Path,
        default=ROOT / "docs" / "phase8" / "step44" / "artifacts",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "docs" / "phase9" / "forecasting" / "predictions",
    )
    parser.add_argument(
        "--allow-test-regeneration",
        action="store_true",
        help="Explicit opt-in; existing prediction files are still never overwritten",
    )
    return parser.parse_args()


def main() -> int:
    args = _arguments()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    scaler, buildings = load_buildings(
        ROOT / "Dataset" / "processed",
        ROOT / "docs" / "data_reports" / "step21_temporal_split.csv",
        list(range(6479, 6496)),
    )

    ids = list(range(6479, 6496))
    phase6 = args.phase6_checkpoints_dir
    fedavg = args.fedavg_checkpoints_dir
    experiments = [
        ("single_building_cnn", 1, {
            6479: phase6 / "step32_building_6479" / "best_model.pt"
        }),
        ("centralized_cnn", 4, {
            building_id: phase6 / "step33" / "best_model.pt"
            for building_id in range(6479, 6483)
        }),
        ("local_only_cnn", 4, {
            building_id:
                phase6 / "step34" / f"building_{building_id}" / "best_model.pt"
            for building_id in range(6479, 6483)
        }),
    ]
    for count in (4, 8, 17):
        checkpoint = (
            fedavg / f"{count}-clients" / "checkpoints" / "global_best.pt"
        )
        experiments.append((
            "fedavg_cnn",
            count,
            {building_id: checkpoint for building_id in ids[:count]},
        ))

    for method, count, mapping in experiments:
        destination = args.output_dir / f"{method}_{count}buildings_test.csv"
        if destination.exists():
            print(f"PRESERVED: {destination}")
            continue
        if not args.allow_test_regeneration:
            print(f"FROZEN-MISSING: {destination}")
            continue

        rows = []
        loaded_models = {}
        for building_id, checkpoint_path in mapping.items():
            if not checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"Missing checkpoint for {method} building {building_id}: "
                    f"{checkpoint_path}"
                )
            if checkpoint_path not in loaded_models:
                checkpoint = torch.load(
                    checkpoint_path, map_location="cpu", weights_only=True
                )
                features = checkpoint.get(
                    "feature_names", checkpoint.get("feature_order")
                )
                if list(features) != EXPECTED_FEATURES:
                    raise ValueError(
                        f"Unexpected feature order in checkpoint: {checkpoint_path}"
                    )
                if checkpoint["window_days"] != 7:
                    raise ValueError(
                        f"Unexpected window length in checkpoint: {checkpoint_path}"
                    )
                probe = np.array([0.0, 1.0], dtype=np.float64)
                checkpoint_scale = (
                    probe * float(checkpoint["target_std"])
                    + float(checkpoint["target_mean"])
                )
                if not np.allclose(
                    checkpoint_scale,
                    scaler.inverse_target(probe),
                    rtol=1e-7,
                    atol=1e-5,
                ):
                    raise ValueError(
                        f"Target scaler mismatch: {checkpoint_path}"
                    )
                model = DailyHeatingCNN(num_features=4)
                model.load_state_dict(checkpoint["model_state_dict"], strict=True)
                model.eval()
                loaded_models[checkpoint_path] = model

            model = loaded_models[checkpoint_path]
            test = buildings[building_id].splits["test"]
            with torch.inference_mode():
                predictions_normalized = model(
                    torch.from_numpy(test.X)
                ).cpu().numpy().reshape(-1)
            actual = scaler.inverse_target(test.y).reshape(-1)
            predictions = scaler.inverse_target(
                predictions_normalized
            ).reshape(-1)
            if len(actual) != len(predictions) or len(actual) != len(test.dates):
                raise RuntimeError(
                    f"Prediction alignment failed for building {building_id}"
                )
            if not np.isfinite(actual).all() or not np.isfinite(predictions).all():
                raise RuntimeError(
                    f"Non-finite test prediction for building {building_id}"
                )
            for target_date, observed, predicted in zip(
                test.dates, actual, predictions, strict=True
            ):
                rows.append({
                    "method": method,
                    "num_buildings": count,
                    "building_id": building_id,
                    "split": "test",
                    "target_date": target_date,
                    "actual_kwh": float(observed),
                    "predicted_kwh": float(predicted),
                })

        if len(rows) != count * 45:
            raise RuntimeError(
                f"{method}: expected {count * 45} test rows, got {len(rows)}"
            )
        with destination.open("x", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)
        print(f"GENERATED-EXPLICIT: {destination}")

    print("PASS: Test-prediction paths verified; existing files preserved.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
