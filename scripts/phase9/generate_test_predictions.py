import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.cnn import DailyHeatingCNN
from src.training.data import load_buildings

torch.set_num_threads(1)

BASE = Path.home() / "Desktop/step32_building_6479"
FED = ROOT / "docs/phase8/step44/artifacts"
OUTPUT = ROOT / "results/phase9/forecasting/predictions"

ids = list(range(6479, 6496))
scaler, buildings = load_buildings(
    ROOT / "Dataset/processed",
    ROOT / "docs/data_reports/step21_temporal_split.csv",
    ids,
)

expected_features = [
    "HtSpace_kWh_day",
    "Tout_mean_C",
    "SolGlob_kWh_m2_day",
    "WindSpd_mean_m_s",
]

experiments = [
    ("single_building_cnn", 1, {
        6479: BASE / "step32_building_6479/best_model.pt"
    }),
    ("centralized_cnn", 4, {
        b: BASE / "step33/best_model.pt"
        for b in range(6479, 6483)
    }),
    ("local_only_cnn", 4, {
        b: BASE / f"step34/building_{b}/best_model.pt"
        for b in range(6479, 6483)
    }),
]

for n in (4, 8, 17):
    path = FED / f"{n}-clients/checkpoints/global_best.pt"
    experiments.append((
        "fedavg_cnn",
        n,
        {b: path for b in ids[:n]},
    ))

fieldnames = [
    "method", "num_buildings", "building_id", "split",
    "target_date", "actual_kwh", "predicted_kwh",
]

for method, n, mapping in experiments:
    destination = OUTPUT / f"{method}_{n}buildings_test.csv"

    if destination.exists():
        print(f"EXISTS: Preserved {destination}")
        continue

    rows = []
    loaded_models = {}

    for building_id, path in mapping.items():
        if path not in loaded_models:
            ckpt = torch.load(
                path, map_location="cpu", weights_only=True
            )

            features = ckpt.get(
                "feature_names", ckpt.get("feature_order")
            )
            assert list(features) == expected_features
            assert ckpt["window_days"] == 7

            probe = np.array([0.0, 1.0], dtype=np.float64)
            from_checkpoint = (
                probe * float(ckpt["target_std"])
                + float(ckpt["target_mean"])
            )
            from_scaler = scaler.inverse_target(probe)

            assert np.allclose(
                from_checkpoint, from_scaler,
                rtol=1e-7, atol=1e-5
            ), f"Target scaler mismatch: {path}"

            model = DailyHeatingCNN(num_features=4)
            model.load_state_dict(
                ckpt["model_state_dict"], strict=True
            )
            model.eval()
            loaded_models[path] = model

        model = loaded_models[path]
        test = buildings[building_id].splits["test"]

        with torch.inference_mode():
            predicted_normalized = model(
                torch.from_numpy(test.X)
            ).cpu().numpy().reshape(-1)

        actual = np.asarray(
            scaler.inverse_target(test.y)
        ).reshape(-1)
        predicted = np.asarray(
            scaler.inverse_target(predicted_normalized)
        ).reshape(-1)

        assert len(actual) == len(predicted) == len(test.dates)
        assert np.isfinite(actual).all()
        assert np.isfinite(predicted).all()

        for date, y, prediction in zip(
            test.dates, actual, predicted
        ):
            rows.append({
                "method": method,
                "num_buildings": n,
                "building_id": building_id,
                "split": "test",
                "target_date": date,
                "actual_kwh": float(y),
                "predicted_kwh": float(prediction),
            })

    assert len(rows) == n * 45, (
        f"{method}: unexpected test sample count"
    )

    with destination.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(
        f"PASS: {method}, {n} buildings, "
        f"{len(rows)} test predictions"
    )

print("\nPASS: Test prediction generation completed.")
