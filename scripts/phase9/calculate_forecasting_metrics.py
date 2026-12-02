import csv
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results/phase9/forecasting"
PRED = BASE / "predictions"

experiments = [
    ("single_building_cnn", 1),
    ("centralized_cnn", 4),
    ("local_only_cnn", 4),
    ("fedavg_cnn", 4),
    ("fedavg_cnn", 8),
    ("fedavg_cnn", 17),
]

def metrics(rows):
    actual = [float(r["actual_kwh"]) for r in rows]
    predicted = [float(r["predicted_kwh"]) for r in rows]

    assert actual and all(
        math.isfinite(x) for x in actual + predicted
    ), "Empty or non-finite observations"

    errors = [p - a for a, p in zip(actual, predicted)]
    n = len(actual)

    mae = sum(abs(e) for e in errors) / n
    sse = sum(e * e for e in errors)
    rmse = math.sqrt(sse / n)

    mean_actual = sum(actual) / n
    sst = sum((a - mean_actual) ** 2 for a in actual)
    r2 = 1 - sse / sst if sst > 0 else None

    return {
        "n_test": n,
        "mae_kwh_day": mae,
        "rmse_kwh_day": rmse,
        "r2": r2,
    }

all_metrics = []
per_building = []
reference_actuals = {}

for method, count in experiments:
    filename = f"{method}_{count}buildings_test.csv"
    path = PRED / filename

    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))

    expected_ids = set(range(6479, 6479 + count))
    grouped = defaultdict(list)
    keys = set()

    for r in rows:
        bid = int(r["building_id"])
        date = r["target_date"]
        key = (bid, date)

        assert r["method"] == method
        assert int(r["num_buildings"]) == count
        assert r["split"] == "test"
        assert bid in expected_ids
        assert key not in keys, f"Duplicate: {key}"

        keys.add(key)
        grouped[bid].append(r)

        actual = float(r["actual_kwh"])
        if key in reference_actuals:
            assert math.isclose(
                actual, reference_actuals[key],
                rel_tol=1e-7, abs_tol=1e-4
            ), f"Actual target mismatch: {key}"
        else:
            reference_actuals[key] = actual

    assert set(grouped) == expected_ids
    assert len(rows) == count * 45

    building_scores = []

    for bid in sorted(grouped):
        assert len(grouped[bid]) == 45

        result = metrics(grouped[bid])
        building_scores.append(result)

        per_building.append({
            "method": method,
            "num_buildings": count,
            "building_id": bid,
            **result,
        })

    pooled = metrics(rows)

    def building_mean(field):
        values = [
            result[field]
            for result in building_scores
            if result[field] is not None
        ]
        return sum(values) / len(values) if values else None

    all_metrics.append({
        "method": method,
        "num_buildings": count,
        **pooled,
        "building_mean_mae_kwh_day": building_mean("mae_kwh_day"),
        "building_mean_rmse_kwh_day": building_mean("rmse_kwh_day"),
        "building_mean_r2": building_mean("r2"),
    })

    print(
        f"{method:22} | {count:2} buildings | "
        f"MAE={pooled['mae_kwh_day']:.3f} | "
        f"RMSE={pooled['rmse_kwh_day']:.3f} | "
        f"R2={pooled['r2']:.3f}"
        if pooled["r2"] is not None
        else f"{method} | R2 undefined"
    )

outputs = [
    (BASE / "forecasting_metrics.csv", all_metrics),
    (BASE / "per_building_metrics.csv", per_building),
]

for path, records in outputs:
    if path.exists():
        raise FileExistsError(
            f"Original preserved; refusing to overwrite: {path}"
        )

for path, records in outputs:
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)

    print("SAVED:", path)

print("\nPASS: Forecasting metrics calculated.")
