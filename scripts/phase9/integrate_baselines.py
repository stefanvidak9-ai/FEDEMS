import csv
import math
from collections import defaultdict
from pathlib import Path

root = Path.home() / "Desktop/step32_building_6479"
out = Path("results/phase9/forecasting")

def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

a = read_csv(root / "step33/comparison.csv")
b = read_csv(root / "step34/comparison.csv")

models = {"persistence", "weekly_seasonal_naive"}

def selected(rows):
    return {
        (r["model"], r["scope"], r["building_id"]): r
        for r in rows
        if r["model"] in models and r["split"] == "test"
    }

baseline_a = selected(a)
baseline_b = selected(b)

assert baseline_a.keys() == baseline_b.keys()
assert len(baseline_a) == 10

for key in baseline_a:
    for field in ("n", "mae_kwh", "rmse_kwh"):
        assert math.isclose(
            float(baseline_a[key][field]),
            float(baseline_b[key][field]),
            rel_tol=1e-10,
            abs_tol=1e-10,
        )

existing = read_csv(out / "forecasting_metrics.csv")
existing_building = read_csv(out / "per_building_metrics.csv")

reference = read_csv(
    out / "predictions/centralized_cnn_4buildings_test.csv"
)

actuals = defaultdict(list)

for r in reference:
    actuals[r["building_id"]].append(float(r["actual_kwh"]))

assert set(actuals) == {"6479", "6480", "6481", "6482"}
assert all(len(v) == 45 for v in actuals.values())

all_actuals = [x for values in actuals.values() for x in values]

def r2_from_rmse(rmse, values):
    n = len(values)
    mean = sum(values) / n
    sst = sum((x - mean) ** 2 for x in values)
    return 1 - n * rmse**2 / sst if sst > 0 else None

combined = list(existing)
combined_building = list(existing_building)

for method in sorted(models):
    scores = []

    for bid in sorted(actuals):
        row = baseline_a[(method, "building", bid)]
        assert int(row["n"]) == len(actuals[bid])

        mae = float(row["mae_kwh"])
        rmse = float(row["rmse_kwh"])
        r2 = r2_from_rmse(rmse, actuals[bid])

        scores.append((mae, rmse, r2))

        combined_building.append({
            "method": method,
            "num_buildings": 4,
            "building_id": bid,
            "n_test": 45,
            "mae_kwh_day": mae,
            "rmse_kwh_day": rmse,
            "r2": r2,
        })

    aggregate = baseline_a[(method, "aggregate", "")]
    assert int(aggregate["n"]) == 180

    pooled_mae = float(aggregate["mae_kwh"])
    pooled_rmse = float(aggregate["rmse_kwh"])

    assert math.isclose(
        pooled_mae,
        sum(x[0] for x in scores) / 4,
        rel_tol=1e-7,
    )
    assert math.isclose(
        pooled_rmse,
        math.sqrt(sum(x[1] ** 2 for x in scores) / 4),
        rel_tol=1e-7,
    )

    combined.append({
        "method": method,
        "num_buildings": 4,
        "n_test": 180,
        "mae_kwh_day": pooled_mae,
        "rmse_kwh_day": pooled_rmse,
        "r2": r2_from_rmse(pooled_rmse, all_actuals),
        "building_mean_mae_kwh_day": sum(x[0] for x in scores) / 4,
        "building_mean_rmse_kwh_day": sum(x[1] for x in scores) / 4,
        "building_mean_r2": sum(x[2] for x in scores) / 4,
    })

    print(f"PASS: {method}: MAE={pooled_mae:.3f}, RMSE={pooled_rmse:.3f}")

for filename, records, fields in [
    (
        "forecasting_metrics_complete.csv",
        combined,
        existing[0].keys(),
    ),
    (
        "per_building_metrics_complete.csv",
        combined_building,
        existing_building[0].keys(),
    ),
]:
    path = out / filename
    if path.exists():
        print("EXISTS: Preserved", path)
        continue

    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

    print("PASS: Saved", path)

print("PASS: Baseline integration completed.")
