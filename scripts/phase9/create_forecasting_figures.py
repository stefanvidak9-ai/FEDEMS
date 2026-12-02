import csv
from pathlib import Path
from datetime import datetime

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results/phase9/forecasting"
FIGURES = BASE / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

methods = {
    "centralized_cnn": "Centralized CNN",
    "local_only_cnn": "Local-only CNN",
    "fedavg_cnn": "FedAvg CNN",
}

data = {}

for method in methods:
    path = BASE / "predictions" / f"{method}_4buildings_test.csv"

    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))

    data[method] = {
        (int(r["building_id"]), r["target_date"]):
        (float(r["actual_kwh"]), float(r["predicted_kwh"]))
        for r in rows
    }

    assert len(rows) == len(data[method]) == 180

keys = sorted(data["centralized_cnn"])

for method in methods:
    assert set(data[method]) == set(keys)

reference = np.array([
    data["centralized_cnn"][k][0] for k in keys
])

for method in methods:
    actual = np.array([data[method][k][0] for k in keys])
    assert np.allclose(actual, reference, rtol=1e-7, atol=1e-4)

def save(fig, filename):
    path = FIGURES / filename
    if path.exists():
        print("EXISTS: Preserved", path)
    else:
        fig.savefig(path, dpi=180, bbox_inches="tight")
        print("PASS: Saved", path)
    plt.close(fig)

# Figure 1: Actual versus predicted demand for building 6479
building_keys = [k for k in keys if k[0] == 6479]
dates = [
    datetime.strptime(k[1], "%Y-%m-%d")
    for k in building_keys
]

fig, ax = plt.subplots(figsize=(11, 5))

actual = [
    data["centralized_cnn"][k][0]
    for k in building_keys
]
ax.plot(dates, actual, label="Actual", linewidth=2.5)

for method, label in methods.items():
    predicted = [
        data[method][k][1]
        for k in building_keys
    ]
    ax.plot(dates, predicted, label=label, linewidth=1.5)

ax.set_title("Daily heating demand — Building 6479 (test set)")
ax.set_ylabel("Heating demand (kWh/day)")
ax.set_xlabel("Target date")
ax.legend()
ax.grid(alpha=0.25)
fig.autofmt_xdate()
save(fig, "actual_vs_predicted_building_6479.png")

# Figure 2: Per-building MAE
buildings = [6479, 6480, 6481, 6482]
positions = np.arange(len(buildings))
width = 0.25

fig, ax = plt.subplots(figsize=(10, 5))

for i, (method, label) in enumerate(methods.items()):
    values = []

    for bid in buildings:
        building_rows = [
            data[method][k]
            for k in keys if k[0] == bid
        ]
        errors = [abs(p - a) for a, p in building_rows]
        values.append(np.mean(errors))

    ax.bar(
        positions + (i - 1) * width,
        values,
        width,
        label=label
    )

ax.set_xticks(positions)
ax.set_xticklabels([str(b) for b in buildings])
ax.set_xlabel("Building ID")
ax.set_ylabel("Test MAE (kWh/day)")
ax.set_title("Per-building forecasting accuracy")
ax.legend()
ax.grid(axis="y", alpha=0.25)
save(fig, "per_building_test_mae.png")

# Figure 3: Prediction error distributions
errors = []
labels = []

for method, label in methods.items():
    errors.append([
        data[method][k][1] - data[method][k][0]
        for k in keys
    ])
    labels.append(label)

fig, ax = plt.subplots(figsize=(9, 5))
ax.boxplot(errors, showfliers=True)
ax.set_xticks(range(1, len(labels) + 1))
ax.set_xticklabels(labels)
ax.axhline(0, linestyle="--", linewidth=1)
ax.set_ylabel("Prediction error (kWh/day)")
ax.set_title("Test prediction error distributions")
ax.grid(axis="y", alpha=0.25)
save(fig, "prediction_error_distribution.png")

print("\nPASS: Forecasting figure generation completed.")
