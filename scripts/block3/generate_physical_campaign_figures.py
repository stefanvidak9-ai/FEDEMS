import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs/phase9/block3"
OUTPUT = DOCS / "physical_campaign_20261221"
FIGURES = OUTPUT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

RUNS = {
    42: "block3-b5-extension-50round-seed42",
    43: "block3-b7-seed43",
    44: "block3-b7-seed44",
}

COLORS = {42: "#2563eb", 43: "#059669", 44: "#d97706"}

def load_rmse(path):
    return {
        r["round"]: r["global_validation"]["global_val_rmse_kwh_day"]
        for r in map(json.loads, path.read_text().splitlines())
    }

fig, (ax, delta) = plt.subplots(
    2, 1, figsize=(9, 8), sharex=True
)

for seed, name in RUNS.items():
    local = load_rmse(
        DOCS / "evidence/local_runs" / name / "round_metrics.jsonl"
    )
    physical = load_rmse(
        OUTPUT / "evidence"
        / f"block3-b7-physical-seed{seed}" / "round_metrics.jsonl"
    )

    assert local.keys() == physical.keys()

    rounds = sorted(local)
    color = COLORS[seed]

    ax.plot(
        rounds, [physical[r] for r in rounds],
        color=color, linewidth=2.2, label=f"Physical {seed}"
    )
    ax.plot(
        rounds, [local[r] for r in rounds],
        color=color, linestyle="--", linewidth=1.2,
        label=f"Local {seed}"
    )

    best = min(physical, key=physical.get)
    ax.scatter(best, physical[best], color=color, s=35, zorder=5)

    delta.plot(
        rounds,
        [abs(local[r] - physical[r]) for r in rounds],
        color=color, label=f"Seed {seed}"
    )

ax.set_title("Local and physical FedAvg convergence")
ax.set_ylabel("Validation RMSE (kWh/day)")
ax.legend(ncol=2)
ax.grid(alpha=0.25)

delta.set_title("Absolute difference between deployments")
delta.set_xlabel("Communication round")
delta.set_ylabel("Absolute RMSE difference (kWh/day)")
delta.set_yscale("symlog", linthresh=1e-6)
delta.legend()
delta.grid(alpha=0.25)

fig.tight_layout()
fig.savefig(FIGURES / "physical_local_convergence.png", dpi=250)
plt.close(fig)

with (OUTPUT / "prediction_accuracy_comparison.csv").open() as f:
    rows = {r["method"]: r for r in csv.DictReader(f)}

methods = [
    "persistence", "centralized_cnn", "local_only_cnn",
    "local_fedavg", "physical_fedavg"
]

labels = [
    "Persistence", "Centralized CNN", "Local-only CNN",
    "Local FedAvg", "Physical FedAvg"
]

colors = ["#64748b", "#94a3b8", "#94a3b8", "#2563eb", "#059669"]

fig, axes = plt.subplots(1, 3, figsize=(13, 5), sharey=True)

metrics = [
    ("mae_kwh_day", "MAE (kWh/day)", ".1f"),
    ("rmse_kwh_day", "RMSE (kWh/day)", ".1f"),
    ("r2", "R²", ".3f"),
]

for ax, (metric, title, fmt) in zip(axes, metrics):
    values = [float(rows[m][metric]) for m in methods]
    bars = ax.barh(labels, values, color=colors)
    ax.bar_label(
        bars, labels=[format(v, fmt) for v in values], padding=4
    )
    ax.set_xlim(0, max(values) * 1.20)
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)

axes[0].invert_yaxis()

fig.suptitle("Frozen test dataset: prediction accuracy comparison")
fig.text(
    0.5, 0.02,
    "FedAvg: three-seed means. Historical baselines: unequal training budgets.",
    ha="center", fontsize=9
)
fig.tight_layout(rect=(0, 0.07, 1, 0.95))

fig.savefig(FIGURES / "physical_prediction_accuracy.png", dpi=250)
plt.close(fig)

print("Generated figures:")
for path in sorted(FIGURES.glob("*.png")):
    print(path.relative_to(ROOT))
