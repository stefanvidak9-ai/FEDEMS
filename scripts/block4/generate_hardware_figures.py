import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs/phase9/block4"
FIGURES = DOCS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

BLUE = "#2563eb"
GREEN = "#059669"
ORANGE = "#d97706"

def read(name):
    with (DOCS / name).open() as f:
        return list(csv.DictReader(f))

def vals(rows, key, factor=1):
    return [float(r[key]) * factor for r in rows]

def decorate(ax, title, ylabel, labels):
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlim(-0.55, len(labels) - 0.45)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

def grouped(ax, labels, a, b, names, title, unit, fmt="%.1f"):
    x = list(range(len(labels)))
    first = ax.bar(
        [i - 0.18 for i in x], a, width=0.36,
        label=names[0], color=BLUE
    )
    second = ax.bar(
        [i + 0.18 for i in x], b, width=0.36,
        label=names[1], color=GREEN
    )
    ax.bar_label(first, fmt=fmt, padding=3, fontsize=9)
    ax.bar_label(second, fmt=fmt, padding=3, fontsize=9)
    ax.set_ylim(0, max(a + b) * 1.30)
    decorate(ax, title, unit, labels)
    ax.legend()

def save(fig, name, note):
    fig.text(0.5, 0.02, note, ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(FIGURES / name, dpi=250)
    plt.close(fig)

nodes = read("hardware_by_node.csv")
labels = [r["physical_pi_id"] for r in nodes]

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

grouped(
    axes[0, 0], labels,
    vals(nodes, "train_cpu_mean_percent_one_core"),
    vals(nodes, "train_cpu_peak_percent_one_core"),
    ("Mean", "Sampled peak"),
    "Client process CPU", "% of one core"
)

grouped(
    axes[0, 1], labels,
    vals(nodes, "host_cpu_mean_percent"),
    vals(nodes, "host_cpu_peak_percent"),
    ("Mean", "Sampled peak"),
    "Host CPU utilization", "%"
)

grouped(
    axes[1, 0], labels,
    vals(nodes, "train_rss_mean_mib"),
    vals(nodes, "train_rss_peak_mib"),
    ("Mean", "Sampled peak"),
    "Client process memory", "RSS (MiB)"
)

ax = axes[1, 1]
means = vals(nodes, "local_training_mean_seconds", 1000)
std = vals(nodes, "local_training_std_seconds", 1000)

bars = ax.bar(
    range(len(labels)), means, yerr=std,
    capsize=4, color=BLUE
)
ax.bar_label(bars, fmt="%.1f", padding=4)
ax.set_ylim(0, max(a+b for a, b in zip(means, std)) * 1.2)
decorate(ax, "Local training time (mean ± SD)", "Milliseconds", labels)

fig.suptitle("Physical FedAvg: Raspberry Pi resource utilization")
save(
    fig, "raspberry_pi_resource_usage.png",
    "80 training stages per device. Peaks are observed samples; SD uses population convention."
)

timing = [
    r for r in read("round_timing_by_seed.csv")
    if r["seed"] != "all"
]
labels = [f"Seed {r['seed']}" for r in timing]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))

grouped(
    axes[0], labels,
    vals(timing, "mean_train_through_aggregation_seconds"),
    vals(timing, "mean_round_wall_seconds"),
    ("Through aggregation", "Complete round"),
    "Mean communication-round timing", "Seconds",
    "%.2f"
)

ax = axes[1]
v = vals(timing, "mean_aggregation_seconds", 1000)
bars = ax.bar(range(len(labels)), v, color=GREEN)
ax.bar_label(bars, fmt="%.2f", padding=3)
ax.set_ylim(0, max(v) * 1.25)
decorate(ax, "Mean server aggregation time", "Milliseconds", labels)

fig.suptitle("Physical FedAvg timing across three random seeds")
save(
    fig, "physical_round_timing.png",
    "Complete-round timing includes validation and finalization."
)

scaling = read("scalability_metrics.csv")
labels = [r["num_clients"] for r in scaling]

fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))

for ax, key, title, ylabel, fmt in (
    (axes[0], "train_examples",
     "Training workload", "Examples", "%.0f"),
    (axes[1], "recorded_server_round_seconds",
     "Recorded server round duration", "Seconds", "%.2f"),
    (axes[2], "train_examples_per_server_second",
     "Aggregate training throughput", "Examples / server second", "%.1f"),
):
    available = [
        (i, float(r[key]))
        for i, r in enumerate(scaling) if r[key] != ""
    ]
    xs, ys = zip(*available)
    bars = ax.bar(xs, ys, color=BLUE)
    ax.bar_label(bars, fmt=fmt, padding=3)
    ax.set_ylim(0, max(ys) * 1.2)

    for i, r in enumerate(scaling):
        if r[key] == "":
            ax.text(i, max(ys) * 0.04, "N/A", ha="center")

    decorate(ax, title, ylabel, labels)
    ax.set_xlabel("Physical clients")

fig.suptitle("Historical physical FedAvg scalability")
save(
    fig, "historical_scalability.png",
    "Single-round historical runs with expanding building populations; two-client timing unavailable."
)

fig, ax = plt.subplots(figsize=(8, 4.8))

v = vals(
    scaling,
    "nominal_current_cnn_tensor_bytes_per_round", 1 / 1024
)

bars = ax.bar(range(len(labels)), v, color=GREEN)
ax.bar_label(bars, fmt="%.1f", padding=4)
ax.set_ylim(0, max(v) * 1.2)
decorate(
    ax, "Nominal model tensor transfer per round",
    "Uncompressed model-state payload (KiB)", labels
)
ax.set_xlabel("Physical clients")

save(
    fig, "nominal_communication_scaling.png",
    "Current CNN: three model-state transfers per client per round. Not measured network traffic."
)

print("=== GENERATED HARDWARE FIGURES ===")
for path in sorted(FIGURES.glob("*.png")):
    print(path.relative_to(ROOT))
