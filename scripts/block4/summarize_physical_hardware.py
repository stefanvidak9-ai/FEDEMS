import csv
from pathlib import Path
from statistics import fmean, median, pstdev

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results/phase9/block4"

def read(name):
    with (BASE / name).open() as f:
        return list(csv.DictReader(f))

def write(name, rows):
    with (BASE / name).open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)

def values(rows, key):
    return [float(r[key]) for r in rows if r[key] != ""]

stages = read("physical_stage_metrics.csv")
timings = read("physical_round_timing.csv")

def hardware_summary(seed, node):
    selected = [
        r for r in stages
        if r["physical_pi_id"] == node
        and (seed == "all" or r["seed"] == seed)
    ]
    train = [r for r in selected if r["stage"] == "train"]
    evaluate = [r for r in selected if r["stage"] == "evaluate"]

    training_time = values(train, "local_training_seconds")

    return {
        "seed": seed,
        "physical_pi_id": node,
        "building_id": train[0]["building_id"],
        "train_stages": len(train),
        "evaluate_stages": len(evaluate),
        "train_cpu_mean_percent_one_core": fmean(
            values(train, "process_cpu_mean_percent_one_core")
        ),
        "train_cpu_peak_percent_one_core": max(
            values(train, "process_cpu_peak_percent_one_core")
        ),
        "host_cpu_mean_percent": fmean(
            values(train, "host_cpu_mean_percent")
        ),
        "host_cpu_peak_percent": max(
            values(train, "host_cpu_peak_percent")
        ),
        "train_rss_mean_mib": fmean(
            values(train, "process_rss_mean_mib")
        ),
        "train_rss_peak_mib": max(
            values(train, "process_rss_peak_mib")
        ),
        "evaluate_rss_mean_mib": fmean(
            values(evaluate, "process_rss_mean_mib")
        ),
        "evaluate_rss_peak_sampled_mib": max(
            values(evaluate, "process_rss_peak_mib")
        ),
        "system_ram_available_min_mib": min(
            values(selected, "system_ram_available_min_mib")
        ),
        "observed_rx_total_bytes": int(sum(
            values(train, "network_rx_observed_bytes")
        )),
        "observed_tx_total_bytes": int(sum(
            values(train, "network_tx_observed_bytes")
        )),
        "observed_network_mean_bytes_per_train_stage": fmean(
            values(train, "network_total_observed_bytes")
        ),
        "local_training_mean_seconds": fmean(training_time),
        "local_training_median_seconds": median(training_time),
        "local_training_std_seconds": pstdev(training_time),
        "local_training_max_seconds": max(training_time),
        "observed_monitor_mean_seconds": fmean(
            values(train, "observed_monitor_seconds")
        ),
    }

nodes = sorted({r["physical_pi_id"] for r in stages})
seeds = sorted({r["seed"] for r in stages})

by_node = [hardware_summary("all", node) for node in nodes]

by_seed_node = [
    hardware_summary(seed, node)
    for seed in seeds
    for node in nodes
]

by_seed = []

for seed in seeds + ["all"]:
    selected = [
        r for r in timings
        if seed == "all" or r["seed"] == seed
    ]
    wall = values(selected, "round_wall_seconds")

    by_seed.append({
        "seed": seed,
        "completed_rounds": len(selected),
        "mean_train_through_aggregation_seconds": fmean(
            values(selected, "train_through_aggregation_seconds")
        ),
        "mean_aggregation_seconds": fmean(
            values(selected, "aggregation_seconds")
        ),
        "mean_round_wall_seconds": fmean(wall),
        "std_round_wall_seconds": pstdev(wall),
        "max_round_wall_seconds": max(wall),
        "sum_round_wall_seconds": sum(wall),
    })

write("physical_hardware_by_node.csv", by_node)
write("physical_hardware_by_seed_node.csv", by_seed_node)
write("physical_timing_by_seed.csv", by_seed)

print("=== HARDWARE PERFORMANCE BY NODE ===")

for r in by_node:
    print(
        r["physical_pi_id"],
        f"CPU={r['train_cpu_mean_percent_one_core']:.2f}%",
        f"Host CPU={r['host_cpu_mean_percent']:.2f}%",
        f"RAM mean={r['train_rss_mean_mib']:.2f} MiB",
        f"RAM peak={r['train_rss_peak_mib']:.2f} MiB",
        f"Training={r['local_training_mean_seconds']:.4f} s",
        f"Observed traffic={r['observed_network_mean_bytes_per_train_stage']:.2f} B"
    )

print("\n=== TIMING BY SEED ===")

for r in by_seed:
    print(
        "Seed", r["seed"],
        "| Rounds:", r["completed_rounds"],
        f"| Mean round: {r['mean_round_wall_seconds']:.3f} s",
        f"| Sum of round durations: {r['sum_round_wall_seconds']:.3f} s"
    )

print("\n=== GENERATED TABLES ===")

for name in (
    "physical_hardware_by_node.csv",
    "physical_hardware_by_seed_node.csv",
    "physical_timing_by_seed.csv",
):
    print(BASE / name)
