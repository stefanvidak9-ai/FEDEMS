import csv
import json
from datetime import datetime
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = ROOT / "results/phase9/block3/physical_campaign_20261221"
MONITOR = CAMPAIGN / "collected-evidence/hardware_monitor_logs"
OUTPUT = ROOT / "results/phase9/block4"

SEEDS = {42: 26, 43: 27, 44: 27}
BUILDINGS = {
    "node-52": 6479,
    "node-53": 6480,
    "node-54": 6481,
    "node-55": 6482,
}

def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def numbers(rows, key):
    return [float(r[key]) for r in rows if r[key] != ""]

def mean_or_none(values):
    return fmean(values) if values else None

def max_or_none(values):
    return max(values) if values else None

def network_delta(rows, key):
    values = [int(r[key]) for r in rows]
    if len(values) < 2:
        return None
    assert all(b >= a for a, b in zip(values, values[1:]))
    return values[-1] - values[0]

def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)

stages = []
round_timings = []
used_files = set()

for seed, expected_rounds in SEEDS.items():
    experiment = f"block3-b7-physical-seed{seed}"
    run = CAMPAIGN / "app/results/phase9/block3" / experiment

    rounds = read_jsonl(run / "round_metrics.jsonl")
    clients = read_jsonl(run / "client_metrics.jsonl")

    assert len(rounds) == expected_rounds
    assert len(clients) == expected_rounds * 8

    expected_keys = {
        (node, number, phase)
        for node in BUILDINGS
        for number in range(1, expected_rounds + 1)
        for phase in ("train", "evaluate")
    }

    actual_keys = {
        (r["physical_pi_id"], r["round"], r["phase"])
        for r in clients
    }

    assert actual_keys == expected_keys

    for r in rounds:
        assert r["aggregation_status"] == "passed"
        assert r["validation_status"] == "passed"
        assert r["num_participating_clients"] == 4

        started = datetime.fromisoformat(r["round_started_utc"])
        ended = datetime.fromisoformat(r["round_completed_utc"])

        round_timings.append({
            "seed": seed,
            "round": r["round"],
            "num_clients": r["num_participating_clients"],
            "train_through_aggregation_seconds": r["total_round_seconds"],
            "aggregation_seconds": r["aggregation_seconds"],
            "round_wall_seconds": (ended - started).total_seconds(),
        })

    for client in clients:
        node = client["physical_pi_id"]
        phase = client["phase"]
        number = client["round"]

        assert client["status"] == "succeeded"
        assert client["building_id"] == BUILDINGS[node]

        path = (
            MONITOR / node / experiment
            / f"{node}_round-{number:03d}_{phase}.csv"
        )

        assert path not in used_files
        used_files.add(path)

        with path.open() as f:
            rows = list(csv.DictReader(f))

        assert rows

        for row in rows:
            assert row["experiment_id"] == experiment
            assert row["physical_pi_id"] == node
            assert row["stage"] == phase
            assert int(row["round"]) == number
            assert int(row["building_id"]) == BUILDINGS[node]
            assert row["network_interface_scope"] == \
                "all_non_loopback_interfaces_system_wide"

        times = numbers(rows, "monotonic_seconds")
        assert all(b > a for a, b in zip(times, times[1:]))

        cpu = numbers(rows, "process_cpu_percent_one_core")
        host_cpu = numbers(rows, "host_cpu_percent")
        rss = numbers(rows, "process_rss_mib")
        available = numbers(rows, "system_ram_available_mib")

        rx = network_delta(rows, "network_rx_bytes_system")
        tx = network_delta(rows, "network_tx_bytes_system")

        stages.append({
            "seed": seed,
            "physical_pi_id": node,
            "building_id": BUILDINGS[node],
            "round": number,
            "stage": phase,
            "sample_count": len(rows),
            "cpu_sample_count": len(cpu),
            "process_cpu_mean_percent_one_core": mean_or_none(cpu),
            "process_cpu_peak_percent_one_core": max_or_none(cpu),
            "host_cpu_mean_percent": mean_or_none(host_cpu),
            "host_cpu_peak_percent": max_or_none(host_cpu),
            "process_rss_mean_mib": fmean(rss),
            "process_rss_peak_mib": max(rss),
            "system_ram_available_min_mib": min(available),
            "network_rx_observed_bytes": rx,
            "network_tx_observed_bytes": tx,
            "network_total_observed_bytes": (
                rx + tx if rx is not None and tx is not None else None
            ),
            "observed_monitor_seconds": (
                times[-1] - times[0] if len(times) > 1 else None
            ),
            "local_training_seconds": client.get("training_seconds"),
            "monitor_cpu_seconds_last_sample": float(
                rows[-1]["monitor_cpu_seconds"]
            ),
        })

assert used_files == set(MONITOR.rglob("*.csv"))
assert len(stages) == 640
assert len(round_timings) == 80

train = [r for r in stages if r["stage"] == "train"]
evaluate = [r for r in stages if r["stage"] == "evaluate"]

assert len(train) == len(evaluate) == 320

OUTPUT.mkdir(parents=True, exist_ok=True)

write_csv(OUTPUT / "physical_stage_metrics.csv", stages)
write_csv(OUTPUT / "physical_round_timing.csv", round_timings)

print("=== COVERAGE ===")
print("Training stages:", len(train))
print("Evaluation stages:", len(evaluate))
print("Communication rounds:", len(round_timings))
print("Training samples:", sum(r["sample_count"] for r in train))
print("Evaluation samples:", sum(r["sample_count"] for r in evaluate))

print("\n=== TRAINING-STAGE HARDWARE SUMMARY ===")

for key in (
    "process_cpu_mean_percent_one_core",
    "host_cpu_mean_percent",
    "process_rss_mean_mib",
    "process_rss_peak_mib",
    "network_total_observed_bytes",
    "local_training_seconds",
    "observed_monitor_seconds",
):
    values = [r[key] for r in train if r[key] is not None]
    print(key, "mean:", round(fmean(values), 6),
          "max:", round(max(values), 6))

print("\n=== ROUND TIMING SUMMARY ===")

for key in (
    "train_through_aggregation_seconds",
    "aggregation_seconds",
    "round_wall_seconds",
):
    values = [r[key] for r in round_timings]
    print(key, "mean:", round(fmean(values), 6),
          "max:", round(max(values), 6))

print("\n=== OUTPUT FILES ===")
print(OUTPUT / "physical_stage_metrics.csv")
print(OUTPUT / "physical_round_timing.csv")
