import csv
import json
import math
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "docs/phase8/step44"
OUTPUT = ROOT / "results/phase9/block4"

def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

with (ARCHIVE / "comparison.csv").open() as f:
    reference = {
        int(r["clients"]): r for r in csv.DictReader(f)
    }

records = []
configs = []
initial_digests = set()

reference_time = float(reference[4]["total_round_seconds"])

for n in (2, 4, 8, 17):
    source = reference[n]

    record = {
        "num_clients": n,
        "rounds": int(source["rounds"]),
        "train_examples": int(source["train_examples"]),
        "validation_examples": int(source["validation_examples"]),
        "successful_training_clients": int(source["successful_training_clients"]),
        "successful_evaluation_clients": int(source["successful_evaluation_clients"]),
        "client_failures": int(source["client_failures"]),
        "validation_mae_kwh_day": float(source["val_mae_kwh_day"]),
        "validation_rmse_kwh_day": float(source["val_rmse_kwh_day"]),
        "recorded_server_round_seconds": None,
        "aggregation_seconds": None,
        "mean_client_training_seconds": None,
        "max_client_training_seconds": None,
        "train_examples_per_server_second": None,
        "round_duration_relative_to_4_clients": None,
        "flower_reported_aggregate_compute_seconds": None,
        "flower_reported_inbound_kb_approx": None,
        "flower_reported_outbound_kb_approx": None,
        "historical_cpu_percent": None,
        "historical_ram_mib": None,
        "nominal_current_cnn_tensor_bytes_per_round": n * 3 * 7236,
        "provenance": source["provenance"],
    }

    if n == 2:
        record.update({
            "flower_reported_aggregate_compute_seconds": 12,
            "flower_reported_inbound_kb_approx": 27,
            "flower_reported_outbound_kb_approx": 49,
        })

    else:
        directory = ARCHIVE / "artifacts" / f"{n}-clients"

        config = json.loads(
            (directory / "experiment_config.json").read_text()
        )

        rounds = read_jsonl(directory / "round_metrics.jsonl")
        clients = read_jsonl(directory / "client_metrics.jsonl")

        assert len(rounds) == 1
        assert config["num_clients"] == n

        configs.append((
            config["random_seed"],
            config["learning_rate"],
            config["local_epochs"],
            config["batch_size"],
            config["num_rounds"],
            config["validation_frequency"],
        ))

        initial_digests.add(source["initial_model_sha256"])

        training = [
            r for r in clients
            if r.get("phase") == "train"
            and r.get("status") == "succeeded"
        ]

        assert len(training) == n

        times = [float(r["training_seconds"]) for r in training]
        round_time = float(rounds[0]["total_round_seconds"])

        assert math.isclose(
            round_time,
            float(source["total_round_seconds"]),
            rel_tol=1e-10
        )

        record.update({
            "recorded_server_round_seconds": round_time,
            "aggregation_seconds": float(rounds[0]["aggregation_seconds"]),
            "mean_client_training_seconds": fmean(times),
            "max_client_training_seconds": max(times),
            "train_examples_per_server_second": (
                record["train_examples"] / round_time
            ),
            "round_duration_relative_to_4_clients": (
                round_time / reference_time
            ),
        })

    records.append(record)

assert len(set(configs)) == 1
assert len(initial_digests) == 1
assert "" not in initial_digests

path = OUTPUT / "historical_scalability_metrics.csv"

with path.open("w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(records[0]), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(records)

print("=== VERIFIED COMMON STEP 44 CONFIGURATION ===")
print("Seed, LR, epochs, batch size, rounds, validation frequency:")
print(configs[0])
print("Recorded common initial-model digest:", initial_digests.pop())

print("\n=== HISTORICAL SCALABILITY RESULTS ===")

for r in records:
    print("\nClients:", r["num_clients"])
    for key in (
        "train_examples",
        "recorded_server_round_seconds",
        "mean_client_training_seconds",
        "max_client_training_seconds",
        "aggregation_seconds",
        "train_examples_per_server_second",
        "round_duration_relative_to_4_clients",
        "successful_training_clients",
        "client_failures",
    ):
        value = r[key]
        print(key, "=", round(value, 6) if value is not None else "Unavailable")

print("\nSaved:", path)
