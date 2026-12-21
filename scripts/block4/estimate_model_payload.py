import csv
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/phase9/block3/physical_campaign_20261221/evidence"
OUTPUT = ROOT / "results/phase9/block4"

with (OUTPUT / "physical_stage_metrics.csv").open() as f:
    monitored = list(csv.DictReader(f))

records = []

for seed in (42, 43, 44):
    run = EVIDENCE / f"block3-b7-physical-seed{seed}"

    checkpoint = torch.load(
        run / "checkpoints/global_best.pt",
        map_location="cpu",
        weights_only=True
    )

    state = checkpoint["model_state_dict"]
    payload = sum(t.numel() * t.element_size() for t in state.values())

    rounds = [
        json.loads(line)
        for line in (run / "round_metrics.jsonl").read_text().splitlines()
    ]

    train_clients = sum(len(r["successful_clients"]) for r in rounds)
    validation_clients = sum(len(r["validation_clients"]) for r in rounds)

    training_downlink = payload * train_clients
    training_uplink = payload * train_clients
    validation_downlink = payload * validation_clients

    samples = [
        r for r in monitored
        if r["seed"] == str(seed) and r["stage"] == "train"
    ]

    records.append({
        "seed": seed,
        "completed_rounds": len(rounds),
        "model_tensor_bytes": payload,
        "nominal_training_downlink_bytes": training_downlink,
        "nominal_training_uplink_bytes": training_uplink,
        "nominal_validation_downlink_bytes": validation_downlink,
        "nominal_total_tensor_bytes": (
            training_downlink + training_uplink + validation_downlink
        ),
        "observed_system_rx_bytes_train_windows": sum(
            int(r["network_rx_observed_bytes"]) for r in samples
        ),
        "observed_system_tx_bytes_train_windows": sum(
            int(r["network_tx_observed_bytes"]) for r in samples
        ),
    })

path = OUTPUT / "physical_communication_estimate.csv"

with path.open("w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(records[0]), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(records)

print(path.read_text())
print("Saved:", path)
