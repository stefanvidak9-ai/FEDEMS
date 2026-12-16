"""Read-only validation of Block 1 FedAvg preparation artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from deployment.flower_train.config import load_federated_config
from deployment.flower_train.model_state import (
    load_model_state,
    model_state_digest,
)
from src.training.data import load_buildings, load_scaler, load_split_dates


CONFIGS = (
    "configs/fedavg-block1-diagnostic-20round-seed42.json",
    "configs/fedavg-block1-extended-50round-seed42.json",
    "configs/fedavg-block1-extended-50round-seed43.json",
    "configs/fedavg-block1-extended-50round-seed44.json",
)


def validate_block1() -> dict:
    split_counts = {
        split: len(dates)
        for split, dates in load_split_dates(
            ROOT / "docs" / "data_reports" / "step21_temporal_split.csv"
        ).items()
    }
    if split_counts != {"train": 203, "validation": 59, "test": 45}:
        raise RuntimeError(f"Unexpected split counts: {split_counts}")

    expected_buildings = [6479, 6480, 6481, 6482]
    scaler = load_scaler(ROOT / "Dataset" / "processed")
    _, buildings = load_buildings(
        ROOT / "Dataset" / "processed",
        ROOT / "docs" / "data_reports" / "step21_temporal_split.csv",
        expected_buildings,
    )
    for building_id in expected_buildings:
        if set(buildings[building_id].splits) != {"train", "validation", "test"}:
            raise RuntimeError(f"Missing split for building {building_id}")

    validated_configs = []
    for relative in CONFIGS:
        config = load_federated_config(ROOT / relative)
        if config.selected_clients != (
            "node-52",
            "node-53",
            "node-54",
            "node-55",
        ):
            raise RuntimeError(f"Unexpected clients in {relative}")
        if config.mapping_profile != 4:
            raise RuntimeError(f"Unexpected mapping profile in {relative}")
        if config.local_epochs != 1 or config.batch_size != 32:
            raise RuntimeError(f"Unexpected local training settings in {relative}")
        if config.learning_rate != 0.001:
            raise RuntimeError(f"Unexpected learning rate in {relative}")
        if config.initial_checkpoint:
            checkpoint_path = ROOT / config.initial_checkpoint
            if not checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"Missing initial checkpoint for {relative}: {checkpoint_path}"
                )
        validated_configs.append({
            "path": relative,
            "experiment_id": config.experiment_id,
            "seed": config.random_seed,
            "rounds": config.num_rounds,
        })

    canonical_checkpoints = {}
    for seed in (42, 43, 44):
        manifest_path = (
            ROOT
            / "docs"
            / "phase8"
            / "block1"
            / f"canonical_initial_seed{seed}.json"
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        checkpoint_path = ROOT / manifest["checkpoint_path"]
        payload = torch.load(
            checkpoint_path, map_location="cpu", weights_only=True
        )
        from deployment.flower_train.model_state import create_global_model
        restored = create_global_model(len(scaler.features), seed)
        load_model_state(restored, payload["model_state_dict"])
        digest = model_state_digest(restored.state_dict())
        if digest != manifest["model_state_digest"]:
            raise RuntimeError(f"Canonical digest mismatch for seed {seed}")
        canonical_checkpoints[str(seed)] = {
            "checkpoint": str(checkpoint_path.relative_to(ROOT)).replace("\\", "/"),
            "digest": digest,
        }

    return {
        "status": "passed",
        "split_counts": split_counts,
        "buildings": expected_buildings,
        "configs": validated_configs,
        "canonical_checkpoints": canonical_checkpoints,
    }


def main() -> int:
    result = validate_block1()
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
