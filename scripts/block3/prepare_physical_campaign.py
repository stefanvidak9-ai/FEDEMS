#!/usr/bin/env python3
"""Validate local Block 3 campaign configs and canonical checkpoints."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deployment.flower_train.config import load_federated_config

CLIENTS = {
    "node-52": 6479,
    "node-53": 6480,
    "node-54": 6481,
    "node-55": 6482,
}
SEEDS = (42, 43, 44)


def main() -> int:
    errors: list[str] = []
    checked_configs: list[str] = []
    checked_checkpoints: list[str] = []

    for seed in SEEDS:
        config_path = ROOT / "configs" / f"block3-b7-physical-seed{seed}.json"
        if not config_path.is_file():
            errors.append(f"Missing config: {config_path.relative_to(ROOT)}")
            continue

        try:
            config = load_federated_config(config_path)
        except (OSError, ValueError, KeyError) as exc:
            errors.append(f"Invalid config {config_path.relative_to(ROOT)}: {exc}")
            continue

        if config.deployment_mode != "physical":
            errors.append(f"{config_path.name} must use physical deployment mode")
        if config.random_seed != seed:
            errors.append(f"{config_path.name} must use seed {seed}")

        if config.selected_clients != tuple(CLIENTS):
            errors.append(f"{config_path.name} has an unexpected client/building map")

        mapping_path = ROOT / config.mapping_file
        try:
            mapping_document = json.loads(mapping_path.read_text(encoding="utf-8"))
            profile = mapping_document["profiles"][str(config.mapping_profile)]
            device_map = {
                entry["physical_pi_id"]: entry["building_id"] for entry in profile
            }
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
            errors.append(f"Invalid mapping for {config_path.name}: {exc}")
        else:
            if device_map != CLIENTS:
                errors.append(f"{config_path.name} has an unexpected client/building map")

        checkpoint_path = ROOT / "artifacts" / "block1" / f"canonical_initial_seed{seed}.pt"
        if checkpoint_path.is_file():
            checked_checkpoints.append(checkpoint_path.relative_to(ROOT).as_posix())
        else:
            errors.append(f"Missing checkpoint: {checkpoint_path.relative_to(ROOT)}")

        if config.deployment_mode == "physical" and config.random_seed == seed:
            checked_configs.append(config_path.relative_to(ROOT).as_posix())

    report = {
        "status": "local_artifacts_passed" if not errors else "failed",
        "checked_configs": checked_configs,
        "checked_checkpoints": checked_checkpoints,
        "errors": errors,
        "note": "This check does not test SSH authentication, network reachability, TLS, or Pi readiness.",
    }
    print(json.dumps(report, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
