"""Load the Phase 5 dataset assigned to one federated client."""

import json
import os
from pathlib import Path

from src.training.data import load_buildings


def load_client_data(
    pi_id,
    profile=2,
    mapping_file=None,
    processed_dir=None,
    split_file=None,
):
    """Select one building from trusted local client configuration."""

    mapping_file = mapping_file or os.environ.get(
        "FEDEMS_MAPPING_FILE",
        "configs/raspberry-pi-clients.json",
    )
    processed_dir = processed_dir or os.environ.get(
        "FEDEMS_PROCESSED_DIR",
        "Dataset/processed",
    )
    split_file = split_file or os.environ.get(
        "FEDEMS_SPLIT_FILE",
        "docs/data_reports/step21_temporal_split.csv",
    )

    with Path(mapping_file).open(encoding="utf-8") as file:
        config = json.load(file)

    clients = config["profiles"][str(profile)]

    matches = [
        client for client in clients
        if client["physical_pi_id"] == pi_id
    ]

    if len(matches) != 1:
        raise ValueError(
            f"Expected one mapping for {pi_id}, found {len(matches)}"
        )

    assignment = matches[0]
    building_id = assignment["building_id"]

    expected_path = f"Dataset/processed/building_{building_id}"
    if assignment["data_path"] != expected_path:
        raise ValueError("Unexpected building data path in mapping")

    scaler, buildings = load_buildings(
        processed_dir,
        split_file,
        [building_id],
    )

    building = buildings[building_id]

    for split, expected in assignment["expected_samples"].items():
        actual = len(building.splits[split].y)
        if actual != expected:
            raise ValueError(
                f"Building {building_id}: {split} has {actual} "
                f"samples; expected {expected}"
            )

    return building_id, scaler, building
