"""Validated configuration for Flower FedAvg experiments."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class FederatedConfig:
    experiment_id: str | None
    mapping_profile: int
    selected_clients: tuple[str, ...]
    min_successful_clients: int
    num_rounds: int
    local_epochs: int
    batch_size: int
    learning_rate: float
    random_seed: int
    validation_frequency: int
    checkpoint_frequency: int
    output_directory: str
    client_timeout_seconds: float
    error_handling: str
    mapping_file: str
    processed_directory: str
    split_file: str
    resume_checkpoint: str | None

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> FederatedConfig:
        expected = {
            "experiment_id",
            "mapping_profile",
            "selected_clients",
            "min_successful_clients",
            "num_clients",
            "num_rounds",
            "local_epochs",
            "batch_size",
            "learning_rate",
            "random_seed",
            "validation_frequency",
            "checkpoint_frequency",
            "output_directory",
            "client_timeout_seconds",
            "error_handling",
            "mapping_file",
            "processed_directory",
            "split_file",
            "resume_checkpoint",
        }
        unknown = set(raw) - expected
        if unknown:
            raise ValueError(f"Unknown federated configuration keys: {sorted(unknown)}")

        clients = raw.get("selected_clients")
        if (
            not isinstance(clients, list)
            or not clients
            or any(not isinstance(client, str) or not client.strip() for client in clients)
        ):
            raise ValueError("selected_clients must be a non-empty list of client IDs")
        if len(set(clients)) != len(clients):
            raise ValueError("selected_clients must be unique")

        config = cls(
            experiment_id=raw.get("experiment_id"),
            mapping_profile=_positive_int(raw, "mapping_profile"),
            selected_clients=tuple(clients),
            min_successful_clients=_positive_int(
                raw, "min_successful_clients"
            ),
            num_rounds=_positive_int(raw, "num_rounds"),
            local_epochs=_positive_int(raw, "local_epochs"),
            batch_size=_positive_int(raw, "batch_size"),
            learning_rate=_positive_float(raw, "learning_rate"),
            random_seed=_nonnegative_int(raw, "random_seed"),
            validation_frequency=_positive_int(raw, "validation_frequency"),
            checkpoint_frequency=_positive_int(raw, "checkpoint_frequency"),
            output_directory=_nonempty_str(raw, "output_directory"),
            client_timeout_seconds=_positive_float(raw, "client_timeout_seconds"),
            error_handling=_nonempty_str(raw, "error_handling"),
            mapping_file=_nonempty_str(raw, "mapping_file"),
            processed_directory=_nonempty_str(raw, "processed_directory"),
            split_file=_nonempty_str(raw, "split_file"),
            resume_checkpoint=_optional_str(raw, "resume_checkpoint"),
        )
        num_clients = raw.get("num_clients")
        if (
            isinstance(num_clients, bool)
            or not isinstance(num_clients, int)
            or num_clients != len(config.selected_clients)
        ):
            raise ValueError(
                "num_clients must equal the number of selected_clients"
            )
        if config.min_successful_clients > num_clients:
            raise ValueError(
                "min_successful_clients cannot exceed num_clients"
            )
        if config.error_handling != "fail-fast":
            raise ValueError("error_handling must be 'fail-fast'")
        if config.experiment_id is not None and (
            not isinstance(config.experiment_id, str)
            or not config.experiment_id.strip()
            or Path(config.experiment_id).name != config.experiment_id
        ):
            raise ValueError("experiment_id must be a non-empty directory name")
        return config

    def as_dict(self) -> dict[str, Any]:
        values = asdict(self)
        values["selected_clients"] = list(self.selected_clients)
        values["num_clients"] = len(self.selected_clients)
        return values


def load_federated_config(path: str | Path) -> FederatedConfig:
    """Load a versioned JSON configuration and reject malformed input."""
    config_path = Path(path)
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read federated config {config_path}: {error}") from error
    if not isinstance(raw, dict):
        raise ValueError("Federated configuration must be a JSON object")
    if raw.get("schema_version") != 1:
        raise ValueError("Unsupported federated configuration schema_version")
    values = dict(raw)
    values.pop("schema_version")
    return FederatedConfig.from_mapping(values)


def _positive_int(values: dict[str, Any], key: str) -> int:
    value = values.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{key} must be a positive integer")
    return value


def _nonnegative_int(values: dict[str, Any], key: str) -> int:
    value = values.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{key} must be a non-negative integer")
    return value


def _positive_float(values: dict[str, Any], key: str) -> float:
    value = values.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a positive finite number")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{key} must be a positive finite number")
    return result


def _nonempty_str(values: dict[str, Any], key: str) -> str:
    value = values.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    return value


def _optional_str(values: dict[str, Any], key: str) -> str | None:
    value = values.get(key)
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise ValueError(f"{key} must be null or a non-empty string")
    return value
