"""Flower ServerApp for sample-weighted FEDEMS CNN FedAvg."""

from __future__ import annotations

import json
import math
import os
import platform
import subprocess
import sys
import importlib.metadata
import tempfile
import time
import uuid
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg

from deployment.flower_train.config import FederatedConfig, load_federated_config
from deployment.flower_train.model_state import (
    create_global_model,
    load_model_state,
    model_state_digest,
    validate_client_state,
)
from src.training.data import Scaler, load_scaler


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "federated-training.json"
app = ServerApp()


class ExperimentArtifacts:
    """Create exclusive, machine-readable outputs for one experiment."""

    def __init__(self, config: FederatedConfig) -> None:
        experiment_id = config.experiment_id
        if experiment_id is None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            experiment_id = f"fedavg-{stamp}-{uuid.uuid4().hex[:8]}"
            config = replace(config, experiment_id=experiment_id)
        self.config = config
        output_base = _resolve_path(config.output_directory)
        self.directory = output_base / experiment_id
        try:
            self.directory.mkdir(parents=True, exist_ok=False)
        except FileExistsError as error:
            raise FileExistsError(
                f"Experiment output already exists: {self.directory}"
            ) from error
        (self.directory / "checkpoints").mkdir()
        self.client_log = self.directory / "client_metrics.jsonl"
        self.round_log = self.directory / "round_metrics.jsonl"
        self.checkpoint_log = self.directory / "checkpoint_metadata.jsonl"
        self.write_json(
            self.directory / "experiment_config.json",
            config.as_dict(),
        )

    @staticmethod
    def write_json(path: Path, value: dict[str, Any]) -> None:
        path.write_text(
            json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    @staticmethod
    def append_jsonl(path: Path, value: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")

    def record_client(self, event: dict[str, Any]) -> None:
        self.append_jsonl(self.client_log, event)

    def record_round(self, event: dict[str, Any]) -> None:
        self.append_jsonl(self.round_log, event)


def resolve_assignments(
    config: FederatedConfig,
) -> dict[str, dict[str, Any]]:
    """Resolve selected Pi IDs against the versioned client/building mapping."""
    path = _resolve_path(config.mapping_file)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        profile = raw["profiles"][str(config.mapping_profile)]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
        raise ValueError(f"Cannot load client mapping profile: {path}") from error
    if not isinstance(profile, list):
        raise ValueError(f"Mapping profile {config.mapping_profile} must be a list")
    all_assignments: dict[str, dict[str, Any]] = {}
    buildings: set[int] = set()
    logical_ids: set[str] = set()
    for item in profile:
        try:
            pi_id = item["physical_pi_id"]
            building_id = item["building_id"]
            logical_id = item["logical_client_id"]
        except (KeyError, TypeError) as error:
            raise ValueError("Client mapping entry is incomplete") from error
        if not isinstance(pi_id, str) or not pi_id:
            raise ValueError("Mapped physical Pi IDs must be non-empty strings")
        if isinstance(building_id, bool) or not isinstance(building_id, int):
            raise ValueError(f"Invalid building ID for {pi_id}")
        if pi_id in all_assignments:
            raise ValueError(f"Duplicate physical Pi assignment: {pi_id}")
        if building_id in buildings:
            raise ValueError(f"Duplicate building assignment: {building_id}")
        if logical_id in logical_ids:
            raise ValueError(f"Duplicate logical client assignment: {logical_id}")
        all_assignments[pi_id] = item
        buildings.add(building_id)
        logical_ids.add(logical_id)

    if not set(config.selected_clients).issubset(all_assignments):
        missing = sorted(set(config.selected_clients) - set(all_assignments))
        raise ValueError(f"Selected clients are not mapped in this profile: {missing}")
    selected = {client: all_assignments[client] for client in config.selected_clients}
    if len({item["building_id"] for item in selected.values()}) != len(selected):
        raise ValueError("Selected clients must use distinct buildings")
    unverified = [
        client_id
        for client_id, item in selected.items()
        if item.get("host_status") != "inventory-verified"
    ]
    if unverified:
        raise ValueError(
            "Selected physical Pis are not inventory-verified: "
            f"{unverified}"
        )
    return selected


def aggregate_train_metrics(
    records: list[RecordDict],
    weighting_metric_name: str,
) -> MetricRecord:
    """Aggregate only numeric training metrics, never client identity strings."""
    metrics = [record["metrics"] for record in records]
    weights = [_positive_count(item, weighting_metric_name) for item in metrics]
    total = sum(weights)
    result: dict[str, int | float] = {"num-clients": len(metrics)}
    for key in ("train_loss", "training_seconds"):
        values = [_finite_metric(item, key) for item in metrics]
        result[key] = float(np.average(values, weights=weights))
    result["num-training-examples"] = total
    return MetricRecord(result)


def aggregate_global_validation_metrics(
    records: list[RecordDict],
    weighting_metric_name: str,
) -> MetricRecord:
    """Pool absolute and squared errors across samples before RMSE conversion."""
    counts = [_positive_count(record["metrics"], weighting_metric_name) for record in records]
    absolute_sums = [
        _nonnegative_metric(record["metrics"], "val_abs_error_sum_kwh")
        for record in records
    ]
    squared_sums = [
        _nonnegative_metric(record["metrics"], "val_squared_error_sum_kwh2")
        for record in records
    ]
    actual_sums: list[float] = []
    actual_squared_sums: list[float] = []
    for record in records:
        metrics = record["metrics"]
        if "val_actual_sum_kwh" not in metrics or "val_actual_squared_sum_kwh2" not in metrics:
            actual_sums = []
            actual_squared_sums = []
            break
        actual_sums.append(_nonnegative_metric(metrics, "val_actual_sum_kwh"))
        actual_squared_sums.append(
            _nonnegative_metric(metrics, "val_actual_squared_sum_kwh2")
        )
    total_count = sum(counts)
    absolute_sum = math.fsum(absolute_sums)
    squared_sum = math.fsum(squared_sums)
    r2 = None
    if actual_sums and actual_squared_sums:
        actual_sum = math.fsum(actual_sums)
        actual_squared_sum = math.fsum(actual_squared_sums)
        total_sum_squares = actual_squared_sum - (
            actual_sum * actual_sum / total_count
        )
        r2 = (
            1.0 - squared_sum / total_sum_squares
            if total_count >= 2 and total_sum_squares > 0.0
            else None
        )
    result = {
        "global_val_mae_kwh_day": absolute_sum / total_count,
        "global_val_rmse_kwh_day": math.sqrt(squared_sum / total_count),
        "num-validation-examples": total_count,
        "num-clients": len(records),
    }
    if r2 is not None:
        result["global_val_r2"] = r2
    return MetricRecord(
        result
    )


class QuorumFedAvg(FedAvg):
    """Flower FedAvg with client identity checks, logging, and strict quorum."""

    def __init__(
        self,
        *,
        config: FederatedConfig,
        assignments: dict[str, dict[str, Any]],
        model: torch.nn.Module,
        scaler: Scaler,
        artifacts: ExperimentArtifacts,
        round_offset: int = 0,
        resume_validation_rmse: float = math.inf,
    ) -> None:
        super().__init__(
            fraction_train=1.0,
            fraction_evaluate=1.0,
            min_train_nodes=config.min_successful_clients,
            min_evaluate_nodes=config.min_successful_clients,
            min_available_nodes=len(config.selected_clients),
            weighted_by_key="num-examples",
            train_metrics_aggr_fn=aggregate_train_metrics,
            evaluate_metrics_aggr_fn=aggregate_global_validation_metrics,
        )
        self.experiment_config = config
        self.assignments = assignments
        self.model = model
        self.scaler = scaler
        self.artifacts = artifacts
        self.round_offset = round_offset
        self._round_started: dict[int, float] = {}
        self._round_started_utc: dict[int, str] = {}
        self._pending_round: dict[int, dict[str, Any]] = {}
        self._last_validation_rmse = resume_validation_rmse
        self._validation_rounds_without_improvement = 0
        self._early_stopping_triggered = False
        self._current_model_sha256 = model_state_digest(model.state_dict())
        self._latest_checkpoint_round: int | None = None

    def configure_train(
        self,
        server_round: int,
        arrays: ArrayRecord,
        config: ConfigRecord,
        grid: Grid,
    ):
        node_ids = list(grid.get_node_ids())
        if len(node_ids) != len(self.experiment_config.selected_clients):
            raise RuntimeError(
                "Connected Flower node count does not match configured clients: "
                f"{len(node_ids)} != {len(self.experiment_config.selected_clients)}"
            )
        self._round_started[server_round] = time.perf_counter()
        self._round_started_utc[server_round] = datetime.now(timezone.utc).isoformat(
            timespec="milliseconds"
        ).replace("+00:00", "Z")
        messages = list(super().configure_train(server_round, arrays, config, grid))
        absolute_round = self.round_offset + server_round
        for message in messages:
            message.content["config"]["mapping-profile"] = (
                self.experiment_config.mapping_profile
            )
            message.content["config"]["random-seed"] = (
                self.experiment_config.random_seed
            )
            message.content["config"]["server-round"] = absolute_round
            message.content["config"]["experiment-id"] = self.experiment_config.experiment_id
        return messages

    def configure_evaluate(
        self,
        server_round: int,
        arrays: ArrayRecord,
        config: ConfigRecord,
        grid: Grid,
    ):
        if server_round % self.experiment_config.validation_frequency:
            return []
        messages = list(super().configure_evaluate(server_round, arrays, config, grid))
        for message in messages:
            message.content["config"]["mapping-profile"] = (
                self.experiment_config.mapping_profile
            )
            message.content["config"]["server-round"] = (
                self.round_offset + server_round
            )
            message.content["config"]["experiment-id"] = self.experiment_config.experiment_id
        return messages

    def aggregate_train(self, server_round: int, replies):
        started = time.perf_counter()
        valid_replies: list[Message] = []
        successful_clients: set[str] = set()
        failures: list[dict[str, Any]] = []
        for reply in list(replies):
            node_id = reply.metadata.src_node_id
            if reply.has_error():
                failures.append(
                    {
                        "flower_node_id": node_id,
                        "status": "failed",
                        "error": reply.error.reason,
                    }
                )
                self.artifacts.record_client(
                    self._client_event(server_round, node_id, "train", "failed", error=reply.error.reason)
                )
                continue
            try:
                metrics = reply.content["metrics"]
                identity = reply.content["identity"]
                client_id = str(identity["physical-pi-id"])
                assignment = self._validate_identity(identity, client_id)
                received_digest = _validate_digest(
                    identity["received-model-sha256"],
                    "received-model-sha256",
                )
                trained_digest = _validate_digest(
                    identity["trained-model-sha256"],
                    "trained-model-sha256",
                )
                if received_digest != self._current_model_sha256:
                    raise ValueError(f"{client_id} trained from stale global parameters")
                if trained_digest == received_digest:
                    raise ValueError(f"{client_id} returned unchanged model parameters")
                if client_id in successful_clients:
                    raise ValueError(f"Duplicate client response: {client_id}")
                examples = _positive_count(metrics, "num-examples")
                expected_examples = int(assignment["expected_samples"]["train"])
                if examples != expected_examples:
                    raise ValueError(
                        f"{client_id} returned {examples} training windows; "
                        f"expected {expected_examples}"
                    )
                if int(metrics["server-round"]) != self.round_offset + server_round:
                    raise ValueError(f"{client_id} reported the wrong server round")
                for key in ("train_loss", "training_seconds"):
                    _nonnegative_metric(metrics, key)
                state = reply.content["arrays"].to_torch_state_dict()
                validate_client_state(self.model, state)
                successful_clients.add(client_id)
                valid_replies.append(reply)
                self.artifacts.record_client(
                    self._client_event(
                        server_round,
                        node_id,
                        "train",
                        "succeeded",
                        physical_pi_id=client_id,
                        logical_client_id=assignment["logical_client_id"],
                        building_id=assignment["building_id"],
                        received_model_sha256=received_digest,
                        trained_model_sha256=trained_digest,
                        num_training_examples=examples,
                        train_loss=float(metrics["train_loss"]),
                        training_seconds=float(metrics["training_seconds"]),
                    )
                )
            except (KeyError, TypeError, ValueError, OverflowError) as error:
                failures.append(
                    {
                        "flower_node_id": node_id,
                        "status": "invalid",
                        "error": str(error),
                    }
                )
                self.artifacts.record_client(
                    self._client_event(server_round, node_id, "train", "invalid", error=str(error))
                )

        missing = sorted(set(self.experiment_config.selected_clients) - successful_clients)
        if len(valid_replies) < self.experiment_config.min_successful_clients:
            event = {
                "round": self.round_offset + server_round,
                "round_started_utc": self._round_started_utc.get(server_round),
                "round_completed_utc": datetime.now(timezone.utc).isoformat(
                    timespec="milliseconds"
                ).replace("+00:00", "Z"),
                "status": "failed",
                "aggregation_status": "quorum-not-met",
                "num_participating_clients": len(valid_replies),
                "required_clients": self.experiment_config.min_successful_clients,
                "successful_clients": sorted(successful_clients),
                "missing_clients": missing,
                "failures": failures,
                "aggregation_seconds": time.perf_counter() - started,
                "total_round_seconds": time.perf_counter()
                - self._round_started.get(server_round, started),
            }
            self.artifacts.record_round(event)
            raise RuntimeError(
                "FedAvg client quorum not met: "
                f"received {len(valid_replies)}, "
                f"required {self.experiment_config.min_successful_clients}; "
                f"missing={missing}"
            )

        aggregated_arrays, metrics = super().aggregate_train(
            server_round,
            valid_replies,
        )
        if aggregated_arrays is None or metrics is None:
            raise RuntimeError("Flower FedAvg did not produce aggregated parameters")
        state = aggregated_arrays.to_torch_state_dict()
        load_model_state(self.model, state)
        self._current_model_sha256 = model_state_digest(state)
        aggregation_seconds = time.perf_counter() - started
        self._pending_round[server_round] = {
            "round": self.round_offset + server_round,
            "round_started_utc": self._round_started_utc.get(server_round),
            "round_completed_utc": datetime.now(timezone.utc).isoformat(
                timespec="milliseconds"
            ).replace("+00:00", "Z"),
            "aggregation_status": "passed",
            "num_participating_clients": len(valid_replies),
            "successful_clients": sorted(successful_clients),
            "missing_clients": missing,
            "failures": failures,
            "num_training_examples": int(metrics["num-training-examples"]),
            "weighted_local_train_loss": float(metrics["train_loss"]),
            "global_model_sha256": self._current_model_sha256,
            "aggregation_seconds": aggregation_seconds,
            "total_round_seconds": time.perf_counter()
            - self._round_started.get(server_round, started),
        }
        return aggregated_arrays, metrics

    def aggregate_evaluate(self, server_round: int, replies):
        if server_round % self.experiment_config.validation_frequency:
            pending = self._pending_round.pop(server_round, None)
            if pending is not None:
                self._finish_round(server_round, pending, None)
            return None

        valid_replies: list[Message] = []
        successful_clients: set[str] = set()
        failures: list[dict[str, Any]] = []
        for reply in list(replies):
            node_id = reply.metadata.src_node_id
            if reply.has_error():
                failures.append(
                    {"flower_node_id": node_id, "status": "failed", "error": reply.error.reason}
                )
                self.artifacts.record_client(
                    self._client_event(server_round, node_id, "evaluate", "failed", error=reply.error.reason)
                )
                continue
            try:
                metrics = reply.content["metrics"]
                identity = reply.content["identity"]
                client_id = str(identity["physical-pi-id"])
                assignment = self._validate_identity(identity, client_id)
                received_digest = _validate_digest(
                    identity["received-model-sha256"],
                    "received-model-sha256",
                )
                if received_digest != self._current_model_sha256:
                    raise ValueError(f"{client_id} evaluated stale global parameters")
                if client_id in successful_clients:
                    raise ValueError(f"Duplicate evaluation response: {client_id}")
                examples = _positive_count(metrics, "num-examples")
                expected_examples = int(assignment["expected_samples"]["validation"])
                if examples != expected_examples:
                    raise ValueError(
                        f"{client_id} returned {examples} validation windows; "
                        f"expected {expected_examples}"
                    )
                if int(metrics["server-round"]) != self.round_offset + server_round:
                    raise ValueError(f"{client_id} reported the wrong server round")
                for key in (
                    "val_mae_kwh_day",
                    "val_rmse_kwh_day",
                    "val_abs_error_sum_kwh",
                    "val_squared_error_sum_kwh2",
                ):
                    _nonnegative_metric(metrics, key)
                if float(metrics["val_rmse_kwh_day"]) < float(
                    metrics["val_mae_kwh_day"]
                ):
                    raise ValueError(f"{client_id} returned inconsistent validation errors")
                successful_clients.add(client_id)
                valid_replies.append(reply)
                client_event = self._client_event(
                        server_round,
                        node_id,
                        "evaluate",
                        "succeeded",
                        physical_pi_id=client_id,
                        logical_client_id=assignment["logical_client_id"],
                        building_id=assignment["building_id"],
                        received_model_sha256=received_digest,
                        num_validation_examples=examples,
                        local_val_mae_kwh_day=float(metrics["val_mae_kwh_day"]),
                        local_val_rmse_kwh_day=float(metrics["val_rmse_kwh_day"]),
                    )
                if "val_r2" in metrics:
                    client_event["local_val_r2"] = float(metrics["val_r2"])
                self.artifacts.record_client(client_event)
            except (KeyError, TypeError, ValueError, OverflowError) as error:
                failures.append(
                    {
                        "flower_node_id": node_id,
                        "status": "invalid",
                        "error": str(error),
                    }
                )
                self.artifacts.record_client(
                    self._client_event(server_round, node_id, "evaluate", "invalid", error=str(error))
                )

        missing = sorted(set(self.experiment_config.selected_clients) - successful_clients)
        if len(valid_replies) < self.experiment_config.min_successful_clients:
            pending = self._pending_round.pop(server_round, {})
            pending.update(
                {
                    "round": self.round_offset + server_round,
                    "aggregation_status": "passed",
                    "validation_status": "failed-quorum",
                    "validation_clients": sorted(successful_clients),
                    "missing_validation_clients": missing,
                    "validation_failures": failures,
                }
            )
            self.artifacts.record_round(pending)
            raise RuntimeError(
                "Federated validation quorum not met: "
                f"received {len(valid_replies)}, "
                f"required {self.experiment_config.min_successful_clients}; "
                f"missing={missing}"
            )
        metrics = super().aggregate_evaluate(server_round, valid_replies)
        if metrics is None:
            raise RuntimeError("Flower did not produce global validation metrics")
        pending = self._pending_round.pop(server_round)
        pending["validation_clients"] = sorted(successful_clients)
        pending["missing_validation_clients"] = missing
        pending["validation_failures"] = failures
        self._finish_round(server_round, pending, metrics)
        return metrics

    def _validate_identity(
        self,
        identity: ConfigRecord,
        client_id: str,
    ) -> dict[str, Any]:
        if client_id not in self.assignments:
            raise ValueError(f"Unexpected physical client ID: {client_id}")
        assignment = self.assignments[client_id]
        if int(identity["building-id"]) != int(assignment["building_id"]):
            raise ValueError(
                f"{client_id} reported building {identity['building-id']}; "
                f"expected {assignment['building_id']}"
            )
        return assignment

    def _client_event(
        self,
        server_round: int,
        node_id: int,
        phase: str,
        status: str,
        **details: Any,
    ) -> dict[str, Any]:
        return {
            "round": self.round_offset + server_round,
            "phase": phase,
            "status": status,
            "flower_node_id": node_id,
            "retry_count": 0,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(
                timespec="milliseconds"
            ).replace("+00:00", "Z"),
            "monotonic_seconds": time.monotonic(),
            **details,
        }

    def _finish_round(
        self,
        server_round: int,
        event: dict[str, Any],
        validation_metrics: MetricRecord | None,
    ) -> None:
        event["round_completed_utc"] = datetime.now(timezone.utc).isoformat(
            timespec="milliseconds"
        ).replace("+00:00", "Z")
        event.setdefault(
            "round_started_utc",
            self._round_started_utc.get(server_round),
        )
        if validation_metrics is not None:
            values = dict(validation_metrics)
            event["validation_status"] = "passed"
            event["global_validation"] = values
            rmse = float(values["global_val_rmse_kwh_day"])
            improvement = self._last_validation_rmse - rmse
            first_result = not math.isfinite(self._last_validation_rmse)
            qualifies = first_result or (
                improvement >= self.experiment_config.early_stopping_min_delta
            )
            if rmse < self._last_validation_rmse and qualifies:
                self._validation_rounds_without_improvement = 0
                self._last_validation_rmse = rmse
                self._save_checkpoint(
                    "global_best.pt",
                    server_round,
                    values,
                    event["successful_clients"],
                )
            else:
                self._validation_rounds_without_improvement += 1
            absolute_round = self.round_offset + server_round
            early_stopping_triggered = (
                self.experiment_config.early_stopping_enabled
                and absolute_round >= self.experiment_config.early_stopping_start_round
                and self._validation_rounds_without_improvement
                >= self.experiment_config.early_stopping_patience
            )
            self._early_stopping_triggered = early_stopping_triggered
            event["early_stopping"] = {
                "enabled": self.experiment_config.early_stopping_enabled,
                "rounds_without_qualifying_improvement":
                    self._validation_rounds_without_improvement,
                "minimum_improvement_kwh_day":
                    self.experiment_config.early_stopping_min_delta,
                "triggered": early_stopping_triggered,
            }
        else:
            event["validation_status"] = "skipped"
            event["global_validation"] = None

        self.artifacts.record_round(event)
        absolute_round = self.round_offset + server_round
        if absolute_round % self.experiment_config.checkpoint_frequency == 0:
            self._save_checkpoint(
                "global_latest.pt",
                server_round,
                None if validation_metrics is None else dict(validation_metrics),
                event["successful_clients"],
            )

    def _save_checkpoint(
        self,
        filename: str,
        server_round: int,
        validation_metrics: dict[str, Any] | None,
        participants: list[str],
    ) -> None:
        checkpoint_path = self.artifacts.directory / "checkpoints" / filename
        payload = _checkpoint_payload(
            model=self.model,
            scaler=self.scaler,
            communication_round=self.round_offset + server_round,
            config=self.experiment_config,
            validation_metrics=validation_metrics,
            participants=participants,
        )
        _atomic_torch_save(payload, checkpoint_path)
        if filename == "global_latest.pt":
            self._latest_checkpoint_round = self.round_offset + server_round
        self.artifacts.append_jsonl(
            self.artifacts.checkpoint_log,
            {
                "round": self.round_offset + server_round,
                "path": str(checkpoint_path),
                "checkpoint_type": filename.removesuffix(".pt"),
                "validation_metrics": validation_metrics,
                "participating_clients": participants,
            },
        )


def run_server(
    grid: Grid,
    config: FederatedConfig,
    *,
    artifacts: ExperimentArtifacts | None = None,
) -> Any:
    """Initialize the global CNN and execute the configured Flower FedAvg run."""
    if artifacts is None:
        config = _with_experiment_id(config)
        artifacts = ExperimentArtifacts(config)
    else:
        config = artifacts.config

    connected_node_ids = list(grid.get_node_ids())
    if len(connected_node_ids) != len(config.selected_clients):
        raise RuntimeError(
            "Expected one connected Flower SuperNode per selected client; "
            f"found {len(connected_node_ids)}, expected {len(config.selected_clients)}"
        )

    assignments = resolve_assignments(config)
    scaler = load_scaler(_resolve_path(config.processed_directory))
    model = create_global_model(len(scaler.features), config.random_seed)
    round_offset = 0
    resume_validation_rmse = math.inf
    if config.initial_checkpoint:
        initial_path = _resolve_path(config.initial_checkpoint)
        model, initial_payload = load_global_checkpoint(initial_path, model=model)
        _validate_resume_compatibility(initial_payload, scaler)
        if int(initial_payload["communication_round"]) != 0:
            raise ValueError(
                "initial_checkpoint must be an untrained round-0 global checkpoint"
            )
    elif config.resume_checkpoint:
        resume_path = _resolve_path(config.resume_checkpoint)
        model, checkpoint = load_global_checkpoint(resume_path, model=model)
        _validate_resume_compatibility(checkpoint, scaler)
        round_offset = int(checkpoint["communication_round"])
        resume_metrics = checkpoint.get("validation_metrics")
        if isinstance(resume_metrics, dict):
            resume_validation_rmse = float(
                resume_metrics.get(
                    "global_val_rmse_kwh_day",
                    resume_validation_rmse,
                )
            )

    try:
        flower_version = importlib.metadata.version("flwr")
    except importlib.metadata.PackageNotFoundError:
        flower_version = None
    try:
        git_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(ROOT),
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        git_commit = "unknown"

    artifacts.write_json(
        artifacts.directory / "experiment_metadata.json",
        {
            "experiment_id": config.experiment_id,
            "deployment_mode": config.deployment_mode,
            "physical_device_ids": (
                list(config.selected_clients)
                if config.deployment_mode == "physical"
                else []
            ),
            "model_config": {"num_features": len(scaler.features)},
            "feature_order": list(scaler.features),
            "target": scaler.target,
            "window_days": scaler.window_days,
            "preprocessing_reference": config.processed_directory,
            "initial_communication_round": round_offset,
            "initial_model_sha256": model_state_digest(model.state_dict()),
            "resume_mode": (
                "model-only warm start"
                if config.resume_checkpoint
                else "canonical initial checkpoint"
                if config.initial_checkpoint
                else "fresh initialization"
            ),
            "environment": {
                "python": platform.python_version(),
                "python_executable": sys.executable,
                "torch": torch.__version__,
                "numpy": np.__version__,
                "flower": flower_version,
                "architecture": platform.machine(),
                "operating_system": platform.platform(),
                "git_commit": git_commit,
            },
            "planned_rounds": config.num_rounds,
            "completed_rounds": 0,
            "early_stopping": {
                "enabled": config.early_stopping_enabled,
                "start_round": config.early_stopping_start_round,
                "patience": config.early_stopping_patience,
                "minimum_improvement_kwh_day":
                    config.early_stopping_min_delta,
                "metric": "pooled_validation_rmse_kwh_day",
            },
            "run_status": "running",
        },
    )
    strategy = QuorumFedAvg(
        config=config,
        assignments=assignments,
        model=model,
        scaler=scaler,
        artifacts=artifacts,
        round_offset=round_offset,
        resume_validation_rmse=resume_validation_rmse,
    )
    train_config = ConfigRecord(
        {
            "lr": config.learning_rate,
            "local-epochs": config.local_epochs,
            "batch-size": config.batch_size,
            "mapping-profile": config.mapping_profile,
            "random-seed": config.random_seed,
        }
    )
    result = strategy.start(
        grid=grid,
        initial_arrays=ArrayRecord(torch_state_dict=model.state_dict()),
        num_rounds=config.num_rounds,
        timeout=config.client_timeout_seconds,
        train_config=train_config,
        evaluate_config=ConfigRecord(
            {"mapping-profile": config.mapping_profile}
        ),
        should_stop=lambda _server_round, _result:
            strategy._early_stopping_triggered,
    )
    final_state = result.arrays.to_torch_state_dict()
    load_model_state(model, final_state)
    final_metrics = result.evaluate_metrics_clientapp.get(config.num_rounds)
    validation_metrics = None if final_metrics is None else dict(final_metrics)
    if strategy._latest_checkpoint_round != round_offset + config.num_rounds:
        strategy._save_checkpoint(
            "global_latest.pt",
            config.num_rounds,
            validation_metrics,
            list(config.selected_clients),
        )
    metadata_path = artifacts.directory / "experiment_metadata.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        metadata = {}
    completed_rounds = len(result.train_metrics_clientapp)
    metadata["completed_rounds"] = int(completed_rounds)
    metadata["run_status"] = "completed"
    artifacts.write_json(metadata_path, metadata)
    return result


def load_global_checkpoint(
    checkpoint_path: str | Path,
    *,
    model: torch.nn.Module | None = None,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Restore a model-only FedAvg checkpoint; optimizer state is not included."""
    path = Path(checkpoint_path)
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError) as error:
        raise ValueError(f"Cannot load global checkpoint {path}: {error}") from error
    if not isinstance(payload, dict) or payload.get("format_version") != 1:
        raise ValueError(f"Unsupported global checkpoint format: {path}")
    model_config = payload.get("model_config")
    if not isinstance(model_config, dict) or not isinstance(
        model_config.get("num_features"), int
    ):
        raise ValueError("Global checkpoint is missing model configuration")
    if model is None:
        model = create_global_model(
            int(model_config["num_features"]),
            int(payload.get("random_seed", 0)),
        )
    if int(model.num_features) != model_config["num_features"]:
        raise ValueError("Global checkpoint feature count does not match model")
    state = payload.get("model_state_dict")
    if not isinstance(state, dict):
        raise ValueError("Global checkpoint is missing model_state_dict")
    load_model_state(model, state)
    return model, payload


def _checkpoint_payload(
    model: torch.nn.Module,
    scaler: Scaler,
    communication_round: int,
    config: FederatedConfig,
    validation_metrics: dict[str, Any] | None,
    participants: list[str] | tuple[str, ...],
) -> dict[str, Any]:
    return {
        "format_version": 1,
        "model_state_dict": {
            name: tensor.detach().cpu().clone()
            for name, tensor in model.state_dict().items()
        },
        "communication_round": int(communication_round),
        "model_config": {"num_features": len(scaler.features)},
        "feature_order": list(scaler.features),
        "target": scaler.target,
        "window_days": scaler.window_days,
        "target_mean": scaler.target_mean,
        "target_std": scaler.target_std,
        "preprocessing_reference": config.processed_directory,
        "experiment_config": config.as_dict(),
        "validation_metrics": validation_metrics,
        "random_seed": config.random_seed,
        "participating_buildings": sorted(
            int(resolve_assignments(config)[client]["building_id"])
            for client in participants
            if client in resolve_assignments(config)
        ),
        "model_sha256": model_state_digest(model.state_dict()),
        "optimizer_state_included": False,
        "restoration_semantics": "model-only warm start; client optimizers reset each round",
    }


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        torch.save(payload, temporary_path)
        os.replace(temporary_path, path)
    except OSError:
        temporary_path.unlink(missing_ok=True)
        raise


def _validate_resume_compatibility(payload: dict[str, Any], scaler: Scaler) -> None:
    if payload.get("feature_order") != list(scaler.features):
        raise ValueError("Resume checkpoint feature order differs from Phase 5")
    if payload.get("target") != scaler.target:
        raise ValueError("Resume checkpoint target differs from Phase 5")
    if payload.get("window_days") != scaler.window_days:
        raise ValueError("Resume checkpoint window length differs from Phase 5")
    if payload.get("target_mean") != scaler.target_mean or payload.get(
        "target_std"
    ) != scaler.target_std:
        raise ValueError("Resume checkpoint target scaling differs from Phase 5")


def _with_experiment_id(config: FederatedConfig) -> FederatedConfig:
    if config.experiment_id is not None:
        return config
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return replace(config, experiment_id=f"fedavg-{stamp}-{uuid.uuid4().hex[:8]}")


def _resolve_path(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def _positive_count(metrics: MetricRecord, key: str) -> int:
    value = metrics[key]
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{key} must be a positive integer")
    return int(value)


def _finite_metric(metrics: MetricRecord, key: str) -> float:
    value = metrics[key]
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{key} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{key} must be finite")
    return result


def _nonnegative_metric(metrics: MetricRecord, key: str) -> float:
    value = _finite_metric(metrics, key)
    if value < 0:
        raise ValueError(f"{key} must be non-negative")
    return value


def _validate_digest(value: Any, key: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{key} must be a SHA-256 hex digest")
    try:
        int(value, 16)
    except ValueError as error:
        raise ValueError(f"{key} must be a SHA-256 hex digest") from error
    return value


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Flower ServerApp entry point used by `flwr run`."""
    config, overrides = _load_app_config(context.run_config)
    if "num-rounds" in overrides:
        overrides["num_rounds"] = overrides.pop("num-rounds")
    if "local-epochs" in overrides:
        overrides["local_epochs"] = overrides.pop("local-epochs")
    if overrides:
        values = config.as_dict()
        values.update(overrides)
        config = FederatedConfig.from_mapping(values)
    run_server(grid, config)


def _load_app_config(
    run_config: dict[str, Any],
) -> tuple[FederatedConfig, dict[str, Any]]:
    overrides = dict(run_config)
    configured_path = overrides.pop("federated-config", None)
    config_path = Path(
        configured_path
        or os.environ.get("FEDEMS_FEDERATED_CONFIG", str(DEFAULT_CONFIG))
    )
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config = load_federated_config(config_path)
    return config, overrides
