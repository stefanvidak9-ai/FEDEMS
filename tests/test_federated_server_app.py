"""Tests for Phase 8 Step 42 FedAvg coordination."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
from flwr.supercore.task_identity import TaskIdentity

from deployment.flower_train.client_app import train
from deployment.flower_train.client_data import load_client_data
from deployment.flower_train.config import FederatedConfig, load_federated_config
from deployment.flower_train.model_state import (
    create_global_model,
    load_model_state,
    model_state_digest,
    validate_client_state,
)
from deployment.flower_train.run_local_experiment import InProcessGrid
from deployment.flower_train.server_app import (
    ExperimentArtifacts,
    QuorumFedAvg,
    _atomic_torch_save,
    _checkpoint_payload,
    aggregate_global_validation_metrics,
    aggregate_train_metrics,
    load_global_checkpoint,
    _load_app_config,
    resolve_assignments,
    run_server,
)
from src.training.data import load_scaler


ROOT = Path(__file__).resolve().parents[1]


def _config(tmp_path: Path, **overrides) -> FederatedConfig:
    raw = json.loads((ROOT / "configs" / "federated-training.json").read_text())
    raw.pop("schema_version")
    raw["experiment_id"] = "step42-test"
    raw["output_directory"] = str(tmp_path)
    raw.update(overrides)
    return FederatedConfig.from_mapping(raw)


def _strategy(tmp_path: Path, config: FederatedConfig | None = None):
    config = config or _config(tmp_path)
    artifacts = ExperimentArtifacts(config)
    scaler = load_scaler(ROOT / config.processed_directory)
    model = create_global_model(len(scaler.features), config.random_seed)
    assignments = resolve_assignments(config)
    return QuorumFedAvg(
        config=config,
        assignments=assignments,
        model=model,
        scaler=scaler,
        artifacts=artifacts,
    ), model, scaler, artifacts


def _reply(
    *,
    client_id: str,
    building_id: int,
    parameters: dict[str, torch.Tensor],
    num_examples: int = 203,
    message_type: str = "train",
    metrics: dict | None = None,
    node_id: int = 1,
    received_model_sha256: str | None = None,
    trained_model_sha256: str | None = None,
) -> Message:
    TaskIdentity.task_id = 1
    TaskIdentity.run_id = 1
    TaskIdentity.node_id = node_id
    request = Message(
        content=RecordDict(),
        dst_node_id=node_id,
        message_type=message_type,
    )
    if metrics is None:
        metrics = {
            "num-examples": num_examples,
            "train_loss": 1.0,
            "training_seconds": 0.1,
            "server-round": 1,
        }
    return Message(
        content=RecordDict(
            {
                "arrays": ArrayRecord(torch_state_dict=parameters),
                "metrics": MetricRecord(metrics),
                "identity": ConfigRecord(
                    {
                        "physical-pi-id": client_id,
                        "building-id": building_id,
                        "received-model-sha256": received_model_sha256
                        or model_state_digest(create_global_model(4, 42).state_dict()),
                        "trained-model-sha256": trained_model_sha256
                        or model_state_digest(parameters),
                    }
                ),
            }
        ),
        reply_to=request,
    )


def test_global_model_initialization_is_deterministic_and_matches_phase5():
    first = create_global_model(num_features=4, seed=19)
    second = create_global_model(num_features=4, seed=19)
    assert first.num_features == 4
    assert list(first.state_dict()) == list(second.state_dict())
    assert all(
        torch.equal(first.state_dict()[key], second.state_dict()[key])
        for key in first.state_dict()
    )
    assert all(tensor.is_floating_point() for tensor in first.state_dict().values())


def test_server_initialized_state_loads_in_person_a_clientapp():
    model = create_global_model(num_features=4, seed=4)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    TaskIdentity.task_id = 1
    TaskIdentity.run_id = 1
    TaskIdentity.node_id = 0
    message = Message(
        content=RecordDict(
            {
                "arrays": ArrayRecord(torch_state_dict=model.state_dict()),
                "config": ConfigRecord(
                    {
                        "lr": 0.001,
                        "local-epochs": 1,
                        "batch-size": 32,
                        "mapping-profile": 2,
                        "random-seed": 4,
                        "server-round": 1,
                    }
                ),
            }
        ),
        dst_node_id=52,
        message_type="train",
    )
    context = _context("node-52")
    reply = train(message, context)
    assert not reply.has_error()
    loaded = reply.content["arrays"].to_torch_state_dict()
    assert list(loaded) == list(before)
    assert all(loaded[key].shape == before[key].shape for key in before)
    assert any(not torch.equal(loaded[key], before[key]) for key in before)
    assert reply.content["metrics"]["num-examples"] == 203


def _context(pi_id: str):
    from flwr.app import Context

    return Context(
        run_id=1,
        node_id=int(pi_id.split("-")[-1]),
        node_config={"physical-pi-id": pi_id},
        state=RecordDict(),
        run_config={},
    )


def test_state_loading_rejects_names_order_shape_dtype_and_nonfinite_values():
    model = create_global_model(num_features=4, seed=1)
    state = {key: value.clone() for key, value in model.state_dict().items()}
    load_model_state(model, state)

    reversed_state = dict(reversed(list(state.items())))
    with pytest.raises(ValueError, match="names or order"):
        load_model_state(model, reversed_state)

    bad_shape = dict(state)
    first_key = next(iter(bad_shape))
    bad_shape[first_key] = bad_shape[first_key].reshape(-1)
    with pytest.raises(ValueError, match="shape"):
        load_model_state(model, bad_shape)

    bad_dtype = dict(state)
    bad_dtype[first_key] = bad_dtype[first_key].double()
    with pytest.raises(TypeError, match="dtype"):
        load_model_state(model, bad_dtype)

    bad_finite = dict(state)
    bad_finite[first_key].view(-1)[0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        load_model_state(model, bad_finite)


def test_fedavg_uses_actual_unequal_training_window_counts(tmp_path):
    config = _config(tmp_path)
    strategy, model, _, _ = _strategy(tmp_path, config)
    assignments = {
        "node-52": {
            "logical_client_id": "client-01",
            "building_id": 6479,
            "expected_samples": {"train": 1, "validation": 2},
        },
        "node-53": {
            "logical_client_id": "client-02",
            "building_id": 6480,
            "expected_samples": {"train": 3, "validation": 3},
        },
    }
    strategy.assignments = assignments
    state_one = {key: torch.ones_like(value) for key, value in model.state_dict().items()}
    state_five = {key: torch.full_like(value, 5) for key, value in model.state_dict().items()}
    first = _reply(
        client_id="node-52",
        building_id=6479,
        parameters=state_one,
        num_examples=1,
        node_id=52,
    )
    second = _reply(
        client_id="node-53",
        building_id=6480,
        parameters=state_five,
        num_examples=3,
        node_id=53,
    )

    arrays, metrics = strategy.aggregate_train(1, [first, second])
    aggregated = arrays.to_torch_state_dict()
    assert all(torch.allclose(value, torch.full_like(value, 4)) for value in aggregated.values())
    assert metrics["num-training-examples"] == 4
    assert metrics["num-clients"] == 2


def test_aggregation_rejects_missing_client_quorum(tmp_path):
    strategy, model, _, _ = _strategy(tmp_path)
    reply = _reply(
        client_id="node-52",
        building_id=6479,
        parameters=model.state_dict(),
        node_id=52,
        trained_model_sha256="f" * 64,
    )
    with pytest.raises(RuntimeError, match="quorum not met"):
        strategy.aggregate_train(1, [reply])
    round_event = json.loads(strategy.artifacts.round_log.read_text().splitlines()[0])
    assert round_event["aggregation_status"] == "quorum-not-met"
    assert round_event["missing_clients"] == ["node-53"]


@pytest.mark.parametrize("invalid", ["shape", "nonfinite", "sample-count"])
def test_aggregation_rejects_invalid_client_updates(tmp_path, invalid):
    strategy, model, _, _ = _strategy(tmp_path)
    valid_state = {key: value.clone() for key, value in model.state_dict().items()}
    bad_state = {key: value.clone() for key, value in model.state_dict().items()}
    first_key = next(iter(bad_state))
    count = 203
    if invalid == "shape":
        bad_state[first_key] = bad_state[first_key].reshape(-1)
    elif invalid == "nonfinite":
        bad_state[first_key].view(-1)[0] = float("inf")
    else:
        count = 0
    replies = [
        _reply(
            client_id="node-52",
            building_id=6479,
            parameters=bad_state,
            num_examples=count,
            node_id=52,
        ),
        _reply(
            client_id="node-53",
            building_id=6480,
            parameters=valid_state,
            node_id=53,
        ),
    ]
    with pytest.raises(RuntimeError, match="quorum not met"):
        strategy.aggregate_train(1, replies)
    clients = [
        json.loads(line)
        for line in strategy.artifacts.client_log.read_text().splitlines()
    ]
    assert any(item["status"] == "invalid" for item in clients)


def test_invalid_nonfloating_client_state_is_rejected():
    model = create_global_model(num_features=4, seed=5)
    state = dict(model.state_dict())
    state["counter"] = torch.tensor(1, dtype=torch.int64)
    with pytest.raises(ValueError, match="names or order"):
        validate_client_state(model, state)


def test_global_validation_pools_errors_before_rmse():
    records = [
        RecordDict(
            {
                "metrics": MetricRecord(
                    {
                        "num-examples": 2,
                        "val_mae_kwh_day": 1.0,
                        "val_rmse_kwh_day": 1.0,
                        "val_abs_error_sum_kwh": 2.0,
                        "val_squared_error_sum_kwh2": 2.0,
                    }
                )
            }
        ),
        RecordDict(
            {
                "metrics": MetricRecord(
                    {
                        "num-examples": 3,
                        "val_mae_kwh_day": 4.0,
                        "val_rmse_kwh_day": 4.0,
                        "val_abs_error_sum_kwh": 12.0,
                        "val_squared_error_sum_kwh2": 48.0,
                    }
                )
            }
        ),
    ]
    result = aggregate_global_validation_metrics(records, "num-examples")
    assert result["global_val_mae_kwh_day"] == pytest.approx(14 / 5)
    assert result["global_val_rmse_kwh_day"] == pytest.approx(np.sqrt(10))
    assert result["global_val_rmse_kwh_day"] != pytest.approx((1 + 4) / 2)
    assert result["num-validation-examples"] == 5


def test_global_validation_pools_r2_from_actual_and_squared_sums():
    records = [
        RecordDict(
            {
                "metrics": MetricRecord(
                    {
                        "num-examples": 2,
                        "val_abs_error_sum_kwh": 2.0,
                        "val_squared_error_sum_kwh2": 2.0,
                        "val_actual_sum_kwh": 10.0,
                        "val_actual_squared_sum_kwh2": 50.0,
                    }
                )
            }
        ),
        RecordDict(
            {
                "metrics": MetricRecord(
                    {
                        "num-examples": 3,
                        "val_abs_error_sum_kwh": 12.0,
                        "val_squared_error_sum_kwh2": 48.0,
                        "val_actual_sum_kwh": 30.0,
                        "val_actual_squared_sum_kwh2": 450.0,
                    }
                )
            }
        ),
    ]
    result = aggregate_global_validation_metrics(records, "num-examples")
    actual_sum = 40.0
    actual_squared_sum = 500.0
    count = 5
    sse = 50.0
    sst = actual_squared_sum - actual_sum * actual_sum / count
    expected_r2 = 1.0 - sse / sst
    assert result["global_val_r2"] == pytest.approx(expected_r2)


def test_training_metric_aggregation_does_not_mix_global_validation():
    records = [
        RecordDict(
            {
                "metrics": MetricRecord(
                    {
                        "num-examples": 1,
                        "train_loss": 2.0,
                        "training_seconds": 1.0,
                        "server-round": 1,
                    }
                )
            }
        ),
        RecordDict(
            {
                "metrics": MetricRecord(
                    {
                        "num-examples": 3,
                        "train_loss": 6.0,
                        "training_seconds": 2.0,
                        "server-round": 1,
                    }
                )
            }
        ),
    ]
    result = aggregate_train_metrics(records, "num-examples")
    assert result["train_loss"] == pytest.approx(5.0)
    assert result["num-training-examples"] == 4
    assert "global_val_rmse_kwh_day" not in result


def test_checkpoint_saves_and_restores_identical_predictions(tmp_path):
    config = _config(tmp_path)
    scaler = load_scaler(ROOT / config.processed_directory)
    model = create_global_model(len(scaler.features), seed=config.random_seed)
    payload = _checkpoint_payload(
        model,
        scaler,
        communication_round=3,
        config=config,
        validation_metrics={"global_val_rmse_kwh_day": 12.5},
        participants=list(config.selected_clients),
    )
    assert payload["optimizer_state_included"] is False
    path = tmp_path / "round-3.pt"
    _atomic_torch_save(payload, path)
    restored, checkpoint = load_global_checkpoint(path)
    assert checkpoint["communication_round"] == 3
    assert checkpoint["participating_buildings"] == [6479, 6480]
    inputs = torch.randn(4, len(scaler.features), scaler.window_days)
    model.eval()
    restored.eval()
    with torch.no_grad():
        assert torch.equal(model(inputs), restored(inputs))


def test_final_global_checkpoint_is_saved_off_frequency(tmp_path):
    config = _config(tmp_path, checkpoint_frequency=2, num_rounds=1)
    artifacts = ExperimentArtifacts(config)
    run_server(
        InProcessGrid(config.selected_clients, config.mapping_profile),
        config,
        artifacts=artifacts,
    )

    checkpoint_path = artifacts.directory / "checkpoints" / "global_latest.pt"
    _, checkpoint = load_global_checkpoint(checkpoint_path)
    assert checkpoint["communication_round"] == 1
    events = [
        json.loads(line)
        for line in artifacts.checkpoint_log.read_text().splitlines()
    ]
    latest_events = [
        event for event in events if event["checkpoint_type"] == "global_latest"
    ]
    assert len(latest_events) == 1
    assert latest_events[0]["round"] == 1


def test_federated_config_is_reproducible_and_rejects_wrong_client_count():
    config = load_federated_config(ROOT / "configs" / "federated-training.json")
    assert config == load_federated_config(ROOT / "configs" / "federated-training.json")
    assert config.selected_clients == ("node-52", "node-53")
    assert config.min_successful_clients == 2

    raw = config.as_dict()
    raw["num_clients"] = 1
    with pytest.raises(ValueError, match="num_clients"):
        FederatedConfig.from_mapping(raw)


def test_flower_run_can_select_physical_seed_config():
    config, overrides = _load_app_config({
        "federated-config": "configs/block3-b7-physical-seed42.json",
    })

    assert config.experiment_id == "block3-b7-physical-seed42"
    assert config.random_seed == 42
    assert config.deployment_mode == "physical"
    assert overrides == {}


def test_physical_run_metadata_records_selected_devices(tmp_path):
    config = _config(tmp_path, deployment_mode="physical")
    artifacts = ExperimentArtifacts(config)
    run_server(
        InProcessGrid(config.selected_clients, config.mapping_profile),
        config,
        artifacts=artifacts,
    )

    metadata = json.loads(
        (artifacts.directory / "experiment_metadata.json").read_text()
    )
    assert metadata["physical_device_ids"] == list(config.selected_clients)


def test_block1_four_client_configs_are_valid(tmp_path):
    from glob import glob

    for path in glob(str(ROOT / "configs" / "fedavg-block1-*.json")):
        config = load_federated_config(path)
        assert config.selected_clients == (
            "node-52",
            "node-53",
            "node-54",
            "node-55",
        )
        assert config.mapping_profile == 4
        assert config.local_epochs == 1
        assert config.batch_size == 32
        assert config.learning_rate == pytest.approx(0.001)
        assert config.deployment_mode in {"local", "simulation", "physical"}
        if config.initial_checkpoint:
            assert (ROOT / config.initial_checkpoint).is_file()


def test_validation_early_stopping_trigger_is_recorded(tmp_path):
    config = _config(
        tmp_path,
        num_rounds=3,
        early_stopping_enabled=True,
        early_stopping_start_round=2,
        early_stopping_patience=1,
        early_stopping_min_delta=0.0,
    )
    strategy, _, _, _ = _strategy(tmp_path, config)
    strategy._last_validation_rmse = 100.0
    event = {
        "round": 2,
        "successful_clients": ["node-52", "node-53"],
    }
    strategy._finish_round(
        2,
        event,
        MetricRecord(
            {
                "global_val_mae_kwh_day": 110.0,
                "global_val_rmse_kwh_day": 110.0,
                "num-validation-examples": 118,
                "num-clients": 2,
            }
        ),
    )
    assert strategy._early_stopping_triggered is True
    assert event["early_stopping"]["triggered"] is True


def test_canonical_initial_checkpoints_reproduce_seed_digests():
    for seed, expected in (
        (42, "2430ca579710f884da73cd59bc7759158cf82176512df3bfb87acb91b75c2608"),
        (43, "860a8093c391a7c8e16f29ffb3a2713695f0b93fca687010856bacc659549365"),
        (44, "aab46d15b172feeb9ffc80437143fe9d0d378d3111428a946b6b64e399c486f2"),
    ):
        path = ROOT / "artifacts" / "block1" / f"canonical_initial_seed{seed}.pt"
        assert path.is_file()
        payload = torch.load(path, map_location="cpu", weights_only=True)
        assert payload["communication_round"] == 0
        assert payload["random_seed"] == seed
        model = create_global_model(4, seed)
        load_model_state(model, payload["model_state_dict"])
        assert model_state_digest(model.state_dict()) == expected


def test_standalone_pi_verifier_matches_canonical_seed42():
    from scripts.block1.verify_canonical_initial_model_pi import verify

    result = verify(
        ROOT / "artifacts" / "block1" / "canonical_initial_seed42.pt",
        seed=42,
    )
    assert result["model_state_digest"] == (
        "2430ca579710f884da73cd59bc7759158cf82176512df3bfb87acb91b75c2608"
    )
    assert result["model_compatibility"] == "passed"
    assert result["inference_finite"] is True


def test_selected_clients_resolve_to_distinct_mapped_buildings():
    config = load_federated_config(ROOT / "configs" / "federated-training.json")
    assignments = resolve_assignments(config)
    assert assignments["node-52"]["building_id"] == 6479
    assert assignments["node-53"]["building_id"] == 6480
    assert len({item["building_id"] for item in assignments.values()}) == 2


def test_unverified_physical_clients_cannot_be_selected():
    raw = load_federated_config(ROOT / "configs" / "federated-training.json").as_dict()
    raw.update(
        {
            "mapping_profile": 8,
            "selected_clients": ["node-56"],
            "num_clients": 1,
            "min_successful_clients": 1,
        }
    )
    config = FederatedConfig.from_mapping(raw)
    with pytest.raises(ValueError, match="not inventory-verified"):
        resolve_assignments(config)


def test_client_data_uses_explicit_local_data_paths(monkeypatch):
    monkeypatch.setenv(
        "FEDEMS_MAPPING_FILE",
        str(ROOT / "configs" / "raspberry-pi-clients.json"),
    )
    monkeypatch.setenv(
        "FEDEMS_PROCESSED_DIR",
        str(ROOT / "Dataset" / "processed"),
    )
    monkeypatch.setenv(
        "FEDEMS_SPLIT_FILE",
        str(ROOT / "docs" / "data_reports" / "step21_temporal_split.csv"),
    )
    building_id, _, building = load_client_data("node-52")
    assert building_id == 6479
    assert len(building.splits["train"].y) == 203


def test_global_model_seed_does_not_change_numpy_global_state():
    np.random.seed(123)
    expected = np.random.random()
    np.random.seed(123)
    create_global_model(num_features=4, seed=8)
    assert np.random.random() == expected
