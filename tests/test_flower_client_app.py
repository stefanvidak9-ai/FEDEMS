"""Automated tests for Phase 8 Step 41 Flower ClientApp."""

import numpy as np
import pytest
import torch

from flwr.app import (
    ArrayRecord,
    ConfigRecord,
    Context,
    Message,
    RecordDict,
)
from flwr.supercore.task_identity import TaskIdentity

from deployment.flower_train.client_app import train, evaluate
from deployment.flower_train.client_data import load_client_data
from src.models.cnn import DailyHeatingCNN


def create_message(message_type):
    """Create a standalone Flower message without a ServerApp."""

    TaskIdentity.task_id = 1
    TaskIdentity.run_id = 1
    TaskIdentity.node_id = 0

    torch.manual_seed(42)
    model = DailyHeatingCNN(num_features=4)

    initial_weights = {
        key: value.detach().clone()
        for key, value in model.state_dict().items()
    }

    records = {"arrays": ArrayRecord(initial_weights)}

    if message_type == "train":
        records["config"] = ConfigRecord({
            "lr": 0.001,
            "local-epochs": 1,
            "batch-size": 32,
        })

    message = Message(
        content=RecordDict(records),
        dst_node_id=52,
        message_type=message_type,
    )

    return message, initial_weights


def create_context(pi_id):
    """Simulate one client's local node configuration."""

    return Context(
        run_id=1,
        node_id=int(pi_id.split("-")[-1]),
        node_config={"physical-pi-id": pi_id},
        state=RecordDict(),
        run_config={},
    )


@pytest.mark.parametrize(
    "pi_id,expected_building",
    [("node-52", 6479), ("node-53", 6480)],
)
def test_client_training(pi_id, expected_building):
    """Each client trains on its assigned building."""

    building_id, _, _ = load_client_data(pi_id)
    assert building_id == expected_building

    message, initial_weights = create_message("train")
    reply = train(message, create_context(pi_id))

    assert reply.has_content()
    assert not reply.has_error()

    metrics = reply.content["metrics"]
    updated_weights = reply.content["arrays"].to_torch_state_dict()

    assert metrics["num-examples"] == 203
    assert np.isfinite(metrics["train_loss"])
    assert np.isfinite(metrics["training_seconds"])

    assert set(updated_weights) == set(initial_weights)
    assert len(updated_weights) == 6

    assert any(
        not torch.equal(initial_weights[key], updated_weights[key])
        for key in initial_weights
    )


@pytest.mark.parametrize("pi_id", ["node-52", "node-53"])
def test_client_evaluation(pi_id):
    """Each client evaluates on its own validation split."""

    message, initial_weights = create_message("evaluate")
    reply = evaluate(message, create_context(pi_id))

    assert reply.has_content()
    assert not reply.has_error()

    assert "metrics" in reply.content
    assert "arrays" not in reply.content

    metrics = reply.content["metrics"]

    assert metrics["num-examples"] == 59
    assert np.isfinite(metrics["val_mae_kwh_day"])
    assert np.isfinite(metrics["val_rmse_kwh_day"])
    assert metrics["val_rmse_kwh_day"] >= metrics["val_mae_kwh_day"]

    # The original incoming weights must remain unchanged.
    original = message.content["arrays"].to_torch_state_dict()
    assert all(
        torch.equal(initial_weights[key], original[key])
        for key in initial_weights
    )


def test_unknown_client_rejected():
    """An unassigned client must not load another building's data."""

    message, _ = create_message("train")

    with pytest.raises(ValueError, match="Expected one mapping"):
        train(message, create_context("node-99"))
