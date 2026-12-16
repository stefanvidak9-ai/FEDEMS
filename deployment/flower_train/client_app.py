"""Flower ClientApp for federated daily heating demand forecasting."""

from flwr.app import (
    ArrayRecord,
    ConfigRecord,
    Context,
    Message,
    MetricRecord,
    RecordDict,
)
from flwr.clientapp import ClientApp

from deployment.flower_train.client_data import load_client_data
from deployment.flower_train.hardware_monitor import monitor_stage
from deployment.flower_train.local_training import train_local_cnn
from deployment.flower_train.model_state import load_model_state, model_state_digest
from src.models.cnn import DailyHeatingCNN


app = ClientApp()


@app.train()
def train(msg: Message, context: Context) -> Message:
    """Train one building's CNN starting from received global weights."""

    # The Pi identity is supplied by local SuperNode configuration,
    # not by the server's training message.
    pi_id = context.node_config["physical-pi-id"]
    config = msg.content["config"]
    profile = int(config.get("mapping-profile", 2))

    # Load only the dataset assigned to this client.
    building_id, scaler, building = load_client_data(pi_id, profile=profile)

    # Construct the established Phase 6 CNN architecture.
    model = DailyHeatingCNN(num_features=len(scaler.features))

    # Receive global weights from Flower and load them.
    received_weights = msg.content["arrays"].to_torch_state_dict()
    load_model_state(model, received_weights)
    received_model_sha256 = model_state_digest(model.state_dict())

    # Read training settings from the incoming ConfigRecord.
    local_epochs = int(config["local-epochs"])
    batch_size = int(config["batch-size"])
    learning_rate = float(config["lr"])

    # Train only on this building's training split.
    with monitor_stage(
        experiment_id=config.get("experiment-id"),
        physical_pi_id=pi_id,
        building_id=building_id,
        mapping_profile=profile,
        round_number=int(config.get("server-round", 1)),
        stage="train",
    ):
        metrics = train_local_cnn(
            model,
            building.splits["train"],
            local_epochs=local_epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            seed=int(config.get("random-seed", 42)),
        )
    trained_model_sha256 = model_state_digest(model.state_dict())
    if trained_model_sha256 == received_model_sha256:
        raise RuntimeError("Local CNN training did not change model parameters")

    # Return updated CNN parameters.
    arrays = ArrayRecord(model.state_dict())

    # Flower FedAvg uses "num-examples" for weighted aggregation.
    metric_record = MetricRecord(
        {
            "num-examples": metrics["num_examples"],
            "train_loss": metrics["train_loss"],
            "training_seconds": metrics["training_seconds"],
            "server-round": int(config.get("server-round", 1)),
        }
    )

    return Message(
        content=RecordDict(
            {
                "arrays": arrays,
                "metrics": metric_record,
                "identity": ConfigRecord({
                    "physical-pi-id": pi_id,
                    "building-id": building_id,
                    "received-model-sha256": received_model_sha256,
                    "trained-model-sha256": trained_model_sha256,
                }),
            }
        ),
        reply_to=msg,
    )


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    """Evaluate received CNN weights on one building's validation data."""

    from deployment.flower_train.local_evaluation import evaluate_local_cnn

    # Read the client's local identity.
    pi_id = context.node_config["physical-pi-id"]
    config = msg.content.get("config", {})
    profile = int(config.get("mapping-profile", 2))

    # Load only the assigned building.
    building_id, scaler, building = load_client_data(pi_id, profile=profile)

    # Create the established CNN and load received weights.
    model = DailyHeatingCNN(num_features=len(scaler.features))
    received_weights = msg.content["arrays"].to_torch_state_dict()
    load_model_state(model, received_weights)
    received_model_sha256 = model_state_digest(model.state_dict())

    # Evaluate without updating model weights.
    with monitor_stage(
        experiment_id=config.get("experiment-id"),
        physical_pi_id=pi_id,
        building_id=building_id,
        mapping_profile=profile,
        round_number=int(config.get("server-round", 1)),
        stage="evaluate",
    ):
        metrics = evaluate_local_cnn(
            model,
            building.splits["validation"],
            scaler,
        )

    evaluation_metrics = {
                "num-examples": metrics["num_examples"],
                "val_mae_kwh_day": metrics["val_mae_kwh_day"],
                "val_rmse_kwh_day": metrics["val_rmse_kwh_day"],
                "val_abs_error_sum_kwh": metrics["val_abs_error_sum_kwh"],
                "val_squared_error_sum_kwh2": metrics[
                    "val_squared_error_sum_kwh2"
                ],
                "val_actual_sum_kwh": metrics["val_actual_sum_kwh"],
                "val_actual_squared_sum_kwh2": metrics[
                    "val_actual_squared_sum_kwh2"
                ],
                "server-round": int(config.get("server-round", 1)),
            }
    if metrics["val_r2"] is not None:
        evaluation_metrics["val_r2"] = float(metrics["val_r2"])

    return Message(
        content=RecordDict({
            "metrics": MetricRecord(evaluation_metrics),
            "identity": ConfigRecord({
                "physical-pi-id": pi_id,
                "building-id": building_id,
                "received-model-sha256": received_model_sha256,
            }),
        }),
        reply_to=msg,
    )
