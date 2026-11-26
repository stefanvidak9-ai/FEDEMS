"""Flower ClientApp for federated daily heating demand forecasting."""

from flwr.app import (
    ArrayRecord,
    Context,
    Message,
    MetricRecord,
    RecordDict,
)
from flwr.clientapp import ClientApp

from deployment.flower_train.client_data import load_client_data
from deployment.flower_train.local_training import train_local_cnn
from src.models.cnn import DailyHeatingCNN


app = ClientApp()


@app.train()
def train(msg: Message, context: Context) -> Message:
    """Train one building's CNN starting from received global weights."""

    # The Pi identity is supplied by local SuperNode configuration,
    # not by the server's training message.
    pi_id = context.node_config["physical-pi-id"]

    # Load only the dataset assigned to this client.
    building_id, scaler, building = load_client_data(pi_id)

    # Construct the established Phase 6 CNN architecture.
    model = DailyHeatingCNN(num_features=len(scaler.features))

    # Receive global weights from Flower and load them.
    received_weights = msg.content["arrays"].to_torch_state_dict()
    model.load_state_dict(received_weights, strict=True)

    # Read training settings from the incoming ConfigRecord.
    config = msg.content["config"]

    local_epochs = int(config["local-epochs"])
    batch_size = int(config["batch-size"])
    learning_rate = float(config["lr"])

    # Train only on this building's training split.
    metrics = train_local_cnn(
        model,
        building.splits["train"],
        local_epochs=local_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
    )

    # Return updated CNN parameters.
    arrays = ArrayRecord(model.state_dict())

    # Flower FedAvg uses "num-examples" for weighted aggregation.
    metric_record = MetricRecord(
        {
            "num-examples": metrics["num_examples"],
            "train_loss": metrics["train_loss"],
            "training_seconds": metrics["training_seconds"],
        }
    )

    return Message(
        content=RecordDict(
            {
                "arrays": arrays,
                "metrics": metric_record,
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

    # Load only the assigned building.
    building_id, scaler, building = load_client_data(pi_id)

    # Create the established CNN and load received weights.
    model = DailyHeatingCNN(num_features=len(scaler.features))
    received_weights = msg.content["arrays"].to_torch_state_dict()
    model.load_state_dict(received_weights, strict=True)

    # Evaluate without updating model weights.
    metrics = evaluate_local_cnn(
        model,
        building.splits["validation"],
        scaler,
    )

    return Message(
        content=RecordDict({
            "metrics": MetricRecord({
                "num-examples": metrics["num_examples"],
                "val_mae_kwh_day": metrics["val_mae_kwh_day"],
                "val_rmse_kwh_day": metrics["val_rmse_kwh_day"],
            }),
        }),
        reply_to=msg,
    )
