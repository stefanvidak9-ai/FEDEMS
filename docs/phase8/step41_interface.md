# Step 41 — Flower ClientApp Interface

Status: Implemented and locally tested
Flower version: 1.43.0
Integration agreement with Person B: Pending

## 1. Client identity

Read from:

    context.node_config["physical-pi-id"]

Expected local values:
- node-52
- node-53

The identity selects the building using:

    configs/raspberry-pi-clients.json

The default mapping profile is 2.

The server does not supply arbitrary dataset paths.
Unknown or duplicate client assignments are rejected.

## 2. Training request

Flower message type:

    train

Required incoming records:

    msg.content["arrays"]
        ArrayRecord containing the CNN state_dict

    msg.content["config"]
        ConfigRecord containing:

        "lr": float
        "local-epochs": int
        "batch-size": int

Example configuration values:

    lr = 0.001
    local-epochs = 1
    batch-size = 32

All CNN parameter names and dimensions must match
the existing DailyHeatingCNN architecture.

## 3. Training reply

Returned records:

    "arrays": ArrayRecord
        Updated CNN state_dict

    "metrics": MetricRecord
        "num-examples": int
        "train_loss": float
        "training_seconds": float

num-examples is the number of local training samples.
For the initial two buildings, this equals 203.

train_loss is the final training MSE on normalized targets.

training_seconds is local training-function duration,
not total network or federated-round duration.

The ServerApp must agree on the record and metric keys.

## 4. Evaluation request

Flower message type:

    evaluate

Required incoming record:

    msg.content["arrays"]
        ArrayRecord containing the CNN state_dict

No training settings are needed for evaluation.

## 5. Evaluation reply

Returned record:

    "metrics": MetricRecord
        "num-examples": int
        "val_mae_kwh_day": float
        "val_rmse_kwh_day": float

num-examples is the validation sample count.
For the initial two buildings, this equals 59.

Both error metrics use physical kWh/day units.

No updated model ArrayRecord is returned.
Validation must not modify CNN weights.

## 6. Data requirements

Processed data directory:

    Dataset/processed/

Global scaler:

    Dataset/processed/global_scaler.json

Chronological split information:

    docs/data_reports/step21_temporal_split.csv

Inputs have shape (N, 4, 7).
Targets have shape (N,).

The Phase 5 preprocessing and Phase 6 CNN remain unchanged.

## 7. Integration boundary

Step 41 provides the tested ClientApp handlers only.

Not included:
- ServerApp implementation
- FedAvg aggregation implementation
- Flower application packaging for deployment
- Raspberry Pi runtime configuration
- Physical federated training
- Final forecasting performance evaluation

The integration configuration and entry points must be
agreed with Person B before hardware deployment.
