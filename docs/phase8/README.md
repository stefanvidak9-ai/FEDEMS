# Phase 8 — Step 41: Federated CNN ClientApp

## 1. Scope and status

Step 41 implements the Flower ClientApp for daily residential
space-heating demand forecasting on the FEDEMS project.

Implementation: completed and locally tested.
Hardware deployment: not performed.
ServerApp and FedAvg aggregation: outside Step 41.

Step 42 now implements the Flower FedAvg ServerApp around this ClientApp.
See the [Step 42 server and local integration guide](step42_server.md) for
the server strategy, test results, configuration, checkpoints, and the
completed physical Step 43 run.

Step 41 development branch:
feature/step41-clientapp

The ClientApp supports:
- Selecting a single building through local node configuration
- Loading processed Phase 5 datasets
- Receiving CNN weights through Flower ArrayRecord
- Performing local CNN training
- Returning updated CNN weights and training metrics
- Evaluating received weights on validation data
- Rejecting unknown client assignments

## 2. Software environment

Verified local development environment:
- Python 3.12.13
- Flower 1.43.0
- PyTorch 2.15.0
- NumPy 2.5.5
- pandas 3.1.1
- pytest 9.2.0

Installation from the FEDEMS repository root:

    python -m pip install -r requirements.txt \
        -r deployment/requirements-flower.txt

Check dependencies:

    python -m pip check

## 3. Dataset and model

Dataset:
COFACTOR Residential Dataset 1.

Prediction:
Daily space-heating energy demand, one day ahead.

Input:
Seven historical days, four features:
1. HtSpace_kWh_day
2. Tout_mean_C
3. SolGlob_kWh_m2_day
4. WindSpd_mean_m_s

CNN input dimensions:
(N, 4, 7)

Prediction target:
Next-day HtSpace_kWh_day.

Architecture:
Existing DailyHeatingCNN from src/models/cnn.py.

Data locations:
- Dataset/processed/
- Dataset/processed/global_scaler.json
- docs/data_reports/step21_temporal_split.csv

Client assignment configuration:
configs/raspberry-pi-clients.json

Initial assignments:
- node-52: building 6479
- node-53: building 6480

Each building has:
- Train: 203 samples
- Validation: 59 samples
- Test: 45 samples

The ClientApp loads one assigned building at a time.
It reuses Phase 5 normalization without refitting the scaler.

## 4. Source files

deployment/flower_train/__init__.py
    Python package marker.

deployment/flower_train/client_data.py
    Resolves client identity to building ID and loads one
    building's processed data.

deployment/flower_train/local_training.py
    Trains an existing CNN in place using Adam and MSE.

deployment/flower_train/local_evaluation.py
    Computes validation MAE and RMSE in kWh/day.

deployment/flower_train/client_app.py
    Registers Flower training and evaluation handlers.

tests/test_flower_client_app.py
    Tests two clients and rejects an unknown client.

docs/phase8/step41_interface.md
    Flower message and configuration contract.

## 5. Local training behavior

The training handler:
1. Reads physical-pi-id from context.node_config.
2. Loads the assigned building.
3. Creates the established CNN architecture.
4. Loads the CNN weights received in ArrayRecord.
5. Reads lr, local-epochs and batch-size.
6. Trains using the building's training split.
7. Returns updated weights and training metrics.

The received weights are the starting point for local training.
A fresh random model is not substituted for them.

The optimizer is created for each local training invocation.

Training loss is final MSE on normalized training targets.

## 6. Local evaluation behavior

The evaluation handler:
1. Loads the assigned building and received CNN weights.
2. Predicts using the validation split.
3. Inverse-transforms predictions and targets to kWh/day.
4. Calculates MAE and RMSE.
5. Returns metrics without modifying CNN weights.

Test data is not used for training or validation.

## 7. Flower message interface

See step41_interface.md for the exact message keys.

Training returns:
- Updated CNN ArrayRecord
- Training sample count
- Final normalized training MSE
- Local training duration

Evaluation returns:
- Validation sample count
- MAE in kWh/day
- RMSE in kWh/day

Server-side aggregation is not implemented in Step 41.

## 8. Reproduce automated tests

Run from the FEDEMS repository root.

ClientApp tests:

    PYTHONDONTWRITEBYTECODE=1 python -m pytest \
        -q tests/test_flower_client_app.py

Full project tests:

    PYTHONDONTWRITEBYTECODE=1 python -m pytest -q

Verified on 2026-11-26:
- ClientApp: 5 passed
- Complete suite: 55 passed, 51 subtests passed
- Two third-party Typer/Click deprecation warnings
- No test failures

Both building-specific training and evaluation handlers passed
standalone Flower Message tests.

## 9. Local result logs

results/phase8/step41/baseline_tests.txt
results/phase8/step41/dataset_loading_check.txt
results/phase8/step41/client_data_checks.txt
results/phase8/step41/cnn_weights_check.txt
results/phase8/step41/local_training_check.txt
results/phase8/step41/two_client_training_check.txt
results/phase8/step41/flower_message_check.txt
results/phase8/step41/local_evaluation_check.txt
results/phase8/step41/flower_evaluation_check.txt
results/phase8/step41/pytest_client_app.txt
results/phase8/step41/full_regression_tests.txt

These are local logs under results/, which is Git-ignored.
They are not part of the GitLab handover.

## 10. Step 42–43 integration status

The Step 41 handoff requirements were completed in Steps 42–43: the Flower
ServerApp and application bundle were added, runtime imports were verified in
the bundle, assigned Phase 5 data was staged and checked on each Pi, and
`physical-pi-id` was provided to both SuperNodes. A secure one-round physical
run completed with both clients. See the
[Step 42–43 runbook](step42_server.md) for measured results and the temporary
experiment-specific PKI details.

The Phase 7 `deployment/flower_smoke/` application remains a separate
communication-only experiment and was not used for the Step 43 training run.
