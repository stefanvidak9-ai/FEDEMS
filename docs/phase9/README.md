# FEDEMS — Phase 9: Forecasting Evaluation

## Scope and responsibility

**Person A:** Step 45 (controlled experimental design) and
Step 46 (forecasting accuracy evaluation).

**Person B:** Step 47 (hardware performance) and
Step 48 (integrated model comparison).

This package completes Person A's forecasting evaluation using
the experiments already performed. No additional training was
conducted during Phase 9.

## 1. Dataset and forecasting task

- Dataset: COFACTOR Residential Dataset 1
- Target: next-day `HtSpace_kWh_day` (kWh/day)
- Input: preceding seven complete days
- Input shape: `[4, 7]`
- Features: heating history, outdoor temperature,
  global solar irradiation and wind speed
- Scaling: Phase 5 global training-only z-score
- Splits: chronological train / validation / test
- Test observations: 45 per building

The main comparison uses buildings 6479–6482, giving 180
identical held-out test observations per method.

## 2. Dataset consistency

- The 4-client FedAvg mapping corresponds to buildings
  6479, 6480, 6481 and 6482.
- All 416 Phase 6 validation/test date assignments match
  the official Step 21 chronological splits.
- The Phase 6 scaler file has a different byte-level
  SHA-256 from the current GitLab scaler, but their parsed
  JSON contents are identical.
- The building 6479 training-window file hash matches
  the Phase 6 record.
- Centralized, local-only and FedAvg checkpoints passed
  architecture, feature-order, window and target-scaling
  compatibility checks.

## 3. Forecasting test results

### Four-building comparison

| Model | MAE (kWh/day) | RMSE (kWh/day) |
|---|---:|---:|
| Persistence | 53.583 | 80.126 |
| Centralized CNN | 142.569 | 181.910 |
| Local-only CNN | 163.782 | 202.620 |
| Weekly seasonal naive | 228.111 | 289.724 |
| FedAvg CNN, 1 round | 742.993 | 806.156 |

Persistence achieves the lowest test error in this
experiment. These results must not be interpreted as
evidence that federated learning is inherently inferior.

### Additional available CNN evaluations

| Model | Buildings | MAE | RMSE | R² |
|---|---:|---:|---:|---:|
| Single-building CNN | 1 | 188.042 | 226.154 | 0.552 |
| FedAvg CNN | 8 | 756.767 | 818.254 | -5.811 |
| FedAvg CNN | 17 | 876.194 | 969.355 | -4.247 |

The single-building result is a separate diagnostic.
The 8- and 17-building experiments use different test
populations from the 4-building comparison.

Full precision results, including R² and per-building
metrics, are in `forecasting/`.

## 4. Heating-demand regime analysis

For the four-building test set, demand was grouped by
observed daily heating demand:

- Low demand: bottom quartile, at most 1085.50 kWh/day
- High demand: top quartile, at least 1379.25 kWh/day

| Model | Low MAE | High MAE | High bias |
|---|---:|---:|---:|
| Centralized CNN | 116.98 | 145.27 | -117.34 |
| Local-only CNN | 106.96 | 199.58 | -193.16 |
| FedAvg CNN | 270.96 | 1090.58 | -1090.58 |

All values are in kWh/day. Bias is predicted minus actual.

The single-round FedAvg model substantially underpredicts
high heating demand.

The 4-client FedAvg model's validation mean observed demand
was approximately 337.82 kWh/day, versus 1173.78 kWh/day
in the test period. This seasonal difference is a possible
contributor to poor generalization, but causality has not
been established.

## 5. FedAvg verification and convergence

The four-client checkpoint reproduced its archived physical
validation metrics:

- Validation MAE: approximately 164.631 kWh/day
- Validation RMSE: approximately 224.247 kWh/day
- Validation observations: 236

Archived physical experiments used:

- Client counts: 2, 4, 8 and 17
- Communication rounds: 1
- Local epochs: 1
- Batch size: 32
- Learning rate: 0.001
- Random seed: 42

Convergence cannot be assessed from a single communication
round. The available round-one results are recorded in
`forecasting/convergence_results.csv`.

The original 2-client physical run was completed in Phase 8,
but its global checkpoint was not archived for Phase 9 test
evaluation. No 2-client test result is claimed.

## 6. Scientific limitations

1. Phase 6 CNNs used up to 100 epochs with early stopping;
   Phase 8 FedAvg used one local epoch in one round.
   Training budgets are not matched.
2. Increasing FedAvg client count also changes the number
   of buildings and the data population. Differences in
   accuracy cannot be attributed solely to client count.
3. No repeated-seed experiments or uncertainty intervals
   are available.
4. Only observed experimental results are reported.
   Missing configurations are marked in the matrix.
5. The existing physical-run metadata contains a known
   `physical_deployment: false` reporting inconsistency.
   The Step 44 experiments were executed on Raspberry Pis.
6. Step 47 hardware resource analysis and Step 48
   integrated comparison are outside Person A's scope.
7. The Phase 6 original checkpoints were provided separately
   by Person B; they are not part of this Phase 9 archive.

## 7. Files and reproducibility

Protocol and matrix:

- `../../experiments/phase9/experiment_protocol.md`
- `../../experiments/phase9/experiment_matrix.csv`

Evaluation scripts:

- `../../scripts/phase9/generate_test_predictions.py`
- `../../scripts/phase9/calculate_forecasting_metrics.py`
- `../../scripts/phase9/integrate_baselines.py`
- `../../scripts/phase9/create_forecasting_figures.py`

Archived results:

- `forecasting/forecasting_metrics_complete.csv`
- `forecasting/per_building_metrics_complete.csv`
- `forecasting/heating_regime_metrics.csv`
- `forecasting/convergence_results.csv`
- `forecasting/predictions/`
- `forecasting/figures/`

Original FedAvg checkpoints and physical experiment records
are archived under `docs/phase8/step44/`.

The scripts rely on the original Phase 5 inputs and the
separately provided Phase 6 artifacts. Their paths should be
reviewed when reproducing the evaluation on another machine.

## 8. Handover to Person B

Person A's Step 45–46 results are ready for use in Step 48.

Person B should account for the unequal training budgets,
seasonal test-set shift, persistence baseline performance,
absence of multi-round convergence measurements and
differences in participating buildings.

Existing Step 44 hardware and communication logs are
available under `docs/phase8/step44/artifacts/` for
Person B's Step 47 work.

No further experiments are included in Person A's
Phase 9 deliverables. Any model-improvement experiments
should be planned jointly after the original Phase 9
evaluation is completed.
