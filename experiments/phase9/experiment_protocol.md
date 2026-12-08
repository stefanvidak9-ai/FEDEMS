# Phase 9 — Step 45 Experimental Protocol

Status: Protocol and evidence audit complete; no external independent review claimed
Scope: Steps 45–46 (forecasting evaluation only)

## 1. Forecasting task

Predict next-day residential space-heating demand in kWh/day.

- Dataset: COFACTOR Residential Dataset 1
- Target: HtSpace_kWh_day
- Input window: preceding 7 complete days
- Input shape: 4 features x 7 days
- Features: HtSpace_kWh_day, Tout_mean_C,
  SolGlob_kWh_m2_day, WindSpd_mean_m_s
- Normalization: Phase 5 global training-only scaler
- Partitions: chronological train, validation and test

## 2. Existing experiments

- Step 32: single-building CNN, building 6479
- Step 33: centralized CNN, buildings 6479–6482
- Step 34: local-only CNN, buildings 6479–6482
- Step 44: physical FedAvg experiments with
  2, 4, 8 and 17 participating buildings

Experiment availability is recorded in experiment_matrix.csv.

Do not claim missing configurations were executed.

## 3. Verified consistency

- Step 33 and Step 34 use the same four buildings.
- The four-client FedAvg configuration maps to
  buildings 6479, 6480, 6481 and 6482.
- All 416 Phase 6 validation/test date assignments
  match the Step 21 chronological split.
- Person A and Person B scaler JSON contents match.
- Their different scaler SHA-256 values reflect
  different file bytes, not different JSON values.
- Both implementations reference DailyHeatingCNN.

The Step 45–48 audit completed the test-target/date, archived prediction,
checkpoint-reference and cross-method alignment checks. Results and unresolved
limitations are recorded in [the Phase 9 audit](../../docs/phase9/step45-48-audit.md).

## 4. Evaluation methods

Evaluate existing models and available baselines:

- Persistence
- Weekly seasonal naive
- Centralized CNN
- Local-only CNN
- FedAvg CNN

Use identical held-out test observations when
comparing methods.

Report MAE, RMSE and R-squared in original target
units where applicable, plus per-building results.

Calculate pooled MAE and RMSE from individual
prediction errors, not averages of building RMSE.

Also report building-level mean metrics separately.

Handle undefined R-squared explicitly.

## 5. Training budget and repetitions

Phase 6:
- Maximum 100 epochs
- Early stopping patience 15
- Batch size 32
- Learning rate 0.001
- Seed 42

Existing Step 44 FedAvg:
- 1 communication round
- 1 local epoch
- Batch size 32
- Learning rate 0.001
- Seed 42

Training budgets differ. Existing results permit
descriptive comparisons, not a fully controlled
comparison of learning algorithms.

One recorded run per configuration is available.
No repeated-seed variance or confidence intervals
may be claimed without additional experiments.

## 6. Step 46 outputs

- Archived CNN predictions and figures are under
  `docs/phase9/forecasting/`.
- The reproducible integrated build writes
  `results/phase9/experiment_results.csv`,
  `results/phase9/prediction_metrics.csv`,
  `results/phase9/hardware_metrics.csv`, and `results/phase9/figures/`.
- Rebuild instructions and output descriptions are in
  [the Phase 9 README](../../docs/phase9/README.md).

Convergence across rounds cannot be established
from single-round experiments.

Do not fabricate missing results or measurements.

## 7. Scope and handover

This protocol defines the forecasting evaluation (Steps 45–46). Hardware
sampling and the integrated method comparison (Steps 47–48) are documented in
the [Phase 9 README](../../docs/phase9/README.md). Historical CPU/RAM samples
were not collected; the monitor implementation is not physical measurement
evidence. Unresolved limitations and Phase 10 prerequisites are documented in
the [audit](../../docs/phase9/step45-48-audit.md) and
[readiness note](../../docs/phase9/phase10-readiness.md).
