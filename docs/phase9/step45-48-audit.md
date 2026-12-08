# Phase 9 audit — Steps 45–48

Audit date: 2026-12-08. This report uses repository datasets, archived
predictions, local Phase 6 results/checkpoints, and archived physical
Step 44 logs. No model was retrained and no remote device was contacted.

## Step 45 — Controlled experiment design

### Verified configuration

All CNN methods use the Step 31 `DailyHeatingCNN`, four Phase 4/5 features in
the canonical order, a seven-day lookback, next-day `HtSpace_kWh_day`, and the
Phase 5 global training-only scaler. The same chronological train,
validation, and test partitions are used; each building has 203 training,
59 validation, and 45 test windows.

The primary population is buildings 6479–6482:

- **Centralized, Step 33:** 812 training windows and 236 validation windows;
  Adam, normalized-target MSE, learning rate 0.001, batch size 32, seed 42,
  maximum 100 epochs, early-stopping patience 15; selected by pooled
  validation RMSE; best epoch 38.
- **Local-only, Step 34:** the same 812/236 windows and optimizer settings;
  four independent models, seed 42, maximum 100 epochs, patience 15;
  each checkpoint selected on that building's validation RMSE; best epochs
  were 19, 17, 17, and 17.
- **FedAvg, Step 44, four clients:** the same four buildings and
  812/236 windows; seed 42, one communication round, one local epoch,
  batch size 32, learning rate 0.001, and all four clients required.
  The archived initial-state digest is
  `e60b8bb9533f18c347f56309a861259c2d6a43381317057171654bbdd77a95c7`.
- **FedAvg, 8/17 clients:** the same one-round/one-epoch settings and the
  same archived initial-state digest; buildings and data expand to 8/17
  (1,624/3,451 training and 472/1,003 validation windows).

Exact machine-readable entries are in
[`experiment_matrix.csv`](../../experiments/phase9/experiment_matrix.csv)
and the generated [`experiment_results.csv`](../../results/phase9/experiment_results.csv).

### Comparability and reproducibility limits

1. The centralized and local methods and the four-client FedAvg method use
   the same buildings, training windows, target dates, feature order, target
   transform, and held-out test observations. Their training budgets are not
   equal: Phase 6 trained up to 100 epochs with early stopping; Step 44 used
   one local epoch in one communication round. This is a descriptive model
   comparison, not a compute-matched algorithm comparison.
2. The 8/17-client FedAvg runs add buildings and samples. Their accuracy
   differences cannot be attributed only to client count or hardware scale.
3. Step 44's 4/8/17 logs agree on the seed-42 initial digest, but regenerating
   the model from the current local initializer and seed 42 produces digest
   `2430ca579710f884da73cd59bc7759158cf82176512df3bfb87acb91b75c2608`.
   The discrepancy is unresolved; archived 4/8/17 runs agree with one
   another, but exact cross-environment reinitialization is not verified.
4. Phase 6 checkpoints and result JSONs are available in the current local
   `results/phase6/` directory, but are ignored by Git. FedAvg 4/8/17
   checkpoints are archived under `docs/phase8/step44/artifacts/`. The
   two-client Step 43 checkpoint is absent, so no test prediction result is
   claimed for it.
5. Numeric Flower run IDs for successful Step 44 4/8/17 executions were not
   retained in the archive. Experiment IDs and the original server/client
   result records are retained.
6. No repeated seeds or uncertainty intervals exist. Checkpoint selection
   uses validation, not test results; the test set remains held out.

No evidence of test leakage was found in the inspected evaluation paths:
Phase 5 loader aligns NPZ rows to official Step 21 target dates, Step 33/34
documents use validation for selection, and Step 44 uses validation for its
best checkpoint.

## Step 46 — Prediction and metric validation

The audit independently compared all 1,710 archived CNN prediction rows with
inverse-transformed Phase 5 test targets by `(building_id, target_date)`.
There were no missing or duplicate pairs, off-period dates, non-finite
predictions, actual-value mismatches, or negative predictions. Each building
has the official 45 dates from 2022-11-07 through 2022-12-21.

MAE, RMSE, and R² were recomputed from the individual prediction errors:

- `MAE = mean(abs(predicted - actual))`
- `RMSE = sqrt(SSE / n)`
- `R² = 1 - SSE / SST`; R² is undefined for fewer than two observations or
  constant actual targets and is represented as missing, not fabricated.

Pooled metrics use all observations together; the CSV separately records
macro means of per-building MAE, RMSE, and defined R². The Step 30 persistence
and weekly seasonal-naive forecasts are rebuilt from the same Phase 5 test
windows and included in the unified comparison. The main five-method
four-building group was checked to use the exact same 180 target keys.

All archived CNN predictions are finite and positive. Ranges were:

- Centralized, 4 buildings: 479.72–1,555.02 kWh/day.
- Local-only, 4 buildings: 500.83–1,481.19 kWh/day.
- FedAvg, 4 / 8 / 17 buildings: 419.22–450.12 / 419.25–449.95 /
  422.99–491.53 kWh/day.

The narrow FedAvg ranges alongside very large held-out errors are consistent
with substantial underprediction in this test period; this observation does
not identify its cause. Existing Step 46 figures remain archived in
`docs/phase9/forecasting/figures/`; the integrated reproducible figures are
written to `results/phase9/figures/`.

## Step 47 — Physical Raspberry Pi resource evaluation

Existing verified data is limited to the 4/8/17-client Step 44 archives.
Per-client `training_seconds` is the ClientApp local training loop plus its
final training-loss pass; it excludes data loading, serialization,
communication, and validation. Round time is server-observed total round
elapsed time. The server's `aggregation_seconds` measures its recorded
training-reply validation/aggregation processing interval, not an exclusive
network/computation decomposition.

| Pi count | Mean local loop (s) | Max local loop (s) | Total round (s) | Server processing (s) | Successful / failed |
|---:|---:|---:|---:|---:|---:|
| 4 | 0.0518 | 0.0698 | 9.8875 | 0.0120 | 4 / 0 |
| 8 | 0.0332 | 0.0641 | 12.9148 | 0.0129 | 8 / 0 |
| 17 | 0.0517 | 0.1853 | 20.5429 | 0.0235 | 17 / 0 |

The slowest logged client was node-55 (4 clients), node-57 (8), and node-61
(17). There is no CPU, RAM, process-start, communication-time, or
per-client-byte evidence to establish whether those differences are caused
by hardware, network, OS scheduling, or other activity. The 2-client Step 43
report gives aggregate 12-second ClientApp compute and 27/49 KB inbound /
outbound, but has no comparable round timer or per-client records. The
generated [`hardware_metrics.csv`](../../results/phase9/hardware_metrics.csv)
keeps unavailable fields blank.

The new Linux `/proc` monitor is implemented and unit-tested but has not been
executed on a physical Pi. The approved manual measurement process and units
are in [`step47_pi_resources.md`](step47_pi_resources.md). No remote
experiment or infrastructure change was initiated.

## Step 48 — Integrated method comparison

| Method | Buildings | Test n | MAE (kWh/day) | RMSE (kWh/day) | R² |
|---|---:|---:|---:|---:|---:|
| Persistence | 4 | 180 | 53.583 | 80.126 | 0.9366 |
| Centralized CNN | 4 | 180 | 142.569 | 181.910 | 0.6730 |
| Local-only CNN | 4 | 180 | 163.782 | 202.620 | 0.5943 |
| FedAvg CNN | 4 | 180 | 742.993 | 806.156 | -5.4220 |
| Weekly seasonal naive | 4 | 180 | 228.111 | 289.724 | 0.1705 |
| FedAvg CNN | 8 | 360 | 756.767 | 818.254 | -5.8106 |
| FedAvg CNN | 17 | 765 | 876.194 | 969.355 | -4.2467 |

Against persistence, the four-building centralized CNN's MAE improvement is
-166.1% and its RMSE improvement is -127.1%; negative values mean worse
error, using `(persistence_error - model_error) / persistence_error * 100`.
Relative gains are not defined for R². Per-building metrics and both pooled
and macro summaries are in `prediction_metrics.csv`.

Persistence is best on each of the four buildings in this one test period.
Among the CNNs, centralized has lower test MAE and RMSE than local-only on
each building; FedAvg is substantially worse in the one-round result. The
FedAvg four-building model has high-demand underprediction in the archived
regime analysis, while the test period is seasonally different from
validation. These are results and plausible context, not causal findings.

## Validation executed

- Phase 5 target/date cross-check: 1,710 archived CNN predictions, zero
  mismatches.
- Independent pooled/per-building MAE, RMSE, and R² checks and four-building
  cross-method target alignment.
- New focused tests cover config/checkpoint associations, prediction period
  and target alignment, duplicate/non-finite/constant-target handling,
  pooled and macro metrics, hardware log normalization, `/proc` parsers,
  CPU/RAM/network units, network-counter deltas, and reproducible plots.
- `pytest -q tests/test_phase9_analysis.py tests/test_phase9_pi_resource_monitor.py`:
  14 passed at the time of this audit. Full regression validation is recorded
  in the task completion summary.
