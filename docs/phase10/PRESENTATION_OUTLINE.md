# FEDEMS — Presentation outline

This is a content outline, not a slide deck. No approved slide template,
presentation duration, or institutional format was found in the repository.
Confirm those requirements before preparing a final presentation.

## 1. Title and scope

- FEDEMS: residential heating forecasts and federated learning on edge
  hardware.
- State the scope: Phase 4/5 data, Phase 6 models, and Phase 9 local/physical
  experiments.
- Identify that the talk uses operational research-question formulations
  until the original official wording is supplied.

## 2. Motivation and task

- Building-level heating forecasts for energy-management systems.
- One-day-ahead `HtSpace_kWh_day`; four input features over seven days.
- The practical question: how do simple baselines and CNN approaches compare,
  and can the specified federated workload complete on Raspberry Pis?

## 3. Data and experimental design

- COFACTOR Residential Dataset 1; buildings 6479–6482.
- Phase 5 chronological split: 203 train, 59 validation, 45 test samples per
  building.
- Frozen test window: 2022-11-07 through 2022-12-21; 180 total targets.
- Make clear that these results use real Phase 5 windows, not synthetic
  research data.

## 4. Methods

- Persistence and weekly seasonal-naive baselines.
- Shared 1D CNN, centralized versus independent local training.
- Four-client sample-weighted FedAvg, three seeds, validation-selected
  checkpoints.
- Distinguish the historical one-round result from the later multi-round
  three-seed result.

## 5. Forecast accuracy

- Show `figures/four_building_prediction_metrics.png`.
- Emphasize persistence as the best measured method on this test period.
- Report the local FedAvg mean: MAE 155.177, RMSE 193.869 kWh/day, R² 0.6260.
- State that budgets differ and these are descriptive, not causal
  comparisons.

## 6. Building- and seed-level variation

- Show `figures/per_building_test_mae.png` and
  `figures/fedavg_seed_variability.png`.
- Note centralized CNN outperformed the FedAvg mean on each building, while
  FedAvg versus independent local CNN was mixed per building.
- Three seeds are too few for strong population-level uncertainty claims.

## 7. Convergence and local/physical agreement

- Show `figures/fedavg_validation_convergence.png`.
- Selected best rounds were 11, 12, and 12; the run lengths were 26, 27, and
  27.
- Local and physical aggregate predictions are numerically close but not
  bitwise identical.

## 8. Raspberry Pi results

- Four devices, 80 total rounds, no reported client failures.
- Mean process CPU 99.82% of one core; mean train RSS 726.845 MiB; mean round
  17.014 s; nominal model tensor 7,236 bytes.
- Explain system-wide network-counter scope and the absence of energy,
  power, and thermal measurements.
- Raw monitoring archive is not present in this checkout; label these as
  Person A's tracked summaries, not an independently reprocessed raw dataset.

## 9. Scaling and limitations

- Historical 2/4/8/17-client one-round deployments.
- Both client count and training workload increased; do not call this
  controlled fixed-workload scaling.
- Short test period, prior test-score exposure, unequal budgets, three seeds,
  initialization discrepancy, and missing raw local-only evidence.

## 10. Conclusions and next steps

- Persistence remains the benchmark to beat.
- The recorded Raspberry Pi campaign demonstrates execution feasibility for
  this specific workload, not production readiness or energy efficiency.
- Obtain official research-question wording, report/presentation
  requirements, and the missing raw archive through approved channels before
  final submission.
