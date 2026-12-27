# FEDEMS Phase 9 — Experimental Evaluation

## Current status — 2026-12-21

The agreed four-block Phase 9 experimental workflow has been completed
within the documented experimental scope.

| Work block | Outcome |
|---|---|
| Block 1 | Reproducible FedAvg preparation |
| Block 2 | Physical hardware monitoring integration |
| Block 3 | Three-seed local and physical FedAvg experiments |
| Block 4 | Hardware evaluation, scalability analysis and consolidation |

### Updated four-building prediction results

| Method | MAE (kWh/day) | RMSE (kWh/day) | R2 |
|---|---:|---:|---:|
| Persistence | 53.583 | 80.126 | 0.9366 |
| Centralized CNN | 142.569 | 181.910 | 0.6730 |
| Local-only CNN | 163.782 | 202.620 | 0.5943 |
| Local FedAvg | 155.177 | 193.869 | 0.6260 |
| Physical FedAvg | 155.177 | 193.869 | 0.6260 |

The new FedAvg results are three-seed means evaluated using the
same frozen four-building test dataset. Historical baselines have
unequal training budgets.

### Updated physical evidence

Four Raspberry Pis completed 80 communication rounds across seeds
42, 43 and 44, with automatic collection of 640 monitoring CSV files.

Mean client process CPU utilization was approximately 99.82% of one
core. Mean process RSS was 726.845 MiB and the maximum sampled
training-stage RSS was 805.938 MiB.

Mean complete communication-round duration was 17.014 seconds.

Historical deployments with 2, 4, 8 and 17 clients were successful,
subject to the documented evidence and comparability limitations.

The summary tables, round logs, and selected checkpoints are tracked.
However, the raw monitoring archive and six other detailed local-only
campaign items listed in Person A's manifest are absent from this checkout;
the 640-file collection therefore cannot be independently reprocessed here.

### Current deliverables

- [Final Phase 9 handover](PHASE9_FINAL_HANDOVER.md)
- [Block 3 physical campaign](block3/BLOCK3_PERSON_A_PHYSICAL_HANDOVER.md)
- [Prediction accuracy tables and figures](block3/physical_campaign_20261221/)
- [Block 4 hardware evaluation](block4/BLOCK4_HARDWARE_EVALUATION.md)
- [Hardware metrics](block4/hardware_metrics.csv)
- [Scalability metrics](block4/scalability_metrics.csv)
- [Hardware and scalability figures](block4/figures/)

The historical Step 44 initialization mismatch remains unresolved.
The new campaign demonstrates numerical reproducibility, not
bitwise-identical model parameters.

The four-block scope is complete with these disclosed limitations.
Formal Phase 9 acceptance remains subject to the project requirements
and supervisor assessment.

The user-provided Phase 10 Block 2 research-package assignment is being
addressed in [docs/phase10](../phase10/README.md). That package records the
final report draft, reproducibility checks, and missing formal requirements;
it does not replace supervisor acceptance or the official report template.

## Historical evaluation snapshot

The following original December 8 assessment is preserved for
historical reference. Its one-round results and unverified monitoring
status describe the earlier experiments, not the current campaign.

---

## Status at 2026-12-08

| Step | Status | Evidence and remaining limit |
|---|---|---|
| 45 — Controlled experiments | **PARTIALLY COMPLETE** | The configurations, four-building data alignment, and training budgets were audited and recorded in [`experiment_matrix.csv`](../../experiments/phase9/experiment_matrix.csv). Phase 6 and Phase 8 share seed 42, but the archived Step 44 initial-weight digest does not reproduce from the current local model initializer; exact cross-environment initial-weight equality is therefore unverified. Phase 6 also used up to 100 epochs while FedAvg used one local epoch and one round. |
| 46 — Prediction quality | **VERIFIED** | All 1,710 archived CNN predictions were checked against the official Phase 5 test targets/dates. There are 45 observations per building, no duplicate/missing/non-finite rows, and pooled MAE/RMSE/R² were recomputed from predictions. |
| 47 — Raspberry Pi resources | **IMPLEMENTED BUT NOT FULLY VERIFIED** | The 4/8/17-client physical archives provide per-client local training-loop times, round times, aggregation processing times, and participation status. No archived CPU/RAM samples or per-client network byte counts exist. A tested `/proc` monitor is ready for an authorized physical measurement; it has not yet been run on a Pi. |
| 48 — Method comparison | **VERIFIED, DESCRIPTIVE** | Centralized, local-only, FedAvg, persistence, and weekly seasonal-naive predictions were compared on the same 180 held-out targets for buildings 6479–6482. Training budgets are unequal, and the 8/17-client results use larger nested building populations; do not infer a causal client-count effect. |

Phase 9 is **not fully complete** until Step 47 receives physical CPU/RAM monitoring evidence and the Step 45 initialization reproducibility discrepancy is resolved or accepted as a limitation.

## Forecasting contract and dataset validation

- Dataset: COFACTOR Residential Dataset 1; target `HtSpace_kWh_day` in kWh/day.
- Each prediction uses the preceding seven complete days and predicts the next day.
- Input shape: `[4, 7]`; feature order is `HtSpace_kWh_day`,
  `Tout_mean_C`, `SolGlob_kWh_m2_day`, `WindSpd_mean_m_s`.
- Phase 5 global training-only z-score scaling and chronological partitions
  are preserved. The held-out test period is 2022-11-07 through 2022-12-21
  (45 target dates per building).
- Every archived prediction's actual value matches the inverse-transformed
  Phase 5 test target for its `(building_id, target_date)` key.
- No predictions were clipped. Archived CNN prediction ranges are finite and
  non-negative; detailed inputs and outputs remain in the prediction CSVs.

## Main four-building test results

The following methods use the same 180 building/date targets. MAE and RMSE
are pooled over observations; R² is computed from pooled SSE/SST. Macro
building averages are separately available in
[`prediction_metrics.csv`](../../results/phase9/prediction_metrics.csv).

| Method | MAE (kWh/day) | RMSE (kWh/day) | R² |
|---|---:|---:|---:|
| Persistence | 53.583 | 80.126 | 0.9366 |
| Centralized CNN | 142.569 | 181.910 | 0.6730 |
| Local-only CNN | 163.782 | 202.620 | 0.5943 |
| FedAvg CNN, 4 buildings | 742.993 | 806.156 | -5.4220 |
| Weekly seasonal naive | 228.111 | 289.724 | 0.1705 |

Persistence is the best of these measured test predictors. On this run,
centralized CNN reduced MAE by 12.9% relative to local-only CNN, while FedAvg
had substantially larger errors than both CNNs and persistence. The FedAvg
test R² below zero means its pooled predictions were worse than predicting
the pooled observed mean. These are descriptive results from one seed and
one FedAvg round, not evidence that federated learning is generally inferior.

The 8- and 17-building FedAvg test results are 756.767 / 818.254 and
876.194 / 969.355 kWh/day MAE / RMSE, respectively. Their populations
increase with the client count and are not directly controlled comparisons.
The 2-client physical run has no archived global checkpoint or test
predictions; no 2-client test metric is reported.

## Physical resource evidence

For the archived Step 44 runs:

- 4 clients: average local training loop 0.0518 s/client; maximum 0.0698 s;
  server-observed round 9.8875 s; 4/4 clients succeeded, zero failures.
- 8 clients: average 0.0332 s/client; maximum 0.0641 s; round 12.9148 s;
  8/8 succeeded, zero failures.
- 17 clients: average 0.0517 s/client; maximum 0.1853 s; round 20.5429 s;
  17/17 succeeded, zero failures.
- Server `aggregation_seconds` were 0.0120, 0.0129 and 0.0235 s,
  respectively. The server field is not a full exclusive decomposition of
  the round.
- Step 43's two-client run reports 12 seconds of aggregate ClientApp compute
  and 27 KB inbound / 49 KB outbound for the Flower run. These figures are
  not per-client timings, exact byte counts, or a comparable round duration.

The archived `training_seconds` covers the local training loop and final
training-loss pass, not data loading, model serialization, validation, or
communication. Total round time is much larger than that local loop, but the
archives do not isolate communication, synchronization, process startup, or
wait time. CPU utilization, RAM, exact model payload bytes, and per-client
network bytes were not measured. No CPU/RAM zeroes or simulated values have
been inserted into the generated hardware CSV.

## Files and reproduction

Tracked audit and protocol:

- [`step45-48-audit.md`](step45-48-audit.md)
- [`step47_pi_resources.md`](step47_pi_resources.md)
- [`phase10-readiness.md`](phase10-readiness.md)
- [`experiment_protocol.md`](../../experiments/phase9/experiment_protocol.md)
- [`experiment_matrix.csv`](../../experiments/phase9/experiment_matrix.csv)
- Existing predictions, metrics, and figures under `forecasting/`
- Physical run configuration, checkpoints, and logs under
  [`docs/phase8/step44/`](../phase8/step44/)

Generated local outputs (ignored by Git) are in `results/phase9/`:

- `experiment_results.csv`
- `prediction_metrics.csv`
- `hardware_metrics.csv`
- `figures/` — pooled test comparison, per-building MAE, building 6479
  forecasts, physical round runtime, per-client local runtime, participation,
  and FedAvg validation/test-by-profile.

Rebuild those files from the repository root with the project's Python 3.11–3.13
environment:

```powershell
python -m pip install -r requirements.txt -r requirements-phase9.txt
python -m scripts.phase9.build_phase9_package
python -m pytest -q tests/test_phase9_analysis.py tests/test_phase9_pi_resource_monitor.py
```

The build command validates archived forecasts against the local Phase 5
arrays and refuses to overwrite an existing output file. Use a new
`--output-dir` to retain prior generated versions. Original Phase 6
checkpoints remain local under `results/phase6/`; archived FedAvg checkpoints
are in `docs/phase8/step44/artifacts/`. The two-client checkpoint was not
archived.

Phase 10 Steps 49 and 50 are not defined in this repository. See the readiness
note for the exact external requirements needed before claiming Phase 10 is
formally ready.
