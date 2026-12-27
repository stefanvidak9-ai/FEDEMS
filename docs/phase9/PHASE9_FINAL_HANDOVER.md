# FEDEMS — Final Phase 9 Handover

Date: 2026-12-21

## 1. Completed work

| Block | Responsibility | Deliverable |
|---|---|---|
| 1 | Person B | Reproducible FedAvg implementation and configuration |
| 2 | Person A | Automatic physical hardware monitoring |
| 3 | Person B and Person A | Three-seed training, physical deployment and accuracy evaluation |
| 4 | Person A | Hardware evaluation, historical scalability and consolidation |

## 2. Research questions

### Prediction accuracy

The project evaluates daily residential space-heating demand
forecasting using centralized CNN, local-only CNN and FedAvg CNN,
with persistence as a reference.

The final four-building frozen test MAE/RMSE/R2 results are:

| Method | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Persistence | 53.583 | 80.126 | 0.9366 |
| Centralized CNN | 142.569 | 181.910 | 0.6730 |
| Local-only CNN | 163.782 | 202.620 | 0.5943 |
| Local FedAvg | 155.177 | 193.869 | 0.6260 |
| Physical FedAvg | 155.177 | 193.869 | 0.6260 |

MAE and RMSE are in kWh/day. FedAvg results are three-seed means.
Historical baseline training budgets are unequal.

Physical FedAvg reproduced local convergence and held-out prediction
performance. Bitwise-identical model parameters were not established.

Persistence remained the strongest tested forecasting method.

### Hardware feasibility

Four Raspberry Pis successfully completed 80 communication rounds
across seeds 42, 43 and 44.

Key results:

- 640 monitoring CSV files collected and verified.
- Mean client CPU approximately 99.82% of one logical core.
- Mean host CPU approximately 26.29%.
- Mean training-stage process RSS 726.845 MiB.
- Maximum sampled training-stage process RSS 805.938 MiB.
- Mean local training routine duration 0.029598 seconds.
- Mean complete communication-round duration 17.014 seconds.
- Nominal model tensor payload 7236 bytes per model state.

The results support practical feasibility of the tested small CNN
on four Raspberry Pis.

### Scalability

Historical 2/4/8/17-client physical runs completed successfully.

For 4/8/17 clients, recorded server round durations were
9.888, 12.915 and 20.543 seconds respectively.

The 17-client run processed 4.25 times the four-client training
workload in approximately 2.08 times the recorded round duration.

This is descriptive scalability evidence, not a controlled
fixed-workload speedup experiment.

## 3. Deliverable index

### Block 3

- [Physical campaign handover](block3/BLOCK3_PERSON_A_PHYSICAL_HANDOVER.md)
- [Physical seed results](block3/physical_campaign_20261221/physical_seed_summary.csv)
- [Accuracy comparison](block3/physical_campaign_20261221/prediction_accuracy_comparison.csv)
- [Convergence and accuracy figures](block3/physical_campaign_20261221/figures/)
- [Selected physical checkpoints and round evidence](block3/physical_campaign_20261221/evidence/)

Block 3 was integrated into GitLab main through merge request !7,
with merge commit 9c2c882e.

### Block 4

- [Hardware evaluation report](block4/BLOCK4_HARDWARE_EVALUATION.md)
- [Hardware metrics by seed and device](block4/hardware_metrics.csv)
- [Hardware comparison by device](block4/hardware_by_node.csv)
- [Round timing](block4/round_timing_by_seed.csv)
- [Communication estimates](block4/communication_estimate.csv)
- [Historical scalability metrics](block4/scalability_metrics.csv)
- [Hardware and scalability figures](block4/figures/)

### Original evidence

- [Phase 9 historical forecasting archive](forecasting/)
- [Historical Step 44 experiments](../phase8/step44/)
- [Original experimental audit](step45-48-audit.md)

## 4. Preserved raw physical evidence

The complete campaign archive is retained separately from Git:

block3-physical-campaign-20261221.tar.gz

SHA-256:
c90f2c2bba30648a4f96578130904bbf1fc818739e92f34e4df936cae4c393a2

The extracted local campaign directory is:

results/phase9/block3/physical_campaign_20261221/

Raw datasets, detailed monitoring logs, individual test predictions
and private authentication material are not included in the new
Git commits.

Authorized team members can regenerate intermediate hardware
analysis using the separately preserved campaign evidence.

## 5. Outstanding limitations

- Historical Step 44 initialization digest discrepancy.
- Non-bitwise-identical local and physical model parameters.
- Incorrect latest-checkpoint round metadata after early stopping.
- Unequal historical baseline training budgets.
- Limited historical 2-client evidence.
- Single-round historical scalability comparisons.
- Unavailable historical CPU and RAM measurements.
- Single-sample evaluation-stage monitoring.
- Incomplete end-to-end network traffic measurements.
- No power, energy or thermal characterization.

These limitations must accompany research conclusions and
future experimental comparisons.

## 6. Phase 10 handover

The agreed four-block Phase 9 experimental scope is complete.

No additional main FedAvg training is planned.

Formal Phase 9 acceptance and Phase 10 Steps 49/50 requirements
remain subject to the approved project plan and supervisor assessment.

See [Phase 10 readiness](phase10-readiness.md).

Phase 10 implementation is not part of this handover.

## Initial verification outcome before artifact recovery

The new physical evidence checksums were verified and the five
Block 4 analysis tables were regenerated with identical contents.

Existing Phase 9 unit-test results:
- 12 passed.
- 2 failed because original local Phase 6 artifacts are unavailable.

Affected tests:
- test_experiment_catalog_points_to_real_checkpoint_and_explicit_gaps
- test_phase9_package_csvs_and_figures_are_reproducible

Both failures reported FileNotFoundError for:
results/phase6/step32_building_6479/metrics.json

The existing FEDEMS, FEDEMS-block2 and FEDEMS-block3 local clones
were checked. The original Phase 6 training artifacts were not
found in their results/phase6 directories.

No test assertions were disabled and no historical artifacts were
fabricated or regenerated. Full legacy package verification remains
dependent on recovery of the original Phase 6 artifacts.

## Follow-up verification — 2026-12-21

The original Phase 6 training artifacts were recovered from a
separate local backup directory.

All nine required files (three metrics files and six model
checkpoints) were copied and verified against the original backup.

After restoring these artifacts to the expected results/phase6
directory, the previously affected Phase 9 unit tests passed.

The earlier missing-artifact test failures are therefore resolved
on the verified workstation.

No models were retrained, no test assertions were disabled, and
no historical metrics were regenerated.

The recovered Phase 6 artifacts remain outside Git tracking.
Other workstations require access to the original artifacts
through the team's approved storage procedure.
