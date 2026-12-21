# Block 3 — Physical FedAvg Experiment Handover

Date: 2026-12-21
Responsible: Person A

## 1. Objective

Complete the physical Raspberry Pi experiments prepared by Person B
and verify their reproducibility, prediction performance and hardware
monitoring coverage.

## 2. Experiment configuration

- Algorithm: FedAvg
- Model: CNN
- Target: Daily space-heating demand (kWh/day)
- Input window: 7 days
- Physical clients: 4
- Learning rate: 0.001
- Local epochs: 1
- Batch size: 32
- Maximum communication rounds: 50
- Early stopping start round: 20
- Early stopping patience: 15
- Random seeds: 42, 43, 44
- Minimum successful clients: 4

| Raspberry Pi | Building |
|---|---:|
| node-52 | 6479 |
| node-53 | 6480 |
| node-54 | 6481 |
| node-55 | 6482 |

All client datasets and shared preprocessing references were verified
against the local reference files before training.

## 3. Physical training results

| Seed | Flower run ID | Completed rounds | Best round | Validation RMSE |
|---|---|---:|---:|---:|
| 42 | 8169671783916499867 | 26 | 11 | 115.205 |
| 43 | 17413790850616757619 | 27 | 12 | 116.333 |
| 44 | 16234085812309138958 | 27 | 12 | 115.522 |

All three runs completed successfully through early stopping.

All 80 communication rounds involved four successful training and
validation clients. No missing clients or failed aggregation rounds
were observed.

## 4. Local versus physical reproducibility

The local and physical experiments achieved identical completed-round
counts and best-validation-round selections across all three seeds.

The maximum round-wise validation RMSE difference was approximately
0.04762 kWh/day.

Model parameter digests were not bitwise identical. However, the
observed differences in validation and held-out prediction metrics
were negligible.

The exact cause of the numerical differences was not established.
Differences in numerical execution environments are a possible cause.

## 5. Frozen test prediction accuracy

Three validation-selected physical checkpoints were evaluated without
further training. Each seed was evaluated on the same 180 frozen test
observations across four buildings.

| Method | MAE (kWh/day) | RMSE (kWh/day) | R2 |
|---|---:|---:|---:|
| Persistence | 53.583 | 80.126 | 0.9366 |
| Centralized CNN | 142.569 | 181.910 | 0.6730 |
| Local-only CNN | 163.782 | 202.620 | 0.5943 |
| Local FedAvg | 155.177 | 193.869 | 0.6260 |
| Physical FedAvg | 155.177 | 193.869 | 0.6260 |

The FedAvg results are means across three seeds. The historical
baselines have unequal training budgets and are descriptive
comparisons rather than fully controlled benchmarks.

Physical FedAvg reproduced the local held-out prediction accuracy.

Physical FedAvg performed better than the historical local-only CNN,
but worse than the centralized CNN and persistence.

Physical seed test RMSE:
- Seed 42: 210.094 kWh/day
- Seed 43: 199.795 kWh/day
- Seed 44: 171.718 kWh/day

Mean physical test RMSE: 193.869 kWh/day.
Population standard deviation: 16.218 kWh/day.

The three-seed mean is the primary reported result. Seed 44 must not
be selected retrospectively based on its superior frozen test result.

Historical baseline source:
../forecasting/forecasting_metrics_complete.csv

## 6. Hardware monitoring evidence

- Total communication rounds across seeds: 80
- Physical clients per round: 4
- Training monitoring CSV files: 320
- Evaluation monitoring CSV files: 320
- Total monitoring CSV files: 640
- Training monitoring samples: 2161
- Evaluation monitoring samples: 320
- Sampling interval: 0.25 seconds
- Missing or duplicate monitoring stages: none observed

All training-stage files contain CPU, RAM and multiple network
counter samples.

Evaluation stages contain only one monitoring sample per stage.
CPU utilization and network counter differences cannot be reliably
calculated for these single-sample evaluation stages.

Network counters are system-wide across non-loopback interfaces.
They must not be interpreted as Flower-only communication traffic.

Detailed hardware and scalability analysis is deferred to Block 4.

## 7. Deployment correction and provenance

The Flower application bundle originally omitted hardware_monitor.py
from its explicit inclusion configuration.

This was corrected in pyproject.toml.

Packaging fix commit: 4452859

Application bundle:
fedems.fedems-flower-fedavg.0-1-0.7eb00a73.fab

Bundle SHA-256:
7eb00a73e3e526ca7d837408cfbaef2a906984040269a3b6f5b9c235c89c9d57

Flower version: 1.43.0

Controller Python: 3.12.3
Raspberry Pi Python: 3.11.2
Physical PyTorch: 2.15.0+cu132

The local test evaluation used Python 3.12.13 and PyTorch 2.15.0.

The installed Flower application did not report a Git commit in its
experiment metadata. Independent bundle and commit provenance were
recorded instead.

## 8. Known checkpoint metadata limitation

After early stopping, the global_latest.pt checkpoint incorrectly
reports communication_round=50 and null validation metrics.

Its model weights match the actual final completed communication
round, as verified using model state digests.

The global_best.pt checkpoints have the correct selected round
and were verified against the corresponding round model digests.

The original experiment artifacts remain unchanged.
The metadata issue remains unresolved in the training implementation.
Do not use the incorrectly labelled latest checkpoint to resume runs
without correcting or validating the metadata.

The historical Step 44 digest discrepancy also remains documented
and unresolved.

## 9. Evidence and deliverables

Repository documentation:

- physical_campaign_20261221/physical_seed_summary.csv
- physical_campaign_20261221/prediction_accuracy_comparison.csv
- physical_campaign_20261221/figures/physical_local_convergence.png
- physical_campaign_20261221/figures/physical_prediction_accuracy.png

Evaluation and figure-generation implementations:

- scripts/block3/evaluate_block3_test.py
- scripts/block3/generate_physical_campaign_figures.py

Raw campaign evidence, relative to repository root:

results/phase9/block3/physical_campaign_20261221/

Original transferred archive:

block3-physical-campaign-20261221.tar.gz

Archive SHA-256:

c90f2c2bba30648a4f96578130904bbf1fc818739e92f34e4df936cae4c393a2

The archive checksum and collection of all 640 monitoring CSV files
were verified after transfer to the Mac.

Raw archives, detailed logs and predictions remain outside Git
tracking. Preserve the evidence separately.

## 10. Final conclusions and next steps

The physical Raspberry Pi federation successfully reproduced the
local FedAvg training convergence and held-out prediction accuracy.

The completed experiments demonstrate successful four-client
physical deployment and automatic hardware monitoring integration.

Prediction accuracy remains inferior to persistence, which is an
important research finding.

No additional main FedAvg training is planned.

All four campaign SuperNodes and the campaign SuperLink were stopped
after training. Their results were preserved.

Next: Block 4, A5-A8, covering hardware measurements, historical
2/4/8/17-client scalability, technical findings and final Phase 9
consolidation.

## 11. Git-trackable reproducibility evidence

Three physical validation-selected checkpoints and their aggregated
round metrics are preserved under:

physical_campaign_20261221/evidence/

SHA256SUMS records their verified file checksums.

The convergence figure generator uses these selected round metrics.
The complete campaign archive remains stored separately.
