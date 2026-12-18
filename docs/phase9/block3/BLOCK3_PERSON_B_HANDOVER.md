# FEDEMS Block 3 — Person B Handover

## Status at handover

Local in-process FedAvg convergence (B5), controlled optimization (B6),
three-seed reproducibility (B7), and frozen held-out test comparison (B8) are
complete. The authorized physical Raspberry Pi federation and hardware
resource campaign have not been run; these remain for Person A.

Local round/client logs, experiment configs/metadata, and checkpoints are
included in [`evidence/local_runs/`](evidence/local_runs/). The archived
`experiment_metadata.json` files omit only the machine-specific absolute
Python executable path; round/client logs, configs, and checkpoint binaries
are preserved. The three canonical round-0 checkpoints required to start the
physical runs are tracked under `artifacts/block1/`. Flower's FAB format
excludes model-weight files, so the physical runbook transfers them separately
into the extracted app.

## B5 — Convergence

The canonical seed-42 checkpoint completed:

- 20-round diagnostic: best pooled validation RMSE 115.205 kWh/day at round
  11, MAE 82.881 kWh/day, R² 0.713.
- Fresh 50-round extension: early stopped at round 26 after 15 validation
  rounds without qualifying improvement.
- The best extension result remained round 11 and did not improve the
  20-round diagnostic's best checkpoint.
- Four clients participated in every completed round; no round failures
  occurred.

Evidence: [20-round run](evidence/local_runs/block3-b5-main-20round-seed42/)
and [50-round extension](evidence/local_runs/block3-b5-extension-50round-seed42/).

## B6 — Controlled optimization

Only two justified candidates were tested:

| Configuration | Completed rounds | Best validation RMSE | Best round |
|---|---:|---:|---:|
| Baseline: LR 0.001, epochs 1 | 26 | 115.205 kWh/day | 11 |
| LR 0.0005, epochs 1 | 37 | 117.423 kWh/day | 22 |
| LR 0.001, epochs 2 | 21 | 118.247 kWh/day | 6 |

The original `LR=0.001`, `epochs=1` configuration is frozen for B7. Neither
candidate improved RMSE or provided a compelling secondary tradeoff.

Configs: [lower learning rate](../../../configs/block3-b6-f1-lower-lr-seed42.json)
and [two local epochs](../../../configs/block3-b6-f2-two-local-epochs-seed42.json).
Evidence: [lower learning rate run](evidence/local_runs/block3-b6-f1-lower-lr-seed42/)
and [two local epochs run](evidence/local_runs/block3-b6-f2-two-local-epochs-seed42/).

## B7 — Three-seed reproducibility

The frozen configuration used LR 0.001, batch size 32, one local epoch, four
clients, and the same Phase 5 data partitions.

| Seed | Completed rounds | Best validation RMSE | Best MAE | Best R² | Best round |
|---:|---:|---:|---:|---:|---:|
| 42 | 26 | 115.205 kWh/day | 82.881 kWh/day | 0.7130 | 11 |
| 43 | 27 | 116.333 kWh/day | 86.243 kWh/day | 0.7074 | 12 |
| 44 | 27 | 115.522 kWh/day | 86.177 kWh/day | 0.7115 | 12 |

Across seeds:

- Mean best validation RMSE: 115.687 kWh/day; population SD: 0.475 kWh/day.
- Mean best validation MAE: 85.101 kWh/day; population SD: 1.569 kWh/day.

Evidence: [seed 42](evidence/local_runs/block3-b5-extension-50round-seed42/),
[seed 43](evidence/local_runs/block3-b7-seed43/), and
[seed 44](evidence/local_runs/block3-b7-seed44/).

## B8 — Frozen test comparison

The validation-selected global checkpoint from each seed was evaluated once
on the existing 180-observation held-out test split. Test observations were
not used for model selection or hyperparameter decisions.

| Seed | Test MAE | Test RMSE | Test R² |
|---:|---:|---:|---:|
| 42 | 172.564 kWh/day | 210.094 kWh/day | 0.5638 |
| 43 | 162.831 kWh/day | 199.795 kWh/day | 0.6055 |
| 44 | 130.137 kWh/day | 171.717 kWh/day | 0.7086 |

Three-seed mean test MAE: 155.177 kWh/day (population SD 18.147 kWh/day).
Mean test RMSE: 193.869 kWh/day (population SD 16.218 kWh/day).

For context, previously archived four-building results report persistence at
53.583/80.126 kWh/day MAE/RMSE and centralized/local-only CNN at
142.569/181.910 and 163.782/202.620 kWh/day. These are unequal-budget,
historical comparisons and should remain descriptive.

Evidence: [per-seed test metrics](fedavg_three_seed_test_metrics.json),
[summary](fedavg_three_seed_test_summary.json),
[aggregate figures](figures/). Row-level actual/prediction CSVs contain held-out
observations and are kept in the local ignored results directory rather than
uploaded to GitHub; the evaluation script can regenerate them.

## Physical deployment status

The physical campaign has not started. The recorded local artifact preflight
checks only the physical configs, four-client/building mapping, and canonical
initial checkpoints. It does not test SSH authentication, network
reachability, TLS, or Flower services. The user reports that controller-to-Pi
key authentication works and that authorized TLS material is available; these
were not independently verified in this workspace.

Use the [manual physical runbook](PHYSICAL_RUN_COMMANDS.md) for deployment.
It intentionally refers to locally configured SSH aliases and administrator-
provided endpoints rather than storing private network details in the repo.
Never commit passwords, private keys, or certificate private material.

Person A must not mark the physical campaign complete until:

- all four physical nodes are authorized and available,
- deployed code and Python dependencies match the validated environment,
- all three physical seed runs complete with four successful clients per round,
- validation, checkpoint, and monitoring records are collected for every run,
- monitoring records cover every completed client train/evaluate stage,
- experiment and round IDs are propagated and verified,
- network byte counter limitations and interpretation are documented.
