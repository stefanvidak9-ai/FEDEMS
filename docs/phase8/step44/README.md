# Step 44 — Physical FedAvg scaling study (2 / 4 / 8 / 17 clients)

**Project:** Federated Learning on EMS Hardware (FEDEMS)  
**Task:** Daily residential space-heating demand forecasting, COFACTOR Residential Dataset 1  
**Status:** Required physical deployments and descriptive comparison completed on 2026-12-01; controlled fixed-data hardware-only scaling was optional and not performed.

## Executive summary

Flower-based federated CNN training was executed successfully on **2, 4, 8, and 17 physical Raspberry Pi SuperNodes**. All clients in each of the successful runs returned training and validation results without failures. The 4/8/17 deployments use the same initial model SHA-256, one FedAvg round, one local epoch, batch size 32, learning rate 0.001, and fixed random seed 42. A two-client physical test was previously completed as part of Step 43, but its full configuration and initial weight hash were not available in the evidence supplied for this report, so strict comparability to later runs cannot be established.

**Key limitation:** Increasing the client count also increases both the number of participating buildings and the validation population. A change in aggregate MAE or RMSE **cannot be attributed solely to hardware or client count**. Report the client count and the dataset size together.

## Results

All forecasts target `HtSpace_kWh_day`. Error metrics below are aggregated over the participating clients' validation samples; lower is better. `round_seconds` is the `total_round_seconds` field in `round_metrics.jsonl` for the newer experiments, **not** the entire Flower job wall-clock time.

| Physical clients | Buildings | Train windows | Validation windows | MAE (kWh/day) | RMSE (kWh/day) | Round seconds | Client failures |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2 | 406 | 118 | 163.2384 | 222.3217 | n/a | 0 |
| 4 | 4 | 812 | 236 | 164.6306 | 224.2469 | 9.8875 | 0 |
| 8 | 8 | 1,624 | 472 | 169.5542 | 228.1111 | 12.9148 | 0 |
| 17 | 17 | 3,451 | 1,003 | 202.7122 | 263.2197 | 20.5429 | 0 |

Machine-readable summary: [`comparison.csv`](comparison.csv), [`run_manifest.json`](run_manifest.json).

### Run identification and evidence

| Clients | Experiment identifier | Flower run ID | Evidence |
|---:|---|---|---|
| 2 | Step 43 physical 2-client validation | `15508270150486980733` | Step 43 README / physical test report; original artifact directory not supplied for this archive |
| 4 | `step44-physical-4clients-20261201-attempt4` | Not recorded here | ServerApp `round_metrics.jsonl`, checkpoints, client metrics |
| 8 | `step44-physical-8clients-20261201-attempt2` | Not recorded here | ServerApp `round_metrics.jsonl`, checkpoints, client metrics |
| 17 | `step44-physical-17clients-20261201-attempt1` | Not recorded here | ServerApp `round_metrics.jsonl`, checkpoints, 34 client metric records (17 train + 17 evaluate) |

**Do not associate** the failed or directory-collision Flower run IDs with the successful experiments; the successful numeric Flower IDs for the 4/8/17 runs were not retained in the provided transcript.

## Method

- **Architecture:** Flower 1.43.0 SuperLink/ServerApp coordinator and authenticated SuperNode/ClientApp workers, deployed on physical Raspberry Pi hardware. Secure TLS communication and separately registered authentication keys were used. No private keys or TLS server certificates are included in the repository archive.
- **Algorithm:** FedAvg with a CNN forecaster, one global communication round, trained freshly (not checkpoint-resumed) for the recorded 4/8/17 tests.
- **Per-client Phase 5 data:** 203 training, 59 validation and 45 held-out test sequences per building; each CNN input has shape `(4, 7)` (four features, seven days). The held-out test partitions were not used in training or reported validation.
- **Features, in model order:** `HtSpace_kWh_day`, `Tout_mean_C`, `SolGlob_kWh_m2_day`, and `WindSpd_mean_m_s`. Forecast target: `HtSpace_kWh_day`.
- **4/8/17 shared hyperparameters:** `num_rounds=1`, `local_epochs=1`, `batch_size=32`, `learning_rate=0.001`, `random_seed=42`, `min_successful_clients=num_clients`.
- **4/8/17 initial CNN model hash:** `e60b8bb9533f18c347f56309a861259c2d6a43381317057171654bbdd77a95c7`. The two-client initial hash was not verified from the supplied Step 43 evidence.
- **Hardware assignments:** `node-52` through `node-68` mapped to `building_6479` through `building_6495`, respectively; the smaller profiles use the corresponding first 2, 4 or 8 node/building pairs. The 17-profile mapping was verified for physical connectivity, ARM64 environment and data files.
- **Nested data expansion:** Each larger experiment includes the smaller group's buildings plus additional ones. Thus both learning data and evaluation data expand.
- **Actual worker stack for the later deployment:** Raspberry Pi ARM64, Python 3.11.2, Flower 1.43.0, PyTorch 2.15.0, NumPy 2.4.6, pandas 3.1.1. Some PyTorch wheels show a `+cu132` local version suffix even on ARM64; the CPU training path was verified. The older two-client physical run used Flower 1.43.0.

The 2-client study used a different, temporary experiment-specific CA and TLS endpoint `192.168.0.30:8000`. **Its CA must not be reused.** The 4/8/17 deployments used the later controller SuperLink `192.168.50.1:8000`. TLS endpoint differences do not by themselves establish equal measured network conditions.

## Interpretation and limitations

1. **Physical feasibility:** 2/2, 4/4, 8/8 and 17/17 physical workers trained and evaluated successfully in their respective successful one-round experiments. The 4/8/17 group explicitly had zero missing clients and successful aggregation and validation.
2. **Accuracy:** MAE changed from 163.24 to 164.63 to 169.55 to 202.71 kWh/day. RMSE also increased. This is **not a controlled estimate of the effect of client count**, because additional buildings may be harder to predict and the sample distribution changes.
3. **Runtime:** Reported one-round times from the same field were 9.89, 12.91 and 20.54 seconds for 4, 8 and 17 clients. Two-client round time is **not available from a comparable field**. The earlier Step 43 report instead gives 12 seconds of ClientApp compute and approximately 27 KB inbound / 49 KB outbound traffic, which cannot be substituted for round time.
4. **No convergence or model-quality claim:** These were single-round feasibility/scaling runs; one communication round does not show convergence or provide a production-quality accuracy estimate. No multi-seed confidence intervals or independent held-out test set evaluation are reported here.
5. **Metadata erratum:** The actual ServerApp source hardcodes `"physical_deployment": false` in `experiment_metadata.json` for the 4/8/17 runs. That field is inconsistent with observed physical SuperNode execution and must not be interpreted literally. Historical JSON results are preserved unmodified; this erratum is provided separately instead of rewriting evidence.
6. **Optional comparison not performed:** Fixed-data hardware-only scaling (same building samples across different physical client counts) was recommended if time allowed, but was not required and is not included.
7. **Security:** Private authentication keys, TLS CA private key, runtime tokens and full runtime logs must not be committed.

## Artifact structure

The accompanying `scripts/step44/collect_and_push.sh` collects and verifies **actual controller artifacts** before GitLab commit:

```text
docs/phase8/step44/
  README.md
  comparison.csv
  run_manifest.json
  artifacts/
    4-clients/  # round_metrics.jsonl, client_metrics.jsonl, checkpoint metadata,
                # experiment config/metadata, checkpoints/global_best.pt, global_latest.pt
    8-clients/  # same
    17-clients/ # same
  controller_snapshot/
    pyproject.toml
    configs/
      raspberry-pi-clients.json
      federated-training-step44-physical-4clients.json
      federated-training-step44-physical-8clients.json
      federated-training-step44-physical-17clients.json
  SHA256SUMS.txt
scripts/step44/
  collect_and_push.sh
```

The snapshot is a **frozen deployment record**, not an instruction to overwrite repository source files. The archive script verifies success, counts and matching model initialization from the controller's original JSONL files. It does not collect sensitive TLS/authentication state, raw training datasets or ephemeral Flower process logs. The 2-client results are documented from the earlier Step 43 README but have no controller checkpoint in this archive.

## Reproduction and follow-up

1. Use the repository's original Phase 5 split data (per building `train.npz`, `validation.npz`, `test.npz`, plus the common scaler/split); no data is embedded in this docs archive.
2. Inspect `controller_snapshot/` alongside the tracked code to confirm exact run configuration. For the 4/8/17 comparisons, use the same CNN initial state, hyperparameters and global scaler.
3. Provision physical Raspberry Pi SuperNodes with authenticated TLS. Do **not** reuse expired or temporary keys/CA from the Step 43 test.
4. Choose exactly the required number of connected SuperNodes for each experiment: the ServerApp checks `len(grid.get_node_ids()) == len(selected_clients)`.
5. Use a unique `experiment_id` for each re-run; the ServerApp refuses to reuse an existing output directory. Review per-client results and checkpoints before drawing conclusions.
6. If a hardware-only claim is needed, run additional experiments with an identical fixed data population across hardware counts and independent repeats. This was outside required Step 44 scope.

## Completion definition

The required Step 44 *physical* 2/4/8/17-client deployments and descriptive comparisons are complete. The reproducibility limits above must accompany any report or presentation. This is **not** a claim that additional clients independently improve or harm prediction quality. No Step 45 tasks are part of this archive.
