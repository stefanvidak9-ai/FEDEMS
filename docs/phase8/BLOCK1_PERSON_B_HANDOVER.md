# FEDEMS Block 1 — Person B Handover

**Overall status: COMPLETE WITH DOCUMENTED LIMITATIONS — READY FOR PERSON A**

## Section A — Block 1 completion

| Work item | Status | Evidence |
|---|---|---|
| B1 — Reproducibility | COMPLETE; HISTORICAL LIMITATION DOCUMENTED | Canonical seed-42/43/44 checkpoints are generated and reload to the same state digest. The seed-42 checkpoint also passed the no-training verifier on Raspberry Pi node-52. The historical Step 44 seed-42 digest discrepancy remains documented; existing checkpoints are preserved. |
| B2 — FedAvg and metrics | COMPLETE AND VERIFIED | FedAvg sample weighting, stale-state rejection, quorum checks, checkpoint integrity, pooled MAE/RMSE/R², inverse normalization and deployment metadata were verified. |
| B3 — Experiment preparation | COMPLETE AND VERIFIED | Four-client 20-round and 50-round local/in-process-ready configurations exist for buildings 6479–6482. Three seeds are represented. |
| B4 — Integration and logging | COMPLETE AND VERIFIED | Two-round local Flower smoke with actual ClientApp/ServerApp handlers passed. Per-round/client JSONL logging and checkpoint restoration pass. |

The block does not execute the 20/50-round scientific campaign and does not execute any physical Raspberry Pi training.

## Section B — Changed files

### Source and configuration

- `src/evaluation/metrics.py`
  - Adds pooled R² and raw error/actual sums to the shared regression-metric utility.
- `src/training/runner.py`
  - Uses raw squared-error and target-sum information for pooled RMSE/R² instead of averaging per-building RMSE/R².
- `deployment/flower_train/config.py`
  - Adds initial/checkpoint, deployment-mode, and early-stopping fields to the existing configuration schema.
- `deployment/flower_train/server_app.py`
  - Replaces hardcoded deployment metadata with the validated configuration.
  - Records environment, experiment, start/end timing and early-stopping fields.
  - Adds pooled R² and per-round timestamp logging.
- `deployment/flower_train/local_evaluation.py`
  - Returns local R² and actual target sums needed for pooled R².
- `deployment/flower_train/client_app.py`
  - Sends local R² and target sums in evaluation metrics.
- `configs/federated-training.json`
  - Adds explicit Block 1-compatible fields to the existing two-client configuration.
- `configs/fedavg-block1-diagnostic-20round-seed42.json`
- `configs/fedavg-block1-extended-50round-seed42.json`
- `configs/fedavg-block1-extended-50round-seed43.json`
- `configs/fedavg-block1-extended-50round-seed44.json`
  - Four-client prepared experiment configurations.

### Reproducibility and scripts

- `scripts/block1/create_canonical_initial_model.py`
  - Creates and reloads canonical seed-42/43/44 round-zero model checkpoints.
- `scripts/block1/validate_block1.py`
  - Validates four-building datasets, splits, configurations, and canonical digests.
- `scripts/phase9/generate_test_predictions.py`
  - Removes Desktop checkpoint assumptions.
  - Preserves existing prediction files.
  - Requires explicit opt-in for test-prediction regeneration.

### Manifests

- `docs/phase8/block1/canonical_initial_seed42.json`
- `docs/phase8/block1/canonical_initial_seed43.json`
- `docs/phase8/block1/canonical_initial_seed44.json`
  - Environment, Git, model and state-digest manifests.
- `docs/phase8/block1/pi_verification_node52_seed42.json`
  - Successful no-training Raspberry Pi node-52 verification of the canonical seed-42 checkpoint.
- `artifacts/block1/canonical_initial_seed42.pt`
- `artifacts/block1/canonical_initial_seed43.pt`
- `artifacts/block1/canonical_initial_seed44.pt`
  - Local round-zero checkpoints. These are under the existing ignored `artifacts/` path and are not historical model replacements.

### Tests

- `tests/test_federated_server_app.py`
  - Adds Block 1 configuration, canonical checkpoint and pooled-R² coverage.

No CNN implementation or existing historical checkpoint was replaced.

## Section C — Experiment configuration

### Diagnostic

```text
Config: configs/fedavg-block1-diagnostic-20round-seed42.json
Experiment ID: fedavg-block1-diagnostic-20round-seed42
Clients: node-52, node-53, node-54, node-55
Buildings: 6479, 6480, 6481, 6482
Model: existing DailyHeatingCNN, four features, seven-day lookback
Learning rate: 0.001
Batch size: 32
Local epochs: 1
Rounds: 20
Seed: 42
Initial checkpoint: artifacts/block1/canonical_initial_seed42.pt
Main model-selection metric: pooled validation RMSE
Early stopping: prepared in configuration, disabled in the diagnostic run
Result directory: results/phase8/block1/<experiment-id>
Deployment mode: local
```

### Extended

```text
Config: configs/fedavg-block1-extended-50round-seed42.json
Experiment ID: fedavg-block1-extended-50round-seed42
Maximum rounds: 50
Local epochs: 1
LR: 0.001
Batch size: 32
Seed: 42
Initial checkpoint: artifacts/block1/canonical_initial_seed42.pt
```

Equivalent seed-43 and seed-44 configurations exist at:

- `configs/fedavg-block1-extended-50round-seed43.json`
- `configs/fedavg-block1-extended-50round-seed44.json`

The 50-round configurations use the minimum-improvement policy value `0.0 kWh/day`, start round 20, and patience 15. The ServerApp passes a Flower `should_stop` callback and records `triggered=true` when the plateau condition is met. The stopping callback is tested locally; Person A should still validate the behavior during a hardware smoke test.

The current resume implementation is a model-only warm start:

- Loads the saved global model state.
- Restores the communication round offset.
- Restores the previous best validation RMSE when present.
- Resets client optimizers for each round.
- Does not include optimizer state.

An existing 20-round run can be resumed from `global_latest.pt` or `global_best.pt` in a new 50-round experiment. The resume does not create an independent 50-round run from fresh weights.

## Section D — Person A integration instructions

### Stable association

Training and hardware logs should join by:

```text
experiment_id + round + logical_client_id
```

Hardware measurements can add:

```text
physical_device_id
```

Round timestamps are available in:

- `round_metrics.jsonl`: `round_started_utc`, `round_completed_utc`, monotonic server timing.
- `client_metrics.jsonl`: `timestamp_utc`, `monotonic_seconds`, `round`, `phase`, `physical_pi_id`, logical/physical mapping context.

Experiment metadata is written to:

```text
<result-directory>/experiment_metadata.json
```

At this stage, physical IDs must remain in the hardware-mapping configuration and should not be invented or added to source metadata. Set `deployment_mode="physical"` only after independently verified physical execution evidence, and record participating physical device IDs in the run metadata.

### Person A monitoring hooks

Use the existing round and client event files:

1. Experiment start: experiment metadata `run_status=running`.
2. Communication round: `round_started_utc` and round number.
3. Local training start/end: client `train` records.
4. Update exchange: round timestamps plus aggregation duration.
5. Server aggregation: `aggregation_seconds`.
6. Global validation: `global_validation`.
7. Round completion: `round_completed_utc`.
8. Checkpoint: `checkpoint_metadata.jsonl`.
9. Failure: `status`, `failures`, missing client fields.

Person A may add resource CSV/JSON files and monitoring configuration. Person A should not modify:

- CNN architecture.
- FedAvg parameter aggregation.
- Client sample validation.
- Phase 5 split/scaler loading.
- Model-state validation.
- Test-prediction preservation behavior.

## Section E — Reproducibility

Exact environment used for Block 1 validation:

- Python: 3.12.12
- PyTorch: 2.15.0+cpu
- Flower: 1.43.0
- NumPy: 2.5.4
- Operating system: Windows 11
- Architecture: AMD64
- Git commit: 118e1107fa46a5e4289ae119719818d6b4983373

### Initialize/recreate canonical models

```powershell
python -m scripts.block1.create_canonical_initial_model --seed 42 --output artifacts/block1/canonical_initial_seed42.pt --manifest docs/phase8/block1/canonical_initial_seed42.json
python -m scripts.block1.create_canonical_initial_model --seed 43 --output artifacts/block1/canonical_initial_seed43.pt --manifest docs/phase8/block1/canonical_initial_seed43.json
python -m scripts.block1.create_canonical_initial_model --seed 44 --output artifacts/block1/canonical_initial_seed44.pt --manifest docs/phase8/block1/canonical_initial_seed44.json
```

The script refuses to overwrite existing output unless `--allow-overwrite` is supplied.

### Validate configuration and checkpoints

```powershell
python -m scripts.block1.validate_block1
```

### Verify test-prediction preservation

```powershell
python -m scripts.phase9.generate_test_predictions
```

The default command only verifies archived test paths and preserves existing files.

### Run a local two-round smoke test

```powershell
python -m deployment.flower_train.run_local_experiment --config configs/fedavg-block1-diagnostic-20round-seed42.json --rounds 2 --experiment-id block1-local-smoke-20config-seed42
```

This is simulated/in-process Flower traffic with real Phase 5 arrays. It is not a Raspberry Pi measurement.

### Regression tests

```powershell
python -m pytest -q tests/test_training.py tests/test_federated_server_app.py tests/test_flower_client_app.py tests/test_phase9_analysis.py tests/test_phase9_pi_resource_monitor.py
python -m pytest -q
```

Final verified results:

- Full suite: `92 passed, 51 subtests passed`
- Focused Block 1/Phase 9 suite: `48 passed`
- Block 1 validator: passed
- Two-round four-client local Flower smoke: passed
- Pooled validation R² was reported at rounds 1 and 2.

Remaining limitation:

- Historical 4/8/17 initialization digest `e60b8...` remains unresolved relative to the current canonical digest. It is not rewritten or replaced.

## Section F — Remaining prerequisites

Person A must verify before a physical run:

- Approved physical Raspberry Pi identities.
- A frozen 4-node mapping file.
- Per-Pi Python/PyTorch/Flower environment.
- Per-Pi assigned building data and split checks.
- Secure TLS/authentication material.
- Controller reachability and authorized port.
- Monitoring process, output format and automatic/start-stop integration.
- Conversion of `deployment_mode` from `local` to `physical`.
- Actual CPU/RAM/network measurement scope.
- A short monitored local or authorized physical smoke test.

These are deliberately not marked complete.

## Reproducibility findings

Canonical seed-42 model state digest in this environment:

```text
2430ca579710f884da73cd59bc7759158cf82176512df3bfb87acb91b75c2608
```

The historical 4/8/17 Step 44 digest is:

```text
e60b8bb9533f18c347f56309a861259c2d6a43381317057171654bbdd77a95c7
```

The discrepancy is documented as unresolved historical reproducibility evidence. It has not been rewritten or hidden. The future campaign uses a canonical round-zero checkpoint and exact environment manifests.

The test split remains 45 observations per building. Existing test-prediction files in `docs/phase9/forecasting/predictions/` are preserved and are no longer part of the default regeneration workflow.

## Section G — Completed node-52 hardware verification

The standalone verifier ran successfully on Raspberry Pi node-52 against the
canonical seed-42 checkpoint. It performs model loading and a finite-value
inference only; no training or Flower run was started.

Evidence: `docs/phase8/block1/pi_verification_node52_seed42.json`

Results:

- `model_compatibility`: `passed`
- `inference_finite`: `true`
- `inference_shape`: `[2, 1]`
- Checkpoint raw SHA-256:
  `3c5859bc090b8f34a4c084b80e783d53e303bad46450e3de65d87603281ab3e1`
- Model-state digest:
  `2430ca579710f884da73cd59bc7759158cf82176512df3bfb87acb91b75c2608`
- Environment: Python 3.11.2, PyTorch 2.15.0+cu132, NumPy 2.4.6,
  aarch64, Linux 6.6.51+rpt-rpi-2712 (glibc 2.36)
- Flower was not installed (`flower: null`); it is not required for this
  verifier.

Both hashes match the canonical seed-42 manifest. The captured JSON was copied
back to the Windows workspace and is retained at the evidence path above.

## Section H — SSH and historical reproducibility status

Initial non-interactive SSH attempts were denied. Password-authenticated SSH
to node-52 on port 2201 then succeeded, allowing transfer of the checkpoint
and verifier, execution of the Pi check, and retrieval of its JSON result.
SSH authentication is no longer blocking the node-52 verification.

The historical Step 44 seed-42 digest
`e60b8bb9533f18c347f56309a861259c2d6a43381317057171654bbdd77a95c7`
still differs from the canonical digest and remains unresolved. It has not
been rewritten or replaced. The canonical seed-42 checkpoint is now verified
on both Windows and Raspberry Pi node-52.
