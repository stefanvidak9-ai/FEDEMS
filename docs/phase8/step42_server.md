# Step 42 — Flower FedAvg ServerApp

## Status

Step 42 is implemented and locally integrated with Person A's actual Step 41
ClientApp. The local integration completed two Flower FedAvg rounds using the
real Phase 5 datasets for buildings 6479 and 6480. It is an in-process
integration run, not a physical Pi deployment or a networked SuperLink run.

Step 43 physical training completed on 2026-11-29. A secure Flower run used
the controller and both authorized Raspberry Pis with the real Phase 5 data:
node-52/building 6479 and node-53/building 6480. The final run status was
`finished:completed`; measured results are recorded below.

## Implementation

- `deployment/flower_train/server_app.py`: Flower 1.43 `ServerApp` using
  Flower's built-in `FedAvg` with strict response validation and quorum checks.
- `deployment/flower_train/client_app.py`: the existing Step 41 `ClientApp`,
  with a compatible extension for selected mapping profiles, local identity,
  parameter-version hashes, and pooled validation-error sums.
- `deployment/flower_train/model_state.py`: deterministic initialization of
  the unchanged Step 31 `DailyHeatingCNN`; exact state names/order, shapes,
  dtypes and finite-value checks.
- `deployment/flower_train/config.py` and
  `configs/federated-training.json`: validated, versioned experiment settings.
- `deployment/flower_train/run_local_experiment.py`: local Flower FedAvg
  integration through the actual ClientApp handlers and a local in-process
  Grid. It does not simulate or claim physical Pis.
- Root `pyproject.toml`: Flower app components and a scoped bundle manifest.

The default experiment configuration selects `node-52`/building 6479 and
`node-53`/building 6480, requires **both** clients, and specifies one round,
one local epoch, batch size 32, learning rate 0.001, and seed 42. The number of
clients, quorum, rounds, local training settings, mapping profile, validation
frequency, checkpoint frequency, output path, and timeout are configurable.
The server rejects a connected-node count that differs from the selected
client count and stops rather than reporting a successful round below quorum.

FedAvg weights each response by the ClientApp's actual `num-examples` training
window count. Client identity is carried in a Flower `ConfigRecord` because
Flower 1.43 `MetricRecord` values are numeric-only. Training and validation
records are kept separate. The ClientApp returns validation absolute-error
and squared-error sums; the server pools these sums across the 59 validation
windows per building before computing global MAE and RMSE in kWh/day. Per-client
RMSEs are never averaged to create the global RMSE. The Phase 5 test split is
not used for training or checkpoint selection.

The current CNN state consists of six floating-point tensors and has no
non-floating buffers. The server validates that fact for every response and
rejects any non-floating state before FedAvg rather than averaging counters or
other discrete buffers.

Each uniquely named run writes its configuration, experiment metadata,
per-client JSONL metrics, per-round JSONL metrics and checkpoints under
`results/phase8/<experiment-id>/`. Checkpoints include the model state, round,
feature order, target and scaling metadata, configuration, validation metrics,
seed and participating buildings. `global_latest.pt` and validation-selected
`global_best.pt` do not overwrite Phase 6 checkpoints. Restoration is supported
as a **model-only warm start**; optimizer state is not saved, and the Step 41
client creates a fresh optimizer for each round, so this is not a byte-for-byte
continuation of process state. Client events record failures and a retry count;
the configured `fail-fast` policy does not retry failed operations.

## Reproduce local validation

Install the project's existing dependencies and Flower app requirements, then
run:

```powershell
python -m pytest -q tests/test_flower_client_app.py tests/test_federated_server_app.py
python -m deployment.flower_train.run_local_experiment --rounds 2 --experiment-id step42-local-two-rounds
flwr build --app .
```

The two-round integration run uses both actual Step 41 handlers and real Phase
5 data. It verifies that the clients receive the same initial parameters, train
on their assigned buildings, return changed weights and 203 training windows
each, and receive the prior round's aggregated parameters in round 2. It also
checks the global parameter hashes change, computes global validation metrics
from 118 pooled validation observations, and reloads the latest checkpoint to
compare predictions on validation inputs. Local test/validation arrays are not
sent to the coordinating strategy; only model arrays and metrics cross the
Flower Message boundary.

Latest verified local run (`step42-local-verified-20261129`):

- Two rounds completed; 2/2 clients succeeded in each round.
- Each client used 203 training windows; global validation used 118 windows.
- Round 1 global MAE/RMSE: 163.24 / 222.32 kWh/day.
- Round 2 global MAE/RMSE: 155.10 / 211.66 kWh/day.
- Both clients received identical initial weights and the same round-1 global
  weights at the start of round 2; local and global parameter hashes changed.
- Latest checkpoint restored successfully and produced the same finite
  predictions as the final model.

These are validation metrics from a two-round local integration check, not a
convergence study or a physical training result.

## Flower App bundle and data boundary

Build the Flower bundle from the repository root with `flwr build --app .`.
The manifest includes the Flower application code, model/data-loader source,
configuration, mapping and the small Phase 5 scaler metadata. It excludes
processed building NPZs and the chronological split CSV. Those data files must
remain on each Pi; transfer only that Pi's assigned building directory and the
small split metadata needed by the existing loader. The client loader accepts
`FEDEMS_MAPPING_FILE`, `FEDEMS_PROCESSED_DIR`, and `FEDEMS_SPLIT_FILE` so each
SuperNode can point to its local mapping, assigned building data, scaler, and
split file without putting those data paths into the Flower bundle. Do not copy
the full dataset to a Pi or send raw observations to the coordinator.

## Step 43 — physical run record

The successful run used Flower 1.43.0, a TLS-authenticated SuperLink at
`192.168.0.30:8000`, and two SuperNodes with separate P-384 authentication
identities. The run used a fresh, experiment-specific CA with a seven-day
validity and a server certificate SAN for `192.168.0.30`. This was a
self-managed temporary experiment CA, not an institution-issued certificate;
do not reuse it for another run. Its server certificate expired on
2026-12-06.

Before the run, both clients' assigned files were verified on-device. Each
building had 203 training, 59 validation, and 45 test samples with feature
shape `(4, 7)`. The ClientApps trained on the real Phase 5 training splits;
global evaluation used the two validation splits. The test splits were not
used for training or validation.

Run `15508270150486980733` finished with status `finished:completed`:

- One FedAvg round; 2/2 clients returned results with zero failures.
- 406 total training examples (203 per client).
- 118 pooled validation examples.
- Global validation MAE: `163.23843923456914` kWh/day.
- Global validation RMSE: `222.3217078620635` kWh/day.
- Flower reported 27 KB inbound and 49 KB outbound network traffic, and
  12 seconds of ClientApp compute time.

The first physical attempt, run `16731775711229127115`, failed before contacting
clients because the FAB omitted `src/training/engine.py` and its evaluation
dependencies. It recorded zero network traffic and zero ClientApp compute.
The FAB manifest was corrected to include those modules; the successful run
used the rebuilt bundle. The non-fatal missing `license` metadata warning does
not affect execution.

The completed run establishes that this configured one-round experiment
executed on the two physical Pis. It is not a convergence study or a claim of
model quality beyond the recorded validation metrics.

## Readiness for 4/8/17-client expansion

The local allocation/data check passes for all four configured profiles:
2/2, 4/4, 8/8, and 17/17 assigned buildings have the expected Phase 5 split
counts and `(N, 4, 7)` feature shapes. This validates the local mapping and
processed datasets, not the physical readiness of every mapped Pi.

- **2 clients:** ready and physically validated by run
  `15508270150486980733`.
- **4 clients:** all four hosts (`node-52` through `node-55`) are inventory
  verified, but only `node-52` and `node-53` have completed the Step 43 data,
  Flower identity, and training checks. Stage and validate `node-54` and
  `node-55` before a four-client run.
- **8 and 17 clients:** not ready for physical rollout. Their additional
  candidates (`node-56` through `node-68`) remain inventory-unverified and
  have not had Step 43 software, TLS identity, data placement, or training
  checks recorded.

The server strategy is configurable for different selected-client counts,
but the checked-in `configs/federated-training.json` and the successful
physical run are two-client configurations. Expand in stages—4, then 8, then
17—only after inventory, authorization, per-Pi software/TLS setup, local data
checks, and an all-client physical run pass at each stage. The repository
does not currently define Step 44's formal acceptance criteria; confirm those
against the project plan before marking Step 44 complete.
