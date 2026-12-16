# Block 2 — Hardware Monitoring Handover

Date: 2026-12-16
Owner: Person A
Scope: A1–A4, preparation for Person B's federated training.

## A1 — Client Mapping

All four mapping profiles passed data validation.

| Profile | Inventory-verified | Candidate-unverified |
|---|---:|---:|
| 2 clients | 2 | 0 |
| 4 clients | 4 | 0 |
| 8 clients | 4 | 4 |
| 17 clients | 4 | 13 |

Mapping validation does not establish physical readiness
for unverified candidate nodes.

## A2 — Monitoring Integration

- Automatic monitoring added around ClientApp train/evaluate.
- Experiment ID propagated through server messages.
- Monitoring is opt-in via FEDEMS_MONITOR_ENABLED=1.
- Per-round, per-client monitoring CSVs.
- CPU, RAM, network counters and monitoring overhead.
- Automatic stop-file mechanism and CSV preservation.
- Tests: 91 passed, 5 deselected, 2 warnings,
  51 subtests passed.

Five historical-artifact tests remain unresolved:
three Block 1 checkpoint-related tests and two Phase 9
archived-results tests. Canonical checkpoints are absent
from both local worktrees; they were not regenerated.
The documented historical seed-42 digest discrepancy
remains unresolved.

## A3 — Physical Raspberry Pi Verification

Device: node-52, 192.168.50.52
CPU: 4 cores
RAM: approximately 7.9 GiB
Python: 3.11.2
Flower: 1.43.0

Verified:
- Linux CPU/RAM/network monitoring interfaces.
- Standalone physical monitoring: 7 samples.
- Stop-file early termination: 8 samples, 2 seconds.
- Monitored synthetic PyTorch workload: 12 samples.
- Monitored real FEDEMS CNN: 15 samples.
- Actual Flower train handler: 17 samples.
- Building 6479, 203 training examples.
- One local epoch, batch size 32, LR 0.001, seed 42.
- Train loss: 0.6808503270.
- Handler-reported training time: 0.0786631703 seconds.
- Correct worker PID, identity, CSV preservation and cleanup.

Final handler CSV on node-52:
~/fedems-block2-monitor-integration/results/
block2-handler-20261216-155539/node-52_round-001_train.csv

Limitations:
- The Flower handler was invoked locally, not through SuperLink.
- Physical evaluation-handler monitoring remains untested.
- No multi-node monitoring run has been conducted.
- Short training duration does not establish representative
  CPU, RAM, network or communication performance.
- Network counters are system-wide, not Flower-only.
- No 20–50-round federated campaign was run.

## A4 — Handover Requirements

Before Person B starts extended experiments:
1. Review monitoring configuration and output paths.
2. Ensure each authorized Pi has matching deployed code.
3. Verify physical client availability and dependencies.
4. Preserve historical checkpoint provenance.
5. Run an approved end-to-end monitoring smoke test.
6. Only then begin Person B's scheduled experiments.

This document does not claim that the extended federated
training or full physical deployment has been completed.
