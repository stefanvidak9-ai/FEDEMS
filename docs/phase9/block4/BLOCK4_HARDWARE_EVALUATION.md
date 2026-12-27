# Block 4 — Hardware and Scalability Evaluation

Date: 2026-12-21
Responsible: Person A

## 1. Evaluation scope

The hardware evaluation uses three completed four-client physical
FedAvg experiments with random seeds 42, 43 and 44.

The evaluation also uses archived Step 43 and Step 44 physical
experiments for historical 2/4/8/17-client scalability analysis.

No additional main training or scalability runs were required.

## 2. Measurement coverage

- Physical Raspberry Pis: 4
- Completed communication rounds: 80
- Training monitoring stages: 320
- Evaluation monitoring stages: 320
- Total monitoring CSV files: 640
- Training monitoring samples: 2161
- Evaluation monitoring samples: 320
- Configured sampling interval: 0.25 seconds

All expected stages were present, with no duplicate stages or
reported client failures in the completed physical campaign.

## 3. CPU and memory utilization

| Device | Process CPU mean (%) | Host CPU mean (%) | Mean RSS (MiB) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|
| node-52 | 99.79 | 29.26 | 722.54 | 796.97 |
| node-53 | 99.47 | 25.20 | 724.96 | 801.55 |
| node-54 | 99.88 | 25.32 | 730.09 | 805.94 |
| node-55 | 100.13 | 25.39 | 729.80 | 802.98 |

The monitored client process uses approximately one logical CPU core
on average. Process CPU percentage is relative to one core, whereas
host CPU percentage is normalized across the available CPU cores.

The overall mean training-stage process RSS was 726.845 MiB.
The maximum sampled training-stage process RSS was 805.938 MiB,
approximately 10% of the reported physical RAM capacity.

The observations do not indicate a clear CPU or RAM capacity
bottleneck under the tested four-client configuration.

CPU stage means are arithmetic means of valid sampled percentages.
Device and campaign means give equal weight to corresponding stages.
RAM peaks are observed sample maxima, not guaranteed continuous maxima.

## 4. Training and communication-round timing

| Measurement | Mean |
|---|---:|
| Local training time | 0.029598 s |
| Observed monitoring duration | 1.442357 s |
| Training through aggregation | 9.486476 s |
| Server aggregation | 0.007148 s |
| Complete round wall-clock duration | 17.014350 s |

The recorded server total_round_seconds field measures training
configuration through aggregation, excluding subsequent validation.

The complete round wall-clock measurement is calculated from the
recorded start and completion timestamps and includes validation
and round finalization.

The sum of complete round durations across all 80 rounds was
1361.148 seconds. This is not a measurement of total campaign time
including preparation, gaps between runs or shutdown.

The recorded local training routine is short relative to the complete
round. The available measurements do not provide an exclusive
decomposition of startup, transport, synchronization, validation
and waiting times.

Node-52 has higher mean local training time and host CPU utilization
than the other clients. The cause was not established.

## 5. Communication requirements

The current CNN model state contains 1809 float32 tensor elements,
corresponding to a nominal uncompressed tensor payload of 7236 bytes.

For four successful clients per round, assuming one full model state
download for training, one upload after training and one aggregated
model download for validation:

- Nominal training downlink: 28944 bytes
- Nominal training uplink: 28944 bytes
- Nominal validation downlink: 28944 bytes
- Nominal total model tensor volume: 86832 bytes per round
- Nominal volume across 80 rounds: 6946560 bytes, approximately 6.625 MiB

These estimates exclude serialization, protocol overhead, encryption,
metrics, heartbeats and other communications. They are not actual
measured wire traffic.

The sum of observed system-wide network counter differences within
the training monitoring windows was:

- RX: 210620 bytes
- TX: 59819 bytes
- Combined: 270439 bytes

These measured counters cover all non-loopback interfaces during
the observed windows. They may include unrelated traffic and omit
model transfers outside those windows.

Consequently, they cannot establish complete Flower communication
volume, bandwidth utilization or communication-induced latency.

## 6. Historical scalability

| Clients | Training samples | Server round (s) | Examples/server-second | Successful clients |
|---|---:|---:|---:|---:|
| 2 | 406 | N/A | N/A | 2/2 |
| 4 | 812 | 9.888 | 82.12 | 4/4 |
| 8 | 1624 | 12.915 | 125.75 | 8/8 |
| 17 | 3451 | 20.543 | 167.99 | 17/17 |

All four historical federation sizes completed one reported
communication round without client failures.

The 4/8/17-client archives record the same seed, learning rate,
local epochs, batch size, validation frequency and initialization
digest.

Relative to four clients:

- Eight clients processed twice as many samples in 1.306 times
  the recorded server round duration.
- Seventeen clients processed 4.25 times as many samples in
  2.078 times the recorded server round duration.

Aggregate training throughput increased across the recorded
configurations.

These are descriptive observations with expanding building
populations, not fixed-workload speedup measurements.

The two-client run has no comparable archived server round duration
or per-client training time. Its earlier Flower summary reports
12 seconds of aggregate ClientApp compute and approximately
27 KB inbound and 49 KB outbound. These measurements are not
directly comparable with the new monitoring data.

Historical CPU and RAM measurements are unavailable for the
2/4/8/17-client experiments. The new four-client measurements
come from a separate campaign.

## 7. Limitations

- Single-sample evaluation stages provide sampled RAM measurements,
  but not reliable CPU utilization or network byte differences.
- Missing measurements are retained as empty values, not zeroes.
- System-wide network counters do not isolate Flower traffic.
- Historical scalability uses one round per configuration and
  expanding training populations.
- The reported historical initialization digest consistency does
  not resolve the previously documented Step 44 digest discrepancy.
- Temperature, power consumption and energy consumption were not
  measured by this campaign.
- No claim is made about long-duration thermal behavior or
  resource consumption under larger models.
- The early-stopping latest-checkpoint metadata issue remains
  documented in the Block 3 handover.

## 8. Final deliverables

### Tables

- hardware_metrics.csv
- hardware_by_node.csv
- round_timing_by_seed.csv
- communication_estimate.csv
- scalability_metrics.csv

### Research figures

- figures/raspberry_pi_resource_usage.png
- figures/physical_round_timing.png
- figures/historical_scalability.png
- figures/nominal_communication_scaling.png

### Analysis implementations

- scripts/block4/analyze_physical_hardware.py
- scripts/block4/summarize_physical_hardware.py
- scripts/block4/estimate_model_payload.py
- scripts/block4/analyze_historical_scalability.py
- scripts/block4/generate_hardware_figures.py

## 9. Final technical conclusion

Physical FedAvg training was successfully executed on four Raspberry
Pis across three random seeds, with modest observed CPU and memory
requirements and consistent communication-round timings.

The historical experiments demonstrate successful deployment
with up to 17 participating clients under the recorded settings.

The new monitoring evidence supports practical hardware feasibility
for the tested CNN. It does not establish a general scalability
guarantee, exact network communication costs, or energy efficiency.

Prediction performance and hardware feasibility must be evaluated
separately. The physical FedAvg model reproduced local FedAvg
performance but did not outperform the persistence baseline.

No additional main training is required for the completed scope.

## 10. Reproduction

From the repository root, extract the separately preserved campaign
archive at the documented local evidence location.

Using a Python environment with PyTorch and Matplotlib installed:

~~~bash
python -m scripts.block4.analyze_physical_hardware
python -m scripts.block4.summarize_physical_hardware
python -m scripts.block4.estimate_model_payload
python -m scripts.block4.analyze_historical_scalability
python -m scripts.block4.build_hardware_tables
python -m scripts.block4.generate_hardware_figures
~~~

The table-consolidation implementation verifies record counts and
existing table contents instead of silently overwriting different
results.

The tracked summary tables alone are sufficient to regenerate
the hardware figures without raw monitoring logs:

~~~bash
python -m scripts.block4.generate_hardware_figures
~~~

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
