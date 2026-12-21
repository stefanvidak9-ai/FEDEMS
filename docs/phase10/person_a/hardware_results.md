# Phase 10 — Consolidated Hardware Results

Responsible: Person A

## 1. Physical campaign

Four Raspberry Pis participated in three FedAvg runs with random seeds
42, 43 and 44.

The campaign completed 80 communication rounds, with 320 monitored
training stages and 320 monitored evaluation stages.

All four clients completed their expected stages without reported
client failures.

## 2. CPU and memory measurements

The following values summarize the training stages across all three seeds.


| Device | Process CPU mean (% of one core) | Process CPU peak (%) | Host CPU mean (%) | Host CPU peak (%) | Mean RSS (MiB) | Peak RSS (MiB) |
| --- | --- | --- | --- | --- | --- | --- |
| node-52 | 99.79 | 135.47 | 29.26 | 80.00 | 722.54 | 796.97 |
| node-53 | 99.47 | 115.72 | 25.20 | 40.40 | 724.96 | 801.55 |
| node-54 | 99.88 | 115.71 | 25.32 | 40.59 | 730.09 | 805.94 |
| node-55 | 100.13 | 115.62 | 25.39 | 30.61 | 729.80 | 802.98 |

## 3. Local training and observed network measurements

Local training time is reported separately from the monitoring window
and the complete federated round duration.

Observed network bytes represent system-wide counter differences within
training monitoring windows, not complete Flower communication traffic.


| Device | Building | Training stages | Training mean (ms) | Training SD (ms) | Mean monitor duration (s) | Mean observed network bytes |
| --- | --- | --- | --- | --- | --- | --- |
| node-52 | 6479 | 80 | 37.28 | 23.92 | 1.448 | 1041.16 |
| node-53 | 6480 | 80 | 27.39 | 5.59 | 1.413 | 778.15 |
| node-54 | 6481 | 80 | 26.56 | 2.41 | 1.429 | 890.80 |
| node-55 | 6482 | 80 | 27.17 | 4.45 | 1.479 | 670.38 |

## 4. Communication-round timing

Training-through-aggregation excludes federated validation.
Complete-round wall-clock timing includes validation and finalization.


| Seed | Rounds | Train through aggregation (s) | Aggregation (ms) | Mean complete round (s) | Round SD (s) | Sum of round durations (s) |
| --- | --- | --- | --- | --- | --- | --- |
| 42 | 26 | 9.682 | 7.279 | 17.047 | 0.830 | 443.233 |
| 43 | 27 | 9.373 | 7.195 | 16.871 | 0.630 | 455.514 |
| 44 | 27 | 9.412 | 6.976 | 17.126 | 0.743 | 462.401 |
| all | 80 | 9.486 | 7.148 | 17.014 | 0.746 | 1361.148 |

## 5. Communication requirements

The nominal model-state payload is 7236 bytes. Assuming three complete
model-state transfers per participating client and round, the four-client
nominal volume is 86832 bytes per round.

The model tensor estimates and measured system-wide network windows
have different scopes and must not be interpreted as equivalent
communication measurements.


| Seed | Rounds | Nominal model tensor volume (bytes) | Observed RX (bytes) | Observed TX (bytes) |
| --- | --- | --- | --- | --- |
| 42 | 26 | 2257632 | 56847 | 29040 |
| 43 | 27 | 2344464 | 104678 | 13684 |
| 44 | 27 | 2344464 | 49095 | 17095 |

## 6. Historical scalability results

These are earlier physical Step 43/44 experiments with expanding
building populations and one reported communication round per
configuration. They are separate from the three-seed physical campaign.


| Clients | Training examples | Successful clients | Server round (s) | Mean local training (ms) | Aggregation (ms) | Examples/server-second |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 406 | 2 | N/A | N/A | N/A | N/A |
| 4 | 812 | 4 | 9.888 | 51.838 | 11.980 | 82.12 |
| 8 | 1624 | 8 | 12.915 | 33.245 | 12.896 | 125.75 |
| 17 | 3451 | 17 | 20.543 | 51.705 | 23.515 | 167.99 |

The two-client run has no comparable archived server round duration
or per-client training time. Its earlier Flower summary is retained
separately in the original Step 44 comparison and Phase 9 report.

Historical CPU and RAM measurements are unavailable.

## 7. Evidence sources

- [Hardware metrics](../../phase9/block4/hardware_metrics.csv)
- [Device comparison](../../phase9/block4/hardware_by_node.csv)
- [Round timing](../../phase9/block4/round_timing_by_seed.csv)
- [Communication estimates](../../phase9/block4/communication_estimate.csv)
- [Historical scalability metrics](../../phase9/block4/scalability_metrics.csv)
- [Phase 9 hardware evaluation](../../phase9/block4/BLOCK4_HARDWARE_EVALUATION.md)
- [Phase 10 evidence manifest](evidence_manifest.csv)

Missing observations are shown as N/A. No missing results have been
replaced with simulated values or zeroes.
