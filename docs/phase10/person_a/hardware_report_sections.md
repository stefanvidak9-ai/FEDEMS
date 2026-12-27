# Hardware Evaluation and Scalability

Author: Person A

## 1. Physical experimental methodology

To investigate the practical feasibility of federated learning on
energy management system hardware, the proposed FedAvg implementation
was deployed on a physical Raspberry Pi federation.

The experimental system consisted of a Flower SuperLink running on
the controller and four physical Raspberry Pi SuperNodes associated
with buildings 6479-6482. Each client used its assigned building
dataset and the common preprocessing references.

The Raspberry Pi clients used ARM64 environments with four logical
CPU cores and approximately 8 GiB of RAM. Flower 1.43.0 was used for
the physical federation, with authenticated TLS communication.

Three independent seeded experiments were performed using random
seeds 42, 43 and 44. The CNN was trained with a learning rate of
0.001, one local epoch and a batch size of 32. The maximum training
budget was 50 communication rounds, subject to validation-based
early stopping.

The experiments completed 26, 27 and 27 communication rounds,
respectively.

Hardware monitoring was automatically integrated into the ClientApp
execution. CPU utilization, resident memory, system-wide network
byte counters and monitoring timestamps were sampled at a configured
interval of 0.25 seconds.

A total of 640 monitoring CSV files were collected, comprising
320 training-stage and 320 evaluation-stage files.

The hardware measurements were joined with client and server metric
records using the experiment, physical device, round and stage
identifiers.

## 2. CPU and memory performance

Table H1 summarizes the observed resource consumption of the four
physical clients across the three experimental repetitions.

**Table H1. Training-stage CPU and memory measurements.**

| Raspberry Pi | Mean process CPU (% of one core) | Mean host CPU (%) | Mean RSS (MiB) | Sampled peak RSS (MiB) |
|---|---:|---:|---:|---:|
| node-52 | 99.79 | 29.26 | 722.54 | 796.97 |
| node-53 | 99.47 | 25.20 | 724.96 | 801.55 |
| node-54 | 99.88 | 25.32 | 730.09 | 805.94 |
| node-55 | 100.13 | 25.39 | 729.80 | 802.98 |

The client processes utilized approximately the computational
capacity of one logical CPU core on average. Total host CPU
utilization remained between 25.20% and 29.26% across the four
devices.

Although transient CPU utilization increased, the measurements did
not indicate sustained saturation of the available processor
capacity. Node-52 exhibited the highest observed host CPU peak
of 80%.

The mean training-stage resident memory footprint was approximately
726.85 MiB, and the maximum sampled process RSS was 805.94 MiB.
This maximum corresponds to approximately 10% of the reported
physical RAM capacity.

The relatively consistent memory consumption across devices
indicates that the tested CNN imposed similar memory requirements
on the four participating clients.

![Raspberry Pi hardware utilization](../../phase9/block4/figures/raspberry_pi_resource_usage.png)

**Figure H1.** Mean and sampled peak CPU and memory utilization,
together with local training-time statistics across the four
physical Raspberry Pi clients.

These results demonstrate sufficient observed computational and
memory resources for the investigated model and dataset workload.
They do not establish resource requirements for substantially
larger model architectures.

## 3. Training and communication-round performance

The complete federated round duration was evaluated independently
of the local training routine and server aggregation time.

**Table H2. Physical communication-round timing across random seeds.**

| Seed | Completed rounds | Mean training through aggregation (s) | Mean aggregation (ms) | Mean complete round (s) |
|---|---:|---:|---:|---:|
| 42 | 26 | 9.682 | 7.279 | 17.047 |
| 43 | 27 | 9.373 | 7.195 | 16.871 |
| 44 | 27 | 9.412 | 6.976 | 17.126 |
| Overall | 80 | 9.486 | 7.148 | 17.014 |

The mean recorded local training duration was approximately
29.60 ms. Node-52 exhibited a greater mean local training duration
and variability than the other devices, although the mean
difference between the fastest and slowest clients was only 10.72 ms.

The mean complete federated round duration was 17.014 seconds,
with a population standard deviation of approximately 0.746 seconds
across the recorded rounds.

![Physical FedAvg timing](../../phase9/block4/figures/physical_round_timing.png)

**Figure H2.** Mean physical round duration and server aggregation
processing time for the three seeded experiments.

The substantially shorter local training and aggregation durations
suggest that the measured learning routine alone does not determine
overall round performance.

The remaining elapsed time includes other execution components,
such as application execution, message transport, synchronization,
validation and round finalization.

Because these components were not independently isolated, their
individual contributions cannot be quantified from the current
measurements. In particular, the difference between training
duration and complete round duration must not be interpreted as
network latency.

## 4. Communication requirements

The investigated CNN model state contains 1809 float32 tensor
elements. The uncompressed tensor payload of one complete model
state is consequently:

1809 x 4 = 7236 bytes.

Assuming a complete model download for training, a trained model
upload and an aggregated model download for validation, the nominal
model tensor transfer volume is 86832 bytes per communication
round for four participating clients.

Across 80 completed rounds, this corresponds to approximately
6.625 MiB of nominal uncompressed model-state data.

![Nominal communication scaling](../../phase9/block4/figures/nominal_communication_scaling.png)

**Figure H3.** Estimated uncompressed model tensor transfer volume
for different federation sizes under the current CNN configuration.

This estimate characterizes the model-state payload rather than
actual network traffic. It excludes serialization, communication
protocol overhead, metrics, authentication, heartbeats and other
system communications.

The hardware monitor measured cumulative system-wide network
counters during client execution. Within the observed training
windows, the total combined received and transmitted traffic
amounted to 270439 bytes.

The monitored traffic and nominal model transfer estimates have
different temporal and accounting scopes. Consequently, the measured
traffic cannot be used to calculate complete federated communication
volume or transport efficiency.

## 5. Scalability and system reliability

The historical physical experiments provide complementary evidence
for federation sizes of 2, 4, 8 and 17 clients.

**Table H3. Historical physical scalability results.**

| Clients | Training examples | Recorded server round (s) | Aggregate examples/server-second | Successful clients |
|---:|---:|---:|---:|---:|
| 2 | 406 | N/A | N/A | 2/2 |
| 4 | 812 | 9.888 | 82.12 | 4/4 |
| 8 | 1624 | 12.915 | 125.75 | 8/8 |
| 17 | 3451 | 20.543 | 167.99 | 17/17 |

All four historical federation sizes completed the reported
communication round without client failures.

Compared with the four-client experiment, the seventeen-client
configuration processed 4.25 times the training workload in
approximately 2.08 times the recorded server round duration.

Aggregate training throughput increased from approximately 82.12
to 167.99 examples per server second.

![Historical physical scalability](../../phase9/block4/figures/historical_scalability.png)

**Figure H4.** Historical training workload, recorded server runtime
and aggregate throughput across physical federation sizes.

These observations suggest that the distributed system can
accommodate larger building populations. However, the experiments
increased both client count and total dataset workload.

The results therefore represent descriptive scaling behaviour
rather than a controlled fixed-workload speedup experiment. Only
one historical communication round was available per configuration.

For the new four-client campaign, all 80 communication rounds
completed successfully, and all 640 expected monitoring files
were present without missing or duplicate stages.

This provides evidence of consistent operation under the tested
experimental conditions. The absence of observed failures does
not establish a general availability guarantee or fault tolerance.

## 6. Discussion and limitations

The observed results demonstrate that the investigated compact CNN
can be executed in a physical Raspberry Pi federation using modest
CPU and memory resources.

The comparison between local and physical FedAvg experiments
provides further evidence of practical hardware feasibility.
The physical implementation reproduced the local convergence
behaviour and held-out prediction accuracy across three random
seeds, with negligible numerical differences in the evaluated
metrics.

However, numerical prediction reproducibility does not imply
bitwise-identical model parameters.

The relatively short local learning and aggregation durations,
compared with the complete federated round, suggest that future
runtime optimization should investigate end-to-end execution
overhead rather than focus exclusively on the CNN training loop.

The existing measurements do not identify a unique communication,
synchronization or orchestration bottleneck.

Furthermore, the 0.25-second monitor sampling interval limits
temporal resolution. The evaluation stages contained only one
sample each, preventing reliable evaluation-stage CPU utilization
and network counter difference calculations.

Historical CPU and memory measurements were unavailable for the
2/4/8/17-client experiments, and the two-client timing evidence
was incomplete.

The experiments did not measure power consumption, energy
efficiency, long-term thermal behavior or tolerance to device
and network failures. Their findings therefore cannot be
extrapolated directly to production EMS operation or substantially
different model architectures.

## 7. Answer to the hardware research question

The research question addressed by this section was whether
federated learning is practical on Raspberry Pi-based EMS hardware.

The experimental evidence supports a positive answer within the
investigated scope.

The four-client federation successfully completed repeated
FedAvg experiments with moderate observed hardware resource
consumption and consistent round timing. Physical deployment
preserved the prediction performance achieved by local federated
execution.

Historical physical experiments additionally demonstrate successful
deployment with seventeen participating devices, providing
encouraging descriptive scalability evidence.

Nevertheless, these findings establish technical feasibility for
the tested compact CNN and experimental workload rather than
universal production readiness, energy efficiency or scalability.

Forecasting effectiveness, including the comparison against
alternative learning methods and persistence, is evaluated
separately in the prediction-performance section of the report.

## 8. Experimental evidence and supporting documentation

- [Detailed hardware methodology](hardware_methodology.md)
- [Consolidated numerical hardware results](hardware_results.md)
- [Extended hardware research findings](hardware_research_findings.md)
- [Evidence and experiment provenance manifest](evidence_manifest.csv)
- [Phase 9 physical campaign handover](../../phase9/block3/BLOCK3_PERSON_A_PHYSICAL_HANDOVER.md)
- [Phase 9 hardware analysis](../../phase9/block4/BLOCK4_HARDWARE_EVALUATION.md)

The original analysis tables, reproduction scripts and archived
experimental evidence remain in their corresponding Phase 9
repository locations.

The table and figure identifiers H1-H4 are provisional identifiers
for integration into the complete research report.
