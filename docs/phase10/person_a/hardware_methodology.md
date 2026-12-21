# Phase 10 — Hardware Evaluation Methodology

Responsible: Person A

## 1. Experimental system

The physical federated learning experiments were conducted using
the Raspberry Pi infrastructure available in the EMS hardware test
environment.

The federation used a Flower SuperLink on the controller and four
physical Raspberry Pi SuperNodes executing the client applications.

The physical clients were ARM64 devices with four logical CPU cores
and approximately 8 GiB RAM each.

The participating devices and their assigned building datasets were:

| Physical device | Logical client | Building |
|---|---|---:|
| node-52 | client-01 | 6479 |
| node-53 | client-02 | 6480 |
| node-54 | client-03 | 6481 |
| node-55 | client-04 | 6482 |

Each physical client used its assigned building dataset and the
common preprocessing references. The staged data files were verified
against the local reference checksums before training.

The application bundle was transferred to the physical deployment
environment and its checksum was independently verified.

## 2. Software environment

| Component | Controller | Raspberry Pi clients |
|---|---|---|
| Architecture | aarch64 | aarch64 |
| Python | 3.12.3 | 3.11.2 |
| Flower | 1.43.0 | 1.43.0 |
| PyTorch | 2.15.0+cu132 | 2.15.0+cu132 |
| NumPy | 2.5.5 | 2.4.6 |

The physical federation used authenticated TLS communication.

The software versions above are the recorded execution environments.
They do not imply that GPU computation was used for local training.

## 3. Physical experiment protocol

The experiments used a compact CNN for daily space-heating demand
forecasting with four input features and a seven-day input window.

The federated optimization algorithm was FedAvg.

| Parameter | Value |
|---|---|
| Physical clients | 4 |
| Minimum successful clients | 4 |
| Learning rate | 0.001 |
| Local epochs | 1 |
| Batch size | 32 |
| Maximum communication rounds | 50 |
| Validation frequency | Every round |
| Early stopping start round | 20 |
| Early stopping patience | 15 |
| Random seeds | 42, 43, 44 |

Canonical seed-specific initial checkpoints were used to preserve
initial model provenance.

Early stopping was based on pooled validation RMSE. The best
validation-selected checkpoints were retained independently of the
final communication-round weights.

The physical runs were:

| Seed | Experiment ID | Flower run ID | Completed rounds |
|---|---|---|---:|
| 42 | block3-b7-physical-seed42 | 8169671783916499867 | 26 |
| 43 | block3-b7-physical-seed43 | 17413790850616757619 | 27 |
| 44 | block3-b7-physical-seed44 | 16234085812309138958 | 27 |

## 4. Automatic hardware monitoring

Hardware monitoring was integrated into the physical Flower
ClientApp execution rather than performed as an unrelated manual
measurement.

The integration used hardware_monitor.py and pi_resource_monitor.py,
with measurements obtained from Linux process and system counters.

The configured sampling interval was 0.25 seconds.

A separate monitoring CSV was generated for each experiment,
physical device, communication round and training or evaluation
stage.

The recorded process identifier, experiment identifier, logical
client, physical device, building, communication round and stage
provided the basis for joining monitoring records with the
corresponding client and server metric records.

The collected campaign contained:

- 320 training-stage CSV files.
- 320 evaluation-stage CSV files.
- 2161 training-stage samples.
- 320 evaluation-stage samples.
- 640 monitoring CSV files in total.

All expected monitoring stages were present and no duplicate stages
were observed.

## 5. Metric definitions and calculation

### CPU utilization

Process CPU utilization was normalized relative to one logical
CPU core, where 100% corresponds to the computational capacity of
one fully utilized core.

Host CPU utilization was normalized across the available processor
cores on a 0-100% scale.

The training-stage mean is the arithmetic mean of valid sampled
CPU values. Device-level results give equal weight to corresponding
training stages.

Reported peak values represent observed sample maxima rather than
guaranteed continuous maxima.

### Memory utilization

Client process memory was measured as resident set size (RSS)
in MiB.

Mean RSS was computed from the recorded samples in each stage.
Peak RSS was the maximum recorded sample.

Available host memory was recorded separately from process memory.

### Network measurements

The sampler recorded cumulative received and transmitted byte
counters for the system-wide non-loopback network interfaces.

For a monitoring window with multiple samples, observed network
traffic was calculated as:

Observed RX = final RX counter - initial RX counter

Observed TX = final TX counter - initial TX counter

Observed total = observed RX + observed TX

These counters are not attributed exclusively to the Flower process.

Only observed monitoring windows are represented. Network transfers
outside those windows are not included.

### Nominal communication estimate

The uncompressed model-state tensor payload was computed as the sum
of each state tensor's element count multiplied by its element size.

For the current CNN:

Model payload = 1809 elements x 4 bytes = 7236 bytes.

The nominal per-round model tensor transfer was estimated assuming
one full model download for training, one updated model upload and
one full aggregated model download for evaluation.

For C participating clients:

Nominal tensor volume = 3 x C x 7236 bytes.

This estimate excludes serialization, communication protocol
overhead, metrics, TLS, heartbeats and unrelated background traffic.

### Timing metrics

Four distinct timing quantities were retained:

1. Client local training duration from training_seconds.
2. Observed monitoring duration from monotonic timestamps.
3. Server training-through-aggregation duration from total_round_seconds.
4. Complete round wall-clock duration from recorded UTC start and
   completion timestamps.

Server aggregation processing time was retained separately.

These measurements do not represent an exclusive decomposition of
complete round runtime. In particular, the difference between
local training duration and round duration is not interpreted as
network latency.

### Missing and incomplete measurements

CPU utilization and network byte differences require successive
samples.

Evaluation stages contained only one sample per stage, so measured
RAM values are retained while CPU and network deltas for those
stages remain unavailable.

Missing quantities are represented as empty values or N/A, not zero.

Population standard deviations describe variability across the
available observations and are not confidence intervals.

## 6. Historical scalability methodology

The historical Step 43/44 evidence was analyzed separately from the
new four-client physical campaign.

The 4/8/17-client historical configurations used the same recorded
random seed, learning rate, batch size, local epoch count and
communication-round count.

The number of participating buildings and total training samples
increased with federation size.

Recorded server runtime and aggregate training throughput were
compared across the configurations.

Aggregate training throughput was calculated as the number of
training examples divided by the recorded server round duration.

The two-client deployment lacks comparable archived timing and
checkpoint evidence. Historical CPU and RAM measurements are also
unavailable.

The scalability results are descriptive observations and do not
constitute a controlled fixed-workload speedup experiment.

## 7. Figures for final report integration

### Figure H1 — Raspberry Pi resource utilization

![Raspberry Pi resource utilization](../../phase9/block4/figures/raspberry_pi_resource_usage.png)

Mean and sampled peak CPU utilization, process RSS and local
training duration across the four physical devices.

### Figure H2 — Physical FedAvg timing

![Physical round timing](../../phase9/block4/figures/physical_round_timing.png)

Training-through-aggregation duration, complete-round wall-clock
duration and server aggregation time for the three seeds.

### Figure H3 — Historical physical scalability

![Historical scalability](../../phase9/block4/figures/historical_scalability.png)

Training workload, recorded server runtime and aggregate throughput
for historical physical federation sizes. Missing two-client
timing is explicitly marked as N/A.

### Figure H4 — Nominal communication scaling

![Nominal communication scaling](../../phase9/block4/figures/nominal_communication_scaling.png)

Estimated uncompressed model-state transfer volume for the current
CNN across different federation sizes. These values are not
measured transport traffic.

## 8. Tables and evidence sources

- [Consolidated numerical results](hardware_results.md)
- [Scientific hardware findings](hardware_research_findings.md)
- [Evidence manifest](evidence_manifest.csv)
- [Hardware metrics](../../phase9/block4/hardware_metrics.csv)
- [Device comparison](../../phase9/block4/hardware_by_node.csv)
- [Round timing](../../phase9/block4/round_timing_by_seed.csv)
- [Communication estimates](../../phase9/block4/communication_estimate.csv)
- [Scalability metrics](../../phase9/block4/scalability_metrics.csv)
- [Physical campaign handover](../../phase9/block3/BLOCK3_PERSON_A_PHYSICAL_HANDOVER.md)

The original measurement files and analysis scripts are retained
in their documented Phase 9 locations.
