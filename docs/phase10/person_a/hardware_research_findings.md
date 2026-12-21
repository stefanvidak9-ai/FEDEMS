# Phase 10 — Hardware Research Findings

Responsible: Person A

## 1. Hardware performance interpretation

### 1.1 CPU utilization

The physical FedAvg client processes achieved mean CPU utilization
of approximately 100% relative to one logical CPU core.

Mean total host CPU utilization ranged from 25.20% to 29.26%.
This indicates that the monitored client execution generally utilized
approximately the computational capacity of one core on the tested
four-core Raspberry Pi devices.

Sampled process CPU peaks ranged from 115.62% to 135.47% of one core.
Values above 100% are possible because the CPU measurement is relative
to one logical core rather than the entire processor.

Node-52 exhibited the highest sampled host CPU peak, reaching 80%,
and the highest mean host CPU utilization of 29.26%.

Although transient utilization increased, the results do not indicate
sustained saturation of the complete CPU capacity.

### 1.2 Memory utilization

Mean client process resident memory ranged from 722.54 to 730.09 MiB,
with a maximum observed value of 805.94 MiB.

The difference between the highest and lowest mean RSS was only
7.55 MiB, demonstrating a relatively consistent sampled memory
footprint across the four physical clients.

The maximum observed training-stage RSS corresponds to approximately
10% of the reported physical RAM capacity.

Consequently, no memory capacity bottleneck was identified under
the tested model configuration and dataset workload.

This conclusion applies to the observed sample windows and the
specific CNN architecture, not arbitrary future model sizes.

### 1.3 Device-level training performance

The mean recorded local training times were:

- node-52: 37.28 ms
- node-53: 27.39 ms
- node-54: 26.56 ms
- node-55: 27.17 ms

Node-52 had a mean local training duration approximately 40% greater
than node-54. It also exhibited substantially greater local
training-time variability, with a population standard deviation
of 23.92 ms.

Nevertheless, the absolute mean difference between the fastest and
slowest clients was only 10.72 ms.

The measurements therefore reveal device-level execution variability,
but do not establish that node-52 materially limits end-to-end
federation performance.

The causes of the observed variability were not isolated.

### 1.4 Communication-round timing

Across all 80 completed communication rounds, the mean recorded
training-through-aggregation duration was 9.486 seconds.

Mean complete-round wall-clock duration was 17.014 seconds,
with a population standard deviation of 0.746 seconds.

The mean complete-round durations across individual seeds ranged
from 16.871 to 17.126 seconds, indicating relatively consistent
timing across the three experimental repetitions.

The recorded local training routine averaged only 29.598 ms,
while server aggregation averaged 7.148 ms.

These values are much smaller than the complete-round duration.

The measured timing gap includes components outside the recorded
local training routine, such as application execution, transport,
synchronization, validation and finalization.

The current instrumentation does not isolate those components into
an exclusive timing decomposition. The remaining duration must
therefore not be described as measured network latency.

### 1.5 Communication requirements

The CNN model state contains 1809 float32 tensor elements,
corresponding to 7236 uncompressed tensor bytes per complete state.

Under the assumption of one model download for training, one
updated-model upload and one aggregated-model download for
validation, the nominal four-client transfer volume is 86832 bytes
per communication round.

Across all 80 communication rounds, the nominal total tensor
transfer volume is approximately 6.625 MiB.

This estimate characterizes model-state size rather than measured
end-to-end network traffic.

The system-wide network monitoring counters recorded 270439 combined
RX and TX bytes during the observed training windows.

These counters may include background activity and exclude transfers
before or after the monitored stage. Their values must not be used
as complete Flower communication volumes or to infer network
efficiency relative to the nominal payload.

### 1.6 Hardware performance conclusion

For the tested daily heating-demand CNN, the four Raspberry Pi
clients provided sufficient observed computational and memory
resources to complete the physical FedAvg experiments.

The local training and aggregation routines were short relative to
the complete federation round. Consequently, further investigation
of end-to-end execution overhead would be more informative than
assuming that local CNN computation is the principal bottleneck.

However, no individual communication or synchronization bottleneck
was conclusively isolated.

These findings are supported by the consolidated hardware results,
the verified Phase 9 measurement tables and the physical experiment
evidence listed in evidence_manifest.csv.

## 2. Scalability and system reliability

### 2.1 Historical scaling behaviour

The historical physical experiments successfully deployed federated
learning with 2, 4, 8 and 17 participating clients.

The 4/8/17-client configurations used an internally consistent
recorded initial model digest, random seed, learning rate, batch size,
local epoch count and communication-round count.

Each participating building contributed approximately 203 training
examples. Consequently, increasing the client population also
increased the total training workload.

The recorded server round durations were:

- 4 clients: 9.888 seconds
- 8 clients: 12.915 seconds
- 17 clients: 20.543 seconds

Relative to four clients, the eight-client configuration processed
twice the training workload with 1.306 times the recorded runtime.

The seventeen-client configuration processed 4.25 times the training
workload with 2.078 times the recorded runtime.

Aggregate training throughput increased from 82.12 examples per
server second at four clients to 167.99 at seventeen clients.

The recorded runtime therefore increased less than proportionally
to the training workload. These results provide encouraging
descriptive evidence of distributed workload scalability.

Nevertheless, the observed round duration increased with client
count. The system did not demonstrate ideal constant-time weak
scaling under the recorded configurations.

The comparisons do not constitute a controlled fixed-workload
speedup experiment. Only one historical communication round was
recorded for each configuration, and the participating building
populations differed.

### 2.2 Local computation and aggregation scaling

Historical mean local training durations were approximately
51.838, 33.245 and 51.705 ms for 4, 8 and 17 clients, respectively.

The corresponding maximum local training durations were
69.827, 64.115 and 185.268 ms.

The larger maximum in the seventeen-client run indicates observed
client execution variability. It does not independently establish a
systematic straggler effect because repeated comparable measurements
were not available.

Mean local computation did not increase monotonically with the
number of clients.

Recorded server aggregation duration increased from 11.980 ms
at four clients to 23.515 ms at seventeen clients. These durations
remained small relative to the corresponding server round times.

The measurements support the interpretation that local CNN
optimization and server aggregation alone cannot explain the
complete observed runtime.

They do not isolate the remaining execution components.

### 2.3 Nominal communication scaling

For the current CNN architecture, one uncompressed model-state
tensor payload is 7236 bytes.

Assuming full-model training download, training upload and
validation download for every client, the nominal model tensor
volume scales linearly with client count:

| Clients | Nominal tensor volume per round (bytes) |
|---:|---:|
| 2 | 43416 |
| 4 | 86832 |
| 8 | 173664 |
| 17 | 369036 |

These values are illustrative estimates for the current model
configuration. They are not measurements of historical Step 43/44
communication traffic or actual on-wire network utilization.

### 2.4 Observed system reliability

All three new four-client physical campaigns completed successfully
through early stopping.

Across 80 completed communication rounds, all four selected clients
successfully participated in training and validation.

All 320 expected training stages and 320 expected evaluation stages
were recorded by the integrated hardware monitoring system, with
no missing or duplicate monitoring stages.

The historical 2/4/8/17-client deployments also report successful
participation without client failures.

These observations demonstrate reliable operation during the
completed experimental configurations.

They do not establish a general failure probability, long-term
availability or tolerance to device disconnections, network
interruptions or other faults. Such failures were not systematically
injected or evaluated.

### 2.5 System bottlenecks and limitations

No sustained CPU or memory capacity bottleneck was identified in
the monitored four-client campaign.

A substantial difference exists between recorded local training
duration and complete-round duration. However, the available
instrumentation cannot determine the individual contributions
of application startup, transport, synchronization, validation
and other orchestration activities.

Node-52 demonstrated greater sampled CPU utilization and local
training-time variability. A causal explanation was not established.

The historical scalability evidence lacks comparable two-client
round timing and CPU/RAM sampling across client counts.

Therefore, the four-client hardware observations cannot be
extrapolated directly to the resource requirements of seventeen
clients or substantially larger model architectures.

The current experiments do not establish power consumption,
energy efficiency, long-term thermal behavior or production
operational reliability.

### 2.6 Scalability conclusion

The historical experiments demonstrate successful distribution
of the learning workload across up to seventeen Raspberry Pis.

The observed increase in aggregate training throughput suggests
potential for distributed processing of growing building populations.

However, the findings apply to the reported experimental conditions.
A controlled scalability study would require repeated measurements,
comparable datasets and systematic isolation of hardware,
communication and synchronization effects.

Such experiments are outside the completed project scope.

## 3. Answer to the hardware research question

### Research question

Is federated learning practical on Raspberry Pi-based energy
management system hardware?

### Research answer

The experimental results support the technical feasibility of
federated learning on Raspberry Pi hardware for the investigated
daily heating-demand forecasting task.

The four-client physical federation successfully completed three
independent seeded FedAvg experiments, comprising 80 communication
rounds in total.

Mean client process CPU utilization was approximately equivalent to
one logical CPU core, while mean host CPU utilization remained
around 26%.

The maximum sampled training-stage resident memory consumption was
approximately 806 MiB, substantially below the reported physical
RAM capacity.

These measurements indicate that the tested compact CNN can be
trained on the participating Raspberry Pi devices without an
observed sustained CPU or memory capacity bottleneck.

Furthermore, the physical deployment reproduced local FedAvg
convergence and held-out prediction performance across all three
random seeds. The mean test RMSE difference between the local and
physical experiments was approximately 0.000026 kWh/day.

This indicates that physical deployment did not materially degrade
prediction performance under the investigated configuration.
Bitwise-identical model parameters were not established.

The mean complete communication-round duration was approximately
17 seconds, and all expected client stages completed successfully.

These runtimes provide evidence of practical execution for the
investigated experimental forecasting workflow. Compatibility with
a particular operational retraining deadline would require that
deadline to be defined and tested separately.

Historical experiments further demonstrate that the federation
could be deployed with up to seventeen Raspberry Pi clients.
However, the seventeen-client evidence consists of a historical
single-round experiment rather than a repeated long-duration
hardware evaluation.

The experiment therefore establishes practical feasibility
within the tested scope, but not general production readiness,
real-time control suitability, fault tolerance or energy efficiency.

Complete end-to-end communication cost remains unmeasured, and
larger models, other workloads and alternative network conditions
may have different resource requirements.

### Final hardware conclusion

Federated learning is technically feasible on the investigated
Raspberry Pi-based EMS hardware for the tested compact CNN and
daily heating-demand forecasting workload.

The physical deployment achieved consistent convergence and
prediction performance relative to local federated execution,
while maintaining modest observed CPU and memory requirements.

The historical deployments provide additional descriptive evidence
of scalability to seventeen participating devices.

These findings establish the practical feasibility of the
investigated experimental system rather than universal guarantees
of scalability, forecasting superiority or operational reliability.
