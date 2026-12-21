# Step 47 — Raspberry Pi resource measurement procedure

## Current status — 2026-12-21

Physical monitoring has been implemented and verified during the
completed four-client, three-seed FedAvg campaign.

Automatic training-stage and evaluation-stage monitoring is
integrated through deployment/flower_train/hardware_monitor.py.

The physical campaign collected all 640 expected monitoring CSV
files, covering 320 training and 320 evaluation stages.

Training-stage files provide CPU, RAM and multiple network samples.
Evaluation-stage files contain one RAM sample per stage; CPU and
network delta measurements are unavailable for those stages.

The network fields store cumulative system-wide counters. Traffic
during an observed window is calculated from their differences and
must not be treated as Flower-only communication volume.

See [Block 4 hardware evaluation](block4/BLOCK4_HARDWARE_EVALUATION.md)
for the current results and measurement limitations.

## Historical manual monitoring procedure

The original procedure below is preserved as a reference. It predates
automatic integration and physical execution. It does not authorize
or require an additional physical experiment.

---

## Existing evidence and missing measurements

The archived Step 44 physical runs include per-client training-loop duration,
server round duration, server processing time, and participation/failure
records for 4, 8, and 17 clients. They do not include CPU utilization,
resident/available RAM samples, exact model-array payload size, or
per-client network bytes. Step 43's 27 KB inbound / 49 KB outbound values are
aggregate Flower-reported KB and are not converted to bytes because the
reported KB convention is not preserved.

The new sampler uses only Python's standard library and Linux `/proc`; it
does not install a daemon, change system settings, or require `sudo`.
Sampling interval is configurable. Each record contains UTC wall time and
monotonic time, process CPU normalized to one core (100% equals one fully
used core and the value can exceed 100%), host CPU normalized to 0–100%,
process RSS and host RAM in MiB, logical CPU count, system-wide
non-loopback network counter deltas, and sampler CPU time. Network counters
are system-wide, not process-attributed; background traffic must be
controlled or disclosed.

The logged client `training_seconds` remains the primary measure of the
local training loop. It excludes data loading, message transfer, Flower
serialization, and validation. The server's total round timer is not an
exclusive sum of compute and communication stages.

## Authorized physical run

No Pi was contacted for this task. Do not start a new physical run until the
project owner approves the experiment window and participating devices. Use
the already approved Remote-SSH/TLS setup; do not disable host-key checks,
copy private keys, alter shared services, or change firewall settings.

For an approved run, copy `scripts/phase9/pi_resource_monitor.py` to a
user-owned directory on each participating Pi. In the Pi's existing
Remote-SSH terminal, identify the actual ClientApp worker process (not just
the SuperNode parent):

```bash
ps -eo pid,comm,args --sort=pid | grep -E '[f]lower|[c]lientapp'
```

Review the command line and select the PID that executes the ClientApp.
Start the monitor in a second terminal before the training round, replacing
the PID and labels with the run's approved values:

```bash
python3 ~/fedems-phase9/pi_resource_monitor.py \
  --pid <CLIENTAPP_PID> \
  --experiment-id step47-approved-run \
  --physical-pi-id node-52 \
  --logical-client-id client-01 \
  --building-id 6479 \
  --round 1 \
  --stage train \
  --interval-seconds 1 \
  --duration-seconds 180 \
  --output ~/fedems-phase9/node-52-round-01.csv
```

Run one monitor per Pi, with a unique output filename and the correct
identity. Choose a duration that covers the approved run including startup
and evaluation; the 180-second example is a command template, not a claim
that a new run is authorized. The monitor exits after its duration and
records its own CPU time. If the ClientApp exits before the monitor ends,
stop the monitor with Ctrl+C and retain the partial CSV with an explicit
note; do not convert missing intervals to zero.

Copy only the resulting CSV measurements (no credentials or raw sensitive
logs) into:

```text
results/phase9/hardware_monitor_logs/
```

Then generate a new output directory to preserve previous reports:

```powershell
python -m scripts.phase9.build_phase9_package --output-dir results/phase9/approved-run-report
```

The reporting command validates monitor columns, summarizes mean/peak
process and host CPU, peak RSS, minimum available RAM, sampling duration and
system-wide network counter deltas, and adds resource time-series figures
only when real samples exist. A complete CPU/RAM/communication evaluation
requires the physical CSVs; running the monitor tests on Windows does not
count as Raspberry Pi evidence.
