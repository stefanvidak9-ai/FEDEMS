# Block 3 — Manual four-Pi physical run

> **Campaign status (2026-12-27):** The three-seed, four-Pi campaign has been
> completed and is documented in
> [the physical campaign handover](BLOCK3_PERSON_A_PHYSICAL_HANDOVER.md).
> This runbook is retained for an authorized rerun only; it is not a list of
> outstanding work. Reconfirm current authorization, endpoint, certificates,
> and device readiness with the administrator before any rerun.

This runbook describes an authorized physical Block 3 rerun. It assumes
approved SSH aliases are configured locally for the controller and four Pis;
hostnames, addresses, ports, usernames, and private key paths are deliberately
kept out of the repository. Obtain these connection details from the system
administrator through the approved channel.

Do not overwrite or mix the existing seed campaign evidence with rerun
outputs. Give a new run a distinct campaign identifier and preserve its
configuration, checkpoints, monitoring, and logs separately.

## 0. Security and readiness gate

Use only a currently valid, institution-authorized TLS CA/server certificate
and approved node identities. The temporary Phase 7/8 test certificates have
expired and must not be reused. Confirm the coordinator endpoint, TLS material,
and authorization with the system administrator. Keep CA/server private keys
and per-node private identity keys only on their approved machines.

From Windows PowerShell, connect using the aliases in the local SSH config:

```powershell
ssh fedems-controller
ssh fedems-node-52
ssh fedems-node-53
ssh fedems-node-54
ssh fedems-node-55
```

On the controller, verify all four worker logins using the controller's
approved SSH identity:

```bash
for node in node-52 node-53 node-54 node-55; do
  ssh -o BatchMode=yes -o IdentitiesOnly=yes "$node" \
    'printf "%s " "$(hostname)"; whoami; uname -m' || break
done
```

On Windows, run the local artifact check:

```powershell
python -m scripts.block3.prepare_physical_campaign
```

It must report `"status": "local_artifacts_passed"`. This check validates
campaign configs, the four-client/building mapping, and local canonical
checkpoints. It does not test SSH authentication, network reachability, TLS,
or Pi readiness.

On each Pi, verify an existing user-owned environment before proceeding:

```bash
source "$HOME/venvs/fedems-phase7/bin/activate"
python -c 'import platform, flwr, numpy, torch; print(platform.python_version(), platform.machine(), flwr.__version__, numpy.__version__, torch.__version__)'
```

If that environment is missing or imports fail, stop and ask the administrator
to provision the approved environment. Do not use `sudo` or alter system
Python.

## 1. Build and transfer the app

In PowerShell at the FEDEMS repository root:

```powershell
Set-Location C:\path\to\FEDEMS
.\.venv\Scripts\flwr.exe build --app .
$fab = Get-ChildItem .\fedems.*.fab | Sort-Object LastWriteTime -Descending | Select-Object -First 1
$fab.FullName
$controller = "fedems-controller"
ssh -o PreferredAuthentications=password -o PubkeyAuthentication=no $controller "mkdir -p ~/fedems-block3"
scp -o PreferredAuthentications=password -o PubkeyAuthentication=no $fab.FullName "${controller}:~/fedems-block3/"
```

The bundle includes the three physical configs and resource-monitor script.
Flower's bundle format does not include model-weight files, so transfer the
tracked canonical initial checkpoints separately. On the coordinator, extract
the exact transferred bundle filename:

```bash
mkdir -p "$HOME/fedems-block3/app"
set -- "$HOME"/fedems-block3/*.fab
if [ "$#" -ne 1 ]; then
  echo "Expected exactly one transferred FAB in ~/fedems-block3" >&2
  exit 1
fi
python3 -m zipfile -e "$1" "$HOME/fedems-block3/app"
mkdir -p "$HOME/fedems-block3/app/artifacts/block1"
```

If that filename expression does not resolve to exactly one `.fab`, use the
literal filename shown by PowerShell's `$fab.FullName`.

Back in PowerShell, transfer the three canonical round-0 checkpoints:

```powershell
scp -o PreferredAuthentications=password -o PubkeyAuthentication=no .\artifacts\block1\canonical_initial_seed42.pt .\artifacts\block1\canonical_initial_seed43.pt .\artifacts\block1\canonical_initial_seed44.pt "${controller}:~/fedems-block3/app/artifacts/block1/"
```

On the coordinator, verify all three files are present before starting Flower:

```bash
for seed in 42 43 44; do
  test -s "$HOME/fedems-block3/app/artifacts/block1/canonical_initial_seed${seed}.pt" || exit 1
done
sha256sum "$HOME"/fedems-block3/app/artifacts/block1/canonical_initial_seed*.pt
```

Compare these checksums with the local source files in PowerShell:

```powershell
Get-FileHash .\artifacts\block1\canonical_initial_seed42.pt,.\artifacts\block1\canonical_initial_seed43.pt,.\artifacts\block1\canonical_initial_seed44.pt -Algorithm SHA256 | Select-Object Path,Hash
```

## 2. Stage only each Pi's assigned Phase 5 data

In PowerShell, copy each client only its assigned building, the shared scaler
and split metadata, and the mapping file. SSH/SCP prompts for the relevant Pi
password if the local alias is configured for password authentication.

```powershell
$nodes = @(
  @{ Alias = "fedems-node-52"; Building = 6479 },
  @{ Alias = "fedems-node-53"; Building = 6480 },
  @{ Alias = "fedems-node-54"; Building = 6481 },
  @{ Alias = "fedems-node-55"; Building = 6482 }
)
foreach ($node in $nodes) {
  $base = "~/fedems-block3"
  ssh -o PreferredAuthentications=password -o PubkeyAuthentication=no $node.Alias "mkdir -p $base/configs $base/data/processed $base/data/docs/data_reports $base/results/hardware_monitor_logs"
  scp -o PreferredAuthentications=password -o PubkeyAuthentication=no .\configs\raspberry-pi-clients.json "$($node.Alias):${base}/configs/"
  scp -r -o PreferredAuthentications=password -o PubkeyAuthentication=no ".\Dataset\processed\global_scaler.json" ".\Dataset\processed\building_$($node.Building)" "$($node.Alias):${base}/data/processed/"
  scp -o PreferredAuthentications=password -o PubkeyAuthentication=no .\docs\data_reports\step21_temporal_split.csv "$($node.Alias):${base}/data/docs/data_reports/"
}
```

On each Pi, verify its staged assignment and sample files. Substitute its
building ID:

```bash
test -s "$HOME/fedems-block3/configs/raspberry-pi-clients.json"
test -s "$HOME/fedems-block3/data/processed/global_scaler.json"
test -s "$HOME/fedems-block3/data/processed/building_6479/train.npz"
test -s "$HOME/fedems-block3/data/processed/building_6479/validation.npz"
test -s "$HOME/fedems-block3/data/docs/data_reports/step21_temporal_split.csv"
```

Use 6480, 6481, or 6482 on nodes 53, 54, or 55 respectively.

## 3. Provision TLS and per-node identity

Have the authorized administrator provision a valid server certificate for
the approved coordinator endpoint, the matching CA certificate, and a
distinct Flower SuperNode identity for each Pi. The endpoint must match the
server certificate's subject alternative name. Do not reuse expired temporary
certificates or copy any private key between devices.

The project expects the controller's approved files at:

```text
$HOME/fedems-block3/pki/ca.crt
$HOME/fedems-block3/pki/server.crt
$HOME/fedems-block3/pki/server.key
$HOME/fedems-block3/pki/node-52-p384.pub
$HOME/fedems-block3/pki/node-53-p384.pub
$HOME/fedems-block3/pki/node-54-p384.pub
$HOME/fedems-block3/pki/node-55-p384.pub
```

## 4. Start the authenticated Flower federation

On the coordinator, set `SUPERLINK_HOST` and `SUPERLINK_PORT` to the
administrator-approved endpoint. Use the same host and port in the Flower
config and SuperNode commands below:

```bash
export SUPERLINK_HOST="<approved-coordinator-host>"
export SUPERLINK_PORT="<approved-flower-port>"
source "$HOME/venvs/fedems-phase7-controller/bin/activate"
export FLWR_HOME="$HOME/fedems-block3/flower-home"
PKI="$HOME/fedems-block3/pki"
mkdir -p "$FLWR_HOME"
cat > "$FLWR_HOME/config.toml" <<EOF
[superlink]
default = "block3-physical"

[superlink.block3-physical]
address = "${SUPERLINK_HOST}:${SUPERLINK_PORT}"
root-certificates = "$PKI/ca.crt"
EOF
```

In a dedicated coordinator terminal, start the SuperLink in the foreground:

```bash
PKI="$HOME/fedems-block3/pki"
flower-superlink \
  --host "$SUPERLINK_HOST" \
  --port "$SUPERLINK_PORT" \
  --ssl-ca-certfile "$PKI/ca.crt" \
  --ssl-certfile "$PKI/server.crt" \
  --ssl-keyfile "$PKI/server.key" \
  --enable-supernode-auth
```

Do not pass `--insecure`. Keep this terminal open.

In a second coordinator terminal, activate the same environment and Flower
home, then register the four public keys:

```bash
source "$HOME/venvs/fedems-phase7-controller/bin/activate"
export FLWR_HOME="$HOME/fedems-block3/flower-home"
flwr supernode register "$HOME/fedems-block3/pki/node-52-p384.pub" block3-physical
flwr supernode register "$HOME/fedems-block3/pki/node-53-p384.pub" block3-physical
flwr supernode register "$HOME/fedems-block3/pki/node-54-p384.pub" block3-physical
flwr supernode register "$HOME/fedems-block3/pki/node-55-p384.pub" block3-physical
```

## 5. Start the four monitored SuperNodes

In one SSH terminal per Pi, activate its approved environment, set local
data/monitor paths and the administrator-approved coordinator endpoint, and
start its SuperNode in the foreground. Substitute the matching `PI_ID`,
`BUILDING_ID`, and private-key path on each machine:

```bash
source "$HOME/venvs/fedems-phase7/bin/activate"
PI_ID="node-52"
BUILDING_ID="6479"
SUPERLINK_HOST="<approved-coordinator-host>"
SUPERLINK_PORT="<approved-flower-port>"
PKI="$HOME/fedems-block3/pki"
export FEDEMS_MAPPING_FILE="$HOME/fedems-block3/configs/raspberry-pi-clients.json"
export FEDEMS_PROCESSED_DIR="$HOME/fedems-block3/data/processed"
export FEDEMS_SPLIT_FILE="$HOME/fedems-block3/data/docs/data_reports/step21_temporal_split.csv"
export FEDEMS_MONITOR_ENABLED=1
export FEDEMS_MONITOR_OUTPUT_DIR="$HOME/fedems-block3/results/hardware_monitor_logs"
flower-supernode \
  --root-certificates "$PKI/ca.crt" \
  --superlink "$SUPERLINK_HOST:$SUPERLINK_PORT" \
  --auth-supernode-private-key "$PKI/supernode-p384" \
  --node-config "physical-pi-id=\"$PI_ID\""
```

For nodes 53–55 change the node/building labels and use each node's own
`supernode-p384` private-key file. Never copy the key to another node. Leave
the four foreground SuperNode terminals running.

The ClientApp starts the existing `/proc` monitor around each train and
validation stage. It records process/host CPU, process RSS, available RAM,
system-wide network byte counters, experiment ID, node, building, round, and
stage. Network byte counters are system-wide, not Flower-only.

## 6. Run the three physical seeds

On the coordinator, from the extracted app directory, run seeds sequentially.
Each run can stop after round 20 under the existing patience rule and has a
maximum of 50 rounds:

```bash
cd "$HOME/fedems-block3/app"
flwr run . --stream --run-config 'federated-config="configs/block3-b7-physical-seed42.json"'
flwr run . --stream --run-config 'federated-config="configs/block3-b7-physical-seed43.json"'
flwr run . --stream --run-config 'federated-config="configs/block3-b7-physical-seed44.json"'
```

Do not start a later seed if the previous run has missing clients, failed
aggregation, invalid validation, or failed monitoring. Preserve all run
directories and logs. Stop SuperLink and SuperNodes with Ctrl+C after the
three runs finish.

## 7. Collect and validate evidence

From Windows PowerShell, copy the coordinator results and each Pi's monitor
CSV directory into the local ignored `results/` tree:

```powershell
$controller = "fedems-controller"
$nodes = @(
  @{ Alias = "fedems-node-52"; Id = "node-52" },
  @{ Alias = "fedems-node-53"; Id = "node-53" },
  @{ Alias = "fedems-node-54"; Id = "node-54" },
  @{ Alias = "fedems-node-55"; Id = "node-55" }
)
New-Item -ItemType Directory -Force .\results\phase9\block3\physical,.\results\phase9\hardware_monitor_logs | Out-Null
New-Item -ItemType Directory -Force .\results\phase9\hardware_monitor_logs\node-52,.\results\phase9\hardware_monitor_logs\node-53,.\results\phase9\hardware_monitor_logs\node-54,.\results\phase9\hardware_monitor_logs\node-55 | Out-Null
scp -r -o PreferredAuthentications=password -o PubkeyAuthentication=no "${controller}:~/fedems-block3/app/results/phase9/block3" .\results\phase9\block3\physical\
foreach ($node in $nodes) {
  scp -r -o PreferredAuthentications=password -o PubkeyAuthentication=no "$($node.Alias):~/fedems-block3/results/hardware_monitor_logs" ".\results\phase9\hardware_monitor_logs\$($node.Id)\"
}
```

Verify every run has four successful clients in every completed round,
expected validation observations, checkpoints, and monitor CSVs for every
client train/evaluate stage. Keep the raw physical logs separate from local
in-process runs. Run the report builder only after the actual CSVs have been
collected; preserve existing report directories by choosing a new output
directory.
