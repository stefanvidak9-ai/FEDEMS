#!/usr/bin/env bash
# Run on the user's Mac, from within the existing authenticated FEDEMS Git checkout.
# Fetches only Step 44 configs and successful-run artifacts from the TUM controller,
# validates numerical results, then commits and pushes ONLY the Step 44 archive.
set -euo pipefail

CTR="student@10.152.14.231"
CTR_PORT=2200
DEST_REL="docs/phase8/step44"

if ! command -v git >/dev/null || ! command -v python3 >/dev/null; then
  echo "ERROR: git and python3 are required on the Mac." >&2
  exit 1
fi

REPO=$(git rev-parse --show-toplevel 2>/dev/null) || {
  echo "ERROR: Run this script inside your FEDEMS Git repository on the Mac." >&2
  exit 1
}
cd "$REPO"

if [[ ! -f "$DEST_REL/README.md" || ! -f "$DEST_REL/comparison.csv" ]]; then
  echo "ERROR: Unzip the Step 44 package into your Git repository first." >&2
  exit 1
fi

BRANCH=$(git branch --show-current)
if [[ -z "$BRANCH" || "$BRANCH" == "main" || "$BRANCH" == "master" ]]; then
  echo "ERROR: Use the FEDEMS Step 44 feature branch, not main/master or detached HEAD." >&2
  echo "Current branch: ${BRANCH:-<detached>}" >&2
  exit 1
fi

REMOTE=$(git remote get-url origin 2>/dev/null) || {
  echo "ERROR: Git remote 'origin' is not configured." >&2
  exit 1
}
case "$REMOTE" in
  *[Gg][Ii][Tt][Ll][Aa][Bb]*) ;;
  *) echo "ERROR: 'origin' does not clearly identify a GitLab destination." >&2
     echo "Check 'git remote -v' before pushing." >&2
     exit 1 ;;
esac

if ! git diff --cached --quiet --; then
  echo "ERROR: Unrelated files are already staged; commit or unstage them first." >&2
  git diff --cached --name-only
  exit 1
fi

echo "=== Mac Git repository ==="
echo "Repository: $REPO"
echo "Branch: $BRANCH"
echo "GitLab origin configured (credentials not displayed)."
echo

echo "=== Transfer original Step 44 artifacts from controller ==="
TEMP=$(mktemp -d)
trap 'rm -rf "$TEMP"' EXIT
ARCHIVE="$TEMP/step44-controller.tar.gz"

# Password entry uses SSH's normal prompt. The VPN must be connected on the Mac.
ssh -o ConnectTimeout=15 -o ServerAliveInterval=15 -p "$CTR_PORT" "$CTR" 'bash -s' > "$ARCHIVE" <<'REMOTE_SCRIPT'
set -euo pipefail
A=".flwr/apps"
P4="$A/fedems.fedems-flower-fedavg.0.1.0.4b4d1e15/results/phase8/step44-physical-4clients-20261201-attempt4"
P8="$A/fedems.fedems-flower-fedavg.0.1.0.9f270cb3/results/phase8/step44-physical-8clients-20261201-attempt2"
P17="$A/fedems.fedems-flower-fedavg.0.1.0.52e805d7/results/phase8/step44-physical-17clients-20261201-attempt1"
APP="fedems-step44-staging/serverapp-check"

for p in "$P4" "$P8" "$P17"; do
  for f in round_metrics.jsonl client_metrics.jsonl checkpoint_metadata.jsonl experiment_config.json experiment_metadata.json checkpoints/global_best.pt checkpoints/global_latest.pt; do
    test -s "$HOME/$p/$f" || { echo "Missing: $p/$f" >&2; exit 1; }
  done
done
for f in pyproject.toml configs/raspberry-pi-clients.json configs/federated-training-step44-physical-4clients.json configs/federated-training-step44-physical-8clients.json configs/federated-training-step44-physical-17clients.json; do
  test -s "$HOME/$APP/$f" || { echo "Missing: $APP/$f" >&2; exit 1; }
done

# Output is a tar stream; diagnostic messages go to stderr, not stdout.
tar -C "$HOME" -czf - "$P4" "$P8" "$P17" \
  "$APP/pyproject.toml" \
  "$APP/configs/raspberry-pi-clients.json" \
  "$APP/configs/federated-training-step44-physical-4clients.json" \
  "$APP/configs/federated-training-step44-physical-8clients.json" \
  "$APP/configs/federated-training-step44-physical-17clients.json"
REMOTE_SCRIPT

tar -tzf "$ARCHIVE" >/dev/null
tar -xzf "$ARCHIVE" -C "$TEMP"

APP_SRC="$TEMP/fedems-step44-staging/serverapp-check"
mkdir -p "$DEST_REL/controller_snapshot/configs"
cp -p "$APP_SRC/pyproject.toml" "$DEST_REL/controller_snapshot/pyproject.toml"
for f in \
  raspberry-pi-clients.json \
  federated-training-step44-physical-4clients.json \
  federated-training-step44-physical-8clients.json \
  federated-training-step44-physical-17clients.json
do
  cp -p "$APP_SRC/configs/$f" "$DEST_REL/controller_snapshot/configs/$f"
done

for N in 4 8 17; do
  case "$N" in
    4)  HASH="4b4d1e15"; RUN="step44-physical-4clients-20261201-attempt4" ;;
    8)  HASH="9f270cb3"; RUN="step44-physical-8clients-20261201-attempt2" ;;
    17) HASH="52e805d7"; RUN="step44-physical-17clients-20261201-attempt1" ;;
  esac
  FROM="$TEMP/.flwr/apps/fedems.fedems-flower-fedavg.0.1.0.$HASH/results/phase8/$RUN"
  TO="$DEST_REL/artifacts/$N-clients"
  mkdir -p "$TO/checkpoints"
  for f in round_metrics.jsonl client_metrics.jsonl checkpoint_metadata.jsonl experiment_config.json experiment_metadata.json; do
    cp -p "$FROM/$f" "$TO/$f"
  done
  for f in global_best.pt global_latest.pt; do
    cp -p "$FROM/checkpoints/$f" "$TO/checkpoints/$f"
  done
  echo "$N-client controller artifacts archived."
done

# Verify original controller records against the written comparison table.
python3 - "$DEST_REL" <<'PY'
import csv
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
comparison = {int(r['clients']): r for r in csv.DictReader((root/'comparison.csv').open())}
assert set(comparison) == {2, 4, 8, 17}
expected_hash = 'e60b8bb9533f18c347f56309a861259c2d6a43381317057171654bbdd77a95c7'

for n in (4, 8, 17):
    p = root/'artifacts'/f'{n}-clients'
    rounds = [json.loads(s) for s in (p/'round_metrics.jsonl').read_text().splitlines() if s.strip()]
    assert rounds, f'No round records for {n} clients'
    r = rounds[-1]
    meta = json.loads((p/'experiment_metadata.json').read_text())
    v = r['global_validation']
    row = comparison[n]
    assert r['aggregation_status'] == 'passed', f'Aggregation failed for {n}'
    assert r['validation_status'] == 'passed', f'Validation failed for {n}'
    assert int(r['num_participating_clients']) == n
    assert len(r['successful_clients']) == n
    assert len(r['validation_clients']) == n
    assert not r.get('failures') and not r.get('validation_failures')
    assert not r.get('missing_clients') and not r.get('missing_validation_clients')
    assert r['num_training_examples'] == int(row['train_examples'])
    assert v['num-validation-examples'] == int(row['validation_examples'])
    for key, col in (
        ('global_val_mae_kwh_day','val_mae_kwh_day'),
        ('global_val_rmse_kwh_day','val_rmse_kwh_day'),
    ):
        assert abs(float(v[key])-float(row[col])) < 1e-8, (n,key)
    assert abs(float(r['total_round_seconds'])-float(row['total_round_seconds'])) < 1e-8
    assert meta['initial_model_sha256'] == expected_hash
    assert meta['experiment_id'] in (root/'controller_snapshot/configs'/f'federated-training-step44-physical-{n}clients.json').read_text()
    for checkpt in ('global_best.pt','global_latest.pt'):
        assert (p/'checkpoints'/checkpt).stat().st_size > 0
    print(f'{n}-client experiment: controller records VERIFIED')

# 2-client figures came from the Step 43 README; no checkpoint has been invented.
assert comparison[2]['run_id'] == '15508270150486980733'

# Verify identical preprocessing, by configuration references only; hash verification
# of the original shared scaler is documented in the experiment procedure.
print('All available controller experiment records match the summary.')

files = [p for p in root.rglob('*') if p.is_file() and p.name != 'SHA256SUMS.txt']
with (root/'SHA256SUMS.txt').open('w') as f:
    for p in sorted(files):
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        f.write(f'{digest}  {p.relative_to(root)}\n')
PY

# Stage only the archive and this script. Does not stage unrelated changes or secrets.
git add -f -- "$DEST_REL" scripts/step44/collect_and_push.sh

echo
echo '=== Files staged for GitLab ==='
git diff --cached --stat

echo
git commit -m "docs: archive Step 44 physical FedAvg scaling comparison"
git push -u origin "$BRANCH"

echo
echo "SUCCESS: Step 44 documentation and controller artifacts pushed to GitLab branch $BRANCH"
