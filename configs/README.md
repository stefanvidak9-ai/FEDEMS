# Configurations

- `data.yaml`: existing Phase 4/5 data contract.
- `raspberry-pi-clients.json`: candidate 2/4/8/17-client allocations using
  distinct existing building IDs and Phase 5 sample counts. `node-52` through
  `node-55` are inventory-verified; candidates `node-56` through `node-68`
  remain unverified. Only `node-52` and `node-53` completed the Step 43
  physical training run, so inventory status alone does not mean a host is
  ready for Flower training.
- `raspberry-pi-hosts.example.json`: empty example for the read-only inventory
  allowlist. Copy it to the ignored `raspberry-pi-hosts.local.json` and enter
  only verified SSH aliases; keep hostnames, usernames, addresses, SSH keys,
  and credentials in local OpenSSH configuration.

Never commit passwords, SSH or TLS private keys, tokens, or live machine
configuration.