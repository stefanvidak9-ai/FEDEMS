"""Verify a canonical FEDEMS initial model on a local or Raspberry Pi runtime."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from deployment.flower_train.model_state import (
    create_global_model,
    load_model_state,
    model_state_digest,
)


ROOT = Path(__file__).resolve().parents[2]


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _flower_version() -> str | None:
    try:
        return importlib.metadata.version("flwr")
    except importlib.metadata.PackageNotFoundError:
        return None


def verify(checkpoint_path: Path, seed: int) -> dict:
    checkpoint_path = checkpoint_path.resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing canonical checkpoint: {checkpoint_path}")

    payload = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    if payload.get("communication_round") != 0:
        raise ValueError("Checkpoint is not a round-zero initial model")
    if payload.get("random_seed") != seed:
        raise ValueError(
            f"Checkpoint seed {payload.get('random_seed')} does not match requested seed {seed}"
        )

    model = create_global_model(num_features=4, seed=seed)
    load_model_state(model, payload["model_state_dict"])
    state_digest = model_state_digest(model.state_dict())

    probe = torch.zeros((2, 4, 7), dtype=torch.float32)
    model.eval()
    with torch.inference_mode():
        predictions = model(probe)
    if not torch.isfinite(predictions).all():
        raise RuntimeError("Canonical model produced non-finite predictions")

    return {
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_raw_sha256": hashlib.sha256(
            checkpoint_path.read_bytes()
        ).hexdigest(),
        "model_state_digest": state_digest,
        "seed": seed,
        "git_commit": _git_commit(),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "flower": _flower_version(),
            "architecture": platform.machine(),
            "operating_system": platform.platform(),
        },
        "model_compatibility": "passed",
        "inference_shape": list(predictions.shape),
        "inference_finite": True,
    }


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint",
        nargs="?",
        type=Path,
        default=ROOT / "artifacts" / "block1" / "canonical_initial_seed42.pt",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> int:
    args = _arguments()
    result = verify(args.checkpoint, args.seed)
    rendered = json.dumps(result, indent=2, sort_keys=True)
    print(rendered)
    if args.output:
        args.output.resolve().parent.mkdir(parents=True, exist_ok=True)
        args.output.resolve().write_text(
            rendered + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
