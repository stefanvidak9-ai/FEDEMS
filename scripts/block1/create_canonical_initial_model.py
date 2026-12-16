"""Create and verify a canonical seed-42 FEDEMS CNN initial checkpoint."""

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
from src.training.data import load_scaler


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


def create_initial_checkpoint(
    *,
    seed: int,
    output: Path,
    manifest: Path,
    allow_overwrite: bool = False,
) -> dict:
    output = output.resolve()
    manifest = manifest.resolve()
    if output.exists() and not allow_overwrite:
        raise FileExistsError(f"Refusing to overwrite existing checkpoint: {output}")
    if manifest.exists() and not allow_overwrite:
        raise FileExistsError(f"Refusing to overwrite existing manifest: {manifest}")

    scaler = load_scaler(ROOT / "Dataset" / "processed")
    model = create_global_model(len(scaler.features), seed)
    state = model.state_dict()
    digest = model_state_digest(state)

    output.parent.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "model_state_dict": {
            name: tensor.detach().cpu().clone()
            for name, tensor in state.items()
        },
        "communication_round": 0,
        "model_config": {
            "architecture": "DailyHeatingCNN (Step 31)",
            "num_features": len(scaler.features),
            "feature_names": list(scaler.features),
            "input_shape_per_sample": [len(scaler.features), scaler.window_days],
            "conv1_channels": 16,
            "conv2_channels": 32,
            "kernel_size": 3,
        },
        "feature_order": list(scaler.features),
        "target": scaler.target,
        "window_days": scaler.window_days,
        "target_mean": scaler.target_mean,
        "target_std": scaler.target_std,
        "random_seed": seed,
        "model_sha256": digest,
        "preprocessing_reference": "Dataset/processed",
        "experiment_config": None,
        "optimizer_state_included": False,
    }

    torch.save(payload, output)
    loaded_model = create_global_model(len(scaler.features), seed)
    loaded_payload = torch.load(output, map_location="cpu", weights_only=True)
    load_model_state(loaded_model, loaded_payload["model_state_dict"])
    reloaded_digest = model_state_digest(loaded_model.state_dict())
    if reloaded_digest != digest:
        raise RuntimeError("Canonical checkpoint reload changed the model digest")

    try:
        flower = importlib.metadata.version("flwr")
    except importlib.metadata.PackageNotFoundError:
        flower = None
    checkpoint_sha256 = hashlib.sha256(output.read_bytes()).hexdigest()
    manifest_payload = {
        "checkpoint_format": "torch-state-dict-v1",
        "checkpoint_path": str(output.relative_to(ROOT)).replace("\\", "/"),
        "checkpoint_raw_sha256": checkpoint_sha256,
        "model_state_digest": digest,
        "communication_round": 0,
        "seed": seed,
        "git_commit": _git_commit(),
        "model": payload["model_config"],
        "environment": {
            "python": platform.python_version(),
            "python_executable": sys.executable,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "flower": flower,
            "architecture": platform.machine(),
            "operating_system": platform.platform(),
        },
    }
    manifest.write_text(
        json.dumps(manifest_payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return manifest_payload


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts" / "block1" / "canonical_initial_seed42.pt",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "docs" / "phase8" / "block1" / "canonical_initial_seed42.json",
    )
    parser.add_argument("--allow-overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _arguments()
    result = create_initial_checkpoint(
        seed=args.seed,
        output=args.output,
        manifest=args.manifest,
        allow_overwrite=args.allow_overwrite,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
