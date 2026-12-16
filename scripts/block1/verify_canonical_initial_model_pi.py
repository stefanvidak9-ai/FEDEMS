"""Dependency-light Raspberry Pi verifier for a round-zero FEDEMS CNN checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn


class DailyHeatingCNN(nn.Module):
    def __init__(self, num_features: int = 4) -> None:
        super().__init__()
        self.num_features = num_features
        self.feature_extractor = nn.Sequential(
            nn.Conv1d(num_features, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.global_average_pool = nn.AdaptiveAvgPool1d(1)
        self.regression_head = nn.Linear(32, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.feature_extractor(inputs)
        pooled = self.global_average_pool(features).squeeze(-1)
        return self.regression_head(pooled)


def model_state_digest(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, value in state.items():
        digest.update(name.encode("utf-8"))
        digest.update(json.dumps(list(value.shape)).encode("ascii"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def verify(checkpoint_path: Path, seed: int) -> dict:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

    payload = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    if payload.get("communication_round") != 0:
        raise ValueError("Checkpoint is not round zero")
    if payload.get("random_seed") != seed:
        raise ValueError("Checkpoint seed does not match requested seed")

    random.seed(seed)
    np.random.seed(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = DailyHeatingCNN(num_features=4).cpu()

    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    with torch.inference_mode():
        predictions = model(torch.zeros((2, 4, 7), dtype=torch.float32))
    if not torch.isfinite(predictions).all():
        raise RuntimeError("Canonical model produced non-finite predictions")

    digest = model_state_digest(model.state_dict())
    try:
        flower = importlib.metadata.version("flwr")
    except importlib.metadata.PackageNotFoundError:
        flower = None

    return {
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_raw_sha256": hashlib.sha256(
            checkpoint_path.read_bytes()
        ).hexdigest(),
        "model_state_digest": digest,
        "seed": seed,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "flower": flower,
            "architecture": platform.machine(),
            "operating_system": platform.platform(),
        },
        "model_compatibility": "passed",
        "inference_shape": list(predictions.shape),
        "inference_finite": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    result = verify(args.checkpoint.resolve(), args.seed)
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
