"""Model initialization and strict Flower state-dictionary validation."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Mapping

import numpy as np
import torch
from torch import Tensor

from src.models.cnn import DailyHeatingCNN


def create_global_model(num_features: int, seed: int) -> DailyHeatingCNN:
    """Create the established CNN deterministically without changing global RNG."""
    if num_features < 1:
        raise ValueError("num_features must be positive")
    if seed < 0:
        raise ValueError("seed must be non-negative")

    python_state = random.getstate()
    numpy_state = np.random.get_state()
    try:
        random.seed(seed)
        np.random.seed(seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = DailyHeatingCNN(num_features=num_features).cpu()
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
    validate_state_dict(model, model.state_dict())
    return model


def validate_state_dict(
    model: DailyHeatingCNN,
    state: Mapping[str, Tensor],
) -> None:
    """Reject model-state mismatches before strict loading or aggregation."""
    expected = model.state_dict()
    if list(state) != list(expected):
        raise ValueError("Model-state names or order do not match DailyHeatingCNN")

    for name, reference in expected.items():
        value = state[name]
        if not isinstance(value, Tensor):
            raise TypeError(f"Model-state entry {name!r} must be a torch.Tensor")
        if value.shape != reference.shape:
            raise ValueError(
                f"Model-state entry {name!r} has shape {tuple(value.shape)}; "
                f"expected {tuple(reference.shape)}"
            )
        if value.dtype != reference.dtype:
            raise TypeError(
                f"Model-state entry {name!r} has dtype {value.dtype}; "
                f"expected {reference.dtype}"
            )
        if value.is_floating_point() or value.is_complex():
            if not torch.isfinite(value).all():
                raise ValueError(f"Model-state entry {name!r} is non-finite")
        elif not torch.equal(value.cpu(), reference.cpu()):
            raise ValueError(
                f"Non-floating model-state entry {name!r} must remain unchanged"
            )


def load_model_state(
    model: DailyHeatingCNN,
    state: Mapping[str, Tensor],
) -> None:
    """Validate names, order, shapes, dtypes, and values before loading."""
    validate_state_dict(model, state)
    model.load_state_dict(state, strict=True)


def validate_client_state(
    model: DailyHeatingCNN,
    state: Mapping[str, Tensor],
) -> None:
    """Validate that every FedAvg-aggregated state entry is floating point."""
    validate_state_dict(model, state)
    non_floating = [
        name for name, value in state.items()
        if not (value.is_floating_point() or value.is_complex())
    ]
    if non_floating:
        raise TypeError(
            "FedAvg cannot average non-floating state entries; "
            f"this CNN contains: {', '.join(non_floating)}"
        )


def model_state_digest(state: Mapping[str, Tensor]) -> str:
    """Hash ordered model names, shapes, dtypes, and tensor bytes."""
    digest = hashlib.sha256()
    for name, value in state.items():
        digest.update(name.encode("utf-8"))
        digest.update(json.dumps(list(value.shape)).encode("ascii"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()
