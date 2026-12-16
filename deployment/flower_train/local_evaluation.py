"""Local validation for federated heating-demand forecasting."""

import numpy as np
import torch
from torch import nn

from src.training.data import Scaler, WindowSplit


def evaluate_local_cnn(
    model: nn.Module,
    validation_split: WindowSplit,
    scaler: Scaler,
) -> dict:
    """Evaluate one client's CNN without updating its weights."""

    X = np.asarray(validation_split.X)
    y = np.asarray(validation_split.y)

    if X.ndim != 3 or y.ndim != 1:
        raise ValueError("Invalid validation data dimensions")

    if len(y) == 0 or X.shape[0] != len(y):
        raise ValueError("Empty or mismatched validation data")

    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Non-finite validation data")

    model.eval()

    with torch.no_grad():
        inputs = torch.as_tensor(X, dtype=torch.float32)
        predictions = model(inputs).reshape(-1).cpu().numpy()

    if predictions.shape != y.shape:
        raise ValueError("Prediction and target shapes differ")

    # Convert normalized targets back to physical units (kWh/day).
    predicted_kwh = np.asarray(scaler.inverse_target(predictions))
    actual_kwh = np.asarray(scaler.inverse_target(y))

    if not np.isfinite(predicted_kwh).all():
        raise ValueError("Non-finite predictions")

    errors = predicted_kwh - actual_kwh

    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    absolute_error_sum = float(np.abs(errors).sum())
    squared_error_sum = float(np.square(errors).sum())
    if not all(
        np.isfinite(value)
        for value in (mae, rmse, absolute_error_sum, squared_error_sum)
    ):
        raise ValueError("Validation metrics contain non-finite values")

    return {
        "num_examples": len(y),
        "val_mae_kwh_day": mae,
        "val_rmse_kwh_day": rmse,
        "val_r2": (
            float(1.0 - np.square(errors).sum() /
                  (np.square(actual_kwh - actual_kwh.mean()).sum()))
            if len(actual_kwh) >= 2
            and np.square(actual_kwh - actual_kwh.mean()).sum() > 0.0
            else None
        ),
        "val_abs_error_sum_kwh": absolute_error_sum,
        "val_squared_error_sum_kwh2": squared_error_sum,
        "val_actual_sum_kwh": float(actual_kwh.sum()),
        "val_actual_squared_sum_kwh2": float(np.square(actual_kwh).sum()),
    }
