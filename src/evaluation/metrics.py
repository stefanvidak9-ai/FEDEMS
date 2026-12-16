"""Shared regression metrics for heating forecasts."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def regression_metrics(actual_kwh: Any, predicted_kwh: Any) -> dict[str, float | int | None]:
    """Calculate pooled MAE and RMSE from original-scale kWh/day values."""
    actual = np.asarray(actual_kwh, dtype=np.float64).reshape(-1)
    predicted = np.asarray(predicted_kwh, dtype=np.float64).reshape(-1)
    if actual.size == 0:
        raise ValueError("Cannot calculate regression metrics for zero observations")
    if actual.shape != predicted.shape:
        raise ValueError("Actual and predicted values must have matching shapes")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Actual and predicted values must be finite")

    errors = predicted - actual
    residual_sum_squares = float(np.sum(np.square(errors)))
    mean_actual = float(np.mean(actual))
    total_sum_squares = float(np.sum(np.square(actual - mean_actual)))
    r2 = (
        1.0 - residual_sum_squares / total_sum_squares
        if actual.size >= 2 and total_sum_squares > 0.0
        else None
    )
    return {
        "n": int(actual.size),
        "mae_kwh": float(np.mean(np.abs(errors))),
        "rmse_kwh": float(math.sqrt(np.mean(np.square(errors)))),
        "r2": r2,
        "absolute_error_sum_kwh": float(np.sum(np.abs(errors))),
        "squared_error_sum_kwh2": residual_sum_squares,
        "actual_sum_kwh": float(np.sum(actual)),
        "actual_squared_sum_kwh2": float(np.sum(np.square(actual))),
    }
