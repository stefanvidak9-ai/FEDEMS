"""Local CNN training for one federated client."""

import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.training.data import WindowSplit


def train_local_cnn(
    model: nn.Module,
    train_split: WindowSplit,
    *,
    local_epochs: int = 1,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    seed: int = 42,
) -> dict:
    """Train an existing CNN using one building's training samples.

    The model is modified in place. Its initial weights are preserved
    as the starting point; no new model is constructed.

    Returns the number of examples, final training MSE on normalized
    targets, and elapsed training time.
    """
    if local_epochs < 1:
        raise ValueError("local_epochs must be positive")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive and finite")

    X = torch.as_tensor(train_split.X, dtype=torch.float32)
    y = torch.as_tensor(train_split.y, dtype=torch.float32)

    if X.ndim != 3 or y.ndim != 1 or X.shape[0] != y.shape[0]:
        raise ValueError("Invalid training data dimensions")
    if len(y) == 0:
        raise ValueError("Training dataset is empty")
    if not torch.isfinite(X).all() or not torch.isfinite(y).all():
        raise ValueError("Training data contains non-finite values")

    dataset = TensorDataset(X, y)

    generator = torch.Generator()
    generator.manual_seed(seed)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )
    criterion = nn.MSELoss()

    start = time.perf_counter()

    for _ in range(local_epochs):
        model.train()

        for inputs, targets in loader:
            optimizer.zero_grad()

            predictions = model(inputs).reshape(-1)
            loss = criterion(predictions, targets)

            loss.backward()
            optimizer.step()

    # Calculate loss after all local weight updates.
    model.eval()
    with torch.no_grad():
        predictions = model(X).reshape(-1)
        final_loss = criterion(predictions, y).item()

    elapsed = time.perf_counter() - start

    return {
        "num_examples": len(dataset),
        "train_loss": float(final_loss),
        "training_seconds": float(elapsed),
    }
