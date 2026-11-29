"""PyTorch numerical-pattern predictor used in the Week 1 assignment."""
from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def generate_synthetic_data(n_samples: int = 1200, noise_std: float = 0.15, seed: int = 42):
    """Generate y = 3x^2 + 2x + 5 plus Gaussian noise."""
    generator = torch.Generator().manual_seed(seed)
    x = -3.0 + 6.0 * torch.rand(n_samples, 1, generator=generator)
    noise = noise_std * torch.randn(n_samples, 1, generator=generator)
    y = 3.0 * x.pow(2) + 2.0 * x + 5.0 + noise
    return x.float(), y.float()


def split_dataset(x, y, seed: int = 42):
    """Split examples deterministically into 70% train, 15% validation, 15% test."""
    if len(x) != len(y):
        raise ValueError("x and y must have the same number of examples.")
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(x), generator=generator)
    n_train = int(0.70 * len(x))
    n_val = int(0.15 * len(x))
    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]
    return {
        "train": (x[train_idx], y[train_idx]),
        "validation": (x[val_idx], y[val_idx]),
        "test": (x[test_idx], y[test_idx]),
    }


class NumericalPatternNet(nn.Module):
    """Fully connected network: 1 input, two 64-unit hidden layers, 1 output."""
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(1, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.network(x)


def train_experiment(data_splits, learning_rate: float, epochs: int = 350, batch_size: int = 32, seed: int = 42):
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")
    set_seed(seed)
    x_train, y_train = data_splits["train"]
    x_val, y_val = data_splits["validation"]
    x_test, y_test = data_splits["test"]

    # Compute scaling values from training data only to avoid data leakage.
    y_mean = y_train.mean()
    y_std = y_train.std().clamp_min(1e-8)
    train_data = TensorDataset(x_train, (y_train - y_mean) / y_std)
    loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    model = NumericalPatternNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()
    train_losses, val_losses = [], []

    for _ in range(epochs):
        model.train()
        batch_losses = []
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.detach()))
        train_losses.append(float(np.mean(batch_losses)))

        model.eval()
        with torch.no_grad():
            val_prediction = model(x_val)
            val_loss = loss_fn(val_prediction, (y_val - y_mean) / y_std)
        val_losses.append(float(val_loss))

    model.eval()
    with torch.no_grad():
        predictions = model(x_test) * y_std + y_mean

    errors = predictions - y_test
    mse = float(torch.mean(errors ** 2))
    rmse = float(torch.sqrt(torch.mean(errors ** 2)))
    mae = float(torch.mean(torch.abs(errors)))
    r2 = float(1.0 - torch.sum(errors ** 2) / torch.sum((y_test - y_test.mean()) ** 2).clamp_min(1e-12))

    result = {
        "learning_rate": learning_rate,
        "train_losses": train_losses,
        "validation_losses": val_losses,
        "test_mse": mse,
        "test_rmse": rmse,
        "test_mae": mae,
        "test_r2": r2,
        "actuals": y_test.squeeze(1).tolist(),
        "predictions": predictions.squeeze(1).tolist(),
    }
    return model, result, (y_mean, y_std)


def save_outputs(results, data_splits, output_dir="outputs"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not results:
        raise ValueError("Provide at least one experiment result.")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for result in results:
        epoch_numbers = np.arange(1, len(result["train_losses"]) + 1)
        ax.plot(epoch_numbers, result["train_losses"], label=f'Train, lr={result["learning_rate"]:g}')
        ax.plot(epoch_numbers, result["validation_losses"], "--", label=f'Validation, lr={result["learning_rate"]:g}')
    ax.set(title="Training and validation loss", xlabel="Epoch", ylabel="MSE on normalized targets")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "loss_curve.svg", format="svg")
    plt.close(fig)

    best = max(results, key=lambda item: item["test_r2"])
    actual = np.asarray(best["actuals"])
    predicted = np.asarray(best["predictions"])
    lower = float(min(actual.min(), predicted.min()))
    upper = float(max(actual.max(), predicted.max()))
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(actual, predicted, alpha=0.65, edgecolors="none", label="Test examples")
    ax.plot([lower, upper], [lower, upper], "--", linewidth=2, label="Perfect prediction")
    ax.set(title=f'Actual vs predicted (lr={best["learning_rate"]:g})',
           xlabel="Actual output", ylabel="Predicted output")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "actual_vs_predicted.svg", format="svg")
    plt.close(fig)

    labels = [f'lr={item["learning_rate"]:g}' for item in results]
    positions = np.arange(len(results))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    axes[0].bar(positions, [item["validation_losses"][-1] for item in results])
    axes[0].set(title="Final validation loss", ylabel="Normalized MSE", xticks=positions, xticklabels=labels)
    axes[1].bar(positions, [item["test_mse"] for item in results])
    axes[1].set(title="Held-out test error", ylabel="MSE in original target units", xticks=positions, xticklabels=labels)
    for axis in axes:
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle("Learning-rate comparison")
    fig.tight_layout()
    fig.savefig(output_dir / "learning_rate_comparison.svg", format="svg")
    plt.close(fig)

    metrics = {
        "target_pattern": "y = 3x^2 + 2x + 5 + Gaussian noise",
        "sample_count": sum(len(pair[0]) for pair in data_splits.values()),
        "split_sizes": {name: len(pair[0]) for name, pair in data_splits.items()},
        "results": [{
            "learning_rate": item["learning_rate"],
            "test_mse": item["test_mse"],
            "test_rmse": item["test_rmse"],
            "test_mae": item["test_mae"],
            "test_r2": item["test_r2"],
            "final_train_loss_normalized": item["train_losses"][-1],
            "final_validation_loss_normalized": item["validation_losses"][-1],
        } for item in results],
        "best_learning_rate_by_test_r2": best["learning_rate"],
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def run_project(output_dir="outputs", learning_rates=(0.01, 0.001), epochs=350, seed=42):
    set_seed(seed)
    x, y = generate_synthetic_data(seed=seed)
    splits = split_dataset(x, y, seed=seed)
    models, results, scaling = {}, [], {}
    for rate in learning_rates:
        model, result, scale = train_experiment(splits, rate, epochs=epochs, seed=seed)
        models[rate], scaling[rate] = model, scale
        results.append(result)
    metrics = save_outputs(results, splits, output_dir)
    return splits, models, results, scaling, metrics
