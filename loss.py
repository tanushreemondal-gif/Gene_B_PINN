"""Data, physics, initial-condition, and combined PINN losses."""

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as functional


@dataclass(frozen=True)
class LossWeights:
    """Relative importance of physics and initial-condition constraints."""

    physics: float = 1.0
    initial_condition: float = 10.0

    def __post_init__(self) -> None:
        for name, value in (
            ("physics", self.physics),
            ("initial_condition", self.initial_condition),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} loss weight must be finite and non-negative.")


def _require_same_shape(left: torch.Tensor, right: torch.Tensor, name: str) -> None:
    if left.shape != right.shape:
        raise ValueError(f"{name} tensors must have the same shape.")


def data_loss(
    observed: torch.Tensor, predicted: torch.Tensor
) -> torch.Tensor:
    """Mean squared difference between observations and model predictions."""

    _require_same_shape(observed, predicted, "Observed and predicted")
    return functional.mse_loss(predicted, observed)


def physics_loss(residual: torch.Tensor) -> torch.Tensor:
    """Mean squared biological ODE residual."""

    return torch.mean(residual.square())


def initial_condition_loss(
    predicted_at_zero: torch.Tensor, initial_expression: float
) -> torch.Tensor:
    """Penalize predictions that do not satisfy B(0) = B0."""

    target = torch.full_like(predicted_at_zero, initial_expression)
    return functional.mse_loss(predicted_at_zero, target)


def total_loss(
    observed_loss: torch.Tensor,
    residual_loss: torch.Tensor,
    initial_loss: torch.Tensor,
    weights: LossWeights = LossWeights(),
) -> torch.Tensor:
    """Combine the three objectives into one value for optimization."""

    return (
        observed_loss
        + weights.physics * residual_loss
        + weights.initial_condition * initial_loss
    )
