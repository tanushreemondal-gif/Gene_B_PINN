"""Fully connected neural network for predicting Gene B expression."""

from collections.abc import Sequence

import torch
from torch import nn


DEFAULT_HIDDEN_SIZES = (32, 32, 32)


class GeneBPINN(nn.Module):
    """Map time to a non-negative prediction of Gene B mRNA abundance."""

    def __init__(
        self, hidden_sizes: Sequence[int] = DEFAULT_HIDDEN_SIZES
    ) -> None:
        super().__init__()
        if not hidden_sizes or any(size <= 0 for size in hidden_sizes):
            raise ValueError("hidden_sizes must contain positive layer sizes.")

        layers: list[nn.Module] = []
        input_size = 1
        for size in hidden_sizes:
            layers.extend((nn.Linear(input_size, size), nn.Tanh()))
            input_size = size
        layers.extend((nn.Linear(input_size, 1), nn.Softplus()))
        self.network = nn.Sequential(*layers)

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        """Return expression predictions for one or more time points."""

        if time.ndim == 0:
            time = time.reshape(1, 1)
        elif time.ndim == 1:
            time = time.unsqueeze(-1)
        elif time.shape[-1] != 1:
            raise ValueError("time must have one value per input example.")
        return self.network(time)
