"""Biological parameters and equations for the Gene A–Gene B system."""

from dataclasses import dataclass
import math
from typing import Any


ArrayLike = Any


@dataclass(frozen=True)
class BiologicalParameters:
    """Parameters for the simplified Gene A activation and Gene B mRNA model.

    The defaults are illustrative values for the synthetic-data example, not
    estimates from a real biological experiment. Time is measured in hours.
    """

    alpha: float = 2.0
    gamma: float = 0.4
    K: float = 0.5
    hill_coefficient: float = 2.0
    B0: float = 0.1
    A_baseline: float = 0.05
    A_amplitude: float = 1.0
    A_decay_time: float = 2.0

    def __post_init__(self) -> None:
        values = {
            "alpha": self.alpha,
            "gamma": self.gamma,
            "K": self.K,
            "hill_coefficient": self.hill_coefficient,
            "B0": self.B0,
            "A_baseline": self.A_baseline,
            "A_amplitude": self.A_amplitude,
            "A_decay_time": self.A_decay_time,
        }
        for name, value in values.items():
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")

        for name in ("alpha", "gamma", "B0", "A_baseline", "A_amplitude"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative.")

        for name in ("K", "hill_coefficient", "A_decay_time"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be greater than zero.")


DEFAULT_PARAMETERS = BiologicalParameters()


def gene_a_activity(
    time: ArrayLike, parameters: BiologicalParameters = DEFAULT_PARAMETERS
) -> ArrayLike:
    """Return known Gene A regulatory activity, which decays toward baseline."""

    scaled_time = time / parameters.A_decay_time
    return parameters.A_baseline + parameters.A_amplitude / (1 + scaled_time**2)


def hill_activation(
    activity: ArrayLike, K: float, hill_coefficient: float
) -> ArrayLike:
    """Convert non-negative regulator activity to fractional activation."""

    if not math.isfinite(K) or K <= 0:
        raise ValueError("K must be finite and greater than zero.")
    if not math.isfinite(hill_coefficient) or hill_coefficient <= 0:
        raise ValueError("hill_coefficient must be finite and greater than zero.")

    activity_power = activity**hill_coefficient
    return activity_power / (K**hill_coefficient + activity_power)


def gene_b_production(
    time: ArrayLike, parameters: BiologicalParameters = DEFAULT_PARAMETERS
) -> ArrayLike:
    """Return the activated Gene B mRNA production rate at ``time``."""

    activation = hill_activation(
        gene_a_activity(time, parameters),
        parameters.K,
        parameters.hill_coefficient,
    )
    return parameters.alpha * activation


def gene_b_degradation(
    expression: ArrayLike, parameters: BiologicalParameters = DEFAULT_PARAMETERS
) -> ArrayLike:
    """Return the Gene B mRNA degradation rate for the given abundance."""

    return parameters.gamma * expression


def gene_b_ode_rhs(
    time: ArrayLike,
    expression: ArrayLike,
    parameters: BiologicalParameters = DEFAULT_PARAMETERS,
) -> ArrayLike:
    """Evaluate dB/dt = alpha*f(A(t)) - gamma*B."""

    return gene_b_production(time, parameters) - gene_b_degradation(
        expression, parameters
    )
