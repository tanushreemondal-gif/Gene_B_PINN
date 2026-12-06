"""Automatic differentiation and biological ODE residual calculations."""

import torch

from src.biology import DEFAULT_PARAMETERS, BiologicalParameters, gene_b_ode_rhs


def time_derivative(time: torch.Tensor, expression: torch.Tensor) -> torch.Tensor:
    """Differentiate predicted expression with respect to time using autograd."""

    if not time.requires_grad:
        raise ValueError("time must have requires_grad=True to compute its derivative.")
    return torch.autograd.grad(
        outputs=expression,
        inputs=time,
        grad_outputs=torch.ones_like(expression),
        create_graph=True,
        retain_graph=True,
    )[0]


def physics_residual(
    time: torch.Tensor,
    predicted_expression: torch.Tensor,
    parameters: BiologicalParameters = DEFAULT_PARAMETERS,
) -> torch.Tensor:
    """Return dB/dt - [alpha*f(A(t)) - gamma*B] at each time point."""

    predicted_derivative = time_derivative(time, predicted_expression)
    expected_derivative = gene_b_ode_rhs(time, predicted_expression, parameters)
    return predicted_derivative - expected_derivative
