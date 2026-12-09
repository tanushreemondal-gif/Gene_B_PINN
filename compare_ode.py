"""Compare PINN predictions with a numerical solution of the Gene B ODE."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from biology import BiologicalParameters, gene_b_ode_rhs
from physics import physics_residual
from predict import load_trained_model


PROJECT_ROOT = Path(__file__).resolve().parent


def compare_with_ode(
    model: torch.nn.Module,
    parameters: BiologicalParameters,
    time_max: float,
    points: int = 201,
) -> tuple[dict[str, float], list[dict[str, float]]]:
    """Compare PINN values against a SciPy solve_ivp reference trajectory."""

    if time_max <= 0:
        raise ValueError("time_max must be greater than zero.")
    if points < 2:
        raise ValueError("At least two comparison points are required.")

    times = np.linspace(0.0, time_max, points)
    ode_solution = solve_ivp(
        lambda time, state: [gene_b_ode_rhs(time, state[0], parameters)],
        (0.0, time_max),
        [parameters.B0],
        t_eval=times,
        rtol=1e-9,
        atol=1e-11,
    )
    if not ode_solution.success:
        raise RuntimeError(f"ODE comparison failed: {ode_solution.message}")

    device = next(model.parameters()).device
    time_tensor = torch.tensor(times, dtype=torch.float32, device=device).reshape(-1, 1)
    model.eval()
    with torch.enable_grad():
        time_tensor.requires_grad_(True)
        predicted_tensor = model(time_tensor)
        residual_tensor = physics_residual(time_tensor, predicted_tensor, parameters)
    predicted = predicted_tensor.detach().cpu().numpy().reshape(-1)
    residual = residual_tensor.detach().cpu().numpy().reshape(-1)
    reference = ode_solution.y[0]
    errors = predicted - reference

    mse = float(np.mean(errors**2))
    reference_variation = float(np.sum((reference - np.mean(reference)) ** 2))
    r_squared = (
        1.0 - float(np.sum(errors**2)) / reference_variation
        if reference_variation > 0
        else 0.0
    )
    metrics = {
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(np.abs(errors))),
        "r_squared": r_squared,
        "physics_residual_rmse": float(np.sqrt(np.mean(residual**2))),
    }
    rows = [
        {
            "time": float(time),
            "ode_expression": float(ode_value),
            "pinn_expression": float(pinn_value),
            "physics_residual": float(residual_value),
        }
        for time, ode_value, pinn_value, residual_value in zip(
            times, reference, predicted, residual
        )
    ]
    return metrics, rows


def save_comparison(path: str | Path, rows: list[dict[str, float]]) -> Path:
    """Save ODE and PINN values and residuals to a CSV file."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def save_comparison_plot(path: str | Path, rows: list[dict[str, float]]) -> Path:
    """Plot the theoretical ODE trajectory against PINN predictions."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    times = [row["time"] for row in rows]
    ode_values = [row["ode_expression"] for row in rows]
    pinn_values = [row["pinn_expression"] for row in rows]

    figure, axis = plt.subplots(figsize=(9, 6))
    axis.plot(times, ode_values, label="Theoretical ODE", linewidth=2.5)
    axis.plot(times, pinn_values, label="PINN prediction", linewidth=2, linestyle="--")
    axis.set_title("Gene B Expression: Theoretical vs PINN")
    axis.set_xlabel("Time (hours)")
    axis.set_ylabel("Gene B expression")
    axis.legend()
    axis.grid(True, linestyle="--", alpha=0.4)
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "gene_b_pinn.pt",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "ode_comparison.csv",
    )
    parser.add_argument(
        "--plot-output",
        type=Path,
        default=PROJECT_ROOT / "results" / "gene_b_theoretical_vs_pinn.png",
    )
    parser.add_argument("--points", type=int, default=201)
    args = parser.parse_args()

    model, parameters, time_max = load_trained_model(args.checkpoint)
    metrics, rows = compare_with_ode(model, parameters, time_max, args.points)
    output_path = save_comparison(args.output, rows)
    plot_path = save_comparison_plot(args.plot_output, rows)
    print(f"PINN versus ODE metrics: {metrics}")
    print(f"Saved point-by-point comparison to {output_path}")
    print(f"Saved theoretical-versus-PINN plot to {plot_path}")


if __name__ == "__main__":
    main()
