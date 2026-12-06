"""Train the Gene B PINN and save a reusable checkpoint."""

import argparse
import csv
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import solve_ivp

from src.biology import DEFAULT_PARAMETERS, BiologicalParameters, gene_b_ode_rhs
from src.data_loader import GeneExpressionData, load_gene_expression_csv
from src.loss import (
    LossWeights,
    data_loss,
    initial_condition_loss,
    physics_loss,
    total_loss,
)
from src.model import DEFAULT_HIDDEN_SIZES, GeneBPINN
from src.physics import physics_residual


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class TrainingConfig:
    """Small set of training settings, with beginner-friendly defaults."""

    epochs: int = 1000
    learning_rate: float = 1e-3
    collocation_points: int = 128
    seed: int = 42
    hidden_sizes: tuple[int, ...] = DEFAULT_HIDDEN_SIZES
    noise_standard_deviation: float = 0.02
    maximum_time: float = 10.0

    def __post_init__(self) -> None:
        if self.epochs <= 0 or self.collocation_points <= 0:
            raise ValueError("epochs and collocation_points must be positive.")
        if self.learning_rate <= 0 or self.maximum_time <= 0:
            raise ValueError("learning_rate and maximum_time must be positive.")
        if self.noise_standard_deviation < 0:
            raise ValueError("noise_standard_deviation must be non-negative.")


def generate_synthetic_csv(
    path: str | Path,
    parameters: BiologicalParameters = DEFAULT_PARAMETERS,
    seed: int = 42,
    points: int = 41,
    maximum_time: float = 10.0,
    noise_standard_deviation: float = 0.02,
) -> Path:
    """Create clearly synthetic noisy observations from the biological ODE."""

    if points < 2:
        raise ValueError("At least two points are required.")
    if maximum_time <= 0 or noise_standard_deviation < 0:
        raise ValueError("maximum_time must be positive and noise non-negative.")

    time_points = np.linspace(0.0, maximum_time, points)
    solution = solve_ivp(
        lambda time, state: [gene_b_ode_rhs(time, state[0], parameters)],
        (0.0, maximum_time),
        [parameters.B0],
        t_eval=time_points,
        rtol=1e-9,
        atol=1e-11,
    )
    if not solution.success:
        raise RuntimeError(f"Synthetic ODE generation failed: {solution.message}")

    random_generator = np.random.default_rng(seed)
    observations = solution.y[0] + random_generator.normal(
        0.0, noise_standard_deviation, size=points
    )
    csv_path = Path(path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("time", "gene_b_expression"))
        writer.writerows(zip(time_points.tolist(), observations.tolist()))
    return csv_path


def _load_or_create_data(
    data_path: Path, config: TrainingConfig, parameters: BiologicalParameters
) -> GeneExpressionData:
    if not data_path.exists():
        generate_synthetic_csv(
            data_path,
            parameters=parameters,
            seed=config.seed,
            maximum_time=config.maximum_time,
            noise_standard_deviation=config.noise_standard_deviation,
        )
        print(f"Generated synthetic observations at {data_path}")
    return load_gene_expression_csv(data_path)


def train_pinn(
    config: TrainingConfig = TrainingConfig(),
    data_path: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
    history_path: str | Path | None = None,
    parameters: BiologicalParameters = DEFAULT_PARAMETERS,
    weights: LossWeights = LossWeights(),
) -> list[dict[str, float]]:
    """Train the model, save its checkpoint and CSV loss history."""

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    resolved_data_path = Path(data_path) if data_path else PROJECT_ROOT / "data" / "gene_expression.csv"
    resolved_checkpoint = (
        Path(checkpoint_path)
        if checkpoint_path
        else PROJECT_ROOT / "checkpoints" / "gene_b_pinn.pt"
    )
    resolved_history = (
        Path(history_path)
        if history_path
        else PROJECT_ROOT / "results" / "training_history.csv"
    )
    dataset = _load_or_create_data(resolved_data_path, config, parameters)
    if min(dataset.time) < 0:
        raise ValueError("Training time points must be non-negative.")
    time_max = max(dataset.time)
    if time_max <= 0:
        raise ValueError("Training data must include a time point greater than zero.")

    time_observed = torch.tensor(dataset.time, dtype=torch.float32, device=device).reshape(-1, 1)
    expression_observed = torch.tensor(
        dataset.gene_b_expression, dtype=torch.float32, device=device
    ).reshape(-1, 1)
    model = GeneBPINN(config.hidden_sizes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    history: list[dict[str, float]] = []

    for epoch in range(1, config.epochs + 1):
        optimizer.zero_grad()

        predicted_observed = model(time_observed)
        time_collocation = (
            torch.rand(config.collocation_points, 1, device=device) * time_max
        ).requires_grad_(True)
        predicted_collocation = model(time_collocation)
        residual = physics_residual(time_collocation, predicted_collocation, parameters)
        predicted_initial = model(torch.zeros(1, 1, device=device))

        observed_component = data_loss(expression_observed, predicted_observed)
        physics_component = physics_loss(residual)
        initial_component = initial_condition_loss(predicted_initial, parameters.B0)
        combined = total_loss(
            observed_component, physics_component, initial_component, weights
        )
        combined.backward()
        optimizer.step()

        history.append(
            {
                "epoch": float(epoch),
                "total": float(combined.detach().cpu()),
                "data": float(observed_component.detach().cpu()),
                "physics": float(physics_component.detach().cpu()),
                "initial_condition": float(initial_component.detach().cpu()),
            }
        )
        if epoch == 1 or epoch % max(1, config.epochs // 10) == 0:
            print(
                f"Epoch {epoch:4d}/{config.epochs}: "
                f"total={history[-1]['total']:.6f}, "
                f"data={history[-1]['data']:.6f}, "
                f"physics={history[-1]['physics']:.6f}, "
                f"IC={history[-1]['initial_condition']:.6f}"
            )

    resolved_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.cpu().state_dict(),
            "hidden_sizes": list(config.hidden_sizes),
            "biological_parameters": asdict(parameters),
            "time_max": float(time_max),
        },
        resolved_checkpoint,
    )
    resolved_history.parent.mkdir(parents=True, exist_ok=True)
    with resolved_history.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    print(f"Saved trained model to {resolved_checkpoint}")
    print(f"Saved training history to {resolved_history}")
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=TrainingConfig.epochs)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()
    train_pinn(
        config=TrainingConfig(epochs=args.epochs),
        data_path=args.data,
        checkpoint_path=args.checkpoint,
    )


if __name__ == "__main__":
    main()
