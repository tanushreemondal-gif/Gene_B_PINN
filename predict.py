"""Load a trained Gene B PINN and save expression predictions as CSV."""

import argparse
import csv
import math
from pathlib import Path
from typing import Sequence

import torch

from src.biology import BiologicalParameters
from src.model import GeneBPINN


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_trained_model(
    checkpoint_path: str | Path,
    device: str | torch.device | None = None,
) -> tuple[GeneBPINN, BiologicalParameters, float]:
    """Restore a PINN checkpoint and its biological parameters."""

    resolved_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    checkpoint = torch.load(
        Path(checkpoint_path), map_location=resolved_device, weights_only=True
    )
    model = GeneBPINN(checkpoint["hidden_sizes"]).to(resolved_device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    parameters = BiologicalParameters(**checkpoint["biological_parameters"])
    return model, parameters, float(checkpoint["time_max"])


def predict_expression(
    model: GeneBPINN, time_points: Sequence[float]
) -> list[float]:
    """Predict Gene B expression at the supplied time points."""

    if not time_points:
        raise ValueError("At least one time point is required.")
    if any(not math.isfinite(float(time)) for time in time_points):
        raise ValueError("Time points must be finite.")

    device = next(model.parameters()).device
    time_tensor = torch.tensor(
        [float(time) for time in time_points],
        dtype=torch.float32,
        device=device,
    ).reshape(-1, 1)
    model.eval()
    with torch.inference_mode():
        prediction = model(time_tensor).reshape(-1)
    return prediction.cpu().tolist()


def save_predictions(
    path: str | Path, time_points: Sequence[float], predictions: Sequence[float]
) -> Path:
    """Write time and predicted expression columns to a CSV file."""

    if len(time_points) != len(predictions):
        raise ValueError("time_points and predictions must have equal lengths.")
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("time", "gene_b_predicted"))
        writer.writerows(zip(time_points, predictions))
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
        default=PROJECT_ROOT / "results" / "gene_b_predictions.csv",
    )
    parser.add_argument("--points", type=int, default=101)
    args = parser.parse_args()
    if args.points < 2:
        parser.error("--points must be at least 2.")

    model, _, time_max = load_trained_model(args.checkpoint)
    times = [time_max * index / (args.points - 1) for index in range(args.points)]
    predictions = predict_expression(model, times)
    output_path = save_predictions(args.output, times, predictions)
    print(f"Saved {len(times)} predictions to {output_path}")


if __name__ == "__main__":
    main()
