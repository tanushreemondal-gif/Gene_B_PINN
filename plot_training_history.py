"""Plot the PINN training and loss-history curves."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent


def load_history(path: Path) -> dict[str, list[float]]:
    required_columns = ("epoch", "total", "data", "physics", "initial_condition")

    with path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"{path} is empty or has no CSV header.")

        missing = [name for name in required_columns if name not in reader.fieldnames]
        if missing:
            raise ValueError(
                f"{path} is missing required column(s): {', '.join(missing)}."
            )

        history = {name: [] for name in required_columns}
        for row_number, row in enumerate(reader, start=2):
            try:
                for name in required_columns:
                    history[name].append(float(row[name]))
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{path}, row {row_number}: loss values must be numeric."
                ) from error

    if not history["epoch"]:
        raise ValueError(f"{path} contains no training records.")

    return history


def plot_history(history: dict[str, list[float]], output_path: Path) -> None:
    epoch = history["epoch"]

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(epoch, history["total"], label="Total", linewidth=2)
    axes[0].plot(epoch, history["data"], label="Data")
    axes[0].plot(epoch, history["physics"], label="Physics")
    axes[0].plot(epoch, history["initial_condition"], label="Initial condition")
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].plot(epoch, history["total"], label="Total", linewidth=2)
    axes[1].plot(epoch, history["data"], label="Data")
    axes[1].plot(epoch, history["physics"], label="Physics")
    axes[1].plot(epoch, history["initial_condition"], label="Initial condition")
    axes[1].set_yscale("log")
    axes[1].set_title("Training Loss (Log Scale)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, which="both", linestyle="--", alpha=0.4)

    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Saved training graph to {output_path}")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot Gene B PINN training history."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "results" / "training_history.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "training_history.png",
    )
    args = parser.parse_args()

    history = load_history(args.input)
    plot_history(history, args.output)


if __name__ == "__main__":
    main()
