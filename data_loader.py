"""Load and validate time-course observations for Gene B expression."""

import csv
import math
from dataclasses import dataclass
from pathlib import Path
import warnings


@dataclass(frozen=True)
class GeneExpressionData:
    """Observed time points and Gene B expression values."""

    time: list[float]
    gene_b_expression: list[float]
    skipped_rows: int = 0


REQUIRED_COLUMNS = ("time", "gene_b_expression")


def load_gene_expression_csv(path: str | Path) -> GeneExpressionData:
    """Load a CSV with ``time`` and ``gene_b_expression`` columns.

    Rows with either required value missing are skipped and reported. Invalid
    numeric values and non-finite numbers raise ``ValueError`` with the CSV row
    number instead of being silently accepted.
    """

    csv_path = Path(path)
    times: list[float] = []
    expressions: list[float] = []
    skipped_rows = 0

    with csv_path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames
        if columns is None:
            raise ValueError(f"{csv_path} is empty or has no CSV header.")
        if len(columns) != len(set(columns)):
            raise ValueError(f"{csv_path} contains duplicate column names.")

        missing_columns = [name for name in REQUIRED_COLUMNS if name not in columns]
        if missing_columns:
            expected = ", ".join(REQUIRED_COLUMNS)
            missing = ", ".join(missing_columns)
            raise ValueError(
                f"{csv_path} is missing required column(s): {missing}. "
                f"Expected columns: {expected}."
            )

        for row_number, row in enumerate(reader, start=2):
            time_value = row.get("time")
            expression_value = row.get("gene_b_expression")
            if (
                time_value is None
                or expression_value is None
                or not time_value.strip()
                or not expression_value.strip()
            ):
                skipped_rows += 1
                continue

            try:
                time = float(time_value)
                expression = float(expression_value)
            except ValueError as error:
                raise ValueError(
                    f"{csv_path}, row {row_number}: time and "
                    "gene_b_expression must be numeric."
                ) from error

            if not math.isfinite(time) or not math.isfinite(expression):
                raise ValueError(
                    f"{csv_path}, row {row_number}: values must be finite."
                )

            times.append(time)
            expressions.append(expression)

    if skipped_rows:
        warnings.warn(
            f"Skipped {skipped_rows} row(s) with missing required values "
            f"in {csv_path}.",
            UserWarning,
            stacklevel=2,
        )
    if not times:
        raise ValueError(f"{csv_path} contains no complete observation rows.")

    return GeneExpressionData(
        time=times,
        gene_b_expression=expressions,
        skipped_rows=skipped_rows,
    )
