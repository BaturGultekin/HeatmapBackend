"""Analyze matrix values without modifying or imputing the data."""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .exceptions import DataImportError


MISSING_TOKENS = {
    "", "na", "n/a", "nan", "null", "none", "missing"
}


@dataclass
class MatrixValueAnalysis:
    matrix_rows: int
    matrix_columns: int
    total_cells: int

    numeric_cells: int
    missing_cells: int
    invalid_cells: int

    has_missing_values: bool
    has_invalid_values: bool

    missing_percentage: float
    invalid_percentage: float

    rows_with_missing: int
    columns_with_missing: int

    row_missing_counts: List[int]
    column_missing_counts: List[int]

    missing_examples: List[Dict[str, Any]]
    invalid_examples: List[Dict[str, Any]]

    warnings: List[str] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


def _is_missing(value):
    if value is None:
        return True

    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass

    if isinstance(value, str):
        return value.strip().casefold() in MISSING_TOKENS

    return False


def analyze_matrix_values(df, structure):
    """Classify cells within the detected expression matrix.

    Missing values: blanks, nulls and recognized missing tokens.
    Invalid values: nonmissing cells that are not finite numbers.
    No input cells are modified or imputed.
    """
    if not isinstance(df, pd.DataFrame):
        raise DataImportError(
            "Input must be a pandas DataFrame.",
            code="INVALID_DATAFRAME"
        )

    r0 = structure.matrix_start_row
    r1 = structure.matrix_end_row
    c0 = structure.matrix_start_col
    c1 = structure.matrix_end_col

    if not (
        0 <= r0 < r1 <= df.shape[0]
        and 0 <= c0 < c1 <= df.shape[1]
    ):
        raise DataImportError(
            "Invalid detected matrix boundaries.",
            code="INVALID_STRUCTURE"
        )

    matrix = df.iloc[r0:r1, c0:c1]

    # Determine which cells represent missing measurements.
    missing_mask = matrix.apply(
        lambda column: column.map(_is_missing)
    ).to_numpy(dtype=bool)

    # Convert only for validation; the original data is unchanged.
    numeric_values = matrix.apply(
        pd.to_numeric,
        errors="coerce"
    )

    numeric_array = numeric_values.to_numpy(
        dtype=float,
        na_value=np.nan
    )

    numeric_mask = np.isfinite(numeric_array)

    # Every matrix cell belongs to exactly one category.
    invalid_mask = ~missing_mask & ~numeric_mask

    matrix_rows, matrix_columns = matrix.shape
    total_cells = matrix_rows * matrix_columns

    numeric_cells = int(numeric_mask.sum())
    missing_cells = int(missing_mask.sum())
    invalid_cells = int(invalid_mask.sum())

    row_missing_counts = [
        int(value) for value in missing_mask.sum(axis=1)
    ]

    column_missing_counts = [
        int(value) for value in missing_mask.sum(axis=0)
    ]

    def examples(mask, limit=10):
        result = []

        for row_offset, col_offset in np.argwhere(mask)[:limit]:
            row = r0 + int(row_offset)
            col = c0 + int(col_offset)

            result.append({
                "row": row,
                "column": col,
                "value": str(df.iat[row, col])
            })

        return result

    warnings = []

    if invalid_cells:
        warnings.append(
            f"{invalid_cells} expression cells contain "
            "invalid numeric values. Review these before clustering."
        )

    if missing_cells:
        warnings.append(
            f"{missing_cells} expression cells contain "
            "missing values."
        )

    entirely_missing_rows = sum(
        count == matrix_columns
        for count in row_missing_counts
    )

    entirely_missing_columns = sum(
        count == matrix_rows
        for count in column_missing_counts
    )

    if entirely_missing_rows:
        warnings.append(
            f"{entirely_missing_rows} matrix rows contain "
            "only missing values."
        )

    if entirely_missing_columns:
        warnings.append(
            f"{entirely_missing_columns} matrix columns contain "
            "only missing values."
        )

    return MatrixValueAnalysis(
        matrix_rows=matrix_rows,
        matrix_columns=matrix_columns,
        total_cells=total_cells,
        numeric_cells=numeric_cells,
        missing_cells=missing_cells,
        invalid_cells=invalid_cells,
        has_missing_values=missing_cells > 0,
        has_invalid_values=invalid_cells > 0,
        missing_percentage=round(
            100 * missing_cells / total_cells, 4
        ),
        invalid_percentage=round(
            100 * invalid_cells / total_cells, 4
        ),
        rows_with_missing=sum(
            count > 0 for count in row_missing_counts
        ),
        columns_with_missing=sum(
            count > 0 for count in column_missing_counts
        ),
        row_missing_counts=row_missing_counts,
        column_missing_counts=column_missing_counts,
        missing_examples=examples(missing_mask),
        invalid_examples=examples(invalid_mask),
        warnings=warnings,
    )
