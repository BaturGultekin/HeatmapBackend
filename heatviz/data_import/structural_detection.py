
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .exceptions import DataImportError


AXIS_HEADER_TOKENS = {
    "gene", "genes", "gene id", "gene symbol", "gene name",
    "feature", "features", "feature id",
    "protein", "protein id",
    "transcript", "transcript id",
    "id", "identifier",
    "sample", "samples", "sample id", "sampleid",
    "row", "row id",
}


@dataclass
class StructuralDetectionResult:
    """Description of the detected tabular matrix structure.

    Matrix end positions are exclusive, following Python slicing.
    Biological feature orientation is intentionally not inferred here.
    """

    matrix_start_row: int
    matrix_start_col: int
    matrix_end_row: int
    matrix_end_col: int

    row_identifier_col: Optional[int]
    row_metadata_cols: List[int]

    column_identifier_row: Optional[int]
    column_metadata_rows: List[int]

    matrix_rows: int
    matrix_columns: int

    numeric_density: float
    matrix_coverage: float

    numeric_cells: int
    empty_cells: int
    non_numeric_cells: int

    confidence: str
    confidence_score: float

    detection_method: str
    warnings: List[str] = field(default_factory=list)
    invalid_cell_examples: List[Dict[str, Any]] = field(
        default_factory=list
    )

    def to_dict(self):
        return asdict(self)


def _is_empty(value):
    """Identify genuinely empty cells without treating arbitrary text as missing."""

    if value is None:
        return True

    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass

    if isinstance(value, str):
        return not value.strip()

    return False


def _is_axis_header(value):
    """Identify common labels used for row/column identifier headers."""

    if _is_empty(value):
        return False

    normalized = " ".join(
        str(value).strip().lower()
        .replace("_", " ")
        .replace("-", " ")
        .split()
    )

    return normalized in AXIS_HEADER_TOKENS


def _build_masks(df):
    """Build non-empty and numeric masks without modifying the input."""

    nonempty = df.notna().copy()

    for column in df.columns:
        blank_strings = df[column].map(
            lambda value: isinstance(value, str)
            and not value.strip()
        )

        nonempty[column] &= ~blank_strings

    numeric_values = df.apply(
        lambda column: pd.to_numeric(
            column,
            errors="coerce"
        )
    )

    numeric = numeric_values.notna() & np.isfinite(
        numeric_values
    )

    return nonempty, numeric


def _first_nonempty_index(mask):
    """Return the first non-empty position in a Boolean Series."""

    positions = np.flatnonzero(mask.to_numpy())

    if len(positions) == 0:
        return None

    return int(positions[0])


def _last_nonempty_index(mask):
    """Return the last non-empty position in a Boolean Series."""

    positions = np.flatnonzero(mask.to_numpy())

    if len(positions) == 0:
        return None

    return int(positions[-1])


def detect_data_structure(df):
    """
    Detect matrix boundaries and metadata locations.

    Expected ClusterChirp-compatible structure:

        [blank] [blank] [Sample1] [Sample2]
        [blank] [blank] [Metadata] [Metadata]
        [Gene1] [Category] [1.2] [2.3]
        [Gene2] [Category] [3.4] [4.5]

    The detector supports:
        - Metadata on both axes.
        - Metadata on only one axis.
        - No metadata.
        - Standard identifier headers such as Gene and Sample ID.

    It does not determine biological orientation or transpose data.
    """

    if not isinstance(df, pd.DataFrame):
        raise DataImportError(
            "Input must be a pandas DataFrame.",
            code="INVALID_DATAFRAME"
        )

    if df.empty:
        raise DataImportError(
            "The uploaded dataset is empty.",
            code="EMPTY_DATASET"
        )

    nonempty, numeric = _build_masks(df)


    # ---------------------------------------------------------
    # 1. Identify the numerical extent of the dataset.
    # ---------------------------------------------------------

    numeric_array = numeric.to_numpy(dtype=bool)
    nonempty_array = nonempty.to_numpy(dtype=bool)

    numeric_rows = np.flatnonzero(
        numeric_array.any(axis=1)
    )

    numeric_cols = np.flatnonzero(
        numeric_array.any(axis=0)
    )

    if len(numeric_rows) == 0 or len(numeric_cols) == 0:
        raise DataImportError(
            "No numerical expression data could be identified.",
            code="NUMERIC_MATRIX_NOT_FOUND"
        )

    first_numeric_row = int(numeric_rows[0])
    first_numeric_col = int(numeric_cols[0])

    matrix_end_row = int(numeric_rows[-1]) + 1
    matrix_end_col = int(numeric_cols[-1]) + 1

    # ---------------------------------------------------------
    # 2. Evaluate candidate numerical matrix boundaries.
    # ---------------------------------------------------------

    # Evaluate candidate boundaries using precomputed counts.
    # This avoids repeatedly scanning large matrix slices.

    numeric_work = numeric_array[
        :matrix_end_row, :matrix_end_col
    ]

    nonempty_work = nonempty_array[
        :matrix_end_row, :matrix_end_col
    ]

    def suffix_sum(mask):
        counts = (
            mask.astype(np.int64)[::-1, ::-1]
            .cumsum(axis=0)
            .cumsum(axis=1)[::-1, ::-1]
        )
        return np.pad(counts, ((0, 1), (0, 1)))

    numeric_counts = suffix_sum(numeric_work)
    nonempty_counts = suffix_sum(nonempty_work)

    # For each position, count subsequent rows containing
    # at least one numerical value.

    row_presence = np.logical_or.accumulate(
        numeric_work[:, ::-1], axis=1
    )[:, ::-1]

    row_support_counts = (
        row_presence[::-1, :]
        .cumsum(axis=0)[::-1, :]
    )

    # Equivalent counts for columns.

    column_presence = np.logical_or.accumulate(
        numeric_work[::-1, :], axis=0
    )[::-1, :]

    column_support_counts = (
        column_presence[:, ::-1]
        .cumsum(axis=1)[:, ::-1]
    )

    max_area = (
        (matrix_end_row - first_numeric_row)
        * (matrix_end_col - first_numeric_col)
    )

    best_candidate = None

    for candidate_start_row in range(
        first_numeric_row, matrix_end_row - 1
    ):
        for candidate_start_col in range(
            first_numeric_col, matrix_end_col - 1
        ):
            candidate_rows = (
                matrix_end_row - candidate_start_row
            )

            candidate_cols = (
                matrix_end_col - candidate_start_col
            )

            numeric_count = int(
                numeric_counts[
                    candidate_start_row, candidate_start_col
                ]
            )

            nonempty_count = int(
                nonempty_counts[
                    candidate_start_row, candidate_start_col
                ]
            )

            if numeric_count == 0 or nonempty_count == 0:
                continue

            density = numeric_count / nonempty_count

            row_support = (
                row_support_counts[
                    candidate_start_row, candidate_start_col
                ] / candidate_rows
            )

            column_support = (
                column_support_counts[
                    candidate_start_row, candidate_start_col
                ] / candidate_cols
            )

            candidate_area = candidate_rows * candidate_cols
            size_ratio = candidate_area / max_area

            candidate_score = (
                0.45 * density
                + 0.15 * row_support
                + 0.15 * column_support
                + 0.25 * size_ratio
            )

            candidate_key = (
                candidate_score,
                candidate_area,
                -candidate_start_row,
                -candidate_start_col
            )

            if (
                best_candidate is None
                or candidate_key > best_candidate[0]
            ):
                best_candidate = (
                    candidate_key,
                    candidate_start_row,
                    candidate_start_col
                )

    detection_method = "candidate_numeric_region_scoring"

    if best_candidate is None:
        # Sparse matrix fallback:
        # use identifiable feature and sample axes when numeric
        # evidence alone cannot establish a 2D matrix.

        annotation_prefixes = (
            "note:", "notes:", "footnote:", "footnotes:",
            "source:", "method:", "legend:",
            "description:", "generated:",
        )

        row_ids = [
            r for r in range(1, df.shape[0])
            if nonempty_array[r, 0]
            and not str(df.iat[r, 0]).strip().lower().startswith(
                annotation_prefixes
            )
        ]

        col_ids = [
            c for c in range(1, df.shape[1])
            if nonempty_array[0, c]
        ]

        has_header = (
            _is_empty(df.iat[0, 0])
            or _is_axis_header(df.iat[0, 0])
        )

        contiguous_rows = (
            len(row_ids) >= 2
            and len(row_ids) == row_ids[-1] - row_ids[0] + 1
        )

        contiguous_cols = (
            len(col_ids) >= 2
            and len(col_ids) == col_ids[-1] - col_ids[0] + 1
        )

        if (
            has_header
            and contiguous_rows
            and contiguous_cols
            and numeric_array[
                row_ids[0]:row_ids[-1] + 1,
                col_ids[0]:col_ids[-1] + 1
            ].any()
        ):
            matrix_start_row = row_ids[0]
            matrix_start_col = col_ids[0]

            matrix_end_row = row_ids[-1] + 1
            matrix_end_col = col_ids[-1] + 1

            detection_method = "identifier_anchored_sparse_fallback"

        else:
            raise DataImportError(
                "The matrix is too sparse to identify its "
                "boundaries reliably. Please provide feature "
                "and sample identifiers.",
                code="MATRIX_NOT_DETECTED"
            )

    else:
        matrix_start_row = best_candidate[1]
        matrix_start_col = best_candidate[2]

    # ---------------------------------------------------------
    # Header-aligned boundary correction
    # ---------------------------------------------------------
    # Numeric metadata can occur above or to the left of the
    # expression matrix. When both identifier axes are present,
    # their positions provide stronger boundary evidence.

    if (
        df.shape[0] > 1
        and df.shape[1] > 1
        and not numeric_array[0, 0]
    ):
        feature_positions = (
            np.flatnonzero(nonempty_array[1:, 0]) + 1
        )

        sample_positions = (
            np.flatnonzero(nonempty_array[0, 1:]) + 1
        )

        if len(feature_positions) and len(sample_positions):
            feature_start = int(feature_positions[0])
            sample_start = int(sample_positions[0])

            if (
                feature_start < matrix_end_row
                and sample_start < matrix_end_col
                and numeric_array[
                    feature_start:matrix_end_row,
                    sample_start:matrix_end_col
                ].any()
            ):
                matrix_start_row = feature_start
                matrix_start_col = sample_start

    # ---------------------------------------------------------
    # Preserve identifiable, entirely missing trailing rows
    # and columns.
    # ---------------------------------------------------------

    annotation_prefixes = (
        "note:",
        "notes:",
        "footnote:",
        "footnotes:",
        "source:",
        "method:",
        "legend:",
        "description:",
        "generated:",
    )

    def is_candidate_identifier(value):
        if _is_empty(value):
            return False

        label = str(value).strip().lower()

        return not label.startswith(annotation_prefixes)

    # Extend the expression matrix downward only when the
    # first column contains identifiers and the measurement
    # cells in the trailing row are all empty.

    if matrix_start_col > 0:
        for row_idx in range(matrix_end_row, df.shape[0]):

            if not is_candidate_identifier(df.iat[row_idx, 0]):
                break

            if nonempty_array[
                row_idx,
                matrix_start_col:matrix_end_col
            ].any():
                break

            matrix_end_row = row_idx + 1

    # Apply the equivalent rule to trailing sample columns.

    if matrix_start_row > 0:
        for col_idx in range(matrix_end_col, df.shape[1]):

            if not is_candidate_identifier(df.iat[0, col_idx]):
                break

            if nonempty_array[
                matrix_start_row:matrix_end_row,
                col_idx
            ].any():
                break

            matrix_end_col = col_idx + 1


    # ---------------------------------------------------------
    # 3. Extract and validate the candidate numeric matrix.
    # ---------------------------------------------------------

    if (
        matrix_start_row >= matrix_end_row
        or matrix_start_col >= matrix_end_col
    ):
        raise DataImportError(
            "Could not identify a valid numerical matrix.",
            code="MATRIX_NOT_DETECTED"
        )

    numeric_region = numeric.iloc[
        matrix_start_row:matrix_end_row,
        matrix_start_col:matrix_end_col
    ]

    nonempty_region = nonempty.iloc[
        matrix_start_row:matrix_end_row,
        matrix_start_col:matrix_end_col
    ]

    matrix_rows, matrix_columns = numeric_region.shape

    numeric_cells = int(numeric_region.to_numpy().sum())
    nonempty_cells = int(nonempty_region.to_numpy().sum())

    total_cells = matrix_rows * matrix_columns

    if numeric_cells == 0:
        raise DataImportError(
            "No numerical expression data could be identified. "
            "Please check the uploaded matrix and its headers.",
            code="NUMERIC_MATRIX_NOT_FOUND"
        )

    numeric_density = (
        numeric_cells / nonempty_cells
        if nonempty_cells else 0.0
    )

    matrix_coverage = (
        numeric_cells / total_cells
        if total_cells else 0.0
    )

    empty_cells = total_cells - nonempty_cells

    non_numeric_cells = nonempty_cells - numeric_cells

    # ---------------------------------------------------------
    # 4. Identify row and column identifiers and metadata.
    # ---------------------------------------------------------

    row_identifier_col = None
    row_metadata_cols = []

    if matrix_start_col > 0:

        has_row_identifiers = nonempty.iloc[
            matrix_start_row:matrix_end_row, 0
        ].any()

        if has_row_identifiers:
            row_identifier_col = 0
            row_metadata_cols = list(
                range(1, matrix_start_col)
            )
        else:
            row_metadata_cols = list(
                range(matrix_start_col)
            )

    column_identifier_row = None
    column_metadata_rows = []

    if matrix_start_row > 0:

        has_column_identifiers = nonempty.iloc[
            0, matrix_start_col:matrix_end_col
        ].any()

        if has_column_identifiers:
            column_identifier_row = 0
            column_metadata_rows = list(
                range(1, matrix_start_row)
            )
        else:
            column_metadata_rows = list(
                range(matrix_start_row)
            )

    # ---------------------------------------------------------
    # 5. Calculate structural confidence.
    # ---------------------------------------------------------

    row_support = float(
        numeric_region.any(axis=1).mean()
    )

    column_support = float(
        numeric_region.any(axis=0).mean()
    )

    confidence_score = (
        0.50 * numeric_density
        + 0.25 * row_support
        + 0.25 * column_support
    )

    if (
        matrix_rows >= 2
        and matrix_columns >= 2
        and numeric_density >= 0.95
        and row_support >= 0.90
        and column_support >= 0.90
    ):
        confidence = "high"

    elif (
        matrix_rows >= 2
        and matrix_columns >= 2
        and numeric_density >= 0.80
        and row_support >= 0.75
        and column_support >= 0.75
    ):
        confidence = "medium"

    else:
        confidence = "low"

    # ---------------------------------------------------------
    # 6. Generate warnings and invalid-cell examples.
    # ---------------------------------------------------------

    warnings = []

    if confidence == "medium":
        warnings.append(
            "The matrix structure was identified, "
            "but some cells require validation."
        )

    elif confidence == "low":
        warnings.append(
            "The matrix structure is ambiguous. "
            "User confirmation may be required."
        )

    if empty_cells > 0:
        warnings.append(
            f"The matrix contains {empty_cells} empty cells. "
            "These may represent missing expression values."
        )

    if non_numeric_cells > 0:
        warnings.append(
            f"The matrix contains {non_numeric_cells} "
            "non-empty, non-numeric cells."
        )

    if row_identifier_col is None:
        warnings.append(
            "Row identifiers could not be confidently identified."
        )

    if column_identifier_row is None:
        warnings.append(
            "Column identifiers could not be confidently identified."
        )

    # Record a small number of invalid cells for diagnostics.
    invalid_mask = nonempty_region & ~numeric_region

    invalid_positions = np.argwhere(
        invalid_mask.to_numpy()
    )

    invalid_examples = []

    for row_offset, col_offset in invalid_positions[:10]:

        actual_row = matrix_start_row + int(row_offset)
        actual_col = matrix_start_col + int(col_offset)

        invalid_examples.append({
            "row": actual_row,
            "column": actual_col,
            "value": str(df.iloc[actual_row, actual_col])
        })

    # ---------------------------------------------------------
    # 7. Return the standardized structural description.
    # ---------------------------------------------------------

    return StructuralDetectionResult(
        matrix_start_row=matrix_start_row,
        matrix_start_col=matrix_start_col,
        matrix_end_row=matrix_end_row,
        matrix_end_col=matrix_end_col,

        row_identifier_col=row_identifier_col,
        row_metadata_cols=row_metadata_cols,

        column_identifier_row=column_identifier_row,
        column_metadata_rows=column_metadata_rows,

        matrix_rows=matrix_rows,
        matrix_columns=matrix_columns,

        numeric_density=round(numeric_density, 4),
        matrix_coverage=round(matrix_coverage, 4),

        numeric_cells=numeric_cells,
        empty_cells=empty_cells,
        non_numeric_cells=non_numeric_cells,

        confidence=confidence,
        confidence_score=round(confidence_score, 4),

        detection_method=detection_method,
        warnings=warnings,
        invalid_cell_examples=invalid_examples
    )
