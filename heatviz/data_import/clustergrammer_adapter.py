"""Bridge ClusterChirp's importer to the existing Clustergrammer engine."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .exceptions import DataImportError


MISSING_METADATA_LABEL = "Not available"


@dataclass
class ClustergrammerInput:
    matrix_df: pd.DataFrame
    meta_row: Optional[pd.DataFrame]
    meta_col: Optional[pd.DataFrame]
    identifier_mapping: Dict[str, List[dict]]
    warnings: List[str] = field(default_factory=list)
    requires_review: bool = False


def _unique_identifiers(identifiers, axis):
    """Create collision-safe labels and retain positional provenance."""

    reserved = {
        str(value) for value in identifiers
        if value is not None
    }

    used = set()
    mapping = []
    normalized = []

    for position, value in enumerate(identifiers):
        if value is None or not str(value).strip():
            raise DataImportError(
                f"Missing {axis} identifier at matrix "
                f"position {position + 1}.",
                code="MISSING_IDENTIFIER",
                details={"axis": axis, "position": position}
            )

        original = str(value)

        if original not in used:
            unique = original
        else:
            suffix = 2

            while (
                f"{original}_dup{suffix}" in reserved
                or f"{original}_dup{suffix}" in used
            ):
                suffix += 1

            unique = f"{original}_dup{suffix}"

        used.add(unique)
        normalized.append(unique)

        mapping.append({
            "position": position,
            "original": original,
            "unique": unique
        })

    return normalized, mapping


def _metadata_dataframe(metadata, identifiers, axis):
    """Construct metadata with exactly aligned identifier indexes."""

    if not metadata:
        return None

    expected_length = len(identifiers)

    for category, values in metadata.items():
        if len(values) != expected_length:
            raise DataImportError(
                f"{axis} metadata category {category!r} "
                "has an unexpected number of values.",
                code="METADATA_ALIGNMENT_ERROR"
            )

    display_metadata = {
        category: [
            MISSING_METADATA_LABEL
            if value is None else str(value)
            for value in values
        ]
        for category, values in metadata.items()
    }

    return pd.DataFrame(
        display_metadata,
        index=pd.Index(identifiers)
    )


def prepare_clustergrammer_input(preprocessed):
    """Convert preprocessed data into aligned Clustergrammer inputs.

    Does not modify source data, impute, cluster, or create a Network.
    """

    analysis = preprocessed.value_analysis
    structure = preprocessed.structure
    metadata = preprocessed.metadata
    source = preprocessed.file_result.dataframe

    # Invalid text and infinite values must never silently become NaN.
    if analysis.has_invalid_values:
        raise DataImportError(
            "The expression matrix contains invalid numeric "
            "values. Correct these before clustering.",
            code="INVALID_MATRIX_VALUES",
            details={
                "count": analysis.invalid_cells,
                "examples": analysis.invalid_examples
            }
        )

    row_ids, row_mapping = _unique_identifiers(
        metadata.row_identifiers, "row"
    )

    column_ids, column_mapping = _unique_identifiers(
        metadata.column_identifiers, "column"
    )

    r0 = structure.matrix_start_row
    r1 = structure.matrix_end_row
    c0 = structure.matrix_start_col
    c1 = structure.matrix_end_col

    raw_matrix = source.iloc[r0:r1, c0:c1]

    if raw_matrix.shape != (len(row_ids), len(column_ids)):
        raise DataImportError(
            "Matrix dimensions do not match detected identifiers.",
            code="MATRIX_ALIGNMENT_ERROR"
        )

    numeric = raw_matrix.apply(
        pd.to_numeric,
        errors="coerce"
    )

    values = numeric.to_numpy(
        dtype=float,
        na_value=np.nan
    )

    if np.isinf(values).any():
        raise DataImportError(
            "Expression measurements must be finite.",
            code="INVALID_MATRIX_VALUES"
        )

    # Ensure numeric conversion has not silently lost measurements.
    if (
        int(np.isfinite(values).sum()) != analysis.numeric_cells
        or int(np.isnan(values).sum()) != analysis.missing_cells
    ):
        raise DataImportError(
            "Numeric conversion does not match the validated "
            "expression measurements.",
            code="MATRIX_CONVERSION_MISMATCH"
        )

    matrix_df = pd.DataFrame(
        values,
        index=pd.Index(row_ids),
        columns=pd.Index(column_ids)
    )

    meta_row = _metadata_dataframe(
        metadata.row_metadata, row_ids, "Row"
    )

    meta_col = _metadata_dataframe(
        metadata.column_metadata, column_ids, "Column"
    )

    mapping = {
        "row": row_mapping,
        "col": column_mapping
    }

    warnings = list(preprocessed.warnings)

    for axis, entries in mapping.items():
        renamed = sum(
            entry["original"] != entry["unique"]
            for entry in entries
        )

        if renamed:
            warnings.append(
                f"{renamed} duplicate {axis} identifiers were "
                "assigned unique internal labels. "
                "Original identifiers were retained in the mapping."
            )

    return ClustergrammerInput(
        matrix_df=matrix_df,
        meta_row=meta_row,
        meta_col=meta_col,
        identifier_mapping=mapping,
        warnings=warnings,
        requires_review=preprocessed.requires_review
    )


def build_clustergrammer_network(prepared, allow_review=False):
    """Load validated DataFrames into a fresh Clustergrammer Network.

    This initializes the network but does not perform clustering.
    """

    matrix = prepared.matrix_df

    # Entirely missing axes require an explicit preprocessing policy.
    # Do not silently drop them or attempt clustering.
    if (
        matrix.isna().all(axis=1).any()
        or matrix.isna().all(axis=0).any()
    ):
        raise DataImportError(
            "At least one feature or sample contains only "
            "missing measurements. Resolve this before clustering.",
            code="ALL_MISSING_AXIS"
        )

    if prepared.requires_review and not allow_review:
        raise DataImportError(
            "The detected dataset structure requires review "
            "before it can be loaded.",
            code="IMPORT_REQUIRES_REVIEW"
        )

    # Import the application's existing Clustergrammer fork lazily.
    from ..clustergrammer2.clustergrammer_fun import Network

    net = Network()

    try:
        net.load_df(
            matrix,
            meta_row=prepared.meta_row,
            meta_col=prepared.meta_col
        )
    except Exception as error:
        raise DataImportError(
            "Clustergrammer could not load the prepared dataset.",
            code="CLUSTERGRAMMER_LOAD_FAILED",
            details={"reason": str(error)}
        ) from error

    # Verify that the loader did not alter our resolved identifiers.
    if (
        net.dat["nodes"]["row"] != list(matrix.index)
        or net.dat["nodes"]["col"] != list(matrix.columns)
        or np.shape(net.dat["mat"]) != matrix.shape
    ):
        raise DataImportError(
            "Clustergrammer changed the expected matrix "
            "dimensions or identifiers.",
            code="CLUSTERGRAMMER_ALIGNMENT_ERROR"
        )

    return net
