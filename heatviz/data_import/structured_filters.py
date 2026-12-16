"""Structured filtering without legacy TSV round-tripping."""

import pandas as pd

from .clustergrammer_adapter import (
    ClustergrammerInput,
    MISSING_METADATA_LABEL,
)
from .exceptions import DataImportError


def _validate_prepared(prepared):
    """Validate matrix, metadata, and identifier alignment."""

    if not isinstance(prepared, ClustergrammerInput):
        raise DataImportError(
            "Expected a ClustergrammerInput instance.",
            code="INVALID_STRUCTURED_INPUT",
        )

    matrix = prepared.matrix_df

    if (
        not isinstance(matrix, pd.DataFrame)
        or matrix.empty
        or not matrix.index.is_unique
        or not matrix.columns.is_unique
    ):
        raise DataImportError(
            "The structured matrix must have nonempty, unique identifiers.",
            code="INVALID_STRUCTURED_INPUT",
        )

    for axis, metadata, expected in (
        ("row", prepared.meta_row, list(matrix.index)),
        ("col", prepared.meta_col, list(matrix.columns)),
    ):
        if metadata is not None:
            if (
                not isinstance(metadata, pd.DataFrame)
                or list(metadata.index) != expected
            ):
                raise DataImportError(
                    f"{axis.title()} metadata is not aligned with the matrix.",
                    code="METADATA_ALIGNMENT_ERROR",
                    details={"axis": axis},
                )

    mapping = prepared.identifier_mapping

    if not isinstance(mapping, dict):
        raise DataImportError(
            "Invalid identifier mapping.",
            code="IDENTIFIER_MAPPING_ERROR",
        )

    for axis, expected in (
        ("row", list(matrix.index)),
        ("col", list(matrix.columns)),
    ):
        entries = mapping.get(axis)

        if not isinstance(entries, list) or len(entries) != len(expected):
            raise DataImportError(
                f"Incomplete {axis} identifier mapping.",
                code="IDENTIFIER_MAPPING_ERROR",
            )

        mapped = [
            entry.get("unique") if isinstance(entry, dict) else None
            for entry in entries
        ]

        if mapped != expected:
            raise DataImportError(
                f"{axis.title()} identifier mapping is misaligned.",
                code="IDENTIFIER_MAPPING_ERROR",
            )


def _subset_prepared(prepared, row_ids, col_ids):
    """Create a new aligned ClustergrammerInput."""

    matrix = prepared.matrix_df.loc[row_ids, col_ids].copy(deep=True)

    meta_row = (
        prepared.meta_row.loc[row_ids].copy(deep=True)
        if prepared.meta_row is not None else None
    )

    meta_col = (
        prepared.meta_col.loc[col_ids].copy(deep=True)
        if prepared.meta_col is not None else None
    )

    mapping = {}

    for axis, identifiers in (
        ("row", row_ids),
        ("col", col_ids),
    ):
        by_unique = {
            entry["unique"]: entry
            for entry in prepared.identifier_mapping[axis]
        }

        mapping[axis] = [
            dict(by_unique[identifier])
            for identifier in identifiers
        ]

    return ClustergrammerInput(
        matrix_df=matrix,
        meta_row=meta_row,
        meta_col=meta_col,
        identifier_mapping=mapping,
        warnings=list(prepared.warnings or []),
        requires_review=prepared.requires_review,
    )


# ============================================================
# GENE SELECTION
# ============================================================

def select_structured_genes(prepared, gene_ids, axis="row"):
    """Select features from either matrix axis.

    Original duplicated identifiers select all corresponding
    features. Collision-safe unique identifiers select only
    their corresponding feature.

    Args:
        prepared: ClustergrammerInput instance.
        gene_ids: Original or unique feature identifiers.
        axis: Matrix axis containing the features ("row" or "col").
    """

    _validate_prepared(prepared)

    if not isinstance(axis, str) or axis.strip().lower() not in (
        "row", "col"
    ):
        raise DataImportError(
            "Feature axis must be either 'row' or 'col'.",
            code="INVALID_FEATURE_AXIS",
            details={"axis": axis},
        )

    axis = axis.strip().lower()

    if isinstance(gene_ids, str):
        gene_ids = [gene_ids]

    try:
        requested = {
            str(value).strip()
            for value in gene_ids
            if value is not None and str(value).strip()
        }
    except TypeError as error:
        raise DataImportError(
            "Feature identifiers must be a string or iterable.",
            code="INVALID_GENE_SELECTION",
        ) from error

    if not requested:
        raise DataImportError(
            "At least one feature identifier is required.",
            code="INVALID_GENE_SELECTION",
        )

    selected = [
        entry["unique"]
        for entry in prepared.identifier_mapping[axis]
        if (
            entry["original"] in requested
            or entry["unique"] in requested
        )
    ]

    if not selected:
        raise DataImportError(
            "No features matched the supplied identifiers.",
            code="NO_MATCHING_GENES",
            details={
                "requested": sorted(requested),
                "axis": axis,
            },
        )

    if axis == "row":
        row_ids = selected
        col_ids = list(prepared.matrix_df.columns)
    else:
        row_ids = list(prepared.matrix_df.index)
        col_ids = selected

    return _subset_prepared(
        prepared,
        row_ids,
        col_ids,
    )


# ============================================================
# METADATA MATCHING
# ============================================================

def _normalize_metadata_value(value):
    """Normalize metadata for case-insensitive comparison."""

    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    text = str(value).strip()

    if (
        not text
        or text.casefold() == MISSING_METADATA_LABEL.casefold()
    ):
        return None

    return text.casefold()


def _metadata_match_mask(metadata, identifiers, field, value):
    """Find nodes matching one metadata category/value pair."""

    result = pd.Series(
        False, index=pd.Index(identifiers), dtype=bool
    )

    if metadata is None or field is None or value is None:
        return result

    field_key = str(field).strip().casefold()
    value_key = str(value).strip().casefold()

    if not field_key or not value_key:
        return result

    matching_columns = [
        column
        for column in metadata.columns
        if str(column).strip().casefold() == field_key
    ]

    for column in matching_columns:
        normalized = metadata[column].map(_normalize_metadata_value)
        result |= normalized.eq(value_key).fillna(False)

    return result


def _get_filter_specs(filters, axis):
    specs = filters.get(axis, [])

    if specs is None:
        return []

    if not isinstance(specs, (list, tuple)):
        raise DataImportError(
            f"{axis.title()} filters must be a list.",
            code="INVALID_FILTERS",
        )

    if not all(isinstance(spec, dict) for spec in specs):
        raise DataImportError(
            f"Each {axis} filter must be an object.",
            code="INVALID_FILTERS",
        )

    return list(specs)


def _multi_exclude_mask(metadata, identifiers, criteria):
    """Exclude matches to ANY criterion (OR semantics)."""

    excluded = pd.Series(
        False, index=pd.Index(identifiers), dtype=bool
    )

    if not isinstance(criteria, (list, tuple)):
        raise DataImportError(
            "Multi-exclusion criteria must be a list.",
            code="INVALID_FILTERS",
        )

    for criterion in criteria:
        if not isinstance(criterion, dict):
            continue

        field = criterion.get("field")
        value = criterion.get("value")

        if field is None or value is None:
            continue

        excluded |= _metadata_match_mask(
            metadata, identifiers, field, value
        )

    return excluded


# ============================================================
# ROW FILTERING
# ============================================================

def _apply_row_filters(matrix, metadata, specs):
    selected = pd.Series(
        True, index=matrix.index, dtype=bool
    )

    for spec in specs:
        filter_type = spec.get("type")

        if filter_type == "variance":

            try:
                top_n = int(spec.get("top_n", 100))
            except (TypeError, ValueError) as error:
                raise DataImportError(
                    "Variance top_n must be an integer.",
                    code="INVALID_FILTERS",
                ) from error

            if top_n <= 0:
                continue

            variances = (
                matrix
                .replace([float("inf"), float("-inf")], float("nan"))
                .dropna(how="all")
                .var(axis=1)
            )

            if not variances.empty:
                top_ids = variances.nlargest(
                    min(top_n, len(variances))
                ).index

                if len(top_ids):
                    selected &= selected.index.isin(top_ids)

        elif filter_type == "gene_filter":

            field = spec.get("field")
            value = spec.get("value")

            if not field or not value:
                continue

            selected &= _metadata_match_mask(
                metadata, matrix.index, field, value
            )

        elif filter_type == "exclude_filter":

            field = spec.get("field")
            value = spec.get("value")

            if not field or not value:
                continue

            selected &= ~_metadata_match_mask(
                metadata, matrix.index, field, value
            )

        elif filter_type == "multi_exclude":

            criteria = spec.get("criteria", [])

            if not criteria:
                continue

            selected &= ~_multi_exclude_mask(
                metadata, matrix.index, criteria
            )

        # Unknown filter types are ignored, as in the legacy implementation.

    return selected


# ============================================================
# COLUMN FILTERING
# ============================================================

def _apply_column_filters(matrix, metadata, specs):
    selected = pd.Series(
        True, index=matrix.columns, dtype=bool
    )

    for spec in specs:
        filter_type = spec.get("type")

        if filter_type == "sample_filter":

            field = spec.get("field")
            value = spec.get("value")

            if not field or not value:
                continue

            selected &= _metadata_match_mask(
                metadata, matrix.columns, field, value
            )

        elif filter_type == "exclude_filter":

            field = spec.get("field")
            value = spec.get("value")

            if not field or not value:
                continue

            selected &= ~_metadata_match_mask(
                metadata, matrix.columns, field, value
            )

        elif filter_type == "multi_exclude":

            criteria = spec.get("criteria", [])

            if not criteria:
                continue

            selected &= ~_multi_exclude_mask(
                metadata, matrix.columns, criteria
            )

        # Unknown filter types are ignored.

    return selected


# ============================================================
# PUBLIC STRUCTURED FILTERING API
# ============================================================

def apply_structured_filters(prepared, filters):
    """Apply row and column filters directly to structured data.

    Sequential filters use AND semantics.
    Criteria within multi_exclude use OR semantics.

    Returns a new ClustergrammerInput with aligned metadata.
    Raises DataImportError if all rows or columns are removed.
    """

    _validate_prepared(prepared)

    if filters is None:
        filters = {}

    if not isinstance(filters, dict):
        raise DataImportError(
            "Filters must be an object.",
            code="INVALID_FILTERS",
        )

    matrix = prepared.matrix_df

    row_specs = _get_filter_specs(filters, "row")
    col_specs = _get_filter_specs(filters, "col")

    row_mask = _apply_row_filters(
        matrix, prepared.meta_row, row_specs
    )

    selected_rows = list(
        matrix.index[row_mask.to_numpy()]
    )

    if not selected_rows:
        raise DataImportError(
            "Row filtering produced zero matching rows.",
            code="EMPTY_FILTER_RESULT",
            details={"axis": "row"},
        )

    row_filtered = matrix.loc[selected_rows]

    col_mask = _apply_column_filters(
        row_filtered, prepared.meta_col, col_specs
    )

    selected_columns = list(
        row_filtered.columns[col_mask.to_numpy()]
    )

    if not selected_columns:
        raise DataImportError(
            "Column filtering produced zero matching samples.",
            code="EMPTY_FILTER_RESULT",
            details={"axis": "col"},
        )

    return _subset_prepared(
        prepared,
        selected_rows,
        selected_columns,
    )


# ============================================================
# STRUCTURED METADATA EXTRACTION
# ============================================================

def extract_structured_node_metadata(prepared):
    """Generate the existing category-to-distinct-values metadata format.

    Returns:
        {
            "row": {"Category": ["value1", "value2"]},
            "col": {"Category": ["value1", "value2"]}
        }

    Missing metadata placeholders are excluded.
    """

    _validate_prepared(prepared)

    result = {
        "row": {},
        "col": {},
    }

    for axis, metadata in (
        ("row", prepared.meta_row),
        ("col", prepared.meta_col),
    ):
        if metadata is None:
            continue

        for category in metadata.columns:
            values = set()

            for value in metadata[category].tolist():
                if _normalize_metadata_value(value) is not None:
                    values.add(str(value).strip())

            result[axis][str(category)] = sorted(values)

    return result
