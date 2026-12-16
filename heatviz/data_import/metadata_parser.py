"""Extract identifiers and metadata using detected matrix boundaries."""

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import pandas as pd

from .exceptions import DataImportError


@dataclass
class MetadataParseResult:
    row_identifiers: List[Optional[str]]
    column_identifiers: List[Optional[str]]
    row_metadata: Dict[str, List[Optional[str]]]
    column_metadata: Dict[str, List[Optional[str]]]
    legacy_metadata: Dict[str, Dict[str, List[str]]]
    warnings: List[str] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


def _text(value):
    """Convert a cell to text without inventing missing values."""
    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    text = str(value).strip()
    return text or None


def _category_and_value(text):
    """Parse Clustergrammer-style 'Category: Value' cells."""
    category, separator, value = text.partition(":")
    category = category.strip()
    value = value.strip()

    if (
        separator
        and category
        and value
        and category[0].isalpha()
        and all(
            ch.isalnum() or ch in " _/().-"
            for ch in category
        )
    ):
        return category, value

    return None, text


def _extract_axis(
    df, positions, count, cell_at, header_at, axis, warnings
):
    """Extract metadata while preserving alignment with axis IDs."""
    metadata = {}

    for position in positions:
        default_name = (
            _text(header_at(position))
            or f"{axis} metadata {position + 1}"
        )

        keys_in_position = set()

        for item in range(count):
            raw = _text(cell_at(position, item))

            if raw is None:
                continue

            category, value = _category_and_value(raw)
            field_name = category or default_name
            keys_in_position.add(field_name)

            aligned = metadata.setdefault(
                field_name, [None] * count
            )

            if aligned[item] is None:
                aligned[item] = value

            elif aligned[item] != value:
                warnings.append(
                    f"Conflicting {axis.lower()} metadata for "
                    f"{field_name!r} at position {item + 1}; "
                    "preserved the first value."
                )

        if len(keys_in_position) > 1:
            warnings.append(
                f"{axis} metadata at source position "
                f"{position} contains multiple category names; "
                "review the parsed metadata."
            )

    return metadata


def _legacy(metadata):
    """Build the existing category-to-distinct-values contract."""
    return {
        key: sorted({
            value for value in values
            if value is not None
        })
        for key, values in metadata.items()
    }


def parse_metadata(df, structure):
    """Extract metadata from a StructuralDetectionResult.

    Metadata arrays remain aligned with matrix rows or columns.
    The source DataFrame is not modified.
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

    for col in structure.row_metadata_cols:
        if not 0 <= col < c0:
            raise DataImportError(
                "Row metadata column lies inside the matrix.",
                code="INVALID_STRUCTURE"
            )

    for row in structure.column_metadata_rows:
        if not 0 <= row < r0:
            raise DataImportError(
                "Column metadata row lies inside the matrix.",
                code="INVALID_STRUCTURE"
            )

    row_id_col = structure.row_identifier_col
    column_id_row = structure.column_identifier_row

    if row_id_col is not None and not 0 <= row_id_col < c0:
        raise DataImportError(
            "Invalid row identifier column.",
            code="INVALID_STRUCTURE"
        )

    if column_id_row is not None and not 0 <= column_id_row < r0:
        raise DataImportError(
            "Invalid column identifier row.",
            code="INVALID_STRUCTURE"
        )

    warnings = []

    row_identifiers = [
        _text(df.iat[r, row_id_col])
        if row_id_col is not None else None
        for r in range(r0, r1)
    ]

    column_identifiers = [
        _text(df.iat[column_id_row, c])
        if column_id_row is not None else None
        for c in range(c0, c1)
    ]

    for label, identifiers in (
        ("Row", row_identifiers),
        ("Column", column_identifiers)
    ):
        if any(item is None for item in identifiers):
            warnings.append(
                f"{label} identifiers are missing "
                "for some matrix entries."
            )

        populated = [
            item for item in identifiers
            if item is not None
        ]

        if len(set(populated)) < len(populated):
            warnings.append(
                f"Duplicate {label.lower()} identifiers "
                "detected; not renamed."
            )

    row_metadata = _extract_axis(
        df,
        structure.row_metadata_cols,
        r1 - r0,
        lambda col, i: df.iat[r0 + i, col],
        lambda col: df.iat[0, col],
        "Row",
        warnings,
    )

    column_metadata = _extract_axis(
        df,
        structure.column_metadata_rows,
        c1 - c0,
        lambda row, i: df.iat[row, c0 + i],
        lambda row: df.iat[row, 0],
        "Column",
        warnings,
    )

    return MetadataParseResult(
        row_identifiers=row_identifiers,
        column_identifiers=column_identifiers,
        row_metadata=row_metadata,
        column_metadata=column_metadata,
        legacy_metadata={
            "row": _legacy(row_metadata),
            "col": _legacy(column_metadata)
        },
        warnings=warnings,
    )
