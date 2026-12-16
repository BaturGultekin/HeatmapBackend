"""Unified, read-only preprocessing for uploaded datasets."""

from dataclasses import dataclass, field
from typing import List

from .file_reader import read_tabular_file
from .structural_detection import detect_data_structure
from .metadata_parser import parse_metadata
from .missing_values import analyze_matrix_values


@dataclass
class PreprocessingResult:
    file_result: object
    structure: object
    metadata: object
    value_analysis: object

    warnings: List[str] = field(default_factory=list)
    requires_review: bool = False

    def to_preview_dict(self):
        """Return a JSON-compatible upload preview."""

        return {
            "source_format": self.file_result.source_format,
            "delimiter": self.file_result.delimiter,

            "matrix": {
                "rows": self.structure.matrix_rows,
                "columns": self.structure.matrix_columns,
            },

            "structure": self.structure.to_dict(),

            "row_identifiers_preview": (
                self.metadata.row_identifiers[:10]
            ),

            "column_identifiers_preview": (
                self.metadata.column_identifiers[:10]
            ),

            "metadata": self.metadata.legacy_metadata,

            "value_analysis": self.value_analysis.to_dict(),

            "warnings": self.warnings,

            "requires_review": self.requires_review,
        }


def preprocess_tabular_file(file_path, original_filename):
    """Run the full importer without changing the source file."""

    # 1. Read the original file without altering identifiers.
    file_result = read_tabular_file(
        file_path,
        original_filename
    )

    df = file_result.dataframe

    # 2. Detect the expression matrix and metadata boundaries.
    structure = detect_data_structure(df)

    # 3. Extract row and column metadata using those boundaries.
    metadata = parse_metadata(df, structure)

    # 4. Analyze measurements using the same boundaries.
    value_analysis = analyze_matrix_values(df, structure)

    # 5. Collect diagnostic messages.
    warnings = list(dict.fromkeys(
        list(file_result.warnings)
        + list(structure.warnings)
        + list(metadata.warnings)
        + list(value_analysis.warnings)
    ))

    # Flag cases that should not be processed automatically.
    row_ids = metadata.row_identifiers
    col_ids = metadata.column_identifiers

    missing_identifiers = (
        any(value is None for value in row_ids)
        or any(value is None for value in col_ids)
    )

    duplicate_identifiers = (
        len(set(row_ids)) != len(row_ids)
        or len(set(col_ids)) != len(col_ids)
    )

    requires_review = (
        structure.confidence == "low"
        or value_analysis.has_invalid_values
        or missing_identifiers
        or duplicate_identifiers
        or any(
            count == structure.matrix_columns
            for count in value_analysis.row_missing_counts
        )
        or any(
            count == structure.matrix_rows
            for count in value_analysis.column_missing_counts
        )
    )

    return PreprocessingResult(
        file_result=file_result,
        structure=structure,
        metadata=metadata,
        value_analysis=value_analysis,
        warnings=warnings,
        requires_review=requires_review,
    )
