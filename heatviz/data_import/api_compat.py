"""Compatibility output for existing ClusterChirp session consumers."""

import csv
import json
import os
import tempfile
from pathlib import Path

import numpy as np


def legacy_missing_summary(preprocessed):
    """Keep the response contract of the deployed frontend."""
    a = preprocessed.value_analysis
    s = preprocessed.structure

    return {
        "has_missing_values": a.has_missing_values,
        "total_missing": a.missing_cells,
        "missing_percentage": a.missing_percentage,
        "genes_with_missing": a.rows_with_missing,
        "samples_with_missing": a.columns_with_missing,
        "genes_missing_percentage": [
            100.0 * n / a.matrix_columns
            for n in a.row_missing_counts
        ],
        "samples_missing_percentage": [
            100.0 * n / a.matrix_rows
            for n in a.column_missing_counts
        ],
        "total_genes": a.matrix_rows,
        "total_samples": a.matrix_columns,
        "matrix_boundaries": {
            "start_row": s.matrix_start_row,
            "start_col": s.matrix_start_col,
            "numeric_matrix_shape": [
                a.matrix_rows, a.matrix_columns
            ]
        }
    }


def write_legacy_session(prepared, upload_dir, session_id):
    """Write canonical Clustergrammer-style TSV and metadata JSON.

    These are compatibility artifacts, not the authoritative dataset.
    """
    directory = Path(upload_dir)
    directory.mkdir(parents=True, exist_ok=True)

    tsv_path = directory / f"{session_id}.tsv"
    json_path = directory / f"{session_id}_metadata.json"

    matrix = prepared.matrix_df
    row_meta = prepared.meta_row
    col_meta = prepared.meta_col

    row_categories = (
        list(row_meta.columns) if row_meta is not None else []
    )
    col_categories = (
        list(col_meta.columns) if col_meta is not None else []
    )

    metadata = {
        "row": {
            category: sorted(set(row_meta[category].tolist()))
            for category in row_categories
        },
        "col": {
            category: sorted(set(col_meta[category].tolist()))
            for category in col_categories
        }
    }

    values = matrix.to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError("Infinite matrix values cannot be exported.")

    temporary_tsv = None
    temporary_json = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="",
            dir=directory, suffix=".tsv", delete=False
        ) as handle:
            temporary_tsv = Path(handle.name)
            writer = csv.writer(handle, delimiter="\t")

            # First row: blank row-ID/metadata headers, then sample IDs.
            blank_prefix = [""] * (1 + len(row_categories))
            writer.writerow(blank_prefix + list(matrix.columns))

            # Sample metadata rows.
            for category in col_categories:
                writer.writerow(
                    blank_prefix
                    + [
                        f"{category}: {value}"
                        for value in col_meta[category].tolist()
                    ]
                )

            # Expression rows and feature metadata.
            for i, identifier in enumerate(matrix.index):
                annotations = [
                    f"{category}: {row_meta.iloc[i][category]}"
                    for category in row_categories
                ]
                measurements = [
                    "" if np.isnan(value) else format(value, ".17g")
                    for value in values[i]
                ]
                writer.writerow(
                    [identifier] + annotations + measurements
                )

        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8",
            dir=directory, suffix=".json", delete=False
        ) as handle:
            temporary_json = Path(handle.name)
            json.dump(metadata, handle, ensure_ascii=False)

        os.replace(temporary_tsv, tsv_path)
        os.replace(temporary_json, json_path)

    finally:
        for path in (temporary_tsv, temporary_json):
            if path is not None and path.exists():
                path.unlink()

    return tsv_path, json_path
