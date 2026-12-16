"""Safe, versioned persistence for structured imports."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from .clustergrammer_adapter import ClustergrammerInput
from .exceptions import DataImportError


VERSION = 1


def _paths(prefix):
    prefix = Path(prefix)
    return (
        prefix.with_name(prefix.name + "_structured.npz"),
        prefix.with_name(prefix.name + "_structured.json"),
    )


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _metadata_dict(frame, expected_index):
    if frame is None:
        return None

    if list(frame.index) != list(expected_index):
        raise DataImportError(
            "Session metadata is not aligned with the matrix.",
            code="METADATA_ALIGNMENT_ERROR"
        )

    return frame.to_dict(orient="list")


def save_structured_session(prepared, prefix):
    """Save matrix and metadata without TSV round-tripping.

    prefix is a trusted server-generated session path, not a
    user-provided filename.
    """

    npz_path, json_path = _paths(prefix)
    npz_path.parent.mkdir(parents=True, exist_ok=True)

    matrix = prepared.matrix_df
    values = matrix.to_numpy(dtype=np.float64)

    if np.isinf(values).any():
        raise DataImportError(
            "Cannot persist infinite measurements.",
            code="INVALID_MATRIX_VALUES"
        )

    manifest = {
        "version": VERSION,
        "rows": list(matrix.index),
        "columns": list(matrix.columns),
        "row_metadata": _metadata_dict(
            prepared.meta_row, matrix.index
        ),
        "column_metadata": _metadata_dict(
            prepared.meta_col, matrix.columns
        ),
        "identifier_mapping": prepared.identifier_mapping,
        "warnings": prepared.warnings,
        "requires_review": prepared.requires_review,
    }

    tmp_npz = None
    tmp_json = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=npz_path.parent,
            suffix=".npz",
            delete=False
        ) as handle:
            tmp_npz = Path(handle.name)
            np.savez_compressed(handle, matrix=values)

        manifest["matrix_sha256"] = _sha256(tmp_npz)

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=json_path.parent,
            suffix=".json",
            delete=False
        ) as handle:
            tmp_json = Path(handle.name)
            json.dump(
                manifest, handle,
                ensure_ascii=False,
                allow_nan=False
            )

        # Publish the manifest last. Its checksum detects
        # interrupted or mismatched writes.
        os.replace(tmp_npz, npz_path)
        os.replace(tmp_json, json_path)

    finally:
        for temporary in (tmp_npz, tmp_json):
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    return npz_path, json_path


def load_structured_session(prefix):
    """Reconstruct a ClustergrammerInput safely.

    Numpy pickle loading is explicitly disabled.
    """

    npz_path, json_path = _paths(prefix)

    if not npz_path.is_file() or not json_path.is_file():
        raise DataImportError(
            "Structured session files are missing.",
            code="SESSION_NOT_FOUND"
        )

    manifest = json.loads(
        json_path.read_text(encoding="utf-8")
    )

    if manifest.get("version") != VERSION:
        raise DataImportError(
            "Unsupported structured session version.",
            code="UNSUPPORTED_SESSION_VERSION"
        )

    if _sha256(npz_path) != manifest.get("matrix_sha256"):
        raise DataImportError(
            "Structured session matrix failed integrity checking.",
            code="SESSION_INTEGRITY_ERROR"
        )

    with np.load(npz_path, allow_pickle=False) as archive:
        values = archive["matrix"].copy()

    rows = manifest["rows"]
    columns = manifest["columns"]

    if (
        values.ndim != 2
        or values.shape != (len(rows), len(columns))
        or len(rows) != len(set(rows))
        or len(columns) != len(set(columns))
        or np.isinf(values).any()
    ):
        raise DataImportError(
            "Stored matrix dimensions or identifiers are invalid.",
            code="SESSION_INTEGRITY_ERROR"
        )

    matrix = pd.DataFrame(
        values, index=rows, columns=columns
    )

    def restore_metadata(key, identifiers):
        content = manifest.get(key)
        if content is None:
            return None

        try:
            return pd.DataFrame(
                content, index=identifiers
            )
        except (ValueError, TypeError) as error:
            raise DataImportError(
                "Stored metadata cannot be aligned.",
                code="SESSION_INTEGRITY_ERROR"
            ) from error

    return ClustergrammerInput(
        matrix_df=matrix,
        meta_row=restore_metadata("row_metadata", rows),
        meta_col=restore_metadata("column_metadata", columns),
        identifier_mapping=manifest["identifier_mapping"],
        warnings=manifest["warnings"],
        requires_review=manifest["requires_review"],
    )

# ---------------------------------------------------------------------------
# Selected-imputation state and correlation-session resolution
# ---------------------------------------------------------------------------

IMPUTATION_STATE_VERSION = 1


def _imputation_state_path(prefix):
    """Return the state sidecar path for a server-generated session prefix."""
    prefix = Path(prefix)
    return prefix.with_name(prefix.name + "_imputation.json")


def save_imputation_state(prefix, strategy, status="processing"):
    """Atomically record whether a selected imputation is processing/completed.

    The marker is written before imputation starts and changed to completed
    only after the heatmap has been generated successfully.
    """
    if not isinstance(strategy, str) or not strategy.strip():
        raise DataImportError(
            "A valid imputation strategy is required.",
            code="INVALID_IMPUTATION_STATE",
        )

    if status not in {"processing", "completed"}:
        raise DataImportError(
            "Invalid imputation state.",
            code="INVALID_IMPUTATION_STATE",
        )

    state_path = _imputation_state_path(prefix)
    state_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "version": IMPUTATION_STATE_VERSION,
        "strategy": strategy.strip(),
        "status": status,
    }

    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=state_path.parent,
            prefix=state_path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(
                payload,
                handle,
                ensure_ascii=False,
                allow_nan=False,
            )
            handle.flush()
            os.fsync(handle.fileno())

        os.replace(temporary_path, state_path)

    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return state_path


def load_correlation_session(prefix):
    """Load the exact structured matrix appropriate for correlation analysis.

    Returns (prepared_input, "original") when no imputation was selected and
    the original matrix has no missing measurements, or
    (prepared_input, "imputed") after a completed selected imputation.

    Never silently falls back to the original matrix if selected imputation
    is processing, incomplete, or corrupted.
    """
    state_path = _imputation_state_path(prefix)

    imputed_prefix = str(Path(prefix)) + "_imputed"
    imputed_npz, imputed_json = _paths(imputed_prefix)

    has_imputed_npz = imputed_npz.is_file()
    has_imputed_json = imputed_json.is_file()
    has_any_imputed_file = has_imputed_npz or has_imputed_json
    has_complete_imputed_session = has_imputed_npz and has_imputed_json

    if state_path.exists():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError) as error:
            raise DataImportError(
                "The selected-imputation state file is unreadable. "
                "Please reapply the imputation strategy.",
                code="IMPUTATION_STATE_INVALID",
            ) from error

        if (
            not isinstance(state, dict)
            or state.get("version") != IMPUTATION_STATE_VERSION
            or not isinstance(state.get("strategy"), str)
            or not state.get("strategy", "").strip()
        ):
            raise DataImportError(
                "The selected-imputation state file is invalid. "
                "Please reapply the imputation strategy.",
                code="IMPUTATION_STATE_INVALID",
            )

        if state.get("status") != "completed":
            raise DataImportError(
                "The selected imputation has not completed successfully. "
                "Please reapply the imputation strategy.",
                code="IMPUTATION_NOT_READY",
                details={"strategy": state.get("strategy")},
            )

        if not has_complete_imputed_session:
            raise DataImportError(
                "The selected imputed dataset is missing or incomplete. "
                "Please reapply the imputation strategy.",
                code="IMPUTED_SESSION_MISSING",
                details={"strategy": state.get("strategy")},
            )

        return load_structured_session(imputed_prefix), "imputed"

    # Compatibility with complete imputed sessions created before this marker.
    if has_any_imputed_file:
        if not has_complete_imputed_session:
            raise DataImportError(
                "The imputed dataset is incomplete. "
                "Please reapply the imputation strategy.",
                code="IMPUTED_SESSION_INCOMPLETE",
            )
        return load_structured_session(imputed_prefix), "imputed"

    # No selected imputation exists: use the original upload, but do not allow
    # correlation on unresolved missing measurements.
    prepared = load_structured_session(prefix)
    if prepared.matrix_df.isna().any().any():
        raise DataImportError(
            "This dataset still contains missing measurements. "
            "Select an imputation strategy before correlation analysis.",
            code="IMPUTATION_REQUIRED",
        )

    return prepared, "original"
