"""Impute a working copy without modifying the original imported matrix."""

from dataclasses import replace

import numpy as np

from .exceptions import DataImportError


SUPPORTED_METHODS = {
    "auto", "mean", "median", "knn", "iterative",
    "matrix_factorization", "correlation",
    "random_forest", "hybrid"
}


def impute_structured_input(prepared, method="auto", **kwargs):
    """Return a prepared dataset containing completed measurements.

    The original structured input and persisted session remain unchanged.
    """
    if prepared.requires_review:
        raise DataImportError(
            "The dataset requires review before processing.",
            code="IMPORT_REQUIRES_REVIEW"
        )

    if not isinstance(method, str) or method not in SUPPORTED_METHODS:
        raise DataImportError(
            f"Unsupported imputation method: {method}",
            code="INVALID_IMPUTATION_METHOD"
        )

    matrix = prepared.matrix_df
    original = matrix.to_numpy(dtype=np.float64, copy=True)

    if original.ndim != 2 or original.size == 0:
        raise DataImportError(
            "Expression matrix is empty or invalid.",
            code="INVALID_MATRIX"
        )

    if np.isinf(original).any():
        raise DataImportError(
            "Expression matrix contains infinite values.",
            code="INVALID_MATRIX_VALUES"
        )

    if (
        np.isnan(original).all(axis=1).any()
        or np.isnan(original).all(axis=0).any()
    ):
        raise DataImportError(
            "Cannot impute entirely missing rows or columns.",
            code="ALL_MISSING_AXIS"
        )

    missing_mask = np.isnan(original)

    if not missing_mask.any():
        return prepared

    from heatviz.clustergrammer2.clustergrammer_fun.gene_imputation import (
        GeneExpressionImputer,
    )

    try:
        imputer = GeneExpressionImputer(
            method=method, **kwargs
        )
        completed = np.asarray(
            imputer.fit_transform(original.copy()),
            dtype=np.float64
        )
    except Exception as error:
        raise DataImportError(
            f"Imputation with method {method!r} failed.",
            code="IMPUTATION_FAILED",
            details={"reason": str(error)}
        ) from error

    if completed.shape != original.shape:
        raise DataImportError(
            "Imputation changed matrix dimensions.",
            code="IMPUTATION_SHAPE_ERROR"
        )

    if not np.isfinite(completed).all():
        raise DataImportError(
            "Imputation did not produce a fully finite matrix.",
            code="IMPUTATION_INCOMPLETE"
        )

    observed_mask = ~missing_mask

    if not np.allclose(
        completed[observed_mask],
        original[observed_mask],
        rtol=1e-10,
        atol=1e-10
    ):
        raise DataImportError(
            "Imputation unexpectedly modified observed measurements.",
            code="IMPUTATION_MODIFIED_OBSERVED_VALUES"
        )

    working_matrix = matrix.copy(deep=True)
    working_matrix.iloc[:, :] = completed

    return replace(
        prepared,
        matrix_df=working_matrix
    )
