"""Tests for non-destructive structured matrix imputation."""

import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from heatviz.data_import.exceptions import DataImportError
from heatviz.data_import.preprocessing import preprocess_tabular_file
from heatviz.data_import.clustergrammer_adapter import (
    prepare_clustergrammer_input,
)
from heatviz.data_import.imputation import impute_structured_input


class StructuredImputationTests(unittest.TestCase):

    def setUp(self):
        source = Path("heatviz/sample_data/heatmap.tsv")
        preprocessed = preprocess_tabular_file(
            str(source), source.name
        )

        prepared = prepare_clustergrammer_input(preprocessed)
        matrix = prepared.matrix_df.copy(deep=True)
        matrix.iat[0, 0] = np.nan

        self.prepared = replace(
            prepared, matrix_df=matrix
        )

    def test_mean_imputation_preserves_original(self):
        original = self.prepared.matrix_df.to_numpy(copy=True)
        expected = np.nanmean(original[0])

        result = impute_structured_input(
            self.prepared, method="mean"
        )

        self.assertAlmostEqual(
            result.matrix_df.iat[0, 0],
            expected,
            places=8
        )

        self.assertTrue(
            np.isfinite(result.matrix_df.to_numpy()).all()
        )

        self.assertTrue(
            np.isnan(self.prepared.matrix_df.iat[0, 0])
        )

        np.testing.assert_array_equal(
            result.matrix_df.iloc[0, 1:].to_numpy(),
            self.prepared.matrix_df.iloc[0, 1:].to_numpy()
        )

        self.assertEqual(
            list(result.meta_row.columns),
            list(self.prepared.meta_row.columns)
        )

        self.assertEqual(
            list(result.meta_col.columns),
            list(self.prepared.meta_col.columns)
        )

    def test_failed_imputation_does_not_replace_with_zero(self):
        target = (
            "heatviz.clustergrammer2.clustergrammer_fun."
            "gene_imputation.GeneExpressionImputer"
        )

        with patch(target) as imputer_class:
            imputer_class.return_value.fit_transform.side_effect = (
                RuntimeError("Deliberate test failure")
            )

            with self.assertRaises(DataImportError) as context:
                impute_structured_input(
                    self.prepared, method="mean"
                )

        self.assertEqual(
            context.exception.code, "IMPUTATION_FAILED"
        )

        self.assertTrue(
            np.isnan(self.prepared.matrix_df.iat[0, 0])
        )
