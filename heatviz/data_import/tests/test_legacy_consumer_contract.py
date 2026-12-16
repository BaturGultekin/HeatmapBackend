"""Verify compatibility with existing TSV and metadata consumers."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from heatviz.data_import.preprocessing import preprocess_tabular_file
from heatviz.data_import.clustergrammer_adapter import (
    prepare_clustergrammer_input,
)
from heatviz.data_import.api_compat import write_legacy_session


class LegacyConsumerContractTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        source = Path("heatviz/sample_data/heatmap.tsv")
        processed = preprocess_tabular_file(str(source), source.name)
        cls.prepared = prepare_clustergrammer_input(processed)

    def test_existing_pandas_consumer_preserves_data(self):
        prepared = self.prepared

        with tempfile.TemporaryDirectory() as directory:
            tsv_path, json_path = write_legacy_session(
                prepared, directory, "test"
            )

            # Same reading convention as command_execution().
            df = pd.read_csv(tsv_path, sep="\t")
            metadata = json.loads(json_path.read_text())

            n_row_meta = (
                0 if prepared.meta_row is None
                else len(prepared.meta_row.columns)
            )
            n_col_meta = (
                0 if prepared.meta_col is None
                else len(prepared.meta_col.columns)
            )

            first_measurement_col = 1 + n_row_meta

            self.assertEqual(
                df.shape,
                (
                    prepared.matrix_df.shape[0] + n_col_meta,
                    prepared.matrix_df.shape[1] + first_measurement_col
                )
            )

            # Confirm exact identifiers and positional alignment.
            self.assertEqual(
                df.iloc[n_col_meta:, 0].astype(str).tolist(),
                list(prepared.matrix_df.index)
            )

            self.assertEqual(
                list(df.columns[first_measurement_col:]),
                list(prepared.matrix_df.columns)
            )

            # Compare raw measurements, not rounded visualization JSON.
            recovered = df.iloc[
                n_col_meta:, first_measurement_col:
            ].apply(pd.to_numeric, errors="raise").to_numpy(float)

            np.testing.assert_allclose(
                recovered,
                prepared.matrix_df.to_numpy(float),
                rtol=0,
                atol=1e-12,
                equal_nan=True
            )

            # Verify metadata JSON retains the expected schema.
            self.assertEqual(
                set(metadata), {"row", "col"}
            )
            self.assertEqual(
                set(metadata["row"]),
                set(prepared.meta_row.columns)
            )
            self.assertEqual(
                set(metadata["col"]),
                set(prepared.meta_col.columns)
            )

    def test_missing_measurements_remain_missing_in_legacy_tsv(self):
        matrix = self.prepared.matrix_df.copy(deep=True)
        matrix.iat[0, 0] = np.nan

        prepared = replace(
            self.prepared, matrix_df=matrix
        )

        with tempfile.TemporaryDirectory() as directory:
            tsv_path, _ = write_legacy_session(
                prepared, directory, "missing"
            )

            df = pd.read_csv(tsv_path, sep="\t")

            first_measurement_col = (
                1 + len(prepared.meta_row.columns)
            )
            first_measurement_row = len(
                prepared.meta_col.columns
            )

            self.assertTrue(pd.isna(
                df.iloc[
                    first_measurement_row,
                    first_measurement_col
                ]
            ))

            # The source matrix must remain unchanged.
            self.assertTrue(
                np.isnan(prepared.matrix_df.iat[0, 0])
            )
