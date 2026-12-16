import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from heatviz.data_import.exceptions import DataImportError
from heatviz.data_import.preprocessing import preprocess_tabular_file
from heatviz.data_import.clustergrammer_adapter import (
    prepare_clustergrammer_input,
    build_clustergrammer_network,
)


class TestClustergrammerAdapter(unittest.TestCase):

    def preprocess_text(self, content, filename="data.csv"):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / filename
            path.write_text(content, encoding="utf-8")

            original_bytes = path.read_bytes()

            result = preprocess_tabular_file(
                str(path), filename
            )

            self.assertEqual(
                path.read_bytes(), original_bytes
            )

            return result

    def load_network(self, prepared, allow_review=False):
        # Suppress the legacy engine's verbose diagnostic prints.
        with contextlib.redirect_stdout(io.StringIO()):
            return build_clustergrammer_network(
                prepared,
                allow_review=allow_review
            )

    def test_homepage_dataset(self):
        path = (
            Path(__file__).resolve().parents[2]
            / "sample_data"
            / "heatmap.tsv"
        )

        preprocessed = preprocess_tabular_file(
            str(path), "heatmap.tsv"
        )

        prepared = prepare_clustergrammer_input(
            preprocessed
        )

        self.assertEqual(prepared.matrix_df.shape, (250, 97))
        self.assertEqual(prepared.meta_row.shape, (250, 4))
        self.assertEqual(prepared.meta_col.shape, (97, 6))
        self.assertFalse(prepared.requires_review)

        self.assertEqual(
            prepared.matrix_df.index[0], "A2M"
        )
        self.assertEqual(
            prepared.matrix_df.columns[0], "C3L-00081-A"
        )

        net = self.load_network(prepared)

        self.assertEqual(
            np.shape(net.dat["mat"]), (250, 97)
        )

        self.assertEqual(
            len([
                k for k in net.dat["node_info"]["row"]
                if k.startswith("cat-")
            ]),
            4
        )

        self.assertEqual(
            len([
                k for k in net.dat["node_info"]["col"]
                if k.startswith("cat-")
            ]),
            6
        )

        np.testing.assert_allclose(
            np.asarray(net.dat["mat"], dtype=float),
            prepared.matrix_df.to_numpy(),
            equal_nan=True
        )

    def test_duplicate_identifiers_keep_metadata_aligned(self):
        preprocessed = self.preprocess_text(
            ",,S1,S1,S1_dup2\n"
            ",,Condition: A,Condition: B,Condition: C\n"
            "GeneA,Class: X,1,2,3\n"
            "GeneA,Class: Y,4,5,6\n"
            "GeneA_dup2,Class: Z,7,8,9\n"
        )

        prepared = prepare_clustergrammer_input(
            preprocessed
        )

        self.assertTrue(prepared.requires_review)

        self.assertEqual(
            list(prepared.matrix_df.index),
            ["GeneA", "GeneA_dup3", "GeneA_dup2"]
        )

        self.assertEqual(
            list(prepared.matrix_df.columns),
            ["S1", "S1_dup3", "S1_dup2"]
        )

        self.assertEqual(
            list(prepared.meta_row.index),
            list(prepared.matrix_df.index)
        )

        self.assertEqual(
            list(prepared.meta_col.index),
            list(prepared.matrix_df.columns)
        )

        self.assertEqual(
            prepared.identifier_mapping["row"][1]["original"],
            "GeneA"
        )

        with self.assertRaises(DataImportError) as context:
            self.load_network(prepared)

        self.assertEqual(
            context.exception.code,
            "IMPORT_REQUIRES_REVIEW"
        )

        net = self.load_network(
            prepared, allow_review=True
        )

        self.assertEqual(
            net.dat["node_info"]["row"]["cat-0"],
            ["Class: X", "Class: Y", "Class: Z"]
        )

        self.assertEqual(
            net.dat["node_info"]["col"]["cat-0"],
            [
                "Condition: A",
                "Condition: B",
                "Condition: C"
            ]
        )

    def test_missing_metadata_display_value(self):
        preprocessed = self.preprocess_text(
            ",,S1,S2\n"
            ",,Condition: A,\n"
            "G1,Class: X,1,2\n"
            "G2,,3,4\n"
        )

        prepared = prepare_clustergrammer_input(
            preprocessed
        )

        self.assertEqual(
            prepared.meta_row["Class"].tolist(),
            ["X", "Not available"]
        )

        self.assertEqual(
            prepared.meta_col["Condition"].tolist(),
            ["A", "Not available"]
        )

        net = self.load_network(prepared)

        self.assertEqual(
            net.dat["node_info"]["row"]["cat-0"],
            ["Class: X", "Class: Not available"]
        )

    def test_identifiers_remain_literal_strings(self):
        preprocessed = self.preprocess_text(
            'Gene,S1,S2\n'
            '0001,1,2\n'
            '"(A,B)",3,4\n'
            '0003,5,6\n'
        )

        prepared = prepare_clustergrammer_input(
            preprocessed
        )

        self.assertEqual(
            list(prepared.matrix_df.index),
            ["0001", "(A,B)", "0003"]
        )

        net = self.load_network(prepared)

        self.assertEqual(
            net.dat["nodes"]["row"],
            ["0001", "(A,B)", "0003"]
        )

    def test_invalid_measurements_are_rejected(self):
        preprocessed = self.preprocess_text(
            "Gene,S1,S2\n"
            "G1,1.2,invalid\n"
            "G2,3.4,4.5\n"
        )

        with self.assertRaises(DataImportError) as context:
            prepare_clustergrammer_input(preprocessed)

        self.assertEqual(
            context.exception.code,
            "INVALID_MATRIX_VALUES"
        )

    def test_entirely_missing_axis_is_not_discarded(self):
        preprocessed = self.preprocess_text(
            "Gene,S1,S2,S3\n"
            "G1,1,2,\n"
            "G2,3,4,\n"
        )

        prepared = prepare_clustergrammer_input(
            preprocessed
        )

        self.assertEqual(prepared.matrix_df.shape, (2, 3))
        self.assertTrue(
            prepared.matrix_df["S3"].isna().all()
        )

        with self.assertRaises(DataImportError) as context:
            self.load_network(
                prepared, allow_review=True
            )

        self.assertEqual(
            context.exception.code,
            "ALL_MISSING_AXIS"
        )

    def test_partial_missing_values_remain_nan(self):
        preprocessed = self.preprocess_text(
            "Gene,S1,S2\n"
            "G1,1,NA\n"
            "G2,3,4\n"
        )

        prepared = prepare_clustergrammer_input(
            preprocessed
        )

        self.assertTrue(
            np.isnan(prepared.matrix_df.loc["G1", "S2"])
        )

        self.assertEqual(
            prepared.matrix_df.loc["G2", "S2"],
            4.0
        )


if __name__ == "__main__":
    unittest.main()
