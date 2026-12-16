import unittest
from pathlib import Path

import pandas as pd

from heatviz.data_import.structural_detection import (
    detect_data_structure,
)
from heatviz.data_import.missing_values import (
    analyze_matrix_values,
)


class TestMissingValues(unittest.TestCase):

    def analyze(self, rows):
        df = pd.DataFrame(rows)
        original = df.copy(deep=True)

        structure = detect_data_structure(df)
        result = analyze_matrix_values(df, structure)

        pd.testing.assert_frame_equal(df, original)

        self.assertEqual(
            result.numeric_cells
            + result.missing_cells
            + result.invalid_cells,
            result.total_cells
        )

        return result

    def test_complete_numeric_matrix(self):
        result = self.analyze([
            ["Gene", "S1", "S2"],
            ["G1", 0, 1.2],
            ["G2", -3.4, 5],
        ])

        self.assertEqual(result.numeric_cells, 4)
        self.assertEqual(result.missing_cells, 0)
        self.assertEqual(result.invalid_cells, 0)
        self.assertFalse(result.has_missing_values)

    def test_missing_tokens(self):
        result = self.analyze([
            ["Gene", "S1", "S2"],
            ["G1", "", "NA"],
            ["G2", 0, "N/A"],
        ])

        self.assertEqual(result.numeric_cells, 1)
        self.assertEqual(result.missing_cells, 3)
        self.assertEqual(result.invalid_cells, 0)
        self.assertEqual(result.missing_percentage, 75.0)
        self.assertEqual(result.row_missing_counts, [2, 1])
        self.assertEqual(result.column_missing_counts, [1, 2])

    def test_invalid_values(self):
        result = self.analyze([
            ["Gene", "S1", "S2"],
            ["G1", 1.2, "invalid"],
            ["G2", "inf", 3.4],
        ])

        self.assertEqual(result.numeric_cells, 2)
        self.assertEqual(result.invalid_cells, 2)
        self.assertEqual(result.missing_cells, 0)
        self.assertTrue(result.has_invalid_values)
        self.assertEqual(len(result.invalid_examples), 2)

    def test_entirely_missing_feature_and_sample(self):
        result = self.analyze([
            ["Gene", "S1", "S2", "S3"],
            ["G1", 1, 2, ""],
            ["G2", 3, 4, ""],
            ["G3", "", "", ""],
        ])

        self.assertEqual(result.matrix_rows, 3)
        self.assertEqual(result.matrix_columns, 3)
        self.assertEqual(result.numeric_cells, 4)
        self.assertEqual(result.missing_cells, 5)
        self.assertEqual(result.rows_with_missing, 3)
        self.assertEqual(result.columns_with_missing, 3)

        self.assertTrue(
            any("only missing values" in warning
                for warning in result.warnings)
        )

    def test_missing_and_invalid_are_separate(self):
        result = self.analyze([
            ["Gene", "S1", "S2"],
            ["G1", 1.2, "null"],
            ["G2", "abc", 4.5],
        ])

        self.assertEqual(result.numeric_cells, 2)
        self.assertEqual(result.missing_cells, 1)
        self.assertEqual(result.invalid_cells, 1)

    def test_real_homepage_dataset(self):
        path = (
            Path(__file__).resolve().parents[2]
            / "sample_data"
            / "heatmap.tsv"
        )

        df = pd.read_csv(
            path,
            sep="\t",
            header=None,
            dtype=str,
            keep_default_na=False,
            na_filter=False,
        )

        structure = detect_data_structure(df)
        result = analyze_matrix_values(df, structure)

        self.assertEqual(result.matrix_rows, 250)
        self.assertEqual(result.matrix_columns, 97)
        self.assertEqual(result.numeric_cells, 24250)
        self.assertEqual(result.missing_cells, 0)
        self.assertEqual(result.invalid_cells, 0)


if __name__ == "__main__":
    unittest.main()
