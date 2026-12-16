
import unittest

import pandas as pd

from heatviz.data_import.structural_detection import (
    detect_data_structure,
)


class TestStructuralDetection(unittest.TestCase):

    def test_dual_axis_metadata(self):
        df = pd.DataFrame([
            ["", "", "Sample1", "Sample2"],
            ["", "", "Condition: Treated", "Condition: Control"],
            ["Gene1", "Category: A", 1.2, 2.3],
            ["Gene2", "Category: B", 3.4, 4.5],
        ])

        result = detect_data_structure(df)

        self.assertEqual(result.matrix_start_row, 2)
        self.assertEqual(result.matrix_start_col, 2)
        self.assertEqual(result.row_metadata_cols, [1])
        self.assertEqual(result.column_metadata_rows, [1])
        self.assertEqual(result.confidence, "high")

    def test_row_metadata_only(self):
        df = pd.DataFrame([
            ["", "", "Sample1", "Sample2"],
            ["Gene1", "Category: A", 1.2, 2.3],
            ["Gene2", "Category: B", 3.4, 4.5],
        ])

        result = detect_data_structure(df)

        self.assertEqual(result.matrix_start_row, 1)
        self.assertEqual(result.matrix_start_col, 2)
        self.assertEqual(result.row_metadata_cols, [1])
        self.assertEqual(result.column_metadata_rows, [])

    def test_column_metadata_only(self):
        df = pd.DataFrame([
            ["", "Sample1", "Sample2"],
            ["", "Condition: A", "Condition: B"],
            ["Gene1", 1.2, 2.3],
            ["Gene2", 3.4, 4.5],
        ])

        result = detect_data_structure(df)

        self.assertEqual(result.matrix_start_row, 2)
        self.assertEqual(result.matrix_start_col, 1)
        self.assertEqual(result.row_metadata_cols, [])
        self.assertEqual(result.column_metadata_rows, [1])

    def test_no_metadata(self):
        df = pd.DataFrame([
            ["Gene", "Sample1", "Sample2"],
            ["Gene1", 1.2, 2.3],
            ["Gene2", 3.4, 4.5],
        ])

        result = detect_data_structure(df)

        self.assertEqual(result.matrix_start_row, 1)
        self.assertEqual(result.matrix_start_col, 1)
        self.assertEqual(result.row_metadata_cols, [])
        self.assertEqual(result.column_metadata_rows, [])

    def test_missing_expression_values(self):
        df = pd.DataFrame([
            ["Gene", "Sample1", "Sample2"],
            ["Gene1", 1.2, ""],
            ["Gene2", 3.4, 4.5],
        ])

        result = detect_data_structure(df)

        self.assertEqual(result.empty_cells, 1)
        self.assertEqual(result.non_numeric_cells, 0)

    def test_invalid_expression_values(self):
        df = pd.DataFrame([
            ["Gene", "Sample1", "Sample2"],
            ["Gene1", 1.2, "invalid"],
            ["Gene2", 3.4, 4.5],
        ])

        result = detect_data_structure(df)

        self.assertEqual(result.empty_cells, 0)
        self.assertEqual(result.non_numeric_cells, 1)
        self.assertEqual(len(result.invalid_cell_examples), 1)


    def test_multiple_metadata_columns_and_header_rows(self):
        df = pd.DataFrame([
            ["", "", "", "Sample1", "Sample2"],
            ["", "", "", "Condition: A", "Condition: B"],
            ["", "", "", "Timepoint: 0h", "Timepoint: 24h"],
            ["", "", "", "Batch: 1", "Batch: 2"],
            ["Gene1", "Category: A", "Biotype: coding", 1.2, 2.3],
            ["Gene2", "Category: B", "Biotype: noncoding", 3.4, 4.5],
        ])

        result = detect_data_structure(df)

        self.assertEqual(result.matrix_start_row, 4)
        self.assertEqual(result.matrix_start_col, 3)
        self.assertEqual(result.row_metadata_cols, [1, 2])
        self.assertEqual(result.column_metadata_rows, [1, 2, 3])
        self.assertEqual(result.matrix_rows, 2)
        self.assertEqual(result.matrix_columns, 2)

    def test_alternative_identifier_header(self):
        df = pd.DataFrame([
            ["Feature ID", "Sample1", "Sample2"],
            ["Gene1", 1.2, 2.3],
            ["Gene2", 3.4, 4.5],
        ])

        result = detect_data_structure(df)

        self.assertEqual(result.matrix_start_row, 1)
        self.assertEqual(result.matrix_start_col, 1)
        self.assertEqual(result.row_identifier_col, 0)
        self.assertEqual(result.column_identifier_row, 0)

    def test_arbitrary_corner_label(self):
        df = pd.DataFrame([
            ["Expression matrix", "Sample1", "Sample2"],
            ["Gene1", 1.2, 2.3],
            ["Gene2", 3.4, 4.5],
        ])

        result = detect_data_structure(df)

        self.assertEqual(result.matrix_start_row, 1)
        self.assertEqual(result.matrix_start_col, 1)
        self.assertEqual(result.matrix_rows, 2)
        self.assertEqual(result.matrix_columns, 2)

    def test_trailing_annotation_excluded(self):
        df = pd.DataFrame([
            ["Gene", "Sample1", "Sample2"],
            ["Gene1", 1.2, 2.3],
            ["Gene2", 3.4, 4.5],
            ["Note: Values normalized", None, None],
        ])

        result = detect_data_structure(df)

        self.assertEqual(result.matrix_end_row, 3)
        self.assertEqual(result.matrix_rows, 2)


    def test_real_homepage_dataset(self):
        """Preserve the known structure of the homepage dataset."""
        from pathlib import Path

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
            na_filter=False
        )

        result = detect_data_structure(df)

        self.assertEqual(result.matrix_start_row, 7)
        self.assertEqual(result.matrix_start_col, 5)
        self.assertEqual(result.matrix_rows, 250)
        self.assertEqual(result.matrix_columns, 97)
        self.assertEqual(result.row_metadata_cols, [1, 2, 3, 4])
        self.assertEqual(
            result.column_metadata_rows,
            [1, 2, 3, 4, 5, 6]
        )
        self.assertEqual(result.numeric_cells, 24250)
        self.assertEqual(result.confidence, "high")

    def test_entirely_missing_final_feature(self):
        df = pd.DataFrame([
            ["Gene", "S1", "S2"],
            ["Gene1", 1.2, 2.3],
            ["Gene2", 3.4, 4.5],
            ["Gene3", "", ""],
        ])

        result = detect_data_structure(df)

        self.assertEqual(result.matrix_start_row, 1)
        self.assertEqual(result.matrix_end_row, 4)
        self.assertEqual(result.matrix_rows, 3)
        self.assertEqual(result.empty_cells, 2)

    def test_entirely_missing_final_sample(self):
        df = pd.DataFrame([
            ["Gene", "S1", "S2", "S3"],
            ["Gene1", 1.2, 2.3, ""],
            ["Gene2", 3.4, 4.5, ""],
        ])

        result = detect_data_structure(df)

        self.assertEqual(result.matrix_start_col, 1)
        self.assertEqual(result.matrix_end_col, 4)
        self.assertEqual(result.matrix_columns, 3)
        self.assertEqual(result.empty_cells, 2)

    def test_numeric_sample_metadata(self):
        df = pd.DataFrame([
            ["", "S1", "S2"],
            ["", 0, 24],
            ["Gene1", 1.2, 2.3],
            ["Gene2", 3.4, 4.5],
        ])

        result = detect_data_structure(df)

        self.assertEqual(result.matrix_start_row, 2)
        self.assertEqual(result.column_metadata_rows, [1])
        self.assertEqual(result.matrix_rows, 2)

    def test_numeric_feature_metadata(self):
        df = pd.DataFrame([
            ["", "", "S1", "S2"],
            ["Gene1", 20, 1.2, 2.3],
            ["Gene2", 30, 3.4, 4.5],
        ])

        result = detect_data_structure(df)

        self.assertEqual(result.matrix_start_col, 2)
        self.assertEqual(result.row_metadata_cols, [1])
        self.assertEqual(result.matrix_columns, 2)


if __name__ == "__main__":
    unittest.main()
