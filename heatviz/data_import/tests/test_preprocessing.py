import tempfile
import unittest
from pathlib import Path

from heatviz.data_import.preprocessing import (
    preprocess_tabular_file,
)


class TestPreprocessing(unittest.TestCase):

    def preprocess_text(self, content, filename):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / filename
            path.write_text(content, encoding="utf-8")

            original_bytes = path.read_bytes()

            result = preprocess_tabular_file(
                str(path),
                filename
            )

            self.assertEqual(
                path.read_bytes(),
                original_bytes
            )

            return result

    def test_homepage_dataset(self):
        path = (
            Path(__file__).resolve().parents[2]
            / "sample_data"
            / "heatmap.tsv"
        )

        result = preprocess_tabular_file(
            str(path),
            "heatmap.tsv"
        )

        self.assertEqual(result.structure.matrix_rows, 250)
        self.assertEqual(result.structure.matrix_columns, 97)

        self.assertEqual(
            len(result.metadata.row_identifiers),
            250
        )

        self.assertEqual(
            len(result.metadata.column_identifiers),
            97
        )

        self.assertEqual(
            result.value_analysis.numeric_cells,
            24250
        )

        self.assertFalse(result.requires_review)

    def test_semicolon_csv(self):
        result = self.preprocess_text(
            "Gene;S1;S2\n"
            "0001;1.2;2.3\n"
            "0002;3.4;4.5\n",
            "expression.csv"
        )

        self.assertEqual(result.structure.matrix_rows, 2)
        self.assertEqual(result.structure.matrix_columns, 2)

        self.assertEqual(
            result.metadata.row_identifiers,
            ["0001", "0002"]
        )

        self.assertEqual(
            result.metadata.column_identifiers,
            ["S1", "S2"]
        )

        self.assertFalse(result.requires_review)

    def test_sparse_matrix_requires_review(self):
        result = self.preprocess_text(
            "Gene\tS1\tS2\n"
            "G1\t\tNA\n"
            "G2\t0\tN/A\n",
            "sparse.tsv"
        )

        self.assertEqual(
            result.value_analysis.missing_cells,
            3
        )

        self.assertEqual(
            result.value_analysis.numeric_cells,
            1
        )

        self.assertTrue(result.requires_review)

    def test_invalid_measurement_requires_review(self):
        result = self.preprocess_text(
            "Gene\tS1\tS2\n"
            "G1\t1.2\tinvalid\n"
            "G2\t3.4\t4.5\n",
            "invalid.tsv"
        )

        self.assertEqual(
            result.value_analysis.invalid_cells,
            1
        )

        self.assertTrue(result.requires_review)


if __name__ == "__main__":
    unittest.main()
