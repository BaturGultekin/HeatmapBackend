import unittest
from pathlib import Path

import pandas as pd

from heatviz.data_import.structural_detection import (
    detect_data_structure,
)
from heatviz.data_import.metadata_parser import parse_metadata


class TestMetadataParser(unittest.TestCase):

    def parse(self, rows):
        df = pd.DataFrame(rows)
        structure = detect_data_structure(df)
        return parse_metadata(df, structure)

    def test_dual_axis_metadata(self):
        result = self.parse([
            ["", "", "S1", "S2"],
            ["", "", "Condition: A", "Condition: B"],
            ["G1", "Class: X", 1.2, 2.3],
            ["G2", "Class: Y", 3.4, 4.5],
        ])

        self.assertEqual(
            result.row_identifiers, ["G1", "G2"]
        )
        self.assertEqual(
            result.column_identifiers, ["S1", "S2"]
        )
        self.assertEqual(
            result.row_metadata["Class"], ["X", "Y"]
        )
        self.assertEqual(
            result.column_metadata["Condition"], ["A", "B"]
        )
        self.assertEqual(
            result.legacy_metadata,
            {
                "row": {"Class": ["X", "Y"]},
                "col": {"Condition": ["A", "B"]}
            }
        )

    def test_numeric_metadata_without_prefix(self):
        sample_result = self.parse([
            ["", "S1", "S2"],
            ["", 0, 24],
            ["G1", 1.2, 2.3],
            ["G2", 3.4, 4.5],
        ])

        self.assertEqual(
            sample_result.column_metadata[
                "Column metadata 2"
            ],
            ["0", "24"]
        )

        feature_result = self.parse([
            ["", "", "S1", "S2"],
            ["G1", 20, 1.2, 2.3],
            ["G2", 30, 3.4, 4.5],
        ])

        self.assertEqual(
            feature_result.row_metadata[
                "Row metadata 2"
            ],
            ["20", "30"]
        )

    def test_missing_metadata_preserves_alignment(self):
        result = self.parse([
            ["", "", "S1", "S2"],
            ["", "", "Condition: A", ""],
            ["G1", "Class: X", 1.2, 2.3],
            ["G2", "", 3.4, 4.5],
        ])

        self.assertEqual(
            result.row_metadata["Class"], ["X", None]
        )
        self.assertEqual(
            result.column_metadata["Condition"],
            ["A", None]
        )

    def test_no_metadata(self):
        result = self.parse([
            ["Gene", "S1", "S2"],
            ["G1", 1.2, 2.3],
            ["G2", 3.4, 4.5],
        ])

        self.assertEqual(result.row_metadata, {})
        self.assertEqual(result.column_metadata, {})
        self.assertEqual(
            result.legacy_metadata,
            {"row": {}, "col": {}}
        )

    def test_duplicate_identifiers_reported(self):
        result = self.parse([
            ["Gene", "S1", "S2"],
            ["G1", 1.2, 2.3],
            ["G1", 3.4, 4.5],
        ])

        self.assertEqual(
            result.row_identifiers, ["G1", "G1"]
        )
        self.assertTrue(
            any("Duplicate row identifiers" in warning
                for warning in result.warnings)
        )

    def test_real_homepage_metadata(self):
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
        result = parse_metadata(df, structure)

        self.assertEqual(len(result.row_identifiers), 250)
        self.assertEqual(len(result.column_identifiers), 97)

        self.assertEqual(result.row_identifiers[0], "A2M")
        self.assertEqual(
            result.column_identifiers[0], "C3L-00081-A"
        )

        self.assertEqual(
            set(result.legacy_metadata["row"]),
            {
                "Molecular Function",
                "Biological Process",
                "Cellular Component",
                "Gene Type",
            }
        )

        self.assertEqual(
            set(result.legacy_metadata["col"]),
            {
                "PatientId",
                "Timepoint",
                "Sex",
                "Race",
                "Histology",
                "Survival",
            }
        )


if __name__ == "__main__":
    unittest.main()
