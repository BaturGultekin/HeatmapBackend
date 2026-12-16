import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from heatviz.data_import.preprocessing import preprocess_tabular_file
from heatviz.data_import.clustergrammer_adapter import (
    prepare_clustergrammer_input,
)
from heatviz.data_import.session_storage import (
    save_structured_session,
    load_structured_session,
)
from heatviz.data_import.exceptions import DataImportError


class TestStructuredSessionStorage(unittest.TestCase):

    def homepage_input(self):
        path = (
            Path(__file__).resolve().parents[2]
            / "sample_data"
            / "heatmap.tsv"
        )
        return prepare_clustergrammer_input(
            preprocess_tabular_file(str(path), path.name)
        )

    def test_homepage_round_trip(self):
        original = self.homepage_input()

        with tempfile.TemporaryDirectory() as directory:
            prefix = Path(directory) / "session123"
            save_structured_session(original, prefix)
            restored = load_structured_session(prefix)

            pd.testing.assert_frame_equal(
                original.matrix_df,
                restored.matrix_df
            )
            pd.testing.assert_frame_equal(
                original.meta_row,
                restored.meta_row
            )
            pd.testing.assert_frame_equal(
                original.meta_col,
                restored.meta_col
            )

            self.assertEqual(
                original.identifier_mapping,
                restored.identifier_mapping
            )
            self.assertEqual(
                original.requires_review,
                restored.requires_review
            )

    def test_duplicate_mapping_survives(self):
        original = self.homepage_input()

        original.identifier_mapping["row"][0]["original"] = (
            "Original duplicated gene"
        )

        with tempfile.TemporaryDirectory() as directory:
            prefix = Path(directory) / "session456"
            save_structured_session(original, prefix)
            restored = load_structured_session(prefix)

            self.assertEqual(
                restored.identifier_mapping["row"][0]["original"],
                "Original duplicated gene"
            )

    def test_corrupted_matrix_is_rejected(self):
        original = self.homepage_input()

        with tempfile.TemporaryDirectory() as directory:
            prefix = Path(directory) / "session789"
            npz_path, _ = save_structured_session(
                original, prefix
            )

            with open(npz_path, "ab") as handle:
                handle.write(b"corruption")

            with self.assertRaises(DataImportError) as context:
                load_structured_session(prefix)

            self.assertEqual(
                context.exception.code,
                "SESSION_INTEGRITY_ERROR"
            )


if __name__ == "__main__":
    unittest.main()
