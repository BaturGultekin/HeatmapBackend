import unittest

from heatviz.data_import.axis_resolution import resolve_feature_axis


class FeatureAxisResolutionTests(unittest.TestCase):

    def test_explicit_row_override(self):
        result = resolve_feature_axis(
            metadata={},
            cluster_axis_choice="row",
        )
        self.assertEqual(result["feature_axis"], "row")
        self.assertFalse(result["requires_confirmation"])
        self.assertEqual(result["method"], "user_override")

    def test_explicit_column_override(self):
        result = resolve_feature_axis(
            metadata={},
            cluster_axis_choice="col",
        )
        self.assertEqual(result["feature_axis"], "col")
        self.assertFalse(result["requires_confirmation"])
        self.assertEqual(result["method"], "user_override")

    def test_homepage_defaults_to_rows(self):
        result = resolve_feature_axis(
            metadata={},
            cluster_axis_choice="auto",
            homepage=True,
        )
        self.assertEqual(result["feature_axis"], "row")
        self.assertFalse(result["requires_confirmation"])
        self.assertEqual(result["method"], "homepage_default")

    def test_column_metadata_resolves_row_features(self):
        result = resolve_feature_axis(
            metadata={
                "row": {},
                "col": {"condition": ["control", "treated"]},
            }
        )
        self.assertEqual(result["feature_axis"], "row")
        self.assertEqual(result["sample_axis"], "col")
        self.assertFalse(result["requires_confirmation"])

    def test_row_metadata_resolves_column_features(self):
        result = resolve_feature_axis(
            metadata={
                "row": {"condition": ["control", "treated"]},
                "col": {},
            }
        )
        self.assertEqual(result["feature_axis"], "col")
        self.assertEqual(result["sample_axis"], "row")
        self.assertFalse(result["requires_confirmation"])

    def test_metadata_on_both_axes_requires_confirmation(self):
        result = resolve_feature_axis(
            metadata={
                "row": {"annotation": ["A"]},
                "col": {"condition": ["control"]},
            }
        )
        self.assertIsNone(result["feature_axis"])
        self.assertTrue(result["requires_confirmation"])

    def test_missing_metadata_requires_confirmation(self):
        result = resolve_feature_axis(
            metadata={},
        )
        self.assertIsNone(result["feature_axis"])
        self.assertTrue(result["requires_confirmation"])


if __name__ == "__main__":
    unittest.main()
