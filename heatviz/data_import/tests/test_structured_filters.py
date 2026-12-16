import unittest

import pandas as pd

from heatviz.data_import.clustergrammer_adapter import ClustergrammerInput
from heatviz.data_import.exceptions import DataImportError
from heatviz.data_import.structured_filters import (
    select_structured_genes,
    apply_structured_filters,
    extract_structured_node_metadata,
)


def make_prepared():

    rows = ["GENE_A", "GENE_A_dup2", "GENE_B", "GENE_C"]
    cols = ["S1", "S2", "S3", "S4"]

    matrix = pd.DataFrame(
        [
            [1.0, 1.0, 2.0, 4.0],
            [2.0, 2.0, 4.0, 8.0],
            [5.0, 5.0, 5.0, 5.0],
            [10.0, 10.0, 20.0, 20.0],
        ],
        index=rows,
        columns=cols,
    )

    meta_row = pd.DataFrame(
        {
            "Type": ["Kinase", "Kinase", "TF", "Not available"],
            "Tissue": ["Liver", "Brain", "Liver", "Liver"],
        },
        index=rows,
    )

    meta_col = pd.DataFrame(
        {
            "Group": ["Control", "Case", "Control", "Case"],
            "Batch": ["A", "A", "B", "B"],
        },
        index=cols,
    )

    originals = ["GENE_A", "GENE_A", "GENE_B", "GENE_C"]

    mapping = {
        "row": [
            {
                "position": i,
                "original": originals[i],
                "unique": rows[i],
            }
            for i in range(len(rows))
        ],
        "col": [
            {
                "position": i,
                "original": col,
                "unique": col,
            }
            for i, col in enumerate(cols)
        ],
    }

    return ClustergrammerInput(
        matrix_df=matrix,
        meta_row=meta_row,
        meta_col=meta_col,
        identifier_mapping=mapping,
        warnings=[],
        requires_review=False,
    )


class StructuredGeneSelectionTests(unittest.TestCase):

    def setUp(self):
        self.prepared = make_prepared()

    def test_original_id_selects_all_duplicates(self):

        result = select_structured_genes(
            self.prepared, ["GENE_A"]
        )

        self.assertEqual(
            list(result.matrix_df.index),
            ["GENE_A", "GENE_A_dup2"],
        )

        self.assertEqual(
            list(result.meta_row.index),
            list(result.matrix_df.index),
        )

    def test_unique_id_selects_only_one_row(self):

        result = select_structured_genes(
            self.prepared, ["GENE_A_dup2"]
        )

        self.assertEqual(
            list(result.matrix_df.index),
            ["GENE_A_dup2"],
        )

    def test_multiple_gene_ids_preserve_matrix_order(self):

        result = select_structured_genes(
            self.prepared, ["GENE_C", "GENE_A"]
        )

        self.assertEqual(
            list(result.matrix_df.index),
            ["GENE_A", "GENE_A_dup2", "GENE_C"],
        )

    def test_unmatched_gene_raises_error(self):

        with self.assertRaises(DataImportError):
            select_structured_genes(
                self.prepared, ["NOT_A_GENE"]
            )


class StructuredColumnFeatureSelectionTests(unittest.TestCase):

    def setUp(self):
        self.prepared = make_prepared()

    def test_select_column_feature_and_preserve_metadata(self):

        result = select_structured_genes(
            self.prepared,
            ["S2"],
            axis="col"
        )

        self.assertEqual(
            list(result.matrix_df.columns),
            ["S2"]
        )

        self.assertEqual(
            list(result.matrix_df.index),
            ["GENE_A", "GENE_A_dup2", "GENE_B", "GENE_C"]
        )

        self.assertEqual(
            list(result.meta_col.index),
            ["S2"]
        )

        self.assertEqual(
            result.meta_col.loc["S2", "Group"],
            "Case"
        )

    def test_unmatched_column_identifier_raises_error(self):

        with self.assertRaises(DataImportError):
            select_structured_genes(
                self.prepared,
                ["NOT_A_SAMPLE"],
                axis="col"
            )

    def test_invalid_feature_axis_raises_error(self):

        with self.assertRaises(DataImportError):
            select_structured_genes(
                self.prepared,
                ["S1"],
                axis="diagonal"
            )


class StructuredFilterTests(unittest.TestCase):

    def setUp(self):
        self.prepared = make_prepared()

    def test_gene_filter(self):

        result = apply_structured_filters(
            self.prepared,
            {
                "row": [
                    {
                        "type": "gene_filter",
                        "field": "type",
                        "value": "kinase",
                    }
                ]
            },
        )

        self.assertEqual(
            list(result.matrix_df.index),
            ["GENE_A", "GENE_A_dup2"],
        )

    def test_row_exclude_filter(self):

        result = apply_structured_filters(
            self.prepared,
            {
                "row": [
                    {
                        "type": "exclude_filter",
                        "field": "Type",
                        "value": "TF",
                    }
                ]
            },
        )

        self.assertEqual(
            list(result.matrix_df.index),
            ["GENE_A", "GENE_A_dup2", "GENE_C"],
        )

    def test_multi_exclude_uses_or_semantics(self):

        result = apply_structured_filters(
            self.prepared,
            {
                "row": [
                    {
                        "type": "multi_exclude",
                        "criteria": [
                            {"field": "Type", "value": "Kinase"},
                            {"field": "Tissue", "value": "Brain"},
                        ],
                    }
                ]
            },
        )

        self.assertEqual(
            list(result.matrix_df.index),
            ["GENE_B", "GENE_C"],
        )

    def test_variance_filter(self):

        result = apply_structured_filters(
            self.prepared,
            {
                "row": [
                    {"type": "variance", "top_n": 2}
                ]
            },
        )

        self.assertEqual(
            set(result.matrix_df.index),
            {"GENE_A_dup2", "GENE_C"},
        )

    def test_sample_filter(self):

        result = apply_structured_filters(
            self.prepared,
            {
                "col": [
                    {
                        "type": "sample_filter",
                        "field": "Group",
                        "value": "case",
                    }
                ]
            },
        )

        self.assertEqual(
            list(result.matrix_df.columns),
            ["S2", "S4"],
        )

    def test_column_exclude_filter(self):

        result = apply_structured_filters(
            self.prepared,
            {
                "col": [
                    {
                        "type": "exclude_filter",
                        "field": "Group",
                        "value": "Control",
                    }
                ]
            },
        )

        self.assertEqual(
            list(result.matrix_df.columns),
            ["S2", "S4"],
        )

    def test_column_multi_exclude(self):

        result = apply_structured_filters(
            self.prepared,
            {
                "col": [
                    {
                        "type": "multi_exclude",
                        "criteria": [
                            {"field": "Group", "value": "Control"},
                            {"field": "Batch", "value": "B"},
                        ],
                    }
                ]
            },
        )

        self.assertEqual(
            list(result.matrix_df.columns),
            ["S2"],
        )

    def test_combined_row_and_column_filters(self):

        result = apply_structured_filters(
            self.prepared,
            {
                "row": [
                    {
                        "type": "gene_filter",
                        "field": "Type",
                        "value": "Kinase",
                    }
                ],
                "col": [
                    {
                        "type": "sample_filter",
                        "field": "Group",
                        "value": "Case",
                    }
                ],
            },
        )

        self.assertEqual(
            list(result.matrix_df.index),
            ["GENE_A", "GENE_A_dup2"],
        )

        self.assertEqual(
            list(result.matrix_df.columns),
            ["S2", "S4"],
        )

        self.assertEqual(
            list(result.meta_row.index),
            list(result.matrix_df.index),
        )

        self.assertEqual(
            list(result.meta_col.index),
            list(result.matrix_df.columns),
        )

    def test_missing_metadata_is_not_a_selectable_category(self):

        with self.assertRaises(DataImportError):
            apply_structured_filters(
                self.prepared,
                {
                    "row": [
                        {
                            "type": "gene_filter",
                            "field": "Type",
                            "value": "Not available",
                        }
                    ]
                },
            )

    def test_empty_filter_result_raises_error(self):

        with self.assertRaises(DataImportError):
            apply_structured_filters(
                self.prepared,
                {
                    "row": [
                        {
                            "type": "gene_filter",
                            "field": "Type",
                            "value": "Nonexistent",
                        }
                    ]
                },
            )

    def test_source_matrix_is_not_modified(self):

        original = self.prepared.matrix_df.copy(deep=True)

        apply_structured_filters(
            self.prepared,
            {
                "row": [
                    {
                        "type": "gene_filter",
                        "field": "Type",
                        "value": "Kinase",
                    }
                ]
            },
        )

        pd.testing.assert_frame_equal(
            self.prepared.matrix_df,
            original,
        )

    def test_metadata_alignment_is_validated(self):

        broken = make_prepared()
        broken.meta_row = broken.meta_row.iloc[::-1]

        with self.assertRaises(DataImportError):
            apply_structured_filters(broken, {})


class StructuredMetadataExtractionTests(unittest.TestCase):

    def test_legacy_compatible_metadata_summary(self):

        result = extract_structured_node_metadata(
            make_prepared()
        )

        self.assertEqual(
            result["row"],
            {
                "Type": ["Kinase", "TF"],
                "Tissue": ["Brain", "Liver"],
            },
        )

        self.assertEqual(
            result["col"],
            {
                "Group": ["Case", "Control"],
                "Batch": ["A", "B"],
            },
        )


if __name__ == "__main__":
    unittest.main()
