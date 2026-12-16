import json
import os
import tempfile
from unittest.mock import Mock, patch

import pandas as pd
from django.test import SimpleTestCase
from rest_framework.test import APIClient

from heatviz import views


def make_legacy_matrix():
    """Create a small matrix using ClusterChirp's legacy format."""

    return pd.DataFrame(
        [
            ["Sex", "", "Sex: Male", "Sex: Female",
             "Sex: Male", "Sex: Female"],

            ["Race", "", "Race: Caucasian", "Race: Caucasian",
             "Race: Other", "Race: Caucasian"],

            ["Gene Type: Non-coding RNA", "Pathway: Immune",
             1, 2, 3, 4],

            ["Gene Type: Protein-coding", "Pathway: Immune",
             5, 6, 7, 8],

            ["Gene Type: Non-coding RNA", "Pathway: Metabolic",
             9, 10, 11, 12],

            ["Gene Type: Non-coding RNA", "Pathway: Immune",
             13, 14, 15, 16],
        ],
        columns=[
            "Metadata1", "Metadata2", "S1", "S2", "S3", "S4"
        ],
        index=[
            "meta_sex", "meta_race",
            "GENE_A", "GENE_B", "GENE_C", "GENE_D"
        ],
    )


class LegacyMixedAxisValidationTests(SimpleTestCase):

    def setUp(self):
        self.metadata = {
            "row": {
                "Gene Type": [
                    "Non-coding RNA", "Protein-coding"
                ],
                "Pathway": ["Immune", "Metabolic"],
            },
            "col": {
                "Sex": ["Male", "Female"],
                "Race": ["Caucasian", "Other"],
            },
        }

    def validate(self, action, filters, metadata=None):
        return views.validate_command_values(
            action,
            None,
            None,
            None,
            metadata if metadata is not None else self.metadata,
            filters=filters,
        )

    def test_multi_filter_accepts_mixed_axes(self):

        filters = [
            {"target": "Gene Type", "value": "Non-coding RNA"},
            {"target": "Sex", "value": "Male"},
        ]

        valid, error = self.validate("multi_filter", filters)

        self.assertTrue(valid, error)

    def test_multi_exclude_rejects_mixed_axes(self):

        filters = [
            {"target": "Gene Type", "value": "Non-coding RNA"},
            {"target": "Sex", "value": "Male"},
        ]

        valid, error = self.validate("multi_exclude", filters)

        self.assertFalse(valid)

    def test_multi_exclude_accepts_same_axis(self):

        filters = [
            {"target": "Sex", "value": "Male"},
            {"target": "Race", "value": "Caucasian"},
        ]

        valid, error = self.validate("multi_exclude", filters)

        self.assertTrue(valid, error)

    def test_ambiguous_metadata_is_rejected(self):

        metadata = {
            "row": {"Shared": ["A"]},
            "col": {"Shared": ["A"]},
        }

        filters = [{"target": "Shared", "value": "A"}]

        valid, error = self.validate(
            "multi_filter", filters, metadata
        )

        self.assertFalse(valid)

    def test_invalid_metadata_value_is_rejected(self):

        filters = [
            {"target": "Sex", "value": "Unknown"}
        ]

        valid, error = self.validate("multi_filter", filters)

        self.assertFalse(valid)

    def test_multi_filter_routes_to_physical_axes(self):

        filters = [
            {"target": "Gene Type", "value": "Non-coding RNA"},
            {"target": "Sex", "value": "Male"},
            {"target": "Race", "value": "Caucasian"},
        ]

        updated = views.update_filters_multi(
            {"row": [], "col": []},
            "multi_filter",
            filter_list=filters,
            metadata=self.metadata,
        )

        self.assertEqual(len(updated["row"]), 1)
        self.assertEqual(
            updated["row"][0]["type"], "gene_filter"
        )

        self.assertEqual(len(updated["col"]), 2)

        self.assertTrue(
            all(
                f["type"] == "sample_filter"
                for f in updated["col"]
            )
        )


class LegacyMixedAxisProductionFilterTests(SimpleTestCase):

    def setUp(self):
        self.df = make_legacy_matrix()
        self.original_df = self.df.copy(deep=True)

    def test_mixed_axis_filtering(self):

        filters = {
            "row": [
                {
                    "type": "gene_filter",
                    "field": "Gene Type",
                    "value": "Non-coding RNA",
                }
            ],
            "col": [
                {
                    "type": "sample_filter",
                    "field": "Sex",
                    "value": "Male",
                },
                {
                    "type": "sample_filter",
                    "field": "Race",
                    "value": "Caucasian",
                },
            ],
        }

        result = views.apply_filters(self.df, filters)

        self.assertEqual(
            result.index[2:].tolist(),
            ["GENE_A", "GENE_C", "GENE_D"],
        )

        self.assertEqual(
            result.columns[2:].tolist(),
            ["S1"],
        )

        self.assertEqual(
            result.iloc[2:, 2:].values.tolist(),
            [[1], [9], [13]],
        )

    def test_multiple_conditions_on_both_axes(self):

        filters = {
            "row": [
                {
                    "type": "gene_filter",
                    "field": "Gene Type",
                    "value": "Non-coding RNA",
                },
                {
                    "type": "gene_filter",
                    "field": "Pathway",
                    "value": "Immune",
                },
            ],
            "col": [
                {
                    "type": "sample_filter",
                    "field": "Sex",
                    "value": "Male",
                },
                {
                    "type": "sample_filter",
                    "field": "Race",
                    "value": "Caucasian",
                },
            ],
        }

        result = views.apply_filters(self.df, filters)

        self.assertEqual(
            result.index[2:].tolist(),
            ["GENE_A", "GENE_D"],
        )

        self.assertEqual(
            result.columns[2:].tolist(),
            ["S1"],
        )

        self.assertEqual(
            result.iloc[2:, 2:].values.tolist(),
            [[1], [13]],
        )

    def test_original_dataframe_is_not_modified(self):

        filters = {
            "row": [
                {
                    "type": "gene_filter",
                    "field": "Gene Type",
                    "value": "Non-coding RNA",
                }
            ],
            "col": [
                {
                    "type": "sample_filter",
                    "field": "Sex",
                    "value": "Male",
                }
            ],
        }

        views.apply_filters(self.df, filters)

        pd.testing.assert_frame_equal(
            self.df,
            self.original_df,
        )



class LegacyMixedAxisCommandExecutionTests(SimpleTestCase):

    def test_natural_language_command_filters_both_axes(self):

        session_id = "mixed-axis-integration"

        sample_ids = [
            "S1", "S2", "S3", "S4",
            "S5", "S6", "S7", "S8"
        ]

        sexes = [
            "Male", "Female", "Male", "Female",
            "Male", "Female", "Male", "Male"
        ]

        races = [
            "Caucasian", "Caucasian", "Other", "Other",
            "Caucasian", "Caucasian", "Caucasian", "Caucasian"
        ]

        # Reproduce the canonical ClusterChirp TSV structure:
        # 3 metadata columns, followed by sample columns.
        tsv_rows = [
            ["", "", ""] + sample_ids,
            ["", "", ""] + [f"Sex: {v}" for v in sexes],
            ["", "", ""] + [f"Race: {v}" for v in races],
        ]

        features = [
            (
                "GENE_A", "Non-coding RNA", "Immune",
                [1, 2, 3, 4, 5, 6, 7, 8]
            ),
            (
                "GENE_B", "Protein-coding", "Immune",
                [11, 12, 13, 14, 15, 16, 17, 18]
            ),
            (
                "GENE_C", "Non-coding RNA", "Metabolic",
                [21, 22, 23, 24, 25, 26, 27, 28]
            ),
            (
                "GENE_D", "Non-coding RNA", "Immune",
                [31, 32, 33, 34, 35, 36, 37, 38]
            ),
        ]

        for identifier, gene_type, pathway, values in features:
            tsv_rows.append([
                identifier,
                f"Gene Type: {gene_type}",
                f"Pathway: {pathway}",
                *values
            ])

        tsv_content = "\n".join(
            "\t".join(map(str, row))
            for row in tsv_rows
        ) + "\n"

        metadata = {
            "row": {
                "Gene Type": [
                    "Non-coding RNA",
                    "Protein-coding"
                ],
                "Pathway": ["Immune", "Metabolic"]
            },
            "col": {
                "Sex": ["Female", "Male"],
                "Race": ["Caucasian", "Other"]
            }
        }

        criteria = [
            {
                "target": "Gene Type",
                "value": "Non-coding RNA"
            },
            {
                "target": "Sex",
                "value": "Male"
            },
            {
                "target": "Race",
                "value": "Caucasian"
            }
        ]

        llm_result = {
            "action": "multi_filter",
            "target": "",
            "value": "",
            "filters": criteria
        }

        openai_response = Mock()
        openai_response.status_code = 200
        openai_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(llm_result)
                    }
                }
            ]
        }

        captured = {}

        def capture_cluster(dataframe, **kwargs):
            captured["dataframe"] = dataframe.copy(deep=True)
            captured["kwargs"] = kwargs

            return json.dumps({
                "row_nodes": [],
                "col_nodes": []
            })

        with tempfile.TemporaryDirectory() as upload_dir:

            tsv_path = os.path.join(
                upload_dir, f"{session_id}.tsv"
            )
            metadata_path = os.path.join(
                upload_dir, f"{session_id}_metadata.json"
            )

            with open(tsv_path, "w", encoding="utf-8") as handle:
                handle.write(tsv_content)

            with open(
                metadata_path, "w", encoding="utf-8"
            ) as handle:
                json.dump(metadata, handle)

            original_tsv = open(tsv_path, "rb").read()
            original_metadata = open(metadata_path, "rb").read()

            request_payload = {
                "session_id": session_id,
                "command": (
                    "Show non-coding RNA features "
                    "in male Caucasian samples."
                ),
                "current_state": {
                    "filters": {},
                    "commandHistory": [],
                    "transformation": {},
                    "clusterAxisChoice": "auto",
                    "homepage": False
                }
            }

            with (
                patch.object(views, "UPLOAD_DIR", upload_dir),
                patch.dict(
                    os.environ,
                    {"OPENAI_API_KEY": "test-integration-key"}
                ),
                patch.object(
                    views.requests,
                    "post",
                    return_value=openai_response
                ) as mock_openai,
                patch.object(
                    views,
                    "make_cluster",
                    side_effect=capture_cluster
                ) as mock_cluster
            ):

                client = APIClient()

                response = client.post(
                    "/api/heatmapdata/command/",
                    request_payload,
                    format="json"
                )

            data = response.json()

            # 1. HTTP execution succeeded.
            self.assertEqual(response.status_code, 200, data)

            # 2. The OpenAI request was actually made.
            mock_openai.assert_called_once()

            # 3. The command was interpreted correctly.
            self.assertEqual(data["action"], "multi_filter")

            # 4. All three original criteria survived validation.
            self.assertEqual(
                data["resolved_filters"],
                criteria
            )

            # 5. Filters were routed to their physical axes.
            updated = data["updated_filters"]

            self.assertEqual(len(updated["row"]), 1)
            self.assertEqual(len(updated["col"]), 2)

            self.assertEqual(
                updated["row"][0]["type"],
                "gene_filter"
            )

            self.assertEqual(
                {f["field"] for f in updated["col"]},
                {"Sex", "Race"}
            )

            self.assertTrue(
                all(
                    f["type"] == "sample_filter"
                    for f in updated["col"]
                )
            )

            # 6. The actual production filtering reached clustering.
            mock_cluster.assert_called_once()
            self.assertIn("dataframe", captured)

            filtered_df = captured["dataframe"]

            # Original TSV layout: 2 metadata rows, 3 metadata columns.
            selected_features = (
                filtered_df.iloc[2:, 0].tolist()
            )

            selected_samples = (
                filtered_df.columns[3:].tolist()
            )

            self.assertEqual(
                selected_features,
                ["GENE_A", "GENE_C", "GENE_D"]
            )

            self.assertEqual(
                selected_samples,
                ["S1", "S5", "S7", "S8"]
            )

            # 7. Clustering result was returned successfully.
            self.assertEqual(
                data["clustering_result"],
                {"row_nodes": [], "col_nodes": []}
            )

            # 8. Original session files were not modified.
            self.assertEqual(
                open(tsv_path, "rb").read(),
                original_tsv
            )

            self.assertEqual(
                open(metadata_path, "rb").read(),
                original_metadata
            )

            print(
                "\nPASS: Complete natural-language mixed-axis "
                "command execution."
            )
            print("Selected features:", selected_features)
            print("Selected samples:", selected_samples)


