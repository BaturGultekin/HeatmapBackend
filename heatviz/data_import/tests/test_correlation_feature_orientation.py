"""Integration tests for structured correlation feature orientation."""

import tempfile
import uuid
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from django.test import SimpleTestCase
from rest_framework.test import APIRequestFactory

from heatviz import views
from heatviz.data_import.clustergrammer_adapter import ClustergrammerInput
from heatviz.data_import.session_storage import save_structured_session


GENES = ["GENE1", "GENE2", "GENE3"]
SAMPLES = ["S1", "S2", "S3", "S4", "S5"]

GENE_METADATA = {
    "pathway": ["PATHWAY_A", "PATHWAY_B", "PATHWAY_C"],
    "organism": ["human", "human", "human"],
}

SAMPLE_METADATA = {
    "condition": ["control", "control", "treated", "treated", "treated"],
    "batch": ["B1", "B1", "B2", "B2", "B3"],
}


def make_identifier_mapping(identifiers):
    return [
        {
            "position": position,
            "original": identifier,
            "unique": identifier,
        }
        for position, identifier in enumerate(identifiers)
    ]


def make_prepared_session(feature_axis="row"):

    matrix = pd.DataFrame(
        [
            [1, 2, 3, 4, 5],
            [2, 4, 6, 8, 10],
            [5, 4, 3, 2, 1],
        ],
        index=GENES,
        columns=SAMPLES,
        dtype=float,
    )

    gene_metadata = pd.DataFrame(
        GENE_METADATA,
        index=GENES,
    )

    sample_metadata = pd.DataFrame(
        SAMPLE_METADATA,
        index=SAMPLES,
    )

    row_mapping = make_identifier_mapping(GENES)
    column_mapping = make_identifier_mapping(SAMPLES)

    if feature_axis == "row":
        return ClustergrammerInput(
            matrix_df=matrix,
            meta_row=gene_metadata,
            meta_col=sample_metadata,
            identifier_mapping={
                "row": row_mapping,
                "col": column_mapping,
            },
        )

    if feature_axis == "col":
        return ClustergrammerInput(
            matrix_df=matrix.T.copy(),
            meta_row=sample_metadata.copy(),
            meta_col=gene_metadata.copy(),
            identifier_mapping={
                "row": column_mapping,
                "col": row_mapping,
            },
        )

    raise ValueError("feature_axis must be 'row' or 'col'.")


class CorrelationFeatureOrientationTests(SimpleTestCase):

    def setUp(self):
        self.factory = APIRequestFactory()

        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        upload_patch = patch.object(
            views,
            "UPLOAD_DIR",
            self.temp_dir.name,
        )
        upload_patch.start()
        self.addCleanup(upload_patch.stop)

        self.captured_matrices = []

    def fake_correlation(self, dataframe, filters):

        self.captured_matrices.append(dataframe.copy())

        edge = {
            "gene1": "GENE1",
            "gene2": "GENE2",
            "correlation": 0.99,
            "pValue": 0.001,
            "absCorrelation": 0.99,
            "sampleCount": 5,
        }

        return {
            "correlations": [edge],
            "totalCorrelations": 1,
            "totalSignificantFound": 1,
            "totalPairsComputed": 1,
            "computationTime": 0.01,
            "pairsPerSecond": 100,
            "sampleCorrelations": [edge],
        }

    def save_session(self, prepared):

        session_id = str(uuid.uuid4())

        prefix = str(
            Path(self.temp_dir.name) / session_id
        )

        save_structured_session(prepared, prefix)

        return session_id

    def post_correlation(self, session_id, feature_axis):

        payload = {
            "sessionId": session_id,
            "geneIds": ["GENE1", "GENE2"],
            "filters": {},
            "featureAxis": feature_axis,
        }

        request = self.factory.post(
            "/api/heatmapdata/network-correlation/",
            payload,
            format="json",
        )

        return views.correlation_network(request)

    def expected_feature_matrix(self):

        return pd.DataFrame(
            [
                [1, 2, 3, 4, 5],
                [2, 4, 6, 8, 10],
            ],
            index=["GENE1", "GENE2"],
            columns=SAMPLES,
            dtype=float,
        )

    def assert_feature_metadata(self, response):

        metadata = response.data["nodeMetadata"]

        self.assertEqual(
            metadata["GENE1"]["pathway"],
            "PATHWAY_A",
        )

        self.assertEqual(
            metadata["GENE2"]["pathway"],
            "PATHWAY_B",
        )

        self.assertEqual(
            metadata["GENE1"]["organism"],
            "human",
        )

    def test_row_feature_axis_uses_rows_and_preserves_metadata(self):

        prepared = make_prepared_session("row")
        session_id = self.save_session(prepared)

        with patch.object(
            views,
            "compute_correlation_matrix",
            side_effect=self.fake_correlation,
        ) as mock_compute:

            response = self.post_correlation(
                session_id,
                "row",
            )

        self.assertEqual(
            response.status_code,
            200,
            getattr(response, "data", None),
        )

        mock_compute.assert_called_once()

        pd.testing.assert_frame_equal(
            self.captured_matrices[0],
            self.expected_feature_matrix(),
        )

        self.assertEqual(response.data["featureAxis"], "row")

        self.assert_feature_metadata(response)

    def test_column_feature_axis_transposes_and_preserves_metadata(self):

        prepared = make_prepared_session("col")
        session_id = self.save_session(prepared)

        with patch.object(
            views,
            "compute_correlation_matrix",
            side_effect=self.fake_correlation,
        ) as mock_compute:

            response = self.post_correlation(
                session_id,
                "col",
            )

        self.assertEqual(
            response.status_code,
            200,
            getattr(response, "data", None),
        )

        mock_compute.assert_called_once()

        pd.testing.assert_frame_equal(
            self.captured_matrices[0],
            self.expected_feature_matrix(),
        )

        self.assertEqual(response.data["featureAxis"], "col")

        self.assert_feature_metadata(response)

    def test_column_axis_normalizes_whitespace_and_case(self):

        prepared = make_prepared_session("col")
        session_id = self.save_session(prepared)

        with patch.object(
            views,
            "compute_correlation_matrix",
            side_effect=self.fake_correlation,
        ):

            response = self.post_correlation(
                session_id,
                " COL ",
            )

        self.assertEqual(
            response.status_code,
            200,
            getattr(response, "data", None),
        )

        self.assertEqual(response.data["featureAxis"], "col")

        pd.testing.assert_frame_equal(
            self.captured_matrices[0],
            self.expected_feature_matrix(),
        )

    def test_row_and_column_orientations_produce_identical_inputs(self):

        row_session = self.save_session(
            make_prepared_session("row")
        )

        col_session = self.save_session(
            make_prepared_session("col")
        )

        with patch.object(
            views,
            "compute_correlation_matrix",
            side_effect=self.fake_correlation,
        ):

            row_response = self.post_correlation(
                row_session,
                "row",
            )

            col_response = self.post_correlation(
                col_session,
                "col",
            )

        self.assertEqual(row_response.status_code, 200)
        self.assertEqual(col_response.status_code, 200)

        self.assertEqual(len(self.captured_matrices), 2)

        pd.testing.assert_frame_equal(
            self.captured_matrices[0],
            self.captured_matrices[1],
        )

        self.assertEqual(
            row_response.data["nodeMetadata"],
            col_response.data["nodeMetadata"],
        )

    def test_column_feature_axis_is_rejected_for_legacy_session(self):

        session_id = str(uuid.uuid4())

        legacy_path = (
            Path(self.temp_dir.name) / f"{session_id}.tsv"
        )

        legacy_path.write_text(
            "Gene\tS1\tS2\nGENE1\t1\t2\nGENE2\t3\t4\n",
            encoding="utf-8",
        )

        with patch.object(
            views,
            "compute_correlation_matrix",
            side_effect=self.fake_correlation,
        ) as mock_compute:

            response = self.post_correlation(
                session_id,
                "col",
            )

        self.assertEqual(response.status_code, 400)

        self.assertEqual(
            response.data["code"],
            "UNSUPPORTED_FEATURE_AXIS",
        )

        mock_compute.assert_not_called()


if __name__ == "__main__":
    import unittest
    unittest.main()
