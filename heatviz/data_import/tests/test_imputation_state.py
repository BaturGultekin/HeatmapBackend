"""Regression tests for selected-imputation session state."""

import json
import tempfile
import unittest
import uuid
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from types import SimpleNamespace
from rest_framework.test import APIRequestFactory

from heatviz import views
from heatviz.data_import.clustergrammer_adapter import ClustergrammerInput
from heatviz.data_import.exceptions import DataImportError
from heatviz.data_import.imputation import impute_structured_input
from heatviz.data_import.session_storage import (
    load_correlation_session,
    load_structured_session,
    save_imputation_state,
    save_structured_session,
)


def make_prepared(missing=False):
    row_ids = ["GENE_A", "GENE_B"]
    column_ids = ["SAMPLE_1", "SAMPLE_2"]
    second_row_second_value = np.nan if missing else 4.0

    matrix = pd.DataFrame(
        [[1.0, 2.0], [3.0, second_row_second_value]],
        index=row_ids,
        columns=column_ids,
    )
    meta_row = pd.DataFrame({"Group": ["A", "B"]}, index=row_ids)
    meta_col = pd.DataFrame(
        {"Condition": ["Control", "Case"]}, index=column_ids
    )

    mapping = {
        "row": [
            {"position": 0, "original": "GENE_A", "unique": "GENE_A"},
            {"position": 1, "original": "GENE_B", "unique": "GENE_B"},
        ],
        "col": [
            {"position": 0, "original": "SAMPLE_1", "unique": "SAMPLE_1"},
            {"position": 1, "original": "SAMPLE_2", "unique": "SAMPLE_2"},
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


class ImputationStateTests(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        # Keep the handler's upload directory aligned with this test's
        # temporary session directory.
        self.upload_dir_patcher = patch.object(
            views, "UPLOAD_DIR", self.temp_dir.name
        )
        self.upload_dir_patcher.start()
        self.addCleanup(self.upload_dir_patcher.stop)

        self.session_id = str(uuid.uuid4())
        self.prefix = str(Path(self.temp_dir.name) / self.session_id)

    def test_unsupported_strategy_rejected_without_missing_values(self):
        prepared = make_prepared(missing=False)

        with self.assertRaises(DataImportError) as caught:
            impute_structured_input(
                prepared,
                method="unsupported_method"
            )

        self.assertEqual(
            caught.exception.code,
            "INVALID_IMPUTATION_METHOD"
        )

    def test_complete_original_session_is_used_without_selected_strategy(self):
        original = make_prepared(missing=False)
        save_structured_session(original, self.prefix)
        prepared, source = load_correlation_session(self.prefix)
        self.assertEqual(source, "original")
        pd.testing.assert_frame_equal(prepared.matrix_df, original.matrix_df)

    def test_original_session_with_missing_values_requires_imputation(self):
        save_structured_session(make_prepared(missing=True), self.prefix)
        with self.assertRaises(DataImportError) as caught:
            load_correlation_session(self.prefix)
        self.assertEqual(caught.exception.code, "IMPUTATION_REQUIRED")

    def test_completed_selected_imputation_uses_persisted_imputed_session(self):
        imputed = make_prepared(missing=False)
        save_structured_session(imputed, self.prefix + "_imputed")
        save_imputation_state(self.prefix, "mean", status="completed")
        prepared, source = load_correlation_session(self.prefix)
        self.assertEqual(source, "imputed")
        self.assertFalse(prepared.matrix_df.isna().any().any())
        pd.testing.assert_frame_equal(prepared.matrix_df, imputed.matrix_df)

    def test_processing_state_blocks_correlation(self):
        save_structured_session(
            make_prepared(missing=False), self.prefix + "_imputed"
        )
        save_imputation_state(self.prefix, "mean", status="processing")
        with self.assertRaises(DataImportError) as caught:
            load_correlation_session(self.prefix)
        self.assertEqual(caught.exception.code, "IMPUTATION_NOT_READY")

    def test_completed_state_without_imputed_files_fails_closed(self):
        save_imputation_state(self.prefix, "mean", status="completed")
        with self.assertRaises(DataImportError) as caught:
            load_correlation_session(self.prefix)
        self.assertEqual(caught.exception.code, "IMPUTED_SESSION_MISSING")

    def test_partial_imputed_sidecars_fail_closed_without_marker(self):
        Path(self.prefix + "_imputed_structured.json").write_text(
            "{}", encoding="utf-8"
        )
        with self.assertRaises(DataImportError) as caught:
            load_correlation_session(self.prefix)
        self.assertEqual(caught.exception.code, "IMPUTED_SESSION_INCOMPLETE")

    def test_complete_pre_marker_imputed_session_remains_compatible(self):
        imputed = make_prepared(missing=False)
        save_structured_session(imputed, self.prefix + "_imputed")
        prepared, source = load_correlation_session(self.prefix)
        self.assertEqual(source, "imputed")
        pd.testing.assert_frame_equal(prepared.matrix_df, imputed.matrix_df)

    def test_strategy_handler_persists_completed_state(self):
        save_structured_session(make_prepared(missing=True), self.prefix)
        request = SimpleNamespace(
            data={
                "session_id": self.session_id,
                "imputation_strategy": "mean",
            }
        )

        with patch.object(views, "UPLOAD_DIR", self.temp_dir.name):
            with patch.object(
                views,
                "make_cluster",
                return_value=json.dumps({"row_nodes": [], "col_nodes": []}),
            ) as mock_cluster:
                response = views.handle_strategy_processing(request)

        self.assertEqual(response.status_code, 200)
        self.assertTrue(mock_cluster.call_args.kwargs["structured_is_imputed"])

        state_path = Path(self.prefix + "_imputation.json")
        self.assertTrue(state_path.is_file())
        state = json.loads(state_path.read_text(encoding="utf-8"))
        self.assertEqual(state["status"], "completed")
        self.assertEqual(state["strategy"], "mean")

        prepared, source = load_correlation_session(self.prefix)
        self.assertEqual(source, "imputed")
        self.assertFalse(prepared.matrix_df.isna().any().any())

    def test_retry_after_failed_imputation_uses_original_session(self):
        original = make_prepared(missing=True)
        imputed = make_prepared(missing=False)

        save_structured_session(original, self.prefix)
        observed_inputs = []

        def fail_once_then_succeed(prepared, method="auto", **kwargs):
            observed_inputs.append(
                (prepared.matrix_df.copy(deep=True), method)
            )

            if len(observed_inputs) == 1:
                raise RuntimeError("Simulated imputation failure")

            return imputed

        with patch(
            "heatviz.data_import.imputation.impute_structured_input",
            side_effect=fail_once_then_succeed,
        ) as mock_impute:
            with patch.object(
                views,
                "make_cluster",
                return_value=json.dumps({
                    "row_nodes": [],
                    "col_nodes": [],
                }),
            ) as mock_cluster:

                first_response = views.handle_strategy_processing(
                    SimpleNamespace(data={
                        "session_id": self.session_id,
                        "imputation_strategy": "mean",
                    })
                )

                self.assertEqual(first_response.status_code, 500)

                state_path = Path(self.prefix + "_imputation.json")
                first_state = json.loads(
                    state_path.read_text(encoding="utf-8")
                )
                self.assertEqual(first_state["status"], "processing")

                # A failed attempt must not expose stale measurements.
                with self.assertRaises(DataImportError) as caught:
                    load_correlation_session(self.prefix)

                self.assertEqual(
                    caught.exception.code,
                    "IMPUTATION_NOT_READY",
                )

                # Retry with a different strategy.
                second_response = views.handle_strategy_processing(
                    SimpleNamespace(data={
                        "session_id": self.session_id,
                        "imputation_strategy": "median",
                    })
                )

        self.assertEqual(second_response.status_code, 200)
        self.assertEqual(mock_impute.call_count, 2)
        self.assertEqual(mock_cluster.call_count, 1)

        self.assertEqual(
            [method for _, method in observed_inputs],
            ["mean", "median"],
        )

        # Both attempts must receive the original measurements.
        for observed_matrix, _ in observed_inputs:
            pd.testing.assert_frame_equal(
                observed_matrix,
                original.matrix_df,
            )

        persisted, source = load_correlation_session(self.prefix)

        self.assertEqual(source, "imputed")
        pd.testing.assert_frame_equal(
            persisted.matrix_df,
            imputed.matrix_df,
        )

        final_state = json.loads(
            state_path.read_text(encoding="utf-8")
        )
        self.assertEqual(final_state["status"], "completed")
        self.assertEqual(final_state["strategy"], "median")


    def test_strategy_switching_restarts_from_original_measurements(self):
        original = make_prepared(missing=True)
        save_structured_session(original, self.prefix)

        observed_inputs = []

        def controlled_imputation(prepared, method="auto", **kwargs):
            observed_inputs.append(
                (prepared.matrix_df.copy(deep=True), method)
            )

            working_matrix = prepared.matrix_df.copy(deep=True)

            if method == "mean":
                working_matrix.iat[1, 1] = 3.5
            elif method == "median":
                working_matrix.iat[1, 1] = 4.5
            else:
                raise AssertionError(f"Unexpected method: {method}")

            return replace(
                prepared,
                matrix_df=working_matrix,
            )

        with patch(
            "heatviz.data_import.imputation.impute_structured_input",
            side_effect=controlled_imputation,
        ) as mock_impute:
            with patch.object(
                views,
                "make_cluster",
                return_value=json.dumps({
                    "row_nodes": [],
                    "col_nodes": [],
                }),
            ) as mock_cluster:

                mean_response = views.handle_strategy_processing(
                    SimpleNamespace(data={
                        "session_id": self.session_id,
                        "imputation_strategy": "mean",
                    })
                )

                median_response = views.handle_strategy_processing(
                    SimpleNamespace(data={
                        "session_id": self.session_id,
                        "imputation_strategy": "median",
                    })
                )

        self.assertEqual(mean_response.status_code, 200)
        self.assertEqual(median_response.status_code, 200)

        self.assertEqual(mock_impute.call_count, 2)
        self.assertEqual(mock_cluster.call_count, 2)

        self.assertEqual(
            [method for _, method in observed_inputs],
            ["mean", "median"],
        )

        # Both strategies must start from the same original matrix.
        for observed_matrix, _ in observed_inputs:
            pd.testing.assert_frame_equal(
                observed_matrix,
                original.matrix_df,
            )

        # Confirm that the two clustering calls received different
        # imputed results.
        mean_input = mock_cluster.call_args_list[0].kwargs[
            "structured_import"
        ]
        median_input = mock_cluster.call_args_list[1].kwargs[
            "structured_import"
        ]

        self.assertAlmostEqual(
            mean_input.matrix_df.iat[1, 1],
            3.5,
        )
        self.assertAlmostEqual(
            median_input.matrix_df.iat[1, 1],
            4.5,
        )

        # The original persisted measurements must remain unchanged.
        persisted_original = load_structured_session(self.prefix)

        self.assertTrue(
            pd.isna(persisted_original.matrix_df.iat[1, 1])
        )

        # The active correlation session must use the latest strategy.
        persisted, source = load_correlation_session(self.prefix)

        self.assertEqual(source, "imputed")
        self.assertAlmostEqual(
            persisted.matrix_df.iat[1, 1],
            4.5,
        )

        state_path = Path(self.prefix + "_imputation.json")
        state = json.loads(state_path.read_text(encoding="utf-8"))

        self.assertEqual(state["status"], "completed")
        self.assertEqual(state["strategy"], "median")


    def test_cleanup_removes_imputation_state_marker(self):
        save_imputation_state(self.prefix, "mean", status="completed")
        state_path = Path(self.prefix + "_imputation.json")
        self.assertTrue(state_path.is_file())

        factory = APIRequestFactory()
        request = factory.post(
            "/api/heatmapdata/cleanup/",
            {"session_id": self.session_id},
            format="json",
        )
        with patch.object(views, "UPLOAD_DIR", self.temp_dir.name):
            response = views.cleanup_session(request)

        self.assertEqual(response.status_code, 200)
        self.assertFalse(state_path.exists())
        self.assertIn(
            self.session_id + "_imputation.json",
            response.data.get("files_deleted", []),
        )
