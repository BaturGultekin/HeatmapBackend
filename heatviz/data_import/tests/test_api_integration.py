"""Integration tests for the v2.3.0 structured upload endpoints."""

import csv
import io
import json
import os
import tempfile
import uuid
from pathlib import Path
from unittest.mock import patch

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import SimpleTestCase
from rest_framework.test import APIRequestFactory

from heatviz import views
from heatviz.data_import.preprocessing import preprocess_tabular_file
from heatviz.data_import.session_storage import load_structured_session


SAMPLE = Path("heatviz/sample_data/heatmap.tsv")
ENDPOINT = "/api/heatmapdata/process/"


class StructuredUploadAPITests(SimpleTestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        upload_patch = patch.object(
            views, "UPLOAD_DIR", self.temp_dir.name
        )
        upload_patch.start()
        self.addCleanup(upload_patch.stop)

        flag_patch = patch.dict(
            os.environ, {"CLUSTERCHIRP_STRUCTURED_IMPORT": "1"}
        )
        flag_patch.start()
        self.addCleanup(flag_patch.stop)

        self.factory = APIRequestFactory()

    def upload(self, name, contents):
        uploaded = SimpleUploadedFile(
            name, contents,
            content_type="application/octet-stream"
        )
        request = self.factory.post(
            ENDPOINT, {"data": uploaded}, format="multipart"
        )
        response = views.process_data_view(request)
        return response, json.loads(response.content)

    def select_strategy(self, session_id, strategy="mean"):
        request = self.factory.post(
            ENDPOINT,
            {
                "session_id": session_id,
                "imputation_strategy": strategy
            },
            format="multipart"
        )
        response = views.process_data_view(request)
        return response, json.loads(response.content)

    def cleanup(self, session_id):
        request = self.factory.post(
            "/api/heatmapdata/cleanup/",
            {"session_id": session_id},
            format="json"
        )
        return views.cleanup_session(request)

    def rows(self):
        return list(csv.reader(
            io.StringIO(SAMPLE.read_text()),
            delimiter="\t"
        ))

    def encode_rows(self, rows, delimiter="\t"):
        output = io.StringIO()
        writer = csv.writer(output, delimiter=delimiter)
        writer.writerows(rows)
        return output.getvalue().encode("utf-8")

    def test_clean_tsv_upload_and_cleanup(self):
        with patch.object(
            views, "make_cluster",
            return_value=json.dumps({"row_nodes": []})
        ) as mock_cluster:
            response, data = self.upload(
                "heatmap.tsv", SAMPLE.read_bytes()
            )

        self.assertEqual(response.status_code, 200, data)
        self.assertFalse(data["has_missing_values"])
        self.assertIn("heatmap_data", data)
        self.assertEqual(
            data["global_3d_positions_status"], "disabled"
        )

        session_id = data["session_id"]
        prefix = Path(self.temp_dir.name) / session_id

        for suffix in (
            ".tsv", "_metadata.json",
            "_structured.npz", "_structured.json"
        ):
            self.assertTrue(
                Path(str(prefix) + suffix).exists(), suffix
            )

        prepared = load_structured_session(str(prefix))
        self.assertEqual(prepared.matrix_df.shape, (250, 97))
        self.assertEqual(prepared.meta_row.shape[1], 4)
        self.assertEqual(prepared.meta_col.shape[1], 6)

        self.assertIs(
            mock_cluster.call_args.kwargs["structured_import"]
            .__class__,
            prepared.__class__
        )

        cleanup_response = self.cleanup(session_id)
        self.assertEqual(cleanup_response.status_code, 200)

        for suffix in (
            ".tsv", "_metadata.json",
            "_structured.npz", "_structured.json"
        ):
            self.assertFalse(
                Path(str(prefix) + suffix).exists(), suffix
            )

    def test_missing_values_and_strategy_restore(self):
        sample_structure = preprocess_tabular_file(
            str(SAMPLE), SAMPLE.name
        ).structure

        rows = self.rows()
        r = sample_structure.matrix_start_row
        c = sample_structure.matrix_start_col
        rows[r][c] = "NA"

        with patch.object(views, "make_cluster") as mock_cluster:
            response, data = self.upload(
                "missing.tsv", self.encode_rows(rows)
            )
            mock_cluster.assert_not_called()

        self.assertEqual(response.status_code, 200, data)
        self.assertTrue(data["has_missing_values"])
        self.assertEqual(
            data["missing_value_summary"]["total_missing"], 1
        )
        self.assertEqual(
            data["missing_value_summary"]["total_genes"], 250
        )

        session_id = data["session_id"]

        with patch.object(
            views, "make_cluster",
            return_value=json.dumps({"row_nodes": []})
        ) as mock_cluster:
            response, result = self.select_strategy(
                session_id, "mean"
            )

        self.assertEqual(response.status_code, 200, result)
        self.assertIn("heatmap_data", result)

        kwargs = mock_cluster.call_args.kwargs
        self.assertEqual(kwargs["imputation_method"], "mean")
        self.assertIn("structured_import", kwargs)

        restored = kwargs["structured_import"]

        # The object passed to make_cluster must already be imputed.
        self.assertEqual(restored.matrix_df.shape, (250, 97))
        self.assertEqual(
            int(restored.matrix_df.isna().sum().sum()), 0
        )
        self.assertEqual(restored.meta_row.shape[1], 4)
        self.assertEqual(restored.meta_col.shape[1], 6)

        # Verify that the original uploaded session remains unchanged.
        from pathlib import Path
        from heatviz.data_import.session_storage import (
            load_structured_session,
        )
        import numpy as np

        session_prefix = str(
            Path(self.temp_dir.name) / session_id
        )

        original = load_structured_session(session_prefix)

        self.assertEqual(
            int(original.matrix_df.isna().sum().sum()), 1
        )

        # Verify that the separately persisted imputed session
        # contains no missing measurements.
        persisted_imputed = load_structured_session(
            session_prefix + "_imputed"
        )

        self.assertEqual(
            int(persisted_imputed.matrix_df.isna().sum().sum()), 0
        )

        # The matrix passed to clustering must match the persisted
        # imputed matrix.
        self.assertTrue(
            restored.matrix_df.equals(
                persisted_imputed.matrix_df
            )
        )

        # Imputation must not change any originally observed values.
        original_values = original.matrix_df.to_numpy(dtype=float)
        imputed_values = persisted_imputed.matrix_df.to_numpy(
            dtype=float
        )

        observed_mask = ~np.isnan(original_values)

        np.testing.assert_allclose(
            imputed_values[observed_mask],
            original_values[observed_mask],
            rtol=0,
            atol=1e-12
        )

    def test_csv_upload(self):
        csv_data = self.encode_rows(self.rows(), delimiter=",")

        with patch.object(
            views, "make_cluster",
            return_value=json.dumps({"row_nodes": []})
        ):
            response, data = self.upload("heatmap.csv", csv_data)

        self.assertEqual(response.status_code, 200, data)
        self.assertFalse(data["has_missing_values"])

        prefix = str(
            Path(self.temp_dir.name) / data["session_id"]
        )
        prepared = load_structured_session(prefix)
        self.assertEqual(prepared.matrix_df.shape, (250, 97))

    def test_xlsx_upload(self):
        from openpyxl import Workbook

        workbook = Workbook()
        sheet = workbook.active

        for row in self.rows():
            sheet.append(row)

        output = io.BytesIO()
        workbook.save(output)

        with patch.object(
            views, "make_cluster",
            return_value=json.dumps({"row_nodes": []})
        ):
            response, data = self.upload(
                "heatmap.xlsx", output.getvalue()
            )

        self.assertEqual(response.status_code, 200, data)

        prefix = str(
            Path(self.temp_dir.name) / data["session_id"]
        )
        prepared = load_structured_session(prefix)
        self.assertEqual(prepared.matrix_df.shape, (250, 97))

    def test_duplicate_identifiers_require_review(self):
        structure = preprocess_tabular_file(
            str(SAMPLE), SAMPLE.name
        ).structure

        rows = self.rows()
        r = structure.matrix_start_row
        identifier_col = structure.row_identifier_col

        rows[r + 1][identifier_col] = rows[r][identifier_col]

        response, data = self.upload(
            "duplicates.tsv", self.encode_rows(rows)
        )

        self.assertEqual(response.status_code, 422, data)
        self.assertEqual(
            data["error_code"], "IMPORT_REQUIRES_REVIEW"
        )
        self.assertTrue(data["import_preview"]["requires_review"])

    def test_legacy_clean_tsv_rejects_unsupported_strategy(self):
        session_id = str(uuid.uuid4())

        legacy_file = (
            Path(self.temp_dir.name) / f"{session_id}.tsv"
        )
        legacy_file.write_bytes(SAMPLE.read_bytes())

        response, result = self.select_strategy(
            session_id,
            "unsupported_method"
        )

        self.assertEqual(response.status_code, 400, result)

        state_path = (
            Path(self.temp_dir.name)
            / f"{session_id}_imputation.json"
        )

        self.assertFalse(state_path.exists())

    def test_legacy_strategy_migrates_to_persisted_structured_session(self):
        session_id = str(uuid.uuid4())

        legacy_file = (
            Path(self.temp_dir.name) / f"{session_id}.tsv"
        )
        legacy_file.write_bytes(SAMPLE.read_bytes())

        prefix = str(
            Path(self.temp_dir.name) / session_id
        )

        with patch.object(
            views, "make_cluster",
            return_value=json.dumps({"row_nodes": []})
        ) as mock_cluster:
            response, result = self.select_strategy(session_id)

        self.assertEqual(response.status_code, 200, result)

        cluster_kwargs = mock_cluster.call_args.kwargs

        # Heatmap must receive the structured imputed object.
        self.assertIn("structured_import", cluster_kwargs)
        self.assertTrue(
            cluster_kwargs["structured_is_imputed"]
        )
        self.assertNotIn("data", cluster_kwargs)

        # Original legacy TSV must remain available.
        self.assertTrue(legacy_file.is_file())

        # Both original and imputed structured sessions must exist.
        for suffix in (
            "_structured.npz",
            "_structured.json",
            "_imputed_structured.npz",
            "_imputed_structured.json",
        ):
            self.assertTrue(
                Path(prefix + suffix).is_file(),
                f"Missing session file: {suffix}",
            )

        # The imputation state must be completed.
        state_path = Path(prefix + "_imputation.json")
        self.assertTrue(state_path.is_file())

        state = json.loads(state_path.read_text())

        self.assertEqual(state["status"], "completed")
        self.assertEqual(
            state["strategy"],
            cluster_kwargs["imputation_method"],
        )

        # Correlation must retrieve the exact same measurements
        # that were supplied to the heatmap.
        from heatviz.data_import.session_storage import (
            load_correlation_session,
        )

        persisted, source = load_correlation_session(prefix)

        self.assertEqual(source, "imputed")

        self.assertTrue(
            persisted.matrix_df.equals(
                cluster_kwargs["structured_import"].matrix_df
            ),
            "Heatmap and correlation measurements differ.",
        )


    def test_imputed_measurement_is_in_exported_heatmap(self):
        import contextlib
        import numpy as np

        structure = preprocess_tabular_file(
            str(SAMPLE), SAMPLE.name
        ).structure

        rows = self.rows()
        rows[structure.matrix_start_row][structure.matrix_start_col] = "NA"

        response, data = self.upload(
            "missing_real.tsv", self.encode_rows(rows)
        )
        self.assertEqual(response.status_code, 200, data)
        self.assertTrue(data["has_missing_values"])

        session_id = data["session_id"]
        prefix = str(Path(self.temp_dir.name) / session_id)

        original = load_structured_session(prefix)
        self.assertTrue(np.isnan(original.matrix_df.iat[0, 0]))

        with contextlib.redirect_stdout(io.StringIO()):
            response, result = self.select_strategy(
                session_id, "mean"
            )

        self.assertEqual(response.status_code, 200, result)
        heatmap = result["heatmap_data"]

        self.assertEqual(len(heatmap["row_nodes"]), 250)
        self.assertEqual(len(heatmap["col_nodes"]), 97)

        self.assertIn("cat-0", heatmap["row_nodes"][0])
        self.assertIn("cat-0", heatmap["col_nodes"][0])

        exported = heatmap["mat"]

        self.assertEqual(len(exported), 250)
        self.assertEqual(len(exported[0]), 97)

        self.assertTrue(all(
            value is not None
            for row in exported
            for value in row
        ))

        # Mean-imputing a row with its own mean, followed by
        # row-wise Z-scoring, gives approximately zero.
        self.assertAlmostEqual(
            float(exported[0][0]), 0.0, places=2
        )

        # The canonical structured session remains untouched.
        restored = load_structured_session(prefix)
        self.assertTrue(np.isnan(restored.matrix_df.iat[0, 0]))

    def test_cleanup_deletes_original_and_imputed_sessions(self):
        from heatviz.data_import.session_storage import (
            save_structured_session,
        )

        # Create a real structured upload.
        with patch.object(
            views,
            "make_cluster",
            return_value=json.dumps({"row_nodes": []})
        ):
            response, data = self.upload(
                "heatmap.tsv", SAMPLE.read_bytes()
            )

        self.assertEqual(response.status_code, 200, data)

        session_id = data["session_id"]
        prefix = Path(self.temp_dir.name) / session_id

        # Load the original structured session.
        original = load_structured_session(str(prefix))

        # Persist a separate imputed session using the same
        # naming convention as the production implementation.
        imputed_prefix = str(prefix) + "_imputed"

        save_structured_session(
            original,
            imputed_prefix
        )

        # Both original and imputed files must exist.
        suffixes = (
            ".tsv",
            "_metadata.json",
            "_structured.npz",
            "_structured.json",
            "_imputed_structured.npz",
            "_imputed_structured.json",
        )

        for suffix in suffixes:
            self.assertTrue(
                Path(str(prefix) + suffix).exists(),
                f"Expected session file to exist: {suffix}"
            )

        # Clean up the complete session.
        cleanup_response = self.cleanup(session_id)

        self.assertEqual(cleanup_response.status_code, 200)

        deleted = set(
            cleanup_response.data.get("files_deleted", [])
        )

        expected_deleted = {
            f"{session_id}{suffix}"
            for suffix in suffixes
        }

        self.assertTrue(
            expected_deleted.issubset(deleted),
            f"Missing deleted files: {expected_deleted - deleted}"
        )

        # Verify that none of the six files remain.
        for suffix in suffixes:
            self.assertFalse(
                Path(str(prefix) + suffix).exists(),
                f"File was not deleted: {suffix}"
            )

    def test_invalid_session_id_rejected(self):
        response, _ = self.select_strategy("../unsafe")
        self.assertEqual(response.status_code, 400)

        cleanup_response = self.cleanup("../unsafe")
        self.assertEqual(cleanup_response.status_code, 400)
