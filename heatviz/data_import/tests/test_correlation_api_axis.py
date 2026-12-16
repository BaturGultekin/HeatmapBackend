"""API regression tests for explicit correlation feature axes."""

import tempfile
import uuid
from unittest.mock import patch

from django.test import SimpleTestCase
from rest_framework.test import APIRequestFactory

from heatviz import views


_MISSING = object()


class CorrelationNetworkFeatureAxisAPITests(SimpleTestCase):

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

    def post_correlation(self, feature_axis=_MISSING):

        payload = {
            "sessionId": str(uuid.uuid4()),
            "geneIds": ["GENE1"],
            "filters": {},
        }

        if feature_axis is not _MISSING:
            payload["featureAxis"] = feature_axis

        request = self.factory.post(
            "/api/heatmapdata/network-correlation/",
            payload,
            format="json",
        )

        return views.correlation_network(request)

    def assert_axis_error(self, feature_axis, expected_code):

        response = self.post_correlation(feature_axis)

        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.data["code"],
            expected_code,
        )

    def test_missing_feature_axis_is_rejected(self):

        response = self.post_correlation()

        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.data["code"],
            "MISSING_FEATURE_AXIS",
        )

    def test_null_feature_axis_is_rejected(self):

        self.assert_axis_error(
            None,
            "MISSING_FEATURE_AXIS",
        )

    def test_empty_feature_axis_is_rejected(self):

        self.assert_axis_error(
            "",
            "INVALID_FEATURE_AXIS",
        )

    def test_invalid_feature_axis_is_rejected(self):

        invalid_values = [
            "column",
            "sample",
            "unknown",
            123,
            [],
            {},
        ]

        for value in invalid_values:

            with self.subTest(feature_axis=value):

                self.assert_axis_error(
                    value,
                    "INVALID_FEATURE_AXIS",
                )

    def test_row_feature_axis_passes_validation(self):

        response = self.post_correlation("row")

        # The temporary session directory is intentionally empty.
        # Reaching this 404 confirms that axis validation passed.
        self.assertEqual(response.status_code, 404)
        self.assertEqual(
            response.data["error"],
            "Session data not found.",
        )

    def test_column_feature_axis_is_rejected_for_legacy_session(self):

        response = self.post_correlation("col")

        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.data["code"],
            "UNSUPPORTED_FEATURE_AXIS",
        )

    def test_axis_whitespace_and_case_are_normalized(self):

        response = self.post_correlation(" COL ")

        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.data["code"],
            "UNSUPPORTED_FEATURE_AXIS",
        )
