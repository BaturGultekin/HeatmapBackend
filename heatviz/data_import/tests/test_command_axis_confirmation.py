"""API regression tests for biological feature-axis confirmation."""

import json
import os
import tempfile
import uuid

from pathlib import Path
from unittest.mock import Mock, patch

from django.test import SimpleTestCase
from rest_framework.test import APIRequestFactory

from heatviz import views


class CommandAxisConfirmationAPITests(SimpleTestCase):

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

        env_patch = patch.dict(
            os.environ,
            {"OPENAI_API_KEY": "test-key"},
        )
        env_patch.start()
        self.addCleanup(env_patch.stop)

    def create_session(self):
        session_id = str(uuid.uuid4())

        path = Path(self.temp_dir.name) / f"{session_id}.tsv"

        path.write_text(
            "Gene\tS1\tS2\n"
            "Metadata\tmeta1\tmeta2\n"
            "GENE1\t1\t2\n"
            "GENE2\t3\t4\n",
            encoding="utf-8",
        )

        return session_id

    def fake_openai_response(self, action, target="", value=""):

        response = Mock()
        response.status_code = 200
        response.text = ""

        response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps({
                            "action": action,
                            "target": target,
                            "value": value,
                        })
                    }
                }
            ]
        }

        return response

    def execute_command(
        self,
        action,
        target,
        value,
        feature_axis=None,
        ambiguous=False,
        command="test command",
    ):

        session_id = self.create_session()

        current_state = {
            "filters": {},
            "commandHistory": [],
            "transformation": {
                "axis": "row",
                "reZscoreFilteredSubset": False,
            },
            "clusterAxisChoice": "auto",
            "homepage": False,
        }

        request = self.factory.post(
            "/api/heatmapdata/command/",
            {
                "session_id": session_id,
                "command": command,
                "current_state": current_state,
            },
            format="json",
        )

        resolution = {
            "feature_axis": feature_axis,
            "method": "ambiguous" if ambiguous else "explicit",
            "requires_confirmation": ambiguous,
        }

        fake_response = self.fake_openai_response(
            action,
            target,
            value,
        )

        with (
            patch.object(
                views,
                "resolve_feature_axis",
                return_value=resolution,
            ),
            patch.object(
                views.requests,
                "post",
                return_value=fake_response,
            ),
        ):
            return views.command_execution(request)

    def test_ambiguous_search_requires_confirmation(self):

        response = self.execute_command(
            action="search",
            target="",
            value="GENE1",
            ambiguous=True,
            command="find GENE1",
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.data["code"],
            "AXIS_CONFIRMATION_REQUIRED",
        )

        self.assertTrue(
            response.data["requires_axis_confirmation"]
        )

        self.assertIsNone(
            response.data["resolved_feature_axis"]
        )

    def test_ambiguous_functional_filter_requires_confirmation(self):

        response = self.execute_command(
            action="functional_filter",
            target="",
            value="immune",
            ambiguous=True,
            command="show immune genes",
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.data["code"],
            "AXIS_CONFIRMATION_REQUIRED",
        )

    def test_pathway_search_does_not_require_axis_confirmation(self):

        session_id = self.create_session()

        request = self.factory.post(
            "/api/heatmapdata/command/",
            {
                "session_id": session_id,
                "command": "list immune pathways",
                "current_state": {
                    "filters": {},
                    "commandHistory": [],
                    "clusterAxisChoice": "auto",
                    "homepage": False,
                },
            },
            format="json",
        )

        fake_response = self.fake_openai_response(
            "pathway_search",
            "",
            "immune",
        )

        with (
            patch.object(
                views,
                "resolve_feature_axis",
                return_value={
                    "feature_axis": None,
                    "method": "ambiguous",
                    "requires_confirmation": True,
                },
            ),
            patch.object(
                views.requests,
                "post",
                return_value=fake_response,
            ),
            patch.object(
                views,
                "validate_pathway_command",
                return_value=(True, None),
            ),
            patch.object(
                views,
                "search_pathways_by_category",
                return_value=[],
            ),
        ):
            response = views.command_execution(request)

        self.assertEqual(response.status_code, 200)

        self.assertNotEqual(
            response.data.get("code"),
            "AXIS_CONFIRMATION_REQUIRED",
        )

    def test_explicit_row_selection_allows_gene_search(self):

        response = self.execute_command(
            action="search",
            target="",
            value="GENE1",
            feature_axis="row",
            command="find GENE1",
        )

        self.assertEqual(response.status_code, 200)

        self.assertNotEqual(
            response.data.get("code"),
            "AXIS_CONFIRMATION_REQUIRED",
        )

        self.assertEqual(
            response.data["resolved_feature_axis"],
            "row",
        )

    def test_explicit_column_selection_allows_feature_search(self):

        response = self.execute_command(
            action="search",
            target="",
            value="S1",
            feature_axis="col",
            command="find S1",
        )

        self.assertEqual(response.status_code, 200)

        self.assertNotEqual(
            response.data.get("code"),
            "AXIS_CONFIRMATION_REQUIRED",
        )

        self.assertEqual(
            response.data["resolved_feature_axis"],
            "col",
        )

    def test_ordinary_sorting_does_not_require_axis_confirmation(self):

        response = self.execute_command(
            action="sort",
            target="rows",
            value="alphabetical",
            ambiguous=True,
            command="sort rows alphabetically",
        )

        self.assertEqual(response.status_code, 200)

        self.assertNotEqual(
            response.data.get("code"),
            "AXIS_CONFIRMATION_REQUIRED",
        )


if __name__ == "__main__":
    import unittest
    unittest.main()
