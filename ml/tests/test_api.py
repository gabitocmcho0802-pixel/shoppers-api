"""Integration tests for all REST API endpoints, Swagger docs and dashboard views."""

from __future__ import annotations

import tempfile

from django.test import override_settings
from rest_framework import status
from rest_framework.test import APITestCase

from ml.services.predictor import clear_model_cache


class ShoppersApiIntegrationTests(APITestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self._override = override_settings(
            ARTIFACTS_DIR=self._tmpdir.name,
            SECURE_SSL_REDIRECT=False,
        )
        self._override.enable()

    def tearDown(self):
        clear_model_cache()
        self._override.disable()
        self._tmpdir.cleanup()

    def test_dataset_endpoints(self):
        res_summary = self.client.get("/api/dataset/summary/")
        self.assertEqual(res_summary.status_code, status.HTTP_200_OK)
        self.assertEqual(res_summary.data["rows"], 12330)
        self.assertEqual(res_summary.data["columns"], 18)

        res_dist = self.client.get("/api/dataset/distribution/?col=Month")
        self.assertEqual(res_dist.status_code, status.HTTP_200_OK)
        self.assertEqual(res_dist.data["column"], "Month")
        self.assertTrue(len(res_dist.data["categories"]) > 0)

        res_dist_invalid = self.client.get("/api/dataset/distribution/?col=NoExiste")
        self.assertEqual(res_dist_invalid.status_code, status.HTTP_400_BAD_REQUEST)

        res_rows = self.client.get("/api/dataset/rows/?page=1&page_size=10")
        self.assertEqual(res_rows.status_code, status.HTTP_200_OK)
        self.assertEqual(len(res_rows.data["rows"]), 10)

    def test_train_metrics_and_predict_workflow(self):
        train_res = self.client.post(
            "/api/train/",
            {
                "n_estimators": 20,
                "test_size": 0.3,
                "random_state": 30,
                "model_random_state": 42,
            },
            format="json",
        )
        self.assertEqual(train_res.status_code, status.HTTP_201_CREATED)
        run_id = train_res.data["id"]

        runs_res = self.client.get("/api/runs/")
        self.assertEqual(runs_res.status_code, status.HTTP_200_OK)
        self.assertEqual(runs_res.data["count"], 1)

        metrics_res = self.client.get(f"/api/runs/{run_id}/metrics/")
        self.assertEqual(metrics_res.status_code, status.HTTP_200_OK)
        self.assertIn("Sin Compra (0)", metrics_res.data["classes"])
        self.assertIn("Con Compra (1)", metrics_res.data["classes"])
        self.assertIsNotNone(metrics_res.data["roc_auc"])

        cm_res = self.client.get(f"/api/runs/{run_id}/confusion-matrix/")
        self.assertEqual(cm_res.status_code, status.HTTP_200_OK)
        self.assertEqual(cm_res.data["total"], 3699)

        fi_res = self.client.get(f"/api/runs/{run_id}/feature-importance/")
        self.assertEqual(fi_res.status_code, status.HTTP_200_OK)
        self.assertEqual(fi_res.data["features"][0]["feature"], "PageValues")

        pred_res = self.client.post(
            "/api/predict/",
            {
                "Administrative": 2,
                "Administrative_Duration": 80.5,
                "Informational": 1,
                "Informational_Duration": 20.0,
                "ProductRelated": 24,
                "ProductRelated_Duration": 900.0,
                "BounceRates": 0.005,
                "ExitRates": 0.012,
                "PageValues": 35.0,
                "SpecialDay": 0.0,
                "Month": "Nov",
                "OperatingSystems": 2,
                "Browser": 2,
                "Region": 1,
                "TrafficType": 2,
                "VisitorType": "Returning_Visitor",
                "Weekend": False,
            },
            format="json",
        )
        self.assertEqual(pred_res.status_code, status.HTTP_200_OK)
        self.assertEqual(pred_res.data["run_id"], run_id)
        self.assertIn(pred_res.data["predicted_class"], (0, 1))

        invalid_pred = self.client.post(
            "/api/predict/",
            {"BounceRates": 2.5, "Month": "InvalidMonth"},
            format="json",
        )
        self.assertEqual(invalid_pred.status_code, status.HTTP_400_BAD_REQUEST)

    def test_dashboard_pages_render_and_swagger_removed(self):
        for path in ("/", "/dataset/", "/train/", "/predict/"):
            res = self.client.get(path)
            self.assertEqual(res.status_code, status.HTTP_200_OK, f"Failed on {path}")
        self.assertEqual(self.client.get("/api/docs/").status_code, status.HTTP_404_NOT_FOUND)

    def test_dataset_upload_validation_and_success(self):
        from django.core.files.uploadedfile import SimpleUploadedFile

        bad_csv = SimpleUploadedFile("bad.csv", b"col1;col2\n1;2\n", content_type="text/csv")
        bad_res = self.client.post("/api/dataset/upload/", {"file": bad_csv}, format="multipart")
        self.assertEqual(bad_res.status_code, status.HTTP_400_BAD_REQUEST)

        valid_csv_content = (
            "Administrative;Administrative_Duration;Informational;Informational_Duration;"
            "ProductRelated;ProductRelated_Duration;BounceRates;ExitRates;PageValues;"
            "SpecialDay;Month;OperatingSystems;Browser;Region;TrafficType;VisitorType;Weekend;Revenue\n"
            "0;0;0;0;1;0;0.2;0.2;0;0;Feb;1;1;1;1;Returning_Visitor;FALSO;FALSO\n"
            "2;45;1;10;15;400;0.01;0.02;35;0;Nov;2;2;1;2;New_Visitor;VERDADERO;VERDADERO\n"
        ).encode("utf-8-sig")
        good_csv = SimpleUploadedFile("mini.csv", valid_csv_content, content_type="text/csv")
        with override_settings(DATA_UPLOADS_DIR=self._tmpdir.name):
            good_res = self.client.post(
                "/api/dataset/upload/",
                {"file": good_csv, "name": "Mini Test CSV"},
                format="multipart",
            )
        self.assertEqual(good_res.status_code, status.HTTP_201_CREATED)
        self.assertEqual(good_res.data["rows_count"], 2)
        self.assertEqual(good_res.data["positive_count"], 1)
