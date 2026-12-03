"""Unit tests for the ML services layer (preprocessing, training, evaluation, prediction)."""

from __future__ import annotations

import tempfile
from pathlib import Path

from django.conf import settings
from django.test import TestCase

from ml.services.predictor import clear_model_cache, load_model_bundle, predict_session
from ml.services.preprocessing import (
    EXPECTED_COLUMNS,
    get_column_distribution,
    get_dataset_summary,
    load_raw_dataframe,
    parse_bool_value,
    prepare_single_session,
    preprocess_dataframe,
)
from ml.services.training import execute_training_run, train_random_forest


class PreprocessingServiceTests(TestCase):
    def test_parse_bool_value_variants(self):
        self.assertEqual(parse_bool_value("FALSO"), 0)
        self.assertEqual(parse_bool_value("VERDADERO"), 1)
        self.assertEqual(parse_bool_value("false"), 0)
        self.assertEqual(parse_bool_value("true"), 1)
        self.assertEqual(parse_bool_value(False), 0)
        self.assertEqual(parse_bool_value(True), 1)
        self.assertEqual(parse_bool_value(0), 0)
        self.assertEqual(parse_bool_value(1), 1)
        with self.assertRaises(ValueError):
            parse_bool_value("QUIZAS")

    def test_load_raw_dataframe_handles_bom_and_shape(self):
        df = load_raw_dataframe(settings.DATASET_PATH)
        self.assertEqual(list(df.columns), EXPECTED_COLUMNS)
        self.assertEqual(len(df), 12330)
        self.assertEqual(df.columns[0], "Administrative")

    def test_preprocess_dataframe_matches_notebook(self):
        df = load_raw_dataframe(settings.DATASET_PATH)
        X, y = preprocess_dataframe(df)
        self.assertEqual(len(X), 12330)
        self.assertEqual(int((y == 0).sum()), 10422)
        self.assertEqual(int((y == 1).sum()), 1908)
        self.assertNotIn("Revenue", X.columns)
        self.assertNotIn("Month", X.columns)
        self.assertNotIn("VisitorType", X.columns)
        self.assertIn("Month_Nov", X.columns)
        self.assertIn("VisitorType_Returning_Visitor", X.columns)

    def test_dataset_summary_and_distribution(self):
        summary = get_dataset_summary(settings.DATASET_PATH)
        self.assertEqual(summary["rows"], 12330)
        self.assertEqual(summary["columns"], 18)
        self.assertEqual(summary["class_balance"]["Sin Compra (0)"]["count"], 10422)
        self.assertEqual(summary["class_balance"]["Con Compra (1)"]["count"], 1908)

        dist = get_column_distribution(settings.DATASET_PATH, "Month")
        self.assertEqual(dist["column"], "Month")
        self.assertGreaterEqual(len(dist["categories"]), 10)

    def test_prepare_single_session_aligns_columns(self):
        df = load_raw_dataframe(settings.DATASET_PATH)
        X, _ = preprocess_dataframe(df)
        cols = list(X.columns)

        payload = {
            "Administrative": 2,
            "Administrative_Duration": 50.0,
            "Informational": 0,
            "Informational_Duration": 0.0,
            "ProductRelated": 15,
            "ProductRelated_Duration": 400.0,
            "BounceRates": 0.01,
            "ExitRates": 0.02,
            "PageValues": 25.0,
            "SpecialDay": 0.0,
            "Month": "Nov",
            "OperatingSystems": 2,
            "Browser": 2,
            "Region": 1,
            "TrafficType": 2,
            "VisitorType": "Returning_Visitor",
            "Weekend": True,
        }
        single_df = prepare_single_session(payload, cols)
        self.assertEqual(list(single_df.columns), cols)
        self.assertEqual(len(single_df), 1)
        self.assertEqual(int(single_df.iloc[0]["Weekend"]), 1)
        self.assertEqual(int(single_df.iloc[0]["Month_Nov"]), 1)
        self.assertEqual(int(single_df.iloc[0]["VisitorType_Returning_Visitor"]), 1)


class TrainingAndPredictionServiceTests(TestCase):
    def tearDown(self):
        clear_model_cache()

    def test_reproducibility_matches_notebook_metrics(self):
        """RNF-01: Default notebook parameters must yield ~0.90 accuracy and valid ROC-AUC."""
        with tempfile.TemporaryDirectory() as tmpdir:
            result = train_random_forest(
                csv_path=settings.DATASET_PATH,
                n_estimators=100,
                test_size=0.3,
                random_state=30,
                model_random_state=42,
                artifacts_dir=tmpdir,
            )
            self.assertEqual(result["train_samples"], 8631)
            self.assertEqual(result["test_samples"], 3699)
            metrics = result["metrics"]
            self.assertAlmostEqual(metrics["accuracy"], 0.90, places=2)
            self.assertGreater(metrics["roc_auc"], 0.90)
            self.assertTrue(Path(result["model_path"]).exists())

            cm = metrics["confusion_matrix"]
            self.assertEqual(cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"], 3699)
            self.assertEqual(metrics["feature_importances"][0]["feature"], "PageValues")

    def test_execute_training_run_and_fast_prediction(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run = execute_training_run(
                n_estimators=20,
                test_size=0.3,
                random_state=30,
                model_random_state=42,
                artifacts_dir=tmpdir,
            )
            self.assertIsNotNone(run.id)
            self.assertGreater(run.accuracy, 0.85)

            bundle = load_model_bundle(run.model_path)
            self.assertIn("model", bundle)

            payload = {
                "Administrative": 4,
                "Administrative_Duration": 120.0,
                "Informational": 1,
                "Informational_Duration": 30.0,
                "ProductRelated": 30,
                "ProductRelated_Duration": 1200.0,
                "BounceRates": 0.005,
                "ExitRates": 0.01,
                "PageValues": 45.0,
                "SpecialDay": 0.0,
                "Month": "Nov",
                "OperatingSystems": 2,
                "Browser": 2,
                "Region": 1,
                "TrafficType": 2,
                "VisitorType": "New_Visitor",
                "Weekend": False,
            }
            pred = predict_session(payload, training_run=run, save_record=True)
            self.assertIn(pred["predicted_class"], (0, 1))
            self.assertGreaterEqual(pred["purchase_probability"], 0.0)
            self.assertLessEqual(pred["purchase_probability"], 1.0)
            self.assertLess(pred["latency_ms"], 500.0)
