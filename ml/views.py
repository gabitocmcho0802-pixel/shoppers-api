"""REST API views for dataset exploration, training, evaluation and prediction."""

from __future__ import annotations

import uuid
from pathlib import Path

from django.conf import settings
from django.shortcuts import get_object_or_404
from rest_framework import status
from rest_framework.parsers import FormParser, JSONParser, MultiPartParser
from rest_framework.response import Response
from rest_framework.views import APIView

from ml.models import Prediction, TrainingRun
from ml.serializers import (
    DatasetSerializer,
    DatasetUploadSerializer,
    PredictionHistorySerializer,
    PredictRequestSerializer,
    TrainingRunSummarySerializer,
    TrainRequestSerializer,
)
from ml.services.predictor import predict_session
from ml.services.preprocessing import (
    get_column_distribution,
    get_dataset_summary,
    get_paginated_rows,
)
from ml.services.training import (
    execute_training_run,
    get_active_dataset_path,
    get_or_create_active_dataset,
    register_dataset,
)


class DatasetSummaryView(APIView):
    """GET /api/dataset/summary/ — Dataset shape, class balance and column stats."""

    def get(self, request):
        try:
            dataset = get_or_create_active_dataset()
            summary = get_dataset_summary(dataset.file_path)
            summary["dataset"] = DatasetSerializer(dataset).data
            return Response(summary, status=status.HTTP_200_OK)
        except (FileNotFoundError, ValueError) as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_400_BAD_REQUEST)


class DatasetUploadView(APIView):
    """POST /api/dataset/upload/ — Upload a new CSV with the same 18 columns (RF-01)."""

    parser_classes = [MultiPartParser, FormParser]

    def post(self, request):
        serializer = DatasetUploadSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        uploaded_file = serializer.validated_data["file"]
        custom_name = serializer.validated_data.get("name") or uploaded_file.name

        uploads_dir = Path(settings.DATA_UPLOADS_DIR)
        uploads_dir.mkdir(parents=True, exist_ok=True)
        safe_filename = f"{uuid.uuid4().hex[:8]}_{Path(uploaded_file.name).name}"
        dest_path = uploads_dir / safe_filename

        with dest_path.open("wb") as fh:
            for chunk in uploaded_file.chunks():
                fh.write(chunk)

        try:
            dataset = register_dataset(dest_path, name=custom_name, activate=True)
        except Exception as exc:
            dest_path.unlink(missing_ok=True)
            return Response(
                {"detail": f"Archivo CSV inválido: {exc}"},
                status=status.HTTP_400_BAD_REQUEST,
            )

        return Response(DatasetSerializer(dataset).data, status=status.HTTP_201_CREATED)


class DatasetDistributionView(APIView):
    """GET /api/dataset/distribution/?col=Month — Category counts & purchase rate."""

    def get(self, request):
        col = request.query_params.get("col", "Month").strip() or "Month"
        try:
            csv_path = get_active_dataset_path()
            data = get_column_distribution(csv_path, col)
            return Response(data, status=status.HTTP_200_OK)
        except (FileNotFoundError, ValueError) as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_400_BAD_REQUEST)


class DatasetRowsView(APIView):
    """GET /api/dataset/rows/?page=1&page_size=25 — Paginated CSV rows."""

    def get(self, request):
        try:
            page = int(request.query_params.get("page", 1))
            page_size = int(request.query_params.get("page_size", 25))
        except ValueError:
            return Response(
                {"detail": "Los parámetros 'page' y 'page_size' deben ser enteros."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        try:
            csv_path = get_active_dataset_path()
            data = get_paginated_rows(csv_path, page=page, page_size=page_size)
            return Response(data, status=status.HTTP_200_OK)
        except (FileNotFoundError, ValueError) as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_400_BAD_REQUEST)


class TrainModelView(APIView):
    """POST /api/train/ — Train a Random Forest model and persist a TrainingRun."""

    parser_classes = [JSONParser, FormParser]

    def post(self, request):
        serializer = TrainRequestSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        params = serializer.validated_data

        try:
            run = execute_training_run(
                n_estimators=params["n_estimators"],
                test_size=params["test_size"],
                random_state=params["random_state"],
                model_random_state=params["model_random_state"],
                max_depth=params.get("max_depth"),
            )
        except (FileNotFoundError, ValueError) as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_400_BAD_REQUEST)

        return Response(TrainingRunSummarySerializer(run).data, status=status.HTTP_201_CREATED)


class TrainingRunListView(APIView):
    """GET /api/runs/ — List training history ordered from newest to oldest."""

    def get(self, request):
        runs = TrainingRun.objects.select_related("dataset").all()
        serializer = TrainingRunSummarySerializer(runs, many=True)
        return Response(
            {"count": runs.count(), "runs": serializer.data},
            status=status.HTTP_200_OK,
        )


class TrainingRunMetricsView(APIView):
    """GET /api/runs/{id}/metrics/ — Classification report, accuracy, ROC-AUC and ROC curve."""

    def get(self, request, run_id: int):
        run = get_object_or_404(TrainingRun, pk=run_id)
        report = run.classification_report or {}
        payload = {
            "run_id": run.id,
            "params": {
                "n_estimators": run.n_estimators,
                "test_size": run.test_size,
                "random_state": run.random_state,
                "model_random_state": run.model_random_state,
                "max_depth": run.max_depth,
            },
            "train_samples": run.train_samples,
            "test_samples": run.test_samples,
            "accuracy": run.accuracy,
            "roc_auc": run.roc_auc,
            "classes": report.get("classes", {}),
            "macro_avg": report.get("macro_avg", {}),
            "weighted_avg": report.get("weighted_avg", {}),
            "roc_curve": run.roc_curve,
            "training_time_seconds": run.training_time_seconds,
            "created_at": run.created_at,
        }
        return Response(payload, status=status.HTTP_200_OK)


class TrainingRunConfusionMatrixView(APIView):
    """GET /api/runs/{id}/confusion-matrix/ — 2x2 confusion matrix (TN, FP, FN, TP)."""

    def get(self, request, run_id: int):
        run = get_object_or_404(TrainingRun, pk=run_id)
        cm = run.confusion_matrix or {}
        tn = cm.get("tn", 0)
        fp = cm.get("fp", 0)
        fn = cm.get("fn", 0)
        tp = cm.get("tp", 0)
        return Response(
            {
                "run_id": run.id,
                "labels": cm.get("labels", ["Sin Compra (0)", "Con Compra (1)"]),
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
                "total": tn + fp + fn + tp,
                "matrix": cm.get("matrix", [[tn, fp], [fn, tp]]),
            },
            status=status.HTTP_200_OK,
        )


class TrainingRunFeatureImportanceView(APIView):
    """GET /api/runs/{id}/feature-importance/ — Sorted Random Forest feature importances."""

    def get(self, request, run_id: int):
        run = get_object_or_404(TrainingRun, pk=run_id)
        return Response(
            {
                "run_id": run.id,
                "count": len(run.feature_importances or []),
                "features": run.feature_importances or [],
            },
            status=status.HTTP_200_OK,
        )


class PredictView(APIView):
    """POST /api/predict/ — Predict purchase intention for a browsing session."""

    def post(self, request):
        serializer = PredictRequestSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        validated = dict(serializer.validated_data)

        run_id = validated.pop("run_id", None)
        training_run = None
        if run_id is not None:
            training_run = get_object_or_404(TrainingRun, pk=run_id)

        try:
            result = predict_session(validated, training_run=training_run, save_record=True)
        except (RuntimeError, FileNotFoundError, ValueError) as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_400_BAD_REQUEST)

        return Response(result, status=status.HTTP_200_OK)


class PredictionHistoryView(APIView):
    """GET /api/predictions/ — Recent prediction records."""

    def get(self, request):
        predictions = Prediction.objects.all()[:20]
        return Response(
            {
                "count": Prediction.objects.count(),
                "predictions": PredictionHistorySerializer(predictions, many=True).data,
            },
            status=status.HTTP_200_OK,
        )
