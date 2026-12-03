"""URL routing for /api/ endpoints."""

from django.urls import path

from ml.views import (
    DatasetDistributionView,
    DatasetRowsView,
    DatasetSummaryView,
    DatasetUploadView,
    PredictionHistoryView,
    PredictView,
    TrainingRunConfusionMatrixView,
    TrainingRunFeatureImportanceView,
    TrainingRunListView,
    TrainingRunMetricsView,
    TrainModelView,
)

urlpatterns = [
    path("dataset/summary/", DatasetSummaryView.as_view(), name="api-dataset-summary"),
    path("dataset/upload/", DatasetUploadView.as_view(), name="api-dataset-upload"),
    path("dataset/distribution/", DatasetDistributionView.as_view(), name="api-dataset-distribution"),
    path("dataset/rows/", DatasetRowsView.as_view(), name="api-dataset-rows"),
    path("train/", TrainModelView.as_view(), name="api-train"),
    path("runs/", TrainingRunListView.as_view(), name="api-runs-list"),
    path("runs/<int:run_id>/metrics/", TrainingRunMetricsView.as_view(), name="api-run-metrics"),
    path(
        "runs/<int:run_id>/confusion-matrix/",
        TrainingRunConfusionMatrixView.as_view(),
        name="api-run-confusion-matrix",
    ),
    path(
        "runs/<int:run_id>/feature-importance/",
        TrainingRunFeatureImportanceView.as_view(),
        name="api-run-feature-importance",
    ),
    path("predict/", PredictView.as_view(), name="api-predict"),
    path("predictions/", PredictionHistoryView.as_view(), name="api-predictions-history"),
]
