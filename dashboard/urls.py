"""URL routing for dashboard HTML pages."""

from django.urls import path

from dashboard.views import dataset_view, index_view, predict_view, train_view

urlpatterns = [
    path("", index_view, name="dashboard-index"),
    path("dataset/", dataset_view, name="dashboard-dataset"),
    path("train/", train_view, name="dashboard-train"),
    path("predict/", predict_view, name="dashboard-predict"),
]
