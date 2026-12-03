from django.contrib import admin

from .models import Dataset, Prediction, TrainingRun


@admin.register(Dataset)
class DatasetAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "name",
        "rows_count",
        "columns_count",
        "positive_count",
        "negative_count",
        "is_active",
        "uploaded_at",
    )
    list_filter = ("is_active",)


@admin.register(TrainingRun)
class TrainingRunAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "n_estimators",
        "test_size",
        "random_state",
        "max_depth",
        "accuracy",
        "roc_auc",
        "recall_buy",
        "f1_buy",
        "created_at",
    )
    readonly_fields = ("created_at",)


@admin.register(Prediction)
class PredictionAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "training_run",
        "predicted_class",
        "predicted_label",
        "purchase_probability",
        "latency_ms",
        "created_at",
    )
    list_filter = ("predicted_class", "training_run")
