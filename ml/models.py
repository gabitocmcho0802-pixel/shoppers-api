from django.db import models


class Dataset(models.Model):
    """Metadata for a CSV dataset registered in the system."""

    name = models.CharField(max_length=255)
    file_path = models.CharField(max_length=500)
    rows_count = models.PositiveIntegerField(default=0)
    columns_count = models.PositiveIntegerField(default=0)
    positive_count = models.PositiveIntegerField(default=0)
    negative_count = models.PositiveIntegerField(default=0)
    is_active = models.BooleanField(default=True)
    uploaded_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-uploaded_at", "-id"]

    def __str__(self) -> str:
        return f"{self.name} ({self.rows_count} filas)"


class TrainingRun(models.Model):
    """Stores hyperparameters, metrics and artifact path for a Random Forest run."""

    dataset = models.ForeignKey(
        Dataset,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="training_runs",
    )
    n_estimators = models.PositiveIntegerField(default=100)
    test_size = models.FloatField(default=0.3)
    random_state = models.IntegerField(default=30)
    model_random_state = models.IntegerField(default=42)
    max_depth = models.PositiveIntegerField(null=True, blank=True)

    train_samples = models.PositiveIntegerField(default=0)
    test_samples = models.PositiveIntegerField(default=0)

    accuracy = models.FloatField()
    roc_auc = models.FloatField(null=True, blank=True)
    macro_f1 = models.FloatField(default=0.0)
    weighted_f1 = models.FloatField(default=0.0)
    precision_buy = models.FloatField(default=0.0)
    recall_buy = models.FloatField(default=0.0)
    f1_buy = models.FloatField(default=0.0)

    classification_report = models.JSONField(default=dict)
    confusion_matrix = models.JSONField(default=dict)
    roc_curve = models.JSONField(default=dict)
    feature_importances = models.JSONField(default=list)
    feature_columns = models.JSONField(default=list)

    model_path = models.CharField(max_length=500)
    training_time_seconds = models.FloatField(default=0.0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at", "-id"]

    def __str__(self) -> str:
        return (
            f"Run #{self.id} (trees={self.n_estimators}, acc={self.accuracy:.4f}, "
            f"roc_auc={self.roc_auc or 0:.4f})"
        )


class Prediction(models.Model):
    """Audit record of individual shopping session predictions."""

    training_run = models.ForeignKey(
        TrainingRun,
        on_delete=models.CASCADE,
        related_name="predictions",
    )
    input_data = models.JSONField()
    predicted_class = models.PositiveSmallIntegerField()
    predicted_label = models.CharField(max_length=50)
    purchase_probability = models.FloatField()
    no_purchase_probability = models.FloatField()
    latency_ms = models.FloatField(default=0.0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at", "-id"]

    def __str__(self) -> str:
        return f"Predicción #{self.id}: {self.predicted_label} ({self.purchase_probability:.2%})"
