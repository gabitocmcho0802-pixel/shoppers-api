"""DRF serializers with strict input validation and OpenAPI documentation."""

from __future__ import annotations

from rest_framework import serializers

from ml.models import Dataset, Prediction, TrainingRun
from ml.services.preprocessing import (
    MONTH_ORDER,
    VALID_VISITOR_TYPES,
    parse_bool_value,
)


class DatasetSerializer(serializers.ModelSerializer):
    class Meta:
        model = Dataset
        fields = [
            "id",
            "name",
            "rows_count",
            "columns_count",
            "positive_count",
            "negative_count",
            "is_active",
            "uploaded_at",
        ]


class DatasetUploadSerializer(serializers.Serializer):
    file = serializers.FileField(
        help_text="Archivo CSV separado por ';' (UTF-8) con las 18 columnas del dataset."
    )
    name = serializers.CharField(
        max_length=255,
        required=False,
        allow_blank=True,
        help_text="Nombre descriptivo opcional para el dataset.",
    )


class TrainRequestSerializer(serializers.Serializer):
    n_estimators = serializers.IntegerField(
        default=100,
        min_value=10,
        max_value=1000,
        help_text="Número de árboles en el Random Forest (default: 100).",
    )
    test_size = serializers.FloatField(
        default=0.3,
        min_value=0.1,
        max_value=0.5,
        help_text="Fracción del dataset destinada a prueba (0.1 a 0.5, default: 0.3).",
    )
    random_state = serializers.IntegerField(
        default=30,
        min_value=0,
        max_value=100000,
        help_text="Semilla para train_test_split (default: 30, igual al notebook).",
    )
    model_random_state = serializers.IntegerField(
        default=42,
        min_value=0,
        max_value=100000,
        help_text="Semilla para RandomForestClassifier (default: 42, igual al notebook).",
    )
    max_depth = serializers.IntegerField(
        required=False,
        allow_null=True,
        default=None,
        min_value=1,
        max_value=100,
        help_text="Profundidad máxima de cada árbol (null = sin límite).",
    )


class TrainingRunSummarySerializer(serializers.ModelSerializer):
    dataset_name = serializers.CharField(source="dataset.name", read_only=True, default=None)
    params = serializers.SerializerMethodField()

    class Meta:
        model = TrainingRun
        fields = [
            "id",
            "dataset_name",
            "params",
            "train_samples",
            "test_samples",
            "accuracy",
            "roc_auc",
            "macro_f1",
            "weighted_f1",
            "precision_buy",
            "recall_buy",
            "f1_buy",
            "training_time_seconds",
            "created_at",
        ]

    def get_params(self, obj: TrainingRun) -> dict:
        return {
            "n_estimators": obj.n_estimators,
            "test_size": obj.test_size,
            "random_state": obj.random_state,
            "model_random_state": obj.model_random_state,
            "max_depth": obj.max_depth,
        }


class FlexibleBooleanField(serializers.Field):
    """Accepts true/false, 0/1, or FALSO/VERDADERO strings."""

    def to_internal_value(self, data):
        try:
            return bool(parse_bool_value(data))
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from exc

    def to_representation(self, value):
        return bool(value)


class PredictRequestSerializer(serializers.Serializer):
    Administrative = serializers.IntegerField(min_value=0, max_value=1000, default=0)
    Administrative_Duration = serializers.FloatField(min_value=0.0, max_value=100000.0, default=0.0)
    Informational = serializers.IntegerField(min_value=0, max_value=1000, default=0)
    Informational_Duration = serializers.FloatField(min_value=0.0, max_value=100000.0, default=0.0)
    ProductRelated = serializers.IntegerField(min_value=0, max_value=5000, default=10)
    ProductRelated_Duration = serializers.FloatField(min_value=0.0, max_value=200000.0, default=300.0)
    BounceRates = serializers.FloatField(min_value=0.0, max_value=1.0, default=0.01)
    ExitRates = serializers.FloatField(min_value=0.0, max_value=1.0, default=0.02)
    PageValues = serializers.FloatField(min_value=0.0, max_value=10000.0, default=15.0)
    SpecialDay = serializers.FloatField(min_value=0.0, max_value=1.0, default=0.0)
    Month = serializers.ChoiceField(choices=MONTH_ORDER, default="Nov")
    OperatingSystems = serializers.IntegerField(min_value=1, max_value=20, default=2)
    Browser = serializers.IntegerField(min_value=1, max_value=20, default=2)
    Region = serializers.IntegerField(min_value=1, max_value=20, default=1)
    TrafficType = serializers.IntegerField(min_value=1, max_value=30, default=2)
    VisitorType = serializers.ChoiceField(choices=VALID_VISITOR_TYPES, default="Returning_Visitor")
    Weekend = FlexibleBooleanField(default=False)
    run_id = serializers.IntegerField(
        required=False,
        allow_null=True,
        help_text="ID opcional de un TrainingRun específico; si se omite se usa el más reciente.",
    )


class PredictResponseSerializer(serializers.Serializer):
    prediction_id = serializers.IntegerField(allow_null=True)
    run_id = serializers.IntegerField()
    predicted_class = serializers.IntegerField()
    predicted_label = serializers.CharField()
    will_purchase = serializers.BooleanField()
    purchase_probability = serializers.FloatField()
    no_purchase_probability = serializers.FloatField()
    latency_ms = serializers.FloatField()


class PredictionHistorySerializer(serializers.ModelSerializer):
    run_id = serializers.IntegerField(source="training_run_id", read_only=True)

    class Meta:
        model = Prediction
        fields = [
            "id",
            "run_id",
            "predicted_class",
            "predicted_label",
            "purchase_probability",
            "no_purchase_probability",
            "latency_ms",
            "input_data",
            "created_at",
        ]
