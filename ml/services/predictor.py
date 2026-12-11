"""Prediction service: loads saved .joblib models with in-memory caching for fast inference."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib

from ml.models import Prediction, TrainingRun
from ml.services.evaluation import CLASS_LABELS
from ml.services.preprocessing import prepare_single_session

_MODEL_CACHE: dict[str, dict[str, Any]] = {}


def clear_model_cache() -> None:
    """Clear the in-memory model bundle cache (useful in tests)."""
    _MODEL_CACHE.clear()


def load_model_bundle(model_path: str | Path) -> dict[str, Any]:
    """Load a saved .joblib model bundle, caching it in memory by absolute path."""
    path = Path(model_path)
    if not path.exists():
        from django.conf import settings

        fallback = Path(settings.ARTIFACTS_DIR) / path.name
        if fallback.exists():
            path = fallback

    resolved = str(path.resolve())
    if resolved not in _MODEL_CACHE:
        if not path.exists():
            raise FileNotFoundError(
                f"El archivo del modelo entrenado no existe en: {path}. "
                "Ejecute 'python manage.py train_model' o POST /api/train/."
            )
        _MODEL_CACHE[resolved] = joblib.load(path)
    return _MODEL_CACHE[resolved]


def predict_session(
    payload: dict[str, Any],
    training_run: TrainingRun | None = None,
    save_record: bool = True,
) -> dict[str, Any]:
    """Predict purchase intention for a single e-commerce browsing session."""
    start_time = time.perf_counter()

    run = training_run or TrainingRun.objects.order_by("-created_at", "-id").first()
    if run is None:
        raise RuntimeError(
            "No hay ningún modelo entrenado todavía. Ejecute 'python manage.py train_model' "
            "o llame a POST /api/train/ primero."
        )

    bundle = load_model_bundle(run.model_path)
    model = bundle["model"]
    feature_columns = bundle.get("feature_columns") or run.feature_columns

    X_input = prepare_single_session(payload, feature_columns)
    predicted_class = int(model.predict(X_input)[0])

    proba = model.predict_proba(X_input)[0]
    classes_list = list(model.classes_)
    purchase_prob = float(proba[classes_list.index(1)]) if 1 in classes_list else 0.0
    no_purchase_prob = float(proba[classes_list.index(0)]) if 0 in classes_list else 1.0 - purchase_prob

    predicted_label = CLASS_LABELS[predicted_class]
    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    prediction_id = None
    if save_record:
        record = Prediction.objects.create(
            training_run=run,
            input_data=payload,
            predicted_class=predicted_class,
            predicted_label=predicted_label,
            purchase_probability=round(purchase_prob, 4),
            no_purchase_probability=round(no_purchase_prob, 4),
            latency_ms=latency_ms,
        )
        prediction_id = record.id

    return {
        "prediction_id": prediction_id,
        "run_id": run.id,
        "predicted_class": predicted_class,
        "predicted_label": predicted_label,
        "will_purchase": predicted_class == 1,
        "purchase_probability": round(purchase_prob, 4),
        "no_purchase_probability": round(no_purchase_prob, 4),
        "latency_ms": latency_ms,
    }
