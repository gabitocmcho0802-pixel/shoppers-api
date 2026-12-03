"""Training services for the Online Shoppers Random Forest classifier."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any

import joblib
from django.conf import settings
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from ml.models import Dataset, TrainingRun
from ml.services.evaluation import evaluate_model
from ml.services.preprocessing import (
    load_raw_dataframe,
    normalize_boolean_series,
    preprocess_dataframe,
)


def get_active_dataset_path() -> Path:
    """Return the active Dataset file path from DB, falling back to settings.DATASET_PATH."""
    active = Dataset.objects.filter(is_active=True).order_by("-uploaded_at", "-id").first()
    if active and Path(active.file_path).exists():
        return Path(active.file_path)
    return Path(settings.DATASET_PATH)


def register_dataset(csv_path: str | Path, name: str | None = None, activate: bool = True) -> Dataset:
    """Validate a CSV file and register it in the Dataset table."""
    path = Path(csv_path).resolve()
    df = load_raw_dataframe(path)
    revenue = normalize_boolean_series(df["Revenue"])

    if activate:
        Dataset.objects.filter(is_active=True).update(is_active=False)

    dataset = Dataset.objects.create(
        name=name or path.name,
        file_path=str(path),
        rows_count=int(len(df)),
        columns_count=int(len(df.columns)),
        positive_count=int((revenue == 1).sum()),
        negative_count=int((revenue == 0).sum()),
        is_active=activate,
    )
    return dataset


def get_or_create_active_dataset(csv_path: str | Path | None = None) -> Dataset:
    """Return the active Dataset record, creating one from settings.DATASET_PATH if needed."""
    if csv_path is not None:
        resolved = Path(csv_path).resolve()
        existing = Dataset.objects.filter(file_path=str(resolved)).first()
        if existing:
            return existing
        return register_dataset(resolved, name=resolved.name, activate=True)

    active = Dataset.objects.filter(is_active=True).order_by("-uploaded_at", "-id").first()
    if active and Path(active.file_path).exists():
        return active

    default_path = Path(settings.DATASET_PATH).resolve()
    return register_dataset(default_path, name=default_path.name, activate=True)


def train_random_forest(
    csv_path: str | Path,
    n_estimators: int = 100,
    test_size: float = 0.3,
    random_state: int = 30,
    model_random_state: int = 42,
    max_depth: int | None = None,
    artifacts_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Train RandomForestClassifier matching the notebook pipeline and save the .joblib artifact."""
    start_time = time.perf_counter()

    raw_df = load_raw_dataframe(csv_path)
    X, y = preprocess_dataframe(raw_df)
    feature_columns = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )

    rf_model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=model_random_state,
    )
    rf_model.fit(X_train, y_train)

    metrics = evaluate_model(rf_model, X_test, y_test, feature_columns)
    elapsed = round(time.perf_counter() - start_time, 3)

    target_dir = Path(artifacts_dir or settings.ARTIFACTS_DIR)
    target_dir.mkdir(parents=True, exist_ok=True)
    artifact_filename = f"rf_shoppers_{n_estimators}t_{uuid.uuid4().hex[:8]}.joblib"
    artifact_path = target_dir / artifact_filename

    bundle = {
        "model": rf_model,
        "feature_columns": feature_columns,
        "params": {
            "n_estimators": n_estimators,
            "test_size": test_size,
            "random_state": random_state,
            "model_random_state": model_random_state,
            "max_depth": max_depth,
        },
    }
    joblib.dump(bundle, artifact_path)

    return {
        "model_path": str(artifact_path),
        "feature_columns": feature_columns,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "training_time_seconds": elapsed,
        "metrics": metrics,
    }


def execute_training_run(
    n_estimators: int = 100,
    test_size: float = 0.3,
    random_state: int = 30,
    model_random_state: int = 42,
    max_depth: int | None = None,
    csv_path: str | Path | None = None,
    artifacts_dir: str | Path | None = None,
) -> TrainingRun:
    """Train the model, save the .joblib artifact, and persist a TrainingRun record."""
    dataset = get_or_create_active_dataset(csv_path)
    result = train_random_forest(
        csv_path=dataset.file_path,
        n_estimators=n_estimators,
        test_size=test_size,
        random_state=random_state,
        model_random_state=model_random_state,
        max_depth=max_depth,
        artifacts_dir=artifacts_dir,
    )
    metrics = result["metrics"]

    training_run = TrainingRun.objects.create(
        dataset=dataset,
        n_estimators=n_estimators,
        test_size=test_size,
        random_state=random_state,
        model_random_state=model_random_state,
        max_depth=max_depth,
        train_samples=result["train_samples"],
        test_samples=result["test_samples"],
        accuracy=metrics["accuracy"],
        roc_auc=metrics["roc_auc"],
        macro_f1=metrics["macro_f1"],
        weighted_f1=metrics["weighted_f1"],
        precision_buy=metrics["precision_buy"],
        recall_buy=metrics["recall_buy"],
        f1_buy=metrics["f1_buy"],
        classification_report=metrics["classification_report"],
        confusion_matrix=metrics["confusion_matrix"],
        roc_curve=metrics["roc_curve"],
        feature_importances=metrics["feature_importances"],
        feature_columns=result["feature_columns"],
        model_path=result["model_path"],
        training_time_seconds=result["training_time_seconds"],
    )
    return training_run
