"""Evaluation services: confusion matrix, classification report, ROC-AUC and feature importances."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

CLASS_LABELS: list[str] = ["Sin Compra (0)", "Con Compra (1)"]


def _downsample_roc(
    fpr: np.ndarray,
    tpr: np.ndarray,
    thresholds: np.ndarray,
    max_points: int = 120,
) -> dict[str, list[float]]:
    """Downsample ROC curve points evenly so the JSON payload stays lightweight for Chart.js."""
    n = len(fpr)
    if n <= max_points:
        indices = np.arange(n)
    else:
        indices = np.unique(np.linspace(0, n - 1, max_points, dtype=int))

    clean_thresholds = []
    for t in thresholds[indices]:
        val = float(t)
        if np.isinf(val) or np.isnan(val):
            clean_thresholds.append(1.0 if val > 0 else 0.0)
        else:
            clean_thresholds.append(round(val, 4))

    return {
        "fpr": [round(float(v), 4) for v in fpr[indices]],
        "tpr": [round(float(v), 4) for v in tpr[indices]],
        "thresholds": clean_thresholds,
    }


def evaluate_model(
    model: Any,
    X_test: Any,
    y_test: Any,
    feature_columns: list[str],
) -> dict[str, Any]:
    """Compute all model evaluation metrics on the test split."""
    y_pred = model.predict(X_test)
    accuracy = float(accuracy_score(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    raw_report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=CLASS_LABELS,
        output_dict=True,
        zero_division=0,
    )

    sin_compra = raw_report[CLASS_LABELS[0]]
    con_compra = raw_report[CLASS_LABELS[1]]
    macro_avg = raw_report["macro avg"]
    weighted_avg = raw_report["weighted avg"]

    structured_report = {
        "classes": {
            CLASS_LABELS[0]: {
                "precision": round(float(sin_compra["precision"]), 4),
                "recall": round(float(sin_compra["recall"]), 4),
                "f1": round(float(sin_compra["f1-score"]), 4),
                "support": int(sin_compra["support"]),
            },
            CLASS_LABELS[1]: {
                "precision": round(float(con_compra["precision"]), 4),
                "recall": round(float(con_compra["recall"]), 4),
                "f1": round(float(con_compra["f1-score"]), 4),
                "support": int(con_compra["support"]),
            },
        },
        "macro_avg": {
            "precision": round(float(macro_avg["precision"]), 4),
            "recall": round(float(macro_avg["recall"]), 4),
            "f1": round(float(macro_avg["f1-score"]), 4),
            "support": int(macro_avg["support"]),
        },
        "weighted_avg": {
            "precision": round(float(weighted_avg["precision"]), 4),
            "recall": round(float(weighted_avg["recall"]), 4),
            "f1": round(float(weighted_avg["f1-score"]), 4),
            "support": int(weighted_avg["support"]),
        },
    }

    roc_auc: float | None = None
    roc_curve_data: dict[str, list[float]] = {"fpr": [], "tpr": [], "thresholds": []}
    unique_classes = np.unique(y_test)
    if len(unique_classes) == 2 and hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_test)
        classes_list = list(model.classes_)
        if 1 in classes_list:
            pos_idx = classes_list.index(1)
            y_scores = proba[:, pos_idx]
            roc_auc = round(float(roc_auc_score(y_test, y_scores)), 4)
            fpr, tpr, thresholds = roc_curve(y_test, y_scores)
            roc_curve_data = _downsample_roc(fpr, tpr, thresholds)

    importances = sorted(
        [
            {
                "feature": feature,
                "importance": round(float(imp), 6),
                "importance_pct": round(float(imp) * 100, 2),
            }
            for feature, imp in zip(feature_columns, model.feature_importances_)
        ],
        key=lambda item: item["importance"],
        reverse=True,
    )

    return {
        "accuracy": round(accuracy, 4),
        "roc_auc": roc_auc,
        "macro_f1": structured_report["macro_avg"]["f1"],
        "weighted_f1": structured_report["weighted_avg"]["f1"],
        "precision_buy": structured_report["classes"][CLASS_LABELS[1]]["precision"],
        "recall_buy": structured_report["classes"][CLASS_LABELS[1]]["recall"],
        "f1_buy": structured_report["classes"][CLASS_LABELS[1]]["f1"],
        "classification_report": structured_report,
        "confusion_matrix": {
            "labels": CLASS_LABELS,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "matrix": [[tn, fp], [fn, tp]],
        },
        "roc_curve": roc_curve_data,
        "feature_importances": importances,
    }
