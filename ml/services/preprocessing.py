"""Data loading, validation, exploration and preprocessing services.

Reproduces cells 0-1 of Copia de OnlineShopperIntention.ipynb while fixing
UTF-8 BOM handling and configurable CSV paths.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EXPECTED_COLUMNS: list[str] = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
    "Revenue",
]

FEATURE_INPUT_COLUMNS: list[str] = [c for c in EXPECTED_COLUMNS if c != "Revenue"]
CATEGORICAL_COLUMNS: list[str] = ["Month", "VisitorType"]
BOOLEAN_COLUMNS: list[str] = ["Weekend", "Revenue"]
NUMERIC_COLUMNS: list[str] = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
]

DISCRETE_DISTRIBUTION_COLUMNS: set[str] = {
    "Month",
    "VisitorType",
    "Weekend",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "SpecialDay",
    "Revenue",
}

MONTH_ORDER: list[str] = [
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "June",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
]

VALID_MONTHS: list[str] = [
    "Feb",
    "Mar",
    "May",
    "June",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
]

VALID_VISITOR_TYPES: list[str] = [
    "Returning_Visitor",
    "New_Visitor",
    "Other",
]

_BOOL_MAP: dict[Any, int] = {
    "FALSO": 0,
    "VERDADERO": 1,
    "FALSE": 0,
    "TRUE": 1,
    "0": 0,
    "1": 1,
    "NO": 0,
    "SI": 1,
    "SÍ": 1,
    False: 0,
    True: 1,
    0: 0,
    1: 1,
}


def parse_bool_value(value: Any) -> int:
    """Convert Spanish/English boolean strings, bools, or ints to 0 or 1."""
    if isinstance(value, str):
        key: Any = value.strip().upper()
    elif isinstance(value, (bool, np.bool_)):
        key = bool(value)
    elif isinstance(value, (int, np.integer)):
        key = int(value)
    elif isinstance(value, (float, np.floating)) and not math.isnan(value) and value in (0.0, 1.0):
        key = int(value)
    else:
        key = value

    if key in _BOOL_MAP:
        return _BOOL_MAP[key]
    raise ValueError(f"Valor booleano no válido: {value!r}")


def normalize_boolean_series(series: pd.Series) -> pd.Series:
    """Map FALSO/VERDADERO/False/True/0/1 values to integer 0/1."""
    mapped = series.map(parse_bool_value)
    if mapped.isna().any():
        raise ValueError(f"La columna '{series.name}' contiene valores booleanos inválidos.")
    return mapped.astype(int)


def load_raw_dataframe(csv_path: str | Path) -> pd.DataFrame:
    """Load the Online Shoppers CSV using sep=';' and utf-8-sig (strips BOM)."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo CSV en: {path}")

    df = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    df.columns = [str(col).strip().lstrip("\ufeff") for col in df.columns]

    missing = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"El CSV no tiene las 18 columnas requeridas. Faltan: {', '.join(missing)}"
        )

    return df[EXPECTED_COLUMNS].copy()


def preprocess_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Apply the exact notebook preprocessing to produce feature matrix X and target y.

    Steps:
    1. Map 'Weekend' and 'Revenue' (FALSO/VERDADERO or False/True) to 0/1.
    2. One-hot encode 'Month' and 'VisitorType' with drop_first=True.
    3. Separate X (all columns except Revenue) and y (Revenue).
    """
    processed = df.copy()
    processed["Weekend"] = normalize_boolean_series(processed["Weekend"])
    processed["Revenue"] = normalize_boolean_series(processed["Revenue"])

    processed = pd.get_dummies(
        processed,
        columns=CATEGORICAL_COLUMNS,
        drop_first=True,
    )

    y = processed["Revenue"].astype(int)
    X = processed.drop("Revenue", axis=1)
    return X, y


def prepare_single_session(
    payload: dict[str, Any],
    feature_columns: list[str],
) -> pd.DataFrame:
    """Convert a validated 17-attribute session payload into a 1-row DataFrame
    matching the exact feature columns expected by the trained Random Forest.
    """
    row: dict[str, Any] = {col: 0 for col in feature_columns}

    for num_col in NUMERIC_COLUMNS:
        if num_col in row:
            row[num_col] = float(payload[num_col])

    if "Weekend" in row:
        row["Weekend"] = parse_bool_value(payload["Weekend"])

    month_col = f"Month_{str(payload['Month']).strip()}"
    if month_col in row:
        row[month_col] = 1

    visitor_col = f"VisitorType_{str(payload['VisitorType']).strip()}"
    if visitor_col in row:
        row[visitor_col] = 1

    return pd.DataFrame([row], columns=feature_columns)


def get_dataset_summary(csv_path: str | Path) -> dict[str, Any]:
    """Compute summary statistics, class balance and column profiles for the CSV."""
    df = load_raw_dataframe(csv_path)
    revenue = normalize_boolean_series(df["Revenue"])
    weekend = normalize_boolean_series(df["Weekend"])

    total_rows = int(len(df))
    positive_count = int((revenue == 1).sum())
    negative_count = int((revenue == 0).sum())
    purchase_rate = round(positive_count / total_rows, 4) if total_rows else 0.0

    column_stats: list[dict[str, Any]] = []
    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        if col in NUMERIC_COLUMNS:
            numeric_series = pd.to_numeric(series, errors="coerce")
            column_stats.append(
                {
                    "name": col,
                    "type": "numeric",
                    "missing": missing_count,
                    "min": round(float(numeric_series.min()), 4),
                    "max": round(float(numeric_series.max()), 4),
                    "mean": round(float(numeric_series.mean()), 4),
                    "median": round(float(numeric_series.median()), 4),
                    "std": round(float(numeric_series.std()), 4),
                }
            )
        elif col in BOOLEAN_COLUMNS:
            norm = revenue if col == "Revenue" else weekend
            true_cnt = int((norm == 1).sum())
            false_cnt = int((norm == 0).sum())
            column_stats.append(
                {
                    "name": col,
                    "type": "boolean",
                    "missing": missing_count,
                    "unique": 2,
                    "true_count": true_cnt,
                    "false_count": false_cnt,
                    "true_ratio": round(true_cnt / total_rows, 4) if total_rows else 0.0,
                }
            )
        else:
            counts = series.astype(str).value_counts()
            column_stats.append(
                {
                    "name": col,
                    "type": "categorical",
                    "missing": missing_count,
                    "unique": int(counts.shape[0]),
                    "top": str(counts.index[0]) if len(counts) else None,
                    "top_count": int(counts.iloc[0]) if len(counts) else 0,
                }
            )

    return {
        "rows": total_rows,
        "columns": int(len(df.columns)),
        "column_names": list(df.columns),
        "missing_total": int(df.isna().sum().sum()),
        "class_balance": {
            "Sin Compra (0)": {
                "count": negative_count,
                "percentage": round((negative_count / total_rows) * 100, 2) if total_rows else 0.0,
            },
            "Con Compra (1)": {
                "count": positive_count,
                "percentage": round((positive_count / total_rows) * 100, 2) if total_rows else 0.0,
            },
            "purchase_rate": purchase_rate,
        },
        "column_stats": column_stats,
    }


def get_column_distribution(csv_path: str | Path, column: str) -> dict[str, Any]:
    """Compute counts and purchase rate grouped by a given dataset column."""
    df = load_raw_dataframe(csv_path)
    if column not in df.columns:
        raise ValueError(
            f"Columna '{column}' no existe. Columnas disponibles: {', '.join(df.columns)}"
        )

    work = pd.DataFrame(
        {
            "value": df[column],
            "revenue": normalize_boolean_series(df["Revenue"]),
        }
    )

    if column in BOOLEAN_COLUMNS:
        work["value"] = normalize_boolean_series(work["value"]).map(
            {0: "FALSO (0)", 1: "VERDADERO (1)"}
        )

    items: list[dict[str, Any]] = []
    if column in DISCRETE_DISTRIBUTION_COLUMNS:
        grouped = (
            work.groupby("value", dropna=False)["revenue"]
            .agg(total="count", purchases="sum")
            .reset_index()
        )
        if column == "Month":
            order_map = {m: idx for idx, m in enumerate(MONTH_ORDER)}
            grouped["_sort"] = grouped["value"].map(lambda v: order_map.get(str(v), 999))
            grouped = grouped.sort_values("_sort").drop(columns="_sort")
        elif column in ("OperatingSystems", "Browser", "Region", "TrafficType", "SpecialDay"):
            grouped = grouped.sort_values("value")

        for _, row in grouped.iterrows():
            total = int(row["total"])
            purchases = int(row["purchases"])
            no_purchases = total - purchases
            rate = purchases / total if total else 0.0
            items.append(
                {
                    "label": str(row["value"]),
                    "total": total,
                    "purchases": purchases,
                    "no_purchases": no_purchases,
                    "purchase_rate": round(rate, 4),
                    "purchase_rate_pct": round(rate * 100, 2),
                }
            )
    else:
        numeric_vals = pd.to_numeric(work["value"], errors="coerce")
        bins = pd.cut(numeric_vals, bins=10, include_lowest=True)
        work["bin"] = bins.astype(str)
        grouped = (
            work.groupby("bin", observed=False)["revenue"]
            .agg(total="count", purchases="sum")
            .reset_index()
        )
        for _, row in grouped.iterrows():
            total = int(row["total"])
            purchases = int(row["purchases"])
            rate = purchases / total if total else 0.0
            items.append(
                {
                    "label": str(row["bin"]),
                    "total": total,
                    "purchases": purchases,
                    "no_purchases": total - purchases,
                    "purchase_rate": round(rate, 4),
                    "purchase_rate_pct": round(rate * 100, 2),
                }
            )

    return {
        "column": column,
        "categories": items,
        "available_columns": list(df.columns),
    }


def get_paginated_rows(
    csv_path: str | Path,
    page: int = 1,
    page_size: int = 25,
) -> dict[str, Any]:
    """Return paginated rows from the CSV dataset."""
    df = load_raw_dataframe(csv_path)
    total_rows = int(len(df))
    page_size = max(1, min(page_size, 200))
    total_pages = max(1, math.ceil(total_rows / page_size))
    page = max(1, min(page, total_pages))

    start = (page - 1) * page_size
    end = start + page_size
    slice_df = df.iloc[start:end]

    rows: list[dict[str, Any]] = []
    for idx, record in slice_df.iterrows():
        item: dict[str, Any] = {"row_number": int(idx) + 1}
        for col in df.columns:
            val = record[col]
            if isinstance(val, (np.integer,)):
                val = int(val)
            elif isinstance(val, (np.floating,)):
                val = round(float(val), 6)
            elif isinstance(val, (np.bool_,)):
                val = bool(val)
            item[col] = val
        rows.append(item)

    return {
        "total_rows": total_rows,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
        "columns": list(df.columns),
        "rows": rows,
    }
