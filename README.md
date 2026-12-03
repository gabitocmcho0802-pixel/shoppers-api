# Online Shoppers Intention API (Random Forest · TA TP III)

API REST en **Django 5.2 + Django REST Framework** y dashboard web interactivo (**Bootstrap 5 + Chart.js**) que implementa el algoritmo **Random Forest** para predecir la intención de compra (`Revenue`) sobre el dataset *Online Shoppers Purchasing Intention* (12,330 sesiones × 18 variables).

## Características principales

- **Reproducibilidad exacta del notebook:** carga el CSV con `sep=';'` y `encoding='utf-8-sig'` (elimina el BOM UTF-8), mapea `Weekend` y `Revenue` (`FALSO`/`VERDADERO` → `0`/`1`), aplica `pd.get_dummies(..., drop_first=True)` sobre `Month` y `VisitorType`, divide 70/30 (`random_state=30`) y entrena `RandomForestClassifier(n_estimators=100, random_state=42)`.
- **Métricas ampliadas:** exactitud, precisión, recall y F1-score por clase, matriz de confusión (TN, FP, FN, TP), **ROC-AUC**, **curva ROC** e **importancia de variables**.
- **Persistencia eficiente:** cada corrida se guarda en `.joblib` (`artifacts/`) y se registra en SQLite (`TrainingRun`). Las predicciones cargan el modelo en caché sin reentrenar.
- **Dashboard web responsive en español:** Resumen del modelo (`/`), Exploración de Datos (`/dataset/`), Entrenamiento y comparación (`/train/`) y Predictor en vivo (`/predict/`), con etiquetas claras para cualquier usuario.

## Endpoints REST (`/api/`)

| Método | Ruta | Descripción |
| --- | --- | --- |
| `GET` | `/api/dataset/summary/` | Filas, columnas, balance de clases y estadísticas por columna |
| `POST` | `/api/dataset/upload/` | Sube y activa un nuevo CSV con las mismas 18 columnas |
| `GET` | `/api/dataset/distribution/?col=Month` | Conteo por categoría y tasa de compra |
| `GET` | `/api/dataset/rows/?page=1` | Filas del CSV paginadas |
| `POST` | `/api/train/` | Entrena un nuevo Random Forest y guarda un `TrainingRun` |
| `GET` | `/api/runs/` | Historial de entrenamientos |
| `GET` | `/api/runs/{id}/metrics/` | Reporte de clasificación, exactitud, ROC-AUC y curva ROC |
| `GET` | `/api/runs/{id}/confusion-matrix/` | Matriz 2×2 (TN, FP, FN, TP) |
| `GET` | `/api/runs/{id}/feature-importance/` | Importancia ordenada de variables |
| `POST` | `/api/predict/` | Predice intención de compra y probabilidad para 17 atributos |
| `GET` | `/api/predictions/` | Historial de predicciones recientes |

## Ejecución en local

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
python manage.py migrate
python manage.py train_model
python manage.py runserver
```

Luego abre en el navegador:
- Dashboard: `http://127.0.0.1:8080/`

## Pruebas

```bash
python manage.py test
```
