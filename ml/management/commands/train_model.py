"""Management command to train the Online Shoppers Random Forest model."""

from django.core.management.base import BaseCommand

from ml.services.training import execute_training_run


class Command(BaseCommand):
    help = (
        "Entrena el modelo Random Forest con los parámetros del notebook "
        "(n_estimators=100, test_size=0.3, random_state=30, model_random_state=42) "
        "y guarda el artefacto .joblib junto con las métricas en la base de datos."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--n-estimators",
            type=int,
            default=100,
            help="Número de árboles del Random Forest (default: 100).",
        )
        parser.add_argument(
            "--test-size",
            type=float,
            default=0.3,
            help="Proporción del conjunto de prueba (default: 0.3).",
        )
        parser.add_argument(
            "--random-state",
            type=int,
            default=30,
            help="Semilla para train_test_split (default: 30, igual al notebook).",
        )
        parser.add_argument(
            "--model-random-state",
            type=int,
            default=42,
            help="Semilla para RandomForestClassifier (default: 42, igual al notebook).",
        )
        parser.add_argument(
            "--max-depth",
            type=int,
            default=None,
            help="Profundidad máxima de los árboles (default: None / sin límite).",
        )
        parser.add_argument(
            "--csv-path",
            type=str,
            default=None,
            help="Ruta opcional a un archivo CSV alternativo.",
        )

    def handle(self, *args, **options):
        self.stdout.write(self.style.NOTICE("Entrenando Random Forest (Online Shoppers)..."))
        run = execute_training_run(
            n_estimators=options["n_estimators"],
            test_size=options["test_size"],
            random_state=options["random_state"],
            model_random_state=options["model_random_state"],
            max_depth=options["max_depth"],
            csv_path=options["csv_path"],
        )

        classes = run.classification_report.get("classes", {})
        c0 = classes.get("Sin Compra (0)", {})
        c1 = classes.get("Con Compra (1)", {})
        cm = run.confusion_matrix

        self.stdout.write(self.style.SUCCESS(f"Entrenamiento completado (Run #{run.id}) en {run.training_time_seconds}s"))
        self.stdout.write(f"  Modelo guardado en : {run.model_path}")
        self.stdout.write(f"  Train / Test       : {run.train_samples} / {run.test_samples}")
        self.stdout.write(f"  Accuracy           : {run.accuracy:.4f}")
        self.stdout.write(f"  ROC-AUC            : {run.roc_auc:.4f}")
        self.stdout.write(
            f"  Sin Compra (0)     : P={c0.get('precision'):.2f} R={c0.get('recall'):.2f} "
            f"F1={c0.get('f1'):.2f} (n={c0.get('support')})"
        )
        self.stdout.write(
            f"  Con Compra (1)     : P={c1.get('precision'):.2f} R={c1.get('recall'):.2f} "
            f"F1={c1.get('f1'):.2f} (n={c1.get('support')})"
        )
        self.stdout.write(
            f"  Matriz Confusión   : TN={cm.get('tn')} FP={cm.get('fp')} "
            f"FN={cm.get('fn')} TP={cm.get('tp')}"
        )
