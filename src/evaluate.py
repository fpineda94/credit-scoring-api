import logging
import sys
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from src.data_pipeline import get_data
from src.tracker import (
    DEFAULT_EXPERIMENT,
    MLFLOW_TRACKING_URI,
    calcular_metricas,
    calcular_metricas_negocio,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

METRIC_KEY = "cv_roc_auc"
METRIC_TO_OPTIMIZE = f"metrics.{METRIC_KEY}"
MODEL_NAME = "Credit_Scoring_Production_Model"


def evaluate_and_register_best_model():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()

    experiment = client.get_experiment_by_name(DEFAULT_EXPERIMENT)
    if not experiment:
        logger.error(f"No se encontró el experimento '{DEFAULT_EXPERIMENT}'")
        return

    logger.info(
        f"Buscando el mejor modelo en '{DEFAULT_EXPERIMENT}' ordenado por '{METRIC_TO_OPTIMIZE}'..."
    )

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=[f"{METRIC_TO_OPTIMIZE} DESC"],
    )

    if not runs:
        logger.warning("No se encontraron corridas registradas en MLflow.")
        return

    best_run = runs[0]
    best_run_id = best_run.info.run_id
    best_run_name = best_run.data.tags.get("mlflow.runName", "Desconocido")
    best_auc = best_run.data.metrics.get("cv_roc_auc", 0.0)
    best_gini = best_run.data.metrics.get("cv_gini", 0.0)
    best_ks = best_run.data.metrics.get("cv_ks", 0.0)

    logger.info("=" * 50)
    logger.info(f"MODELO GANADOR SELECCIONADO (CV): {best_run_name}")
    logger.info(f"Run ID: {best_run_id}")
    logger.info(f"CV ROC-AUC: {best_auc:.4f} | CV Gini: {best_gini:.4f} | CV KS: {best_ks:.4f}")
    logger.info("=" * 50)

    model_uri = f"runs:/{best_run_id}/model"

    logger.info(f"Registrando el modelo en el Model Registry como '{MODEL_NAME}'...")
    registered_model = mlflow.register_model(model_uri=model_uri, name=MODEL_NAME)

    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias="Champion",
        version=registered_model.version,
    )
    logger.info(
        f"La versión {registered_model.version} ha sido marcada con el alias 'Champion'."
    )

    # Evaluación final en el conjunto de prueba aislado (solo para el ganador)
    _, X_test, _, y_test = get_data(test_size=0.2)
    modelo = mlflow.sklearn.load_model(model_uri)
    _, y_prob, test_metrics = calcular_metricas(modelo, X_test, y_test)
    test_metrics.update(
        calcular_metricas_negocio(y_test, y_prob, threshold=1000 / 6000)
    )

    for k, v in test_metrics.items():
        client.log_metric(best_run_id, f"test_{k}", v)

    logger.info("Métricas finales en TEST (registradas en MLflow):")
    logger.info(test_metrics)


if __name__ == "__main__":
    evaluate_and_register_best_model()
