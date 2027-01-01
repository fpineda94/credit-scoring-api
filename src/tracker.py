import logging
from pathlib import Path
from typing import Tuple

import mlflow
import mlflow.sklearn
import numpy as np
from scipy.stats import ks_2samp
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_predict

ROOT_DIR = Path(__file__).resolve().parent.parent
MLFLOW_TRACKING_URI = f"sqlite:///{ROOT_DIR}/mlflow.db"
DEFAULT_EXPERIMENT = "home_credit_risk_scoring_no_age"

logger = logging.getLogger(__name__)


def calcular_metricas(modelo, X, y) -> Tuple[np.ndarray, np.ndarray, dict]:
    y_pred = modelo.predict(X)
    y_prob = modelo.predict_proba(X)[:, 1]

    auc = roc_auc_score(y, y_prob)
    metricas = {
        "roc_auc": auc,
        "gini": 2 * auc - 1,
        "ks": ks_2samp(y_prob[y == 1], y_prob[y == 0]).statistic,
        "avg_precision": average_precision_score(y, y_prob),
        "brier": brier_score_loss(y, y_prob),
    }
    return y_pred, y_prob, metricas


def calcular_metricas_negocio(
    y_test,
    y_prob,
    threshold: float = 1000 / 6000,
    ganancia_bueno: float = 1000.0,
    perdida_default: float = 5000.0,
) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    total = tn + fp + fn + tp
    aprobados = tn + fn

    return {
        "threshold": threshold,
        "tasa_aprobacion": aprobados / total if total else 0.0,
        "tasa_impago_aprobadas": fn / aprobados if aprobados else 0.0,
        "morosos_detectados": tp / (tp + fn) if (tp + fn) else 0.0,
        "buenos_rechazados": fp / (tn + fp) if (tn + fp) else 0.0,
        "ganancia_esperada": (tn * ganancia_bueno) - (fn * perdida_default),
    }


def tracking_mlflow(
    modelo,
    X_train,
    y_train,
    cv,
    run_name: str,
    params: dict,
    experiment_name: str = DEFAULT_EXPERIMENT,
) -> dict:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(experiment_name)

    y_prob = cross_val_predict(
        modelo, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]

    auc = roc_auc_score(y_train, y_prob)
    metricas = {
        "cv_roc_auc": auc,
        "cv_gini": 2 * auc - 1,
        "cv_ks": ks_2samp(y_prob[y_train == 1], y_prob[y_train == 0]).statistic,
        "cv_avg_precision": average_precision_score(y_train, y_prob),
        "cv_brier": brier_score_loss(y_train, y_prob),
    }

    with mlflow.start_run(run_name=run_name):
        if params:
            mlflow.log_params(params)
        mlflow.log_metrics(metricas)
        mlflow.sklearn.log_model(
            modelo,
            name="model",
            skops_trusted_types=[
                "numpy.dtype",
                "collections.OrderedDict",
                "sklearn.compose._column_transformer.make_column_selector",
                "src.features.CreditFeatures",
                "lightgbm.basic.Booster",
                "lightgbm.sklearn.LGBMClassifier",
                "xgboost.core.Booster",
                "xgboost.sklearn.XGBClassifier",
            ],
        )
        logger.info(f"Run '{run_name}' registrado en MLflow")
        logger.info(f"Métricas CV registradas: {metricas}")

    return metricas
