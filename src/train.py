import logging
import sys
from pathlib import Path

from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from src.data_pipeline import RANDOM_STATE, build_preprocessor, get_data
from src.features import CreditFeatures
from src.tracker import tracking_mlflow

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


def build_models() -> dict:
    return {
        "logreg_baseline": {
            "scale_numeric": True,
            "estimator": LogisticRegression(
                max_iter=1000,
                solver="lbfgs",
                random_state=RANDOM_STATE,
            ),
            "param_grid": {
                "clf__alpha": [100.0, 10.0, 1.0, 0.1],
            },
        },
        "lightgbm": {
            "scale_numeric": False,
            "estimator": LGBMClassifier(
                random_state=RANDOM_STATE,
                verbose=-1,
            ),
            "param_grid": {
                "clf__n_estimators": [200, 400],
                "clf__learning_rate": [0.03, 0.05],
                "clf__num_leaves": [31, 63],
            },
        },
        "xgboost": {
            "scale_numeric": False,
            "estimator": XGBClassifier(
                eval_metric="auc",
                tree_method="hist",
                random_state=RANDOM_STATE,
            ),
            "param_grid": {
                "clf__n_estimators": [200, 400],
                "clf__learning_rate": [0.03, 0.05],
                "clf__max_depth": [4, 6],
            },
        },
    }


def train():
    try:
        logger.info("Cargando y preparando datos desde el data pipeline...")
        X_train, _, y_train, _ = get_data(test_size=0.2)
    except Exception as e:
        logger.critical(f"Error crítico al cargar los datos: {e}")
        raise

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = build_models()

    for run_name, cfg in models.items():
        logger.info("=" * 50)
        logger.info(f"Entrenando '{run_name}' con GridSearchCV (cv=5)...")

        pipe = Pipeline(
            [
                ("features", CreditFeatures()),
                ("preprocessor", build_preprocessor(scale_numeric=cfg["scale_numeric"])),
                ("clf", cfg["estimator"]),
            ]
        )

        grid = GridSearchCV(
            estimator=pipe,
            param_grid=cfg["param_grid"],
            cv=cv,
            scoring="roc_auc",
            n_jobs=-1,
            verbose=1,
        )
        grid.fit(X_train, y_train)

        logger.info(f"[{run_name}] Mejor ROC-AUC CV: {grid.best_score_:.4f}")
        logger.info(f"[{run_name}] Mejores hiperparámetros: {grid.best_params_}")

        tracking_mlflow(
            modelo=grid.best_estimator_,
            X_train=X_train,
            y_train=y_train,
            cv=cv,
            run_name=run_name,
            params=grid.best_params_,
        )


if __name__ == "__main__":
    train()
