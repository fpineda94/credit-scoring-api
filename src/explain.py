import sys
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
import shap
import os

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from src.tracker import MLFLOW_TRACKING_URI

MODEL_URI = os.getenv("MODEL_URI", "models:/Credit_Scoring_Production_Model@Champion")
THRESHOLD = 1000 / (1000 + 5000)  # supuestos: ganancia y pérdida por cliente


class CreditExplainer:
    """Predice y explica con el pipeline champion (requiere un modelo de árboles)."""

    def __init__(self, pipeline=None, threshold: float = THRESHOLD):
        if pipeline is None:
            mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
            pipeline = mlflow.sklearn.load_model(MODEL_URI)
        self.pipeline = pipeline
        self.threshold = threshold
        self.preprocessor = pipeline.named_steps["preprocessor"]
        self.explainer = shap.TreeExplainer(pipeline.named_steps["clf"])
        self.feature_names = self._original_names()

    def _original_names(self) -> list[str]:
        """Nombre de la variable de origen de cada columna transformada."""
        cat_cols = []
        for name, _, cols in self.preprocessor.transformers_:
            if name == "cat":
                cat_cols = list(cols)

        names = []
        for full_name in self.preprocessor.get_feature_names_out():
            prefix, col = full_name.split("__", 1)
            if prefix == "cat":  # agrupa las columnas one-hot
                col = max(
                    (c for c in cat_cols if col.startswith(f"{c}_")), key=len
                )
            names.append(col)
        return names

    def explain(self, X: pd.DataFrame, top_n: int = 3) -> list[dict]:
        probs = self.pipeline.predict_proba(X)[:, 1]
        X_model = self.pipeline[:-1].transform(X)
        shap_values = self.explainer.shap_values(X_model)

        results = []
        for prob, row in zip(probs, shap_values):
            impacts = pd.Series(row, index=self.feature_names)
            impacts = impacts.groupby(level=0).sum()
            # solo factores que AUMENTAN el riesgo
            top = impacts[impacts > 0].nlargest(top_n)
            results.append(
                {
                    "default_probability": round(float(prob), 4),
                    "decision": "REJECT" if prob >= self.threshold else "APPROVE",
                    "top_risk_factors": [
                        {"feature": f, "impact_log_odds": round(float(v), 4)}
                        for f, v in top.items()
                    ],
                }
            )
        return results


if __name__ == "__main__":
    from src.data_pipeline import get_data

    _, X_test, _, _ = get_data()
    for result in CreditExplainer().explain(X_test.head(3)):
        print(result)