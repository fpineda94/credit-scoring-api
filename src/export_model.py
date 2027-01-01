import shutil
from pathlib import Path

import mlflow

ROOT_DIR = Path(__file__).resolve().parent.parent
dst = ROOT_DIR / "models"
shutil.rmtree(dst, ignore_errors=True)
dst.mkdir(parents=True, exist_ok=True)

mlflow.set_tracking_uri(f"sqlite:///{ROOT_DIR}/mlflow.db")

shutil.rmtree(ROOT_DIR / "models", ignore_errors=True)
mlflow.artifacts.download_artifacts(
    artifact_uri="models:/Credit_Scoring_Production_Model@Champion",
    dst_path=str(ROOT_DIR / "models"),
)