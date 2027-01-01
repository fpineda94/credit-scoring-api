import sys
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from src.explain import CreditExplainer
from src.schemas import CreditApplication, Prediction

TEXT_COLS = [
    "name_income_type",
    "name_education_type",
    "occupation_type",
    "organization_type",
]


def to_frame(application: CreditApplication) -> pd.DataFrame:
    df = pd.DataFrame([application.model_dump()])
    num_cols = df.columns.difference(TEXT_COLS)
    df[num_cols] = df[num_cols].astype(float)  # None -> NaN
    df[TEXT_COLS] = df[TEXT_COLS].astype(object).fillna(np.nan)
    return df


@asynccontextmanager
async def lifespan(app: FastAPI):
    explainer = CreditExplainer()  # carga el champion una sola vez

    # Solicitud de ejemplo para comparar columnas con las que espera el modelo
    example = to_frame(CreditApplication(
        amt_income_total=200000, amt_credit=500000,
        name_income_type="Working", name_education_type="Higher education",
        ))
    produced = explainer.pipeline.named_steps["features"].transform(example)
    missing = set(explainer.preprocessor.feature_names_in_) - set(produced.columns)
    if missing:
        raise RuntimeError(f"Faltan variables en el esquema: {sorted(missing)}")

    app.state.explainer = explainer
    yield

app = FastAPI(title="Credit Scoring API", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(application: CreditApplication, request: Request):
    return request.app.state.explainer.explain(to_frame(application))[0]