import logging
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector as selector
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "credit_database.db"
TABLE_NAME = "credit_scoring"
RANDOM_STATE = 101
TARGET = "target"

RAW_FEATURES = [
    "ext_source_1",
    "ext_source_2",
    "ext_source_3",
    "days_birth",
    "days_employed",
    "amt_income_total",
    "amt_credit",
    "amt_annuity",
    "amt_goods_price",
    "own_car_age",
    "days_last_phone_change",
    "days_id_publish",
    "region_rating_client_w_city",
    "region_population_relative",
    "occupation_type",
    "organization_type",
    "name_income_type",
    "name_education_type",
]


def load_data() -> pd.DataFrame:
    cols_sql = ", ".join(RAW_FEATURES + [TARGET])
    query = f"SELECT {cols_sql} FROM {TABLE_NAME}"
    with closing(sqlite3.connect(DB_PATH)) as connection:
        df = pd.read_sql(query, connection)
    df = df.replace({None: np.nan})
    logger.info(f"{len(df)} filas cargadas desde SQLite")
    return df


def split_data(df: pd.DataFrame, test_size: float = 0.2):
    logger.info("Separando datos de entrenamiento y prueba")
    X = df[RAW_FEATURES].copy()
    y = df[TARGET].astype(int)
    return train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Preprocesa las columnas que salen de CreditFeatures."""
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_transformer = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="faltante")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=0.01,
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        [
            ("num", Pipeline(num_steps), selector(dtype_include="number")),
            ("cat", cat_transformer, selector(dtype_exclude="number")),
        ]
    )


def get_data(test_size: float = 0.2):
    return split_data(load_data(), test_size=test_size)


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = get_data()
    logger.info(f"Train: {X_train.shape}, Test: {X_test.shape}")