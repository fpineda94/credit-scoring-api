import pandas as pd
import numpy as np
#Sklearn modules
from sklearn.base import BaseEstimator, TransformerMixin


class CreditFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, drop_credit=True):
        self.drop_credit = drop_credit
        self.null_indicator_cols = ["ext_source_1", "ext_source_3", "own_car_age"]

    def fit(self, X: pd.DataFrame, y=None):
        if "amt_income_total" in X.columns:
            self.income_cap_ = X["amt_income_total"].quantile(0.99)
        else:
            self.income_cap_ = None
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # 1. Banderas de nulos con señal de riesgo (confirmadas en tu EDA)
        for col in self.null_indicator_cols:
            if col in df.columns:
                df[f"{col}_is_null"] = df[col].isna().astype(int)

        # 2. Limpieza de days_employed (anomalía 365243)
        if "days_employed" in df.columns:
            df["days_employed_anomaly"] = (df["days_employed"] == 365243).astype(int)
            df["days_employed"] = df["days_employed"].replace(365243, np.nan)
            # Convertimos días negativos a años positivos
            df["years_employed"] = -df["days_employed"] / 365.25
            df = df.drop(columns=["days_employed"])

        # 3. Conversión de days_birth a edad positiva en años
        if "days_birth" in df.columns:
            df["age_years"] = -df["days_birth"] / 365.25
            df = df.drop(columns=["days_birth"])

        # 4. Control del outlier en ingresos usando el tope aprendido en fit()
        if "amt_income_total" in df.columns and self.income_cap_ is not None:
            df["amt_income_total"] = df["amt_income_total"].clip(upper=self.income_cap_)

        # 5. Ratios financieros bancarios (evitando división entre cero)
        if "amt_credit" in df.columns and "amt_income_total" in df.columns:
            df["debt_to_income"] = df["amt_credit"] / (df["amt_income_total"] + 1e-6)

        if "amt_annuity" in df.columns and "amt_income_total" in df.columns:
            df["annuity_to_income"] = df["amt_annuity"] / (df["amt_income_total"] + 1e-6)

        if "amt_credit" in df.columns and "amt_goods_price" in df.columns:
            df["credit_to_goods_ratio"] = df["amt_credit"] / (df["amt_goods_price"] + 1e-6)

        if "amt_credit" in df.columns and "amt_annuity" in df.columns:
            df["credit_term_approx"] = df["amt_credit"] / (df["amt_annuity"] + 1e-6)

        # 6. Se quita amt_credit, después de usarlo en los ratios
        if self.drop_credit and "amt_credit" in df.columns:
            df = df.drop(columns=["amt_credit"])
        return df


