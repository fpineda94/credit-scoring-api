from pydantic import BaseModel, ConfigDict, Field


class CreditApplication(BaseModel):
    """Variables crudas, tal como vienen en application_train."""

    model_config = ConfigDict(extra="forbid")

    # Obligatorias
    amt_income_total: float = Field(gt=0)
    amt_credit: float = Field(gt=0)
    name_income_type: str
    name_education_type: str

    # Opcionales: el pipeline maneja los faltantes
    days_employed: int | None = Field(default=None, le=365243)
    amt_annuity: float | None = Field(default=None, gt=0)
    amt_goods_price: float | None = Field(default=None, gt=0)
    ext_source_1: float | None = Field(default=None, ge=0, le=1)
    ext_source_2: float | None = Field(default=None, ge=0, le=1)
    ext_source_3: float | None = Field(default=None, ge=0, le=1)
    own_car_age: float | None = Field(default=None, ge=0)
    days_last_phone_change: float | None = Field(default=None, le=0)
    days_id_publish: int | None = Field(default=None, le=0)
    region_rating_client_w_city: int | None = None
    region_population_relative: float | None = Field(default=None, ge=0, le=1)
    floorsmax_avg: float | None = Field(default=None, ge=0, le=1)
    occupation_type: str | None = None
    organization_type: str | None = None


class RiskFactor(BaseModel):
    feature: str
    impact_log_odds: float


class Prediction(BaseModel):
    default_probability: float
    decision: str
    top_risk_factors: list[RiskFactor]