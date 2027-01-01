# Credit Scoring API

Sistema de extremo a extremo que estima la probabilidad de impago de una solicitud de crédito, decide si aprobarla y explica los factores que aumentan su riesgo. Se sirve como API REST con FastAPI y Docker.

> Proyecto de demostración con datos públicos. No debe usarse para decidir sobre solicitantes reales.

## Resultados

Modelo final: **XGBoost**, sin edad ni género como variables. Métricas en el conjunto de prueba (20% de 307,511 solicitudes):

| ROC-AUC | Gini | KS | PR-AUC | Brier |
|---|---|---|---|---|
| 0.755 | 0.509 | 0.379 | 0.236 | 0.068 |

La tasa de impago es de 8.07%, que es también la referencia de PR-AUC para un modelo al azar.

### Política de decisión

Supuestos: +1,000 por cada buen cliente aprobado y −5,000 por cada moroso aprobado (unidades monetarias ficticias). Se rechaza si la probabilidad de impago es de al menos 1000 / 6000 = 0.167.

| | Aprobar a todos | Con el modelo |
|---|---|---|
| Tasa de aprobación | 100% | 88.0% |
| Impago en aprobados | 8.07% | 5.74% |
| Ganancia en prueba | 31.71 M | 35.49 M (**+11.9%**) |

El modelo rechaza al 37.4% de los morosos y al 9.7% de los buenos clientes.

## Decisiones de modelado

- **Edad:** quitarla redujo el ROC-AUC en validación cruzada de 0.764 a 0.762. Se consideró un costo aceptable para no usar una variable sensible.
- **Género:** no se usa como variable.
- **Sin balanceo de clases:** el punto de corte depende de las probabilidades, y ponderar las clases las distorsiona.
- **Nulos informativos:** indicadores para `ext_source_1`, `ext_source_3` y `own_car_age`.
- **Anomalía:** `days_employed = 365243` se convierte en nulo y se marca con un indicador.
- **Selección:** el ganador se elige por validación cruzada estratificada (5 particiones). La prueba se usa solo para evaluarlo.

La regresión logística de referencia obtuvo 0.745 de ROC-AUC en validación cruzada, frente a 0.764 de XGBoost (comparación hecha cuando el modelo todavía incluía la edad).

## Estructura

```
src/
├── ingest_data.py     # carga de datos
├── features.py        # transformaciones (CreditFeatures)
├── data_pipeline.py   # lectura, partición y preprocesamiento
├── train.py           # GridSearchCV: logística, LightGBM, XGBoost
├── tracker.py         # métricas y registro en MLflow
├── evaluate.py        # registra el champion y lo evalúa en prueba
├── explain.py         # decisión y explicación con SHAP
├── export_model.py    # exporta el champion para Docker
├── schemas.py         # validación con Pydantic
└── api.py             # FastAPI
tests/
└── test_api.py
```

## Cómo reproducirlo

Requiere Python 3.12, [uv](https://docs.astral.sh/uv/) y los datos de [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk). Los datos no se incluyen en el repositorio.

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt

python src/ingest_data.py
python src/train.py
python src/evaluate.py
python -m pytest -v
uvicorn src.api:app --reload
```

### Docker

```bash
python src/export_model.py
docker build -t credit-scoring-api .
docker run --rm -p 8000:8000 credit-scoring-api
```

## Uso de la API

Documentación interactiva en `http://127.0.0.1:8000/docs`.

- `GET /health`: estado del servicio.
- `POST /predict`: probabilidad, decisión y hasta 3 factores de riesgo.

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"amt_income_total": 200000, "amt_credit": 500000,
       "name_income_type": "Working",
       "name_education_type": "Higher education",
       "ext_source_2": 0.6}'
```

La respuesta contiene `default_probability`, `decision` (`APPROVE` o `REJECT`) y `top_risk_factors`. El campo `impact_log_odds` es la contribución SHAP en escala logarítmica, no en puntos de probabilidad.

## Limitaciones

- Solo hay desempeño de créditos otorgados (sesgo de selección).
- La partición es aleatoria: no hay validación *out-of-time*.
- `ext_source_*` son puntajes externos de contenido desconocido y pesan mucho en el modelo.
- Los montos de ganancia y pérdida son supuestos.
- Excluir edad y género no garantiza un trato equitativo, porque otras variables se relacionan con ellos.

## Trabajo futuro

- Comparar tasas de aprobación por grupos de edad y género.
- Curva de calibración y sensibilidad de la política a los supuestos de costo.
- Monitoreo de *drift* (PSI).
- *Scorecard* con WoE como comparación.
- Integración continua.