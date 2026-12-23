import sqlite3
import pandas as pd
from pathlib import Path
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# Data path
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def sql_data():
    csv_path = DATA_DIR / "raw" / "application_train.csv"
    db_path = DATA_DIR / "credit_database.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)

    if not csv_path.exists():
        logger.error(f"No se encontró el archivo {csv_path}")
        raise FileNotFoundError(csv_path)

    logger.info(f"Leyendo el CSV desde {csv_path}")
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.lower().str.replace("-", "_").str.replace(" ", "_")
    logger.info(f"{len(df)} filas, {len(df.columns)} columnas leídas")

    with sqlite3.connect(db_path) as connection:
        df.to_sql("credit_scoring", con=connection, if_exists="replace", index=False)
    logger.info(f"Carga a SQLite completada correctamente en {db_path}")


if __name__ == "__main__":
    sql_data()
