import time
from typing import Any

import pandas as pd

from src.utils.logger import Logger


class DASS21Loader:
    DASS21_ITEM_COLS = [f"Q{i}" for i in range(1, 22)]
    DEFAULT_SCHEMA = {
        "required_item_columns": DASS21_ITEM_COLS,
        "optional_target_columns": ["Depression", "Anxiety", "Stress"],
        "likert_min": 0,
        "likert_max": 3,
    }

    def __init__(
        self,
        file_path: str,
        schema: dict[str, Any] | None = None,
        logger: Logger | None = None,
    ):
        self.file_path = file_path
        self.schema = schema if schema is not None else self.DEFAULT_SCHEMA
        self.logger = logger or Logger()

    def load(self) -> pd.DataFrame:
        start = time.perf_counter()
        self.logger.info("Iniciando carga desde: %s", self.file_path)
        try:
            data = pd.read_csv(self.file_path)
        except FileNotFoundError:
            self.logger.error("Archivo no encontrado: %s", self.file_path)
            raise
        except pd.errors.EmptyDataError:
            self.logger.error("El archivo está vacío: %s", self.file_path)
            raise
        except pd.errors.ParserError as e:
            self.logger.error("Error de parseo al leer CSV: %s", e)
            raise

        if not self.validate_schema(data):
            self.logger.error("Esquema del dataset inválido: %s", self.file_path)
            msg = "El dataset no cumple con el esquema esperado de DASS-21"
            raise ValueError(msg)

        elapsed = time.perf_counter() - start
        self.logger.time("DASS21Loader.load", elapsed)
        self.logger.info(
            "Dataset cargado: %d filas, %d columnas", data.shape[0], data.shape[1]
        )
        return data

    def validate_schema(self, data: pd.DataFrame) -> bool:
        required = self.schema["required_item_columns"]
        missing = [col for col in required if col not in data.columns]
        if missing:
            self.logger.error("Columnas requeridas ausentes: %s", missing)
            return False

        likert_min = self.schema["likert_min"]
        likert_max = self.schema["likert_max"]
        for col in required:
            col_series = data[col]
            if not pd.api.types.is_numeric_dtype(col_series):
                self.logger.error("Columna %s no es numérica", col)
                return False
            if col_series.isna().any():
                self.logger.warning("Columna %s contiene valores nulos", col)
            out_of_range = ~col_series.between(likert_min, likert_max) & col_series.notna()
            if out_of_range.any():
                self.logger.warning(
                    "Columna %s tiene %d valores fuera de rango [%d, %d]",
                    col, out_of_range.sum(), likert_min, likert_max,
                )

        self.logger.info("Esquema validado correctamente (%d columnas)", len(required))
        return True
