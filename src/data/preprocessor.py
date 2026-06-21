import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.loader import DASS21Loader
from src.utils.logger import Logger


class DataPreprocessor:
    def __init__(
        self,
        target_columns: list[str] | None = None,
        feature_columns: list[str] | None = None,
        logger: Logger | None = None,
        test_size: float = 0.2,
        random_state: int = 42,
    ):
        self.feature_columns = feature_columns or DASS21Loader.DASS21_ITEM_COLS
        self.target_columns = target_columns or ["Depression", "Anxiety", "Stress"]
        self.logger = logger or Logger()
        self.test_size = test_size
        self.random_state = random_state

    def clean(self, data: pd.DataFrame) -> pd.DataFrame:
        start = time.perf_counter()
        self.logger.info("Iniciando limpieza de datos")
        df = data.copy()

        missing_before = df[self.feature_columns].isna().sum().sum()
        df = df.dropna(subset=self.feature_columns, how="any")
        missing_after = df[self.feature_columns].isna().sum().sum()
        removed = missing_before - missing_after
        if removed:
            self.logger.info("Filas eliminadas por valores nulos: %d", removed)

        for col in self.feature_columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].clip(lower=0, upper=3)
            df[col] = df[col].round(0).astype(int)

        df = df.drop_duplicates()
        elapsed = time.perf_counter() - start
        self.logger.time("DataPreprocessor.clean", elapsed)
        self.logger.info("Limpieza completada: %d filas restantes", df.shape[0])
        return df

    def encode(self, data: pd.DataFrame) -> pd.DataFrame:
        start = time.perf_counter()
        self.logger.info("Iniciando codificación de datos")
        df = data.copy()

        for col in self.feature_columns:
            df[col] = df[col].astype(np.int8)

        for col in self.target_columns:
            if col in df.columns:
                df[col] = df[col].astype("category")

        elapsed = time.perf_counter() - start
        self.logger.time("DataPreprocessor.encode", elapsed)
        return df

    def split(
        self, data: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        start = time.perf_counter()

        missing_targets = [c for c in self.target_columns if c not in data.columns]
        if missing_targets:
            self.logger.error("Columnas objetivo ausentes: %s", missing_targets)
            msg = f"Columnas objetivo requeridas no encontradas: {missing_targets}"
            raise ValueError(msg)

        X = data[self.feature_columns]
        y = data[self.target_columns[0]]

        stratify = y if y.value_counts().min() > 1 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=stratify,
        )

        elapsed = time.perf_counter() - start
        self.logger.time("DataPreprocessor.split", elapsed)
        self.logger.info(
            "Split completado: %d train / %d test", X_train.shape[0], X_test.shape[0]
        )
        return X_train, X_test, y_train, y_test
