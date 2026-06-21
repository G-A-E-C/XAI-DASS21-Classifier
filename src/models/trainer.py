import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold

from src.utils.logger import Logger


class RandomForestTrainer:
    def __init__(
        self,
        hyperparameters: dict[str, Any] | None = None,
        f1_threshold: float = 0.8,
        cv_folds: int = 5,
        random_state: int = 42,
        logger: Logger | None = None,
    ):
        self.hyperparameters = hyperparameters or {}
        self.f1_threshold = f1_threshold
        self.cv_folds = cv_folds
        self.random_state = random_state
        self.logger = logger or Logger()
        self._model: RandomForestClassifier | None = None

    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> "RandomForestTrainer":
        start = time.perf_counter()
        self.logger.info(
            "Iniciando entrenamiento: %d muestras, %d características",
            X_train.shape[0],
            X_train.shape[1],
        )

        params = {
            "n_estimators": 100,
            "max_depth": None,
            "random_state": self.random_state,
            "n_jobs": -1,
            "class_weight": "balanced",
        }
        params.update(self.hyperparameters)

        self._model = RandomForestClassifier(**params)
        self._model.fit(X_train, y_train)

        elapsed = time.perf_counter() - start
        self.logger.time("RandomForestTrainer.train", elapsed)
        return self

    def cross_validate(
        self, X: pd.DataFrame, y: pd.Series
    ) -> dict[str, dict[str, float]]:
        start = time.perf_counter()
        self.logger.info(
            "Iniciando validación cruzada: k=%d, %d muestras",
            self.cv_folds,
            X.shape[0],
        )

        skf = StratifiedKFold(
            n_splits=self.cv_folds, shuffle=True, random_state=self.random_state
        )

        fold_metrics: list[dict[str, float]] = []
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
            X_fold_train, X_fold_val = X.iloc[train_idx], X.iloc[val_idx]
            y_fold_train, y_fold_val = y.iloc[train_idx], y.iloc[val_idx]

            fold_model = RandomForestClassifier(
                n_estimators=100,
                random_state=self.random_state,
                n_jobs=-1,
                class_weight="balanced",
            )
            fold_model.fit(X_fold_train, y_fold_train)
            y_pred = fold_model.predict(X_fold_val)

            fold_metrics.append(
                {
                    "precision": precision_score(
                        y_fold_val, y_pred, average="macro", zero_division=0
                    ),
                    "recall": recall_score(
                        y_fold_val, y_pred, average="macro", zero_division=0
                    ),
                    "f1": f1_score(
                        y_fold_val, y_pred, average="macro", zero_division=0
                    ),
                }
            )
            self.logger.info(
                "Fold %d/%d | precisión=%.4f | recall=%.4f | f1=%.4f",
                fold,
                self.cv_folds,
                fold_metrics[-1]["precision"],
                fold_metrics[-1]["recall"],
                fold_metrics[-1]["f1"],
            )

        elapsed = time.perf_counter() - start
        self.logger.time("RandomForestTrainer.cross_validate", elapsed)

        avg: dict[str, float] = {metric: np.mean([f[metric] for f in fold_metrics]) for metric in fold_metrics[0]}
        std: dict[str, float] = {f"{metric}_std": np.std([f[metric] for f in fold_metrics]) for metric in fold_metrics[0]}

        self.logger.info(
            "CV promedio | precisión=%.4f±%.4f | recall=%.4f±%.4f | f1=%.4f±%.4f",
            avg["precision"], std["precision_std"],
            avg["recall"], std["recall_std"],
            avg["f1"], std["f1_std"],
        )

        return {"per_fold": fold_metrics, "average": avg, "std": std}

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self._model is None:
            self.logger.error("Modelo no entrenado: ejecute train() primero")
            raise RuntimeError("Modelo no entrenado. Ejecute train() primero.")
        start = time.perf_counter()
        predictions = self._model.predict(X)
        elapsed = time.perf_counter() - start
        self.logger.time("RandomForestTrainer.predict", elapsed)
        return predictions

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
        if self._model is None:
            self.logger.error("Modelo no entrenado: ejecute train() primero")
            raise RuntimeError("Modelo no entrenado. Ejecute train() primero.")
        start = time.perf_counter()
        y_pred = self._model.predict(X_test)
        metrics = {
            "precision": precision_score(y_test, y_pred, average="macro", zero_division=0),
            "recall": recall_score(y_test, y_pred, average="macro", zero_division=0),
            "f1": f1_score(y_test, y_pred, average="macro", zero_division=0),
        }
        elapsed = time.perf_counter() - start
        self.logger.time("RandomForestTrainer.evaluate", elapsed)
        self.logger.info(
            "Evaluación | precisión=%.4f | recall=%.4f | f1=%.4f",
            metrics["precision"],
            metrics["recall"],
            metrics["f1"],
        )

        if metrics["f1"] < self.f1_threshold:
            self.logger.warning(
                "F1-Score (%.4f) por debajo del umbral (%.2f). "
                "Modo de explicación deshabilitado.",
                metrics["f1"],
                self.f1_threshold,
            )
        else:
            self.logger.info(
                "F1-Score (%.4f) supera el umbral (%.2f). "
                "Modo de explicación habilitado.",
                metrics["f1"],
                self.f1_threshold,
            )

        return metrics

    def save(self, path: str) -> str:
        if self._model is None:
            self.logger.error("Modelo no entrenado: ejecute train() primero")
            raise RuntimeError("Modelo no entrenado. Ejecute train() primero.")
        start = time.perf_counter()
        joblib.dump(self._model, path)
        elapsed = time.perf_counter() - start
        self.logger.time("RandomForestTrainer.save", elapsed)
        self.logger.info("Modelo persistido en: %s", path)
        return path

    def load(self, path: str) -> "RandomForestTrainer":
        start = time.perf_counter()
        self._model = joblib.load(path)
        elapsed = time.perf_counter() - start
        self.logger.time("RandomForestTrainer.load", elapsed)
        self.logger.info("Modelo cargado desde: %s", path)
        return self

    def get_model(self) -> RandomForestClassifier:
        if self._model is None:
            self.logger.error("Modelo no entrenado: ejecute train() primero")
            raise RuntimeError("Modelo no entrenado. Ejecute train() primero.")
        return self._model

    @property
    def is_trained(self) -> bool:
        return hasattr(self, "_model") and self._model is not None
