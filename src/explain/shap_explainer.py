import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier

from src.utils.logger import Logger


class SHAPExplainer:
    def __init__(self, logger: Logger | None = None):
        self.explainer: shap.TreeExplainer | None = None
        self._model: RandomForestClassifier | None = None
        self._expected_value: float | np.ndarray | None = None
        self.logger = logger or Logger()
        self._fitted: bool = False

    def fit(self, model: RandomForestClassifier) -> "SHAPExplainer":
        start = time.perf_counter()
        self.logger.info("Inicializando SHAP TreeExplainer")
        self._model = model
        self.explainer = shap.TreeExplainer(model)
        self._expected_value = self.explainer.expected_value
        self._fitted = True
        elapsed = time.perf_counter() - start
        self.logger.time("SHAPExplainer.fit", elapsed)
        return self

    def explain_local(self, X: pd.DataFrame) -> list:
        if self.explainer is None:
            self.logger.error("Explainer no inicializado: ejecute fit() primero")
            raise RuntimeError("Explainer no inicializado. Ejecute fit() primero.")

        start = time.perf_counter()
        shap_values = self.explainer.shap_values(X)
        elapsed = time.perf_counter() - start
        self.logger.time("SHAPExplainer.explain_local", elapsed)

        if elapsed > 1.0:
            self.logger.warning(
                "Tiempo SHAP (%.4fs) excede el límite de 1s", elapsed
            )

        n_classes = shap_values.shape[2] if shap_values.ndim == 3 else 1
        result = []
        for i in range(len(X)):
            if n_classes > 1:
                result.append(
                    {
                        "values": shap_values[:, :, 1][i] if n_classes > 2 else shap_values[:, :, 1][i],
                        "base_value": self._expected_value[1] if isinstance(self._expected_value, np.ndarray) else self._expected_value,
                        "features": X.iloc[i].values,
                        "feature_names": list(X.columns),
                        "idx": i,
                    }
                )
            else:
                result.append(
                    {
                        "values": shap_values[i],
                        "base_value": float(self._expected_value) if isinstance(self._expected_value, (float, np.floating)) else self._expected_value,
                        "features": X.iloc[i].values,
                        "feature_names": list(X.columns),
                        "idx": i,
                    }
                )
        return result

    def plot_waterfall(
        self, explanation: dict, idx: int = 0, show: bool = False, save_path: str | None = None
    ):
        if self.explainer is None:
            raise RuntimeError("Explainer no inicializado. Ejecute fit() primero.")

        start = time.perf_counter()
        shap_values = explanation["values"]
        base_value = explanation["base_value"]
        feature_names = explanation["feature_names"]
        features = explanation["features"]

        shap.waterfall_plot(
            shap.Explanation(
                values=shap_values,
                base_values=base_value,
                data=features,
                feature_names=feature_names,
            ),
            show=show,
        )

        fig = plt.gcf()
        if save_path:
            fig.savefig(save_path, bbox_inches="tight", dpi=150)
            self.logger.info("Waterfall guardado en: %s", save_path)

        elapsed = time.perf_counter() - start
        self.logger.time("SHAPExplainer.plot_waterfall", elapsed)
        return fig

    def plot_summary(
        self,
        X: pd.DataFrame,
        shap_values: np.ndarray | None = None,
        show: bool = False,
        save_path: str | None = None,
    ):
        if self.explainer is None:
            raise RuntimeError("Explainer no inicializado. Ejecute fit() primero.")

        start = time.perf_counter()
        if shap_values is None:
            shap_values = self.explainer.shap_values(X)

        shap.summary_plot(shap_values, X, show=show)
        fig = plt.gcf()
        if save_path:
            fig.savefig(save_path, bbox_inches="tight", dpi=150)
            self.logger.info("Summary plot guardado en: %s", save_path)

        plt.close("all")
        elapsed = time.perf_counter() - start
        self.logger.time("SHAPExplainer.plot_summary", elapsed)
        return fig

    @property
    def is_fitted(self) -> bool:
        return self._fitted
