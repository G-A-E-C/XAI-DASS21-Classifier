import time

import numpy as np
import pandas as pd

from src.data.loader import DASS21Loader
from src.data.preprocessor import DataPreprocessor
from src.explain.shap_explainer import SHAPExplainer
from src.models.trainer import RandomForestTrainer
from src.reporting.exporter import ReportExporter
from src.utils.logger import Logger


class PipelineOrchestrator:
    VALID_STATES = [
        "IDLE",
        "CARGANDO",
        "PREPROCESANDO",
        "ENTRENANDO",
        "DIAGNÓSTICO_GENERADO",
    ]

    def __init__(self, logger: Logger | None = None):
        self.logger = logger or Logger()
        self.loader: DASS21Loader | None = None
        self.preprocessor: DataPreprocessor | None = None
        self.trainer: RandomForestTrainer | None = None
        self.explainer: SHAPExplainer | None = None
        self.exporter: ReportExporter | None = None
        self._state: str = "IDLE"
        self._data: pd.DataFrame | None = None
        self.X_train: pd.DataFrame | None = None
        self.X_test: pd.DataFrame | None = None
        self.y_train: pd.Series | None = None
        self.y_test: pd.Series | None = None

    def run_load(self, file_path: str) -> pd.DataFrame:
        self._transition("CARGANDO")
        self.loader = DASS21Loader(file_path, logger=self.logger)
        self._data = self.loader.load()

        self._transition("PREPROCESANDO")
        self.preprocessor = DataPreprocessor(logger=self.logger)
        cleaned = self.preprocessor.clean(self._data)
        encoded = self.preprocessor.encode(cleaned)
        self.X_train, self.X_test, self.y_train, self.y_test = self.preprocessor.split(
            encoded
        )

        self.logger.info(
            "Pipeline: datos listos (%d train, %d test)",
            self.X_train.shape[0],
            self.X_test.shape[0],
        )
        return self._data

    def run_train(self) -> dict:
        if self.X_train is None:
            self.logger.error("No hay datos: ejecute run_load() primero")
            raise RuntimeError("No hay datos. Ejecute run_load() primero.")

        self._transition("ENTRENANDO")
        self.trainer = RandomForestTrainer(logger=self.logger)
        self.trainer.train(self.X_train, self.y_train)
        cv_results = self.trainer.cross_validate(self.X_train, self.y_train)
        metrics = self.trainer.evaluate(self.X_test, self.y_test)

        if metrics["f1"] >= self.trainer.f1_threshold:
            self.explainer = SHAPExplainer(logger=self.logger)
            self.explainer.fit(self.trainer.get_model())
            self.exporter = ReportExporter(logger=self.logger)
            self._state = "DIAGNÓSTICO_GENERADO"
            self.logger.info(
                "Pipeline: modelo entrenado y explainer listo (F1=%.4f)",
                metrics["f1"],
            )
        else:
            self.logger.warning(
                "Pipeline: F1=%.4f no supera umbral (%.2f). "
                "Explainer no disponible.",
                metrics["f1"],
                self.trainer.f1_threshold,
            )

        return {
            "metrics": metrics,
            "cross_validation": {
                "average": cv_results["average"],
                "std": cv_results["std"],
            },
        }

    def run_predict(
        self, X: pd.DataFrame
    ) -> tuple[np.ndarray, list[dict] | None]:
        if self._state == "ENTRENANDO":
            self.logger.error("Pipeline en estado ENTRENANDO: predicción bloqueada")
            raise RuntimeError(
                "Pipeline en estado ENTRENANDO. Espere a que termine."
            )
        if self.trainer is None or not self.trainer.is_trained:
            self.logger.error("Modelo no entrenado: ejecute run_train() primero")
            raise RuntimeError("Modelo no entrenado. Ejecute run_train() primero.")

        predictions = self.trainer.predict(X)

        explanations = None
        if self._state == "DIAGNÓSTICO_GENERADO" and self.explainer is not None:
            explanations = self.explainer.explain_local(X)

        return predictions, explanations

    def run_explain(self, X: pd.DataFrame, idx: int = 0, save_path: str | None = None):
        if self._state != "DIAGNÓSTICO_GENERADO":
            self.logger.error(
                "Pipeline en estado %s: explicaciones no disponibles", self._state
            )
            raise RuntimeError(
                "Las explicaciones solo están disponibles en estado "
                "DIAGNÓSTICO_GENERADO."
            )

        explanations = self.explainer.explain_local(X)
        fig = self.explainer.plot_waterfall(
            explanations[idx], idx=idx, save_path=save_path
        )
        self.logger.info("Pipeline: gráfico waterfall generado para muestra %d", idx)
        return explanations, fig

    def run_export(self, path: str) -> str:
        if self._state != "DIAGNÓSTICO_GENERADO":
            self.logger.warning(
                "Pipeline en estado %s: no hay resultados para exportar", self._state
            )
            return ""

        predictions_arr = self.trainer.predict(self.X_test)
        preds_dict = {
            "values": predictions_arr,
            "true_values": self.y_test.values if self.y_test is not None else None,
        }
        self.exporter.export_predictions(preds_dict, path)

        explanations = self.explainer.explain_local(self.X_test)
        self.exporter.export_shap_values(explanations, path)

        report = {
            "predictions": predictions_arr,
            "true_values": self.y_test.values if self.y_test is not None else None,
            "shap_explanations": explanations,
        }
        combined_path = self.exporter.export_combined(report, path)

        self.logger.info("Pipeline: resultados exportados a %s", combined_path)
        return combined_path

    def get_state(self) -> str:
        return self._state

    def _transition(self, new_state: str) -> None:
        self.logger.info("Pipeline: %s → %s", self._state, new_state)
        self._state = new_state
