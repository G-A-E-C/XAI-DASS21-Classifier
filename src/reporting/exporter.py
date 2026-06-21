import json
import time

import numpy as np
import pandas as pd

from src.utils.logger import Logger


class ReportExporter:
    def __init__(self, output_dir: str = ".", fmt: str = "csv", logger: Logger | None = None):
        self.output_dir = output_dir
        self.format = fmt
        self.logger = logger or Logger()

    def export_predictions(self, predictions: dict, path: str) -> str:
        start = time.perf_counter()
        df = pd.DataFrame(
            {
                "Predicción": predictions["values"],
                "Real": predictions.get("true_values", [None] * len(predictions["values"])),
            }
        )
        resolved_path = f"{path}.csv" if self.format == "csv" else f"{path}.json"

        if self.format == "csv":
            df.to_csv(resolved_path, index=False)
        else:
            df.to_json(resolved_path, orient="records", indent=2)

        elapsed = time.perf_counter() - start
        self.logger.time("ReportExporter.export_predictions", elapsed)
        self.logger.info("Predicciones exportadas a: %s", resolved_path)
        return resolved_path

    def export_shap_values(self, explanations: list, path: str) -> str:
        start = time.perf_counter()
        rows = []
        for exp in explanations:
            row = {"idx": exp["idx"], "base_value": exp["base_value"]}
            for feat, val in zip(exp["feature_names"], exp["values"]):
                row[f"shap_{feat}"] = val
            rows.append(row)

        df = pd.DataFrame(rows)
        resolved_path = f"{path}_shap.csv" if self.format == "csv" else f"{path}_shap.json"

        if self.format == "csv":
            df.to_csv(resolved_path, index=False)
        else:
            df.to_json(resolved_path, orient="records", indent=2)

        elapsed = time.perf_counter() - start
        self.logger.time("ReportExporter.export_shap_values", elapsed)
        self.logger.info("Valores SHAP exportados a: %s", resolved_path)
        return resolved_path

    def export_combined(self, report: dict, path: str) -> str:
        start = time.perf_counter()
        resolved_path = f"{path}_report.json"

        serializable = {}
        for key, value in report.items():
            if isinstance(value, np.ndarray):
                serializable[key] = value.tolist()
            elif isinstance(value, list) and value and isinstance(value[0], dict):
                serializable[key] = value
            else:
                serializable[key] = value

        with open(resolved_path, "w", encoding="utf-8") as f:
            json.dump(serializable, f, indent=2, default=str)

        elapsed = time.perf_counter() - start
        self.logger.time("ReportExporter.export_combined", elapsed)
        self.logger.info("Reporte combinado exportado a: %s", resolved_path)
        return resolved_path
