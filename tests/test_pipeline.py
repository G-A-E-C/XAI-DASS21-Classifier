import numpy as np
import pandas as pd
import pytest

from src.pipeline.orchestrator import PipelineOrchestrator


class TestPipelineOrchestrator:
    def test_initial_state(self):
        pipeline = PipelineOrchestrator()
        assert pipeline.get_state() == "IDLE"

    def test_run_load(self, synthetic_dass21):
        tmp = "/tmp/test_pipeline_load.csv"
        synthetic_dass21.to_csv(tmp, index=False)
        pipeline = PipelineOrchestrator()
        data = pipeline.run_load(tmp)
        assert pipeline.get_state() == "PREPROCESANDO"
        assert pipeline.X_train is not None
        assert pipeline.X_test is not None
        assert pipeline.y_train is not None
        assert pipeline.y_test is not None
        assert len(pipeline.X_train) > len(pipeline.X_test)

    def test_run_train_integration(self, synthetic_dass21):
        tmp = "/tmp/test_pipeline_train.csv"
        synthetic_dass21.to_csv(tmp, index=False)
        pipeline = PipelineOrchestrator()
        pipeline.run_load(tmp)
        result = pipeline.run_train()
        assert "metrics" in result
        assert "cross_validation" in result
        assert "f1" in result["metrics"]
        assert pipeline.get_state() == "DIAGNÓSTICO_GENERADO"

    def test_run_train_no_data_raises(self):
        pipeline = PipelineOrchestrator()
        with pytest.raises(RuntimeError, match="No hay datos"):
            pipeline.run_train()

    def test_run_predict_blocked_during_training(self):
        pipeline = PipelineOrchestrator()
        pipeline._state = "ENTRENANDO"
        with pytest.raises(RuntimeError, match="ENTRENANDO"):
            pipeline.run_predict(None)

    def test_run_predict_no_model_raises(self):
        pipeline = PipelineOrchestrator()
        with pytest.raises(RuntimeError, match="Modelo no entrenado"):
            pipeline.run_predict(None)

    def test_run_explain_wrong_state_raises(self):
        pipeline = PipelineOrchestrator()
        with pytest.raises(RuntimeError, match="DIAGNÓSTICO_GENERADO"):
            pipeline.run_explain(None)

    def test_state_transitions(self, synthetic_dass21):
        tmp = "/tmp/test_transitions.csv"
        synthetic_dass21.to_csv(tmp, index=False)
        pipeline = PipelineOrchestrator()
        assert pipeline.get_state() == "IDLE"
        pipeline.run_load(tmp)
        assert pipeline.get_state() == "PREPROCESANDO"

    def test_run_export_integration(self, synthetic_dass21):
        tmp = "/tmp/test_pipeline_export.csv"
        synthetic_dass21.to_csv(tmp, index=False)
        pipeline = PipelineOrchestrator()
        pipeline.run_load(tmp)
        pipeline.run_train()

        out_path = "/tmp/test_export"
        result = pipeline.run_export(out_path)
        assert result != ""
        df_preds = pd.read_csv(f"{out_path}.csv")
        assert "Predicción" in df_preds.columns
        assert "Real" in df_preds.columns

    def test_pipeline_end_to_end(self, synthetic_dass21):
        tmp = "/tmp/test_pipeline_e2e.csv"
        synthetic_dass21.to_csv(tmp, index=False)
        pipeline = PipelineOrchestrator()
        assert pipeline.get_state() == "IDLE"

        pipeline.run_load(tmp)
        assert pipeline.X_train is not None

        result = pipeline.run_train()
        assert result["metrics"]["f1"] >= 0.0
        assert pipeline.get_state() == "DIAGNÓSTICO_GENERADO"

        predictions, explanations = pipeline.run_predict(pipeline.X_test)
        assert len(predictions) == len(pipeline.X_test)
        assert explanations is not None
        assert len(explanations) == len(pipeline.X_test)

    def test_run_export_without_train_returns_empty(self, synthetic_dass21):
        tmp = "/tmp/test_pipeline_export_empty.csv"
        synthetic_dass21.to_csv(tmp, index=False)
        pipeline = PipelineOrchestrator()
        pipeline.run_load(tmp)
        result = pipeline.run_export("/tmp/out")
        assert result == ""

    def test_exporter_is_composed(self, synthetic_dass21):
        tmp = "/tmp/test_exporter_composition.csv"
        synthetic_dass21.to_csv(tmp, index=False)
        pipeline = PipelineOrchestrator()
        pipeline.run_load(tmp)
        pipeline.run_train()
        assert pipeline.exporter is not None
