import numpy as np
import pytest

from src.explain.shap_explainer import SHAPExplainer


class TestSHAPExplainer:
    def test_fit(self, trained_pipeline):
        explainer = SHAPExplainer()
        explainer.fit(trained_pipeline["trainer"].get_model())
        assert explainer.explainer is not None
        assert explainer.is_fitted

    def test_explain_local_returns_list(self, trained_pipeline):
        explainer = SHAPExplainer()
        explainer.fit(trained_pipeline["trainer"].get_model())
        X_test = trained_pipeline["X_test"]
        explanations = explainer.explain_local(X_test)
        assert isinstance(explanations, list)
        assert len(explanations) == len(X_test)

    def test_explain_local_structure(self, trained_pipeline):
        explainer = SHAPExplainer()
        explainer.fit(trained_pipeline["trainer"].get_model())
        X_test = trained_pipeline["X_test"]
        explanations = explainer.explain_local(X_test)
        first = explanations[0]
        assert "values" in first
        assert "base_value" in first
        assert "features" in first
        assert "feature_names" in first
        assert len(first["feature_names"]) == 21
        assert first["feature_names"][0] == "Q1"
        assert first["feature_names"][20] == "Q21"

    def test_explain_local_no_fit_raises(self):
        explainer = SHAPExplainer()
        with pytest.raises(RuntimeError, match="Explainer no inicializado"):
            explainer.explain_local(None)

    def test_plot_waterfall_no_fit_raises(self):
        explainer = SHAPExplainer()
        with pytest.raises(RuntimeError, match="Explainer no inicializado"):
            explainer.plot_waterfall({})

    def test_is_fitted_initial(self):
        explainer = SHAPExplainer()
        assert not explainer.is_fitted

    def test_performance_under_1s(self, trained_pipeline):
        import time

        explainer = SHAPExplainer()
        explainer.fit(trained_pipeline["trainer"].get_model())
        X_test = trained_pipeline["X_test"]
        start = time.perf_counter()
        explainer.explain_local(X_test.head(1))
        elapsed = time.perf_counter() - start
        assert elapsed < 1.0, f"SHAP {elapsed:.4f}s excede 1s"
