## Why

El pipeline de datos y el clasificador Random Forest ya están implementados, pero el sistema aún no puede explicar sus predicciones. Sin SHAP, el modelo sigue siendo una caja negra para el especialista clínico. Este cambio implementa la capa de explicabilidad (SHAP) y el orquestador que integra todos los componentes en un pipeline cohesivo con máquina de estados.

## What Changes

- Implementación de `SHAPExplainer` en `src/explain/shap_explainer.py`:
  - Cálculo de valores Shapley vía `shap.TreeExplainer` (RF-03)
  - Generación de gráficos waterfall locales en estado "Diagnóstico Generado" (RF-09)
  - Generación opcional de summary plots globales (RF-15)
  - Medición de rendimiento < 1s (RNF-03)
- Implementación de `PipelineOrchestrator` en `src/pipeline/orchestrator.py`:
  - Máquina de estados: IDLE → CARGANDO → PREPROCESANDO → ENTRENANDO → DIAGNÓSTICO_GENERADO
  - Coordinación de DASS21Loader, DataPreprocessor, RandomForestTrainer y SHAPExplainer
  - Bloqueo de predicciones durante entrenamiento (RF-10)
- Implementación de `main.py` como CLI entry point con argparse
- Pruebas unitarias para SHAPExplainer y PipelineOrchestrator

## Capabilities

### New Capabilities
- `shap-explanation`: Cálculo de valores Shapley y generación de gráficos explicativos locales (waterfall) y globales (summary) para predicciones del modelo.
- `pipeline-orchestration`: Orquestación del pipeline completo con máquina de estados, integrando carga, preprocesamiento, entrenamiento y explicación.

### Modified Capabilities
*(Ninguna — las capacidades existentes no cambian.)*

## Impact

- Nuevos archivos: `src/explain/shap_explainer.py`, `src/pipeline/orchestrator.py`, `main.py`
- Nueva dependencia: `shap`, `matplotlib` (agregadas a requirements.txt)
- Dependencia de `RandomForestTrainer.get_model()` para obtener el modelo entrenado
- Sin cambios retroactivos a módulos existentes
