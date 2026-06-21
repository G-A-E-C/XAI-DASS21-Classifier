## Why

El pipeline de datos (carga y preprocesamiento) ya está implementado, pero el sistema no puede clasificar ni generar explicaciones sin un modelo entrenado. Este cambio implementa el clasificador Random Forest con validación cruzada estratificada, estableciendo la capacidad de clasificación de severidad psicológica (RF-02, RF-04) y el umbral de calidad F1 ≥ 80 % (RF-12).

## What Changes

- Implementación de la clase `RandomForestTrainer` en `src/models/trainer.py`:
  - Entrenamiento con validación cruzada estratificada k=5 (RF-04)
  - Predicción sobre nuevos datos (RF-08)
  - Evaluación con métricas: precisión, recall, F1-Score (RF-07)
  - Verificación de umbral F1 ≥ 80 %; deshabilitación de explicaciones si no se cumple (RF-12)
  - Soporte opcional para hiperparámetros personalizados (RF-14)
  - Persistencia opcional del modelo entrenado (RF-16)
- Integración con `Logger` para trazabilidad y medición de tiempos
- Pruebas unitarias para entrenamiento, predicción, evaluación y validación cruzada

## Capabilities

### New Capabilities
- `model-training`: Entrenamiento del clasificador Random Forest con validación cruzada estratificada, evaluación de métricas, verificación de umbral F1 ≥ 80 %, y persistencia opcional del modelo.

### Modified Capabilities
*(Ninguna — las capacidades existentes `data-loading` y `data-preprocessing` no cambian.)*

## Impact

- Nuevo archivo: `src/models/trainer.py`
- Ninguna dependencia nueva (scikit-learn ya está en `requirements.txt`)
- Los módulos `DASS21Loader` y `DataPreprocessor` existentes no se modifican
- El `RandomForestTrainer` consumirá los datos preprocesados (`X_train`, `y_train`, `X_test`, `y_test`) y servirá como insumo para el futuro `SHAPExplainer`
