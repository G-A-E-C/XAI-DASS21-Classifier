## Why

El proyecto carece de implementación concreta. Sin los módulos de carga y preprocesamiento de datos no es posible entrenar el clasificador ni generar explicaciones SHAP. Este cambio establece la base del pipeline implementando las dos primeras etapas: `DASS21Loader` y `DataPreprocessor`, siguiendo estrictamente las clases definidas en `specs/architecture.md`.

## What Changes

- Creación del paquete `src/` con estructura modular (`src/data/`, `src/utils/`)
- Implementación de la clase `DASS21Loader` en `src/data/loader.py`:
  - Carga de CSV (RF-01)
  - Validación de esquema contra 21 columnas Likert + columnas objetivo (RF-11)
  - Notificación de errores al `Logger`
- Implementación de la clase `DataPreprocessor` en `src/data/preprocessor.py`:
  - Limpieza de valores nulos y fuera de rango (RF-06)
  - Codificación de respuestas Likert 0–3 (RF-06)
  - División estratificada train/test (RF-06)
  - Integración con `Logger` para trazabilidad
- Implementación de la clase `Logger` en `src/utils/logger.py`
- Creación de `requirements.txt` con pandas, numpy y dependencias base
- Pruebas unitarias para funciones críticas de ambas clases

## Capabilities

### New Capabilities
- `data-loading`: Carga y validación del dataset DASS-21 desde archivo CSV conforme al esquema esperado de Kaggle, con rechazo y notificación ante datos inválidos.
- `data-preprocessing`: Limpieza, codificación Likert y división estratificada del dataset en conjuntos de entrenamiento y prueba.

### Modified Capabilities
*(Ninguna — no existen capacidades previas implementadas.)*

## Impact

- Nuevos archivos: `src/data/loader.py`, `src/data/preprocessor.py`, `src/utils/logger.py`, `requirements.txt`
- Nuevas dependencias: `pandas`, `numpy` (se agregarán a `requirements.txt`)
- No hay impacto retroactivo — el repositorio no contiene código fuente previo
- La estructura `src/` servirá como base para futuros componentes (`RandomForestTrainer`, `SHAPExplainer`, etc.)
