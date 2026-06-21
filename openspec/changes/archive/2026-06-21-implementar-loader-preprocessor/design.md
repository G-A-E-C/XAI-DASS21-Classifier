## Context

El proyecto se encuentra en fase inicial sin implementación. Los únicos activos existentes son las especificaciones (`specs/overview.md`, `specs/architecture.md`) y la propuesta de cambio `implementar-loader-preprocessor`. Se requiere construir la primera capa del pipeline de datos: carga, validación y preprocesamiento del dataset DASS-21 de Kaggle (~47,000 registros, 21 ítems Likert). Las clases objetivo (`DASS21Loader`, `DataPreprocessor`, `Logger`) ya están definidas en el diagrama UML de `specs/architecture.md` y deben respetarse estrictamente.

## Goals / Non-Goals

**Goals:**
- Implementar `DASS21Loader` con carga de CSV, validación de esquema (21 columnas Q1–Q21 + columnas objetivo), y notificación de errores vía `Logger`.
- Implementar `DataPreprocessor` con limpieza (nulos, valores fuera de rango [0,3]), codificación (`int8` para ítems, `category` para targets), y split estratificado train/test (80/20).
- Implementar `Logger` con salida simultánea a archivo y consola, marcas de tiempo, y soporte para medición de rendimiento.
- Cumplir RNF-01: pipeline carga + preprocesamiento < 2s para 50,000 filas.

**Non-Goals:**
- No se implementa el clasificador Random Forest (cambio futuro).
- No se implementa el cálculo SHAP (cambio futuro).
- No se implementa la CLI ni el orquestador `PipelineOrchestrator`.
- No se incluye integración continua ni despliegue.

## Decisions

| Decisión | Opción elegida | Alternativas consideradas | Rationale |
|---|---|---|---|
| **Validación de esquema** | Validación temprana en `DASS21Loader.load()` antes de devolver el DataFrame | Validación diferida en el preprocesador | Principio de fail-fast: si el CSV no cumple el esquema, se rechaza de inmediato (RF-11) sin desperdiciar cómputo aguas abajo. |
| **Manejo de valores fuera de rango** | `clip(lower=0, upper=3)` + `round().astype(int)` en limpieza | Rechazar filas completas | Los datos clínicos reales pueden contener ruido leve; recortar preserva el máximo de información. El warning en `validate_schema` documenta la anomalía. |
| **Codificación de ítems Likert** | `np.int8` | `int64` (pandas por defecto) | Ahorro de memoria (~8× menos por columna, relevante en 21 columnas × 47k filas) sin pérdida de rango (int8 cubre 0–3). |
| **Split estratificado** | `train_test_split` con `stratify=y` condicional | Siempre estratificar | Si hay clases con frecuencia 1 el estratificado falla; se usa solo si `value_counts().min() > 1`. |
| **Logger** | Envoltorio sobre `logging` estándar con handler dual (archivo + consola) | Logging solo a archivo | El especialista clínico necesita ver feedback inmediato en consola; el archivo sirve para auditoría posterior. |
| **Manejo de tipos nulos** | `pd.to_numeric(errors="coerce")` en limpieza | Confiar en que pandas infiera tipos | El CSV de Kaggle puede contener celdas sucias; `coerce` convierte a NaN valores no numéricos y la limpieza posterior los elimina. |

## Risks / Trade-offs

- **[Rendimiento]** El `clip().round().astype()` itera sobre cada columna individualmente. Con 21 columnas el overhead es despreciable (< 0.03s en 50k filas), pero si el dataset creciera a millones de registros convendría vectorizar con `np.clip()` sobre toda la matriz.
- **[Memoria]** `int8` reduce el uso de memoria, pero requiere conversión explícita. Si en el futuro se agregaran ítems con escala distinta (p.ej. 0–10), `int8` se quedaría corto.
- **[Esquema rígido]** La validación espera columnas Q1–Q21. Si Kaggle publica una versión del dataset con nombres distintos, el loader requerirá una configuración de esquema personalizada (ya soportada vía el parámetro `schema` del constructor).
- **[Datos desbalanceados]** El split estratificado condicional puede fallar si hay clases con frecuencia 1. La mitigación actual es saltarse la estratificación en ese caso.
