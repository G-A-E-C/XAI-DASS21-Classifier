## Context

El pipeline cuenta con `DASS21Loader`, `DataPreprocessor` y `RandomForestTrainer` implementados. Falta la capa de explicabilidad SHAP y el orquestador que integre todos los componentes. La clase `SHAPExplainer` y `PipelineOrchestrator` están definidas en `specs/architecture.md` con sus métodos y la máquina de estados.

## Goals / Non-Goals

**Goals:**
- Implementar `SHAPExplainer` con `shap.TreeExplainer`, gráficos waterfall locales y summary globales.
- Implementar `PipelineOrchestrator` con máquina de estados (IDLE → CARGANDO → PREPROCESANDO → ENTRENANDO → DIAGNÓSTICO_GENERADO).
- Implementar `main.py` como CLI entry point.
- Cumplir RNF-03: SHAP < 1s por muestra.

**Non-Goals:**
- No se implementa `ReportExporter` (pendiente para cambio futuro).
- No se implementa interfaz gráfica ni dashboard web.

## Decisions

| Decisión | Opción elegida | Alternativas | Rationale |
|---|---|---|---|
| **Explainer** | `shap.TreeExplainer` | `shap.KernelExplainer` | TreeExplainer es exacto para árboles y órdenes de magnitud más rápido que KernelExplainer. |
| **Formato gráfico local** | Waterfall plot | Force plot (interactivo) | Waterfall es el estándar recomendado por la documentación SHAP; force plot requiere HTML/JS. |
| **Persistencia de gráficos** | `fig.savefig()` a archivo PNG | Mostrar en pantalla | El especialista clínico necesita guardar los gráficos para su análisis posterior. |
| **PipelineOrchestrator.state** | Atributo privado con getter público | Enumeración con enum | Sencillo y suficiente para el alcance actual. |
| **Bloqueo en entrenamiento** | Verificación de estado al inicio de predict/explain | Verificación externa en CLI | La validación en el orquestador garantiza consistencia incluso si se usa desde API. |

## Risks / Trade-offs

- **[Rendimiento SHAP]** TreeExplainer es rápido, pero con 21 features el tiempo es despreciable (~0.01s). Si el dataset creciera en features, monitorear.
- **[Memoria]** SHAP values se almacenan en memoria como ndarray. Para 40k muestras × 21 features × n_classes, el uso de memoria es moderado (~10-20 MB).
- **[Matplotlib backend]** En macOS sin display, matplotlib puede fallar. Se usa `Agg` backend para generación headless.
