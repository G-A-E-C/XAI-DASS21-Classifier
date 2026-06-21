## Context

El pipeline de datos (`DASS21Loader`, `DataPreprocessor`) ya está implementado y produce `X_train`, `X_test`, `y_train`, `y_test`. El siguiente paso es implementar el clasificador `RandomForestTrainer` según la definición UML en `specs/architecture.md`. El modelo debe cumplir RF-02 (F1 ≥ 80 %) y RF-04 (validación cruzada estratificada k=5). No existen aún módulos de entrenamiento en `src/models/`.

## Goals / Non-Goals

**Goals:**
- Implementar `RandomForestTrainer` con entrenamiento, validación cruzada k=5 estratificada, predicción y evaluación.
- Verificar umbral F1 ≥ 80 % con advertencia en caso contrario (RF-12).
- Soportar hiperparámetros personalizados (RF-14) y persistencia opcional con joblib (RF-16).
- Cumplir RNF-02: entrenamiento < 5s para ~40,000 muestras.

**Non-Goals:**
- No se implementa el pipeline de predicción completo (solo la clase, no el orquestador).
- No se implementa SHAP (cambio futuro).
- No se modifica `DASS21Loader` ni `DataPreprocessor`.

## Decisions

| Decisión | Opción elegida | Alternativas | Rationale |
|---|---|---|---|
| **Validación cruzada** | `StratifiedKFold` con k=5 desde Scikit-Learn | `cross_val_score` simplificado | `cross_val_score` retorna solo una métrica; `StratifiedKFold` manual permite calcular precisión, recall y F1 por pliegue y retornar un dict completo. |
| **Métrica principal** | F1-Score macro promedio | Accuracy | Las clases de severidad pueden estar desbalanceadas; F1 macro pondera equitativamente cada clase. |
| **Persistencia** | `joblib.dump` | `pickle` | joblib es más eficiente con arrays grandes de numpy y está recomendado por la documentación de Scikit-Learn. |
| **Umbral F1** | Parámetro configurable con default 0.8 | Hardcoded | Permite ajustar el umbral sin modificar código. |
| **Seed de reproducibilidad** | `random_state=42` en Random Forest y StratifiedKFold | Sin seed | Garantiza resultados reproducibles entre ejecuciones. |

## Risks / Trade-offs

- **[Rendimiento]** Random Forest con `n_estimators=100` y 40k muestras puede tomar ~3-5s en macOS. Si el tiempo excede 5s, reducir `n_estimators` o usar `n_jobs=-1` para paralelizar.
- **[Sobreajuste]** La validación cruzada mitiga el sobreajuste, pero con datos tabulares pequeños puede haber alta varianza. Monitorear desviación estándar entre pliegues.
- **[Clases desbalanceadas]** Si ciertos niveles de severidad tienen muy pocas muestras, el F1 macro puede ser bajo. Considerar `class_weight='balanced'` en el Random Forest.
