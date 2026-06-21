## ADDED Requirements

### Requirement: Cálculo de valores SHAP
El sistema SHALL calcular los valores Shapley para cada predicción utilizando `shap.TreeExplainer`.

#### Scenario: Cálculo exitoso
- **WHEN** se proporciona un modelo entrenado y datos de entrada
- **THEN** el sistema SHALL retornar los valores SHAP para cada característica por predicción

#### Scenario: Modelo no entrenado
- **WHEN** se intenta calcular SHAP sin un modelo entrenado
- **THEN** el sistema SHALL lanzar RuntimeError indicando que el modelo no está disponible

### Requirement: Generación de gráficos locales (waterfall)
El sistema SHALL renderizar un gráfico waterfall explicativo local para cada predicción en estado "Diagnóstico Generado".

#### Scenario: Visualización local
- **WHEN** se solicita un gráfico waterfall para una predicción específica
- **THEN** el sistema SHALL generar y retornar una figura matplotlib con la contribución de cada feature

### Requirement: Generación de gráficos globales (opcional)
El sistema MAY generar summary plots globales que muestren la importancia de características a nivel del conjunto de datos.

#### Scenario: Summary plot
- **WHEN** se solicita un gráfico summary global
- **THEN** el sistema SHALL generar una figura matplotlib con el summary plot SHAP

### Requirement: Medición de rendimiento SHAP
El sistema SHALL medir y registrar el tiempo de cálculo SHAP a través del Logger.

#### Scenario: Tiempo de generación
- **WHEN** el cálculo SHAP finaliza
- **THEN** el Logger SHALL registrar el tiempo total de generación

#### Scenario: Performance dentro del límite
- **WHEN** se calculan SHAP values para una muestra individual
- **THEN** el tiempo total SHALL ser inferior a 1 segundo (RNF-03)
