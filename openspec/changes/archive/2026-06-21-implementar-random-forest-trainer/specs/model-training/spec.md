## ADDED Requirements

### Requirement: Entrenamiento con validación cruzada estratificada
El sistema SHALL entrenar el clasificador Random Forest utilizando validación cruzada estratificada con k=5 pliegues.

#### Scenario: Entrenamiento exitoso
- **WHEN** se proporcionan datos de entrenamiento etiquetados
- **THEN** el sistema SHALL entrenar el modelo con validación cruzada estratificada de 5 pliegues

#### Scenario: Métricas de validación cruzada
- **WHEN** la validación cruzada concluye
- **THEN** el sistema SHALL retornar un diccionario con precisión, recall y F1-Score promedio por pliegue

### Requirement: Evaluación y umbral de calidad
El sistema SHALL evaluar el modelo entrenado y verificar que el F1-Score cumpla el umbral mínimo del 80 %.

#### Scenario: Evaluación supera umbral
- **WHEN** el F1-Score del modelo es mayor o igual a 80 %
- **THEN** el sistema SHALL registrar las métricas y habilitar el modo de explicación

#### Scenario: Evaluación por debajo del umbral
- **WHEN** el F1-Score del modelo es inferior a 80 %
- **THEN** el sistema SHALL emitir una advertencia y NO habilitar el modo de explicación

### Requirement: Predicción
El sistema SHALL predecir el nivel de severidad para nuevas muestras utilizando el modelo entrenado.

#### Scenario: Predicción de nuevas muestras
- **WHEN** se proporcionan nuevas características de entrada
- **THEN** el sistema SHALL retornar las predicciones de severidad como un arreglo numpy

### Requirement: Hiperparámetros configurables (opcional)
El sistema MAY permitir la configuración manual de hiperparámetros del Random Forest.

#### Scenario: Hiperparámetros por defecto
- **WHEN** el usuario no especifica hiperparámetros
- **THEN** el sistema SHALL usar los valores por defecto de Scikit-Learn (n_estimators=100, max_depth=None)

#### Scenario: Hiperparámetros personalizados
- **WHEN** el usuario proporciona un diccionario de hiperparámetros
- **THEN** el sistema SHALL usarlos en la construcción del Random Forest

### Requirement: Persistencia del modelo (opcional)
El sistema MAY persistir el modelo entrenado en disco para reutilización futura.

#### Scenario: Guardado del modelo
- **WHEN** se solicita la persistencia del modelo entrenado
- **THEN** el sistema SHALL serializar el modelo usando joblib en la ruta especificada

### Requirement: Medición de rendimiento
El sistema SHALL medir y registrar el tiempo de entrenamiento a través del Logger.

#### Scenario: Tiempo de entrenamiento
- **WHEN** el entrenamiento concluye
- **THEN** el Logger SHALL registrar el tiempo total de entrenamiento

#### Scenario: Performance dentro del límite
- **WHEN** se entrena el modelo sobre el dataset DASS-21 (~40,000 muestras train)
- **THEN** el tiempo total SHALL ser inferior a 5 segundos (RNF-02)
