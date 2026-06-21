## ADDED Requirements

### Requirement: Máquina de estados del pipeline
El sistema SHALL mantener una máquina de estados que controle las transiciones del pipeline: IDLE → CARGANDO → PREPROCESANDO → ENTRENANDO → DIAGNÓSTICO_GENERADO.

#### Scenario: Transición IDLE → CARGANDO
- **WHEN** se inicia la carga de datos
- **THEN** el sistema SHALL cambiar al estado "CARGANDO"

#### Scenario: Transición a DIAGNÓSTICO_GENERADO
- **WHEN** el entrenamiento concluye y el F1-Score supera el umbral del 80 %
- **THEN** el sistema SHALL cambiar al estado "DIAGNÓSTICO_GENERADO"

#### Scenario: Bloqueo durante entrenamiento
- **WHEN** el sistema está en estado "ENTRENANDO"
- **THEN** el sistema SHALL rechazar nuevas solicitudes de predicción (RF-10)

### Requirement: Coordinación de componentes
El sistema SHALL orquestar la secuencia completa: DASS21Loader → DataPreprocessor → RandomForestTrainer → SHAPExplainer.

#### Scenario: Pipeline completo
- **WHEN** se ejecuta el pipeline desde carga hasta explicación
- **THEN** cada componente SHALL ejecutarse en orden y pasar los datos al siguiente

#### Scenario: Error en etapa intermedia
- **WHEN** una etapa del pipeline falla
- **THEN** el sistema SHALL registrar el error y retornar al estado "IDLE"

### Requirement: Interfaz de línea de comandos
El sistema SHALL exponer una CLI con comandos para cada etapa del pipeline.

#### Scenario: Comando load
- **WHEN** el usuario ejecuta `python main.py load <ruta>`
- **THEN** el sistema SHALL cargar y preprocesar el dataset

#### Scenario: Comando train
- **WHEN** el usuario ejecuta `python main.py train`
- **THEN** el sistema SHALL entrenar el modelo y mostrar métricas

#### Scenario: Comando explain
- **WHEN** el usuario ejecuta `python main.py explain --idx <n>`
- **THEN** el sistema SHALL generar y guardar el gráfico waterfall SHAP
