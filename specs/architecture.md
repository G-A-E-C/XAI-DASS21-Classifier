# Especificación de Arquitectura — DASS21-XAI Classifier

| Campo                | Valor                                                                    |
| -------------------- | ------------------------------------------------------------------------ |
| **Proyecto**         | Modelo de Aprendizaje Automático Explicable (XAI) para DASS-21           |
| **Versión**          | 1.0                                                                      |
| **Fecha**            | 2026-06-21                                                               |
| **Autor**            | Gabriel Alejandro Espinza Coronel                                       |
| **Estilo**           | C4 Model (Nivel 1 y 2) + UML (Diagrama de Clases)                       |

---

## 1. C4 — Nivel 1: Diagrama de Contexto del Sistema

```mermaid
C4Context
  title System Context — DASS21-XAI Classifier

  Person(clinical, "Especialista Clínico", "Usuario principal que carga datos, entrena el modelo, realiza predicciones e interpreta explicaciones SHAP")

  System_Boundary(dass21_xai, "DASS21-XAI Classifier") {
    System(sys, "Sistema de Clasificación XAI para DASS-21", "Pipeline de ML que clasifica estrés, ansiedad y depresión y genera explicaciones SHAP interpretables")
  }

  System_Ext(kaggle, "Dataset DASS-21 (Kaggle)", "Archivo CSV con 21 respuestas Likert etiquetadas por dimensión")
  System_Ext(report, "Reporte CSV / JSON", "Archivo de exportación con clasificaciones y valores SHAP")
  System_Ext(shap_lib, "SHAP Library", "Librería externa para cálculo de valores Shapley")

  Rel(clinical, sys, "Carga datos, entrena, predice, visualiza explicaciones")
  Rel(sys, kaggle, "Lee dataset desde")
  Rel(sys, shap_lib, "Invocó cálculo de Shapley")
  Rel(sys, report, "Exporta resultados a")

  UpdateLayoutConfig($c4ShapeInRow="3", $c4BoundaryInRow="1")
```

---

## 2. C4 — Nivel 2: Diagrama de Contenedores

```mermaid
C4Container
  title Container Diagram — DASS21-XAI Classifier

  Person(clinical, "Especialista Clínico", "Usuario del sistema")

  System_Boundary(dass21_xai, "DASS21-XAI Classifier") {

    Container(cli, "Interfaz de Línea de Comandos (CLI)", "Python / argparse", "Punto de entrada del usuario. Ofrece comandos: load, train, predict, explain, export")

    Container(loader, "Cargador de Datos", "Python / pandas", "Carga el CSV de Kaggle, valida el esquema (RF-11) y lo transforma en un DataFrame interno")

    Container(preprocessor, "Preprocesador", "Python / pandas + numpy", "Limpia valores nulos, codifica variables categóricas, normaliza/escala y divide en train/test estratificado (RF-06)")

    Container(trainer, "Clasificador Random Forest", "Python / scikit-learn", "Entrena el modelo con validación cruzada estratificada (RF-04), verifica umbral de F1 (RF-02, RF-12)")

    Container(explainer, "Generador SHAP", "Python / shap", "Calcula valores SHAP por predicción (RF-03), genera gráficos waterfall/barra locales (RF-09) y summary plots globales (RF-15)")

    Container(exporter, "Exportador de Reportes", "Python / csv + json", "Escribe resultados de clasificación y explicaciones a archivo CSV o JSON (RF-05)")

    Container(logger, "Módulo de Logging", "Python / logging", "Registra eventos, errores y métricas de rendimiento del sistema (RF-13)")
  }

  System_Ext(kaggle, "Dataset DASS-21 (Kaggle)", "CSV con 21 ítems + etiquetas")
  System_Ext(shap_lib, "SHAP Library", "Librería de explicabilidad")

  Rel(clinical, cli, "Ejecuta comandos")
  Rel(cli, loader, "Inicia carga")
  Rel(cli, trainer, "Inicia entrenamiento")
  Rel(cli, explainer, "Solicita explicación")
  Rel(cli, exporter, "Solicita exportación")

  Rel(loader, kaggle, "Lee CSV desde")
  Rel(loader, preprocessor, "Envía DataFrame crudo")
  Rel(preprocessor, trainer, "Envía datos preprocesados")
  Rel(trainer, explainer, "Envía modelo entrenado")
  Rel(explainer, shap_lib, "Invocó para calcular Shapley")
  Rel(exporter, explainer, "Lee explicaciones para exportar")
  Rel(exporter, trainer, "Lee clasificaciones para exportar")

  Rel(logger, loader, "Registra eventos")
  Rel(logger, preprocessor, "Registra eventos")
  Rel(logger, trainer, "Registra eventos")
  Rel(logger, explainer, "Registra eventos")
  Rel(logger, exporter, "Registra eventos")

  UpdateLayoutConfig($c4ShapeInRow="3", $c4BoundaryInRow="1")
```

---

## 3. Diagrama de Clases UML

```mermaid
classDiagram
  class DASS21Loader {
    -file_path: str
    -schema: dict
    +load() DataFrame
    +validate_schema(data: DataFrame) bool
  }

  class DataPreprocessor {
    -target_columns: list
    -feature_columns: list
    +clean(data: DataFrame) DataFrame
    +encode(data: DataFrame) DataFrame
    +split(data: DataFrame) tuple[DataFrame, DataFrame, Series, Series]
  }

  class RandomForestTrainer {
    -model: RandomForestClassifier
    -hyperparameters: dict
    -f1_threshold: float
    -cv_folds: int
    +train(X_train: DataFrame, y_train: Series) self
    +cross_validate(X: DataFrame, y: Series) dict
    +predict(X: DataFrame) ndarray
    +evaluate(X_test: DataFrame, y_test: Series) dict
    +get_model() RandomForestClassifier
  }

  class SHAPExplainer {
    -explainer: shap.TreeExplainer
    -model: RandomForestClassifier
    -state: str
    +fit(model: RandomForestClassifier) self
    +explain_local(X: DataFrame) list[Explanation]
    +plot_waterfall(explanation: Explanation, idx: int) Figure
    +plot_summary(X: DataFrame) Figure
    +get_state() str
  }

  class ReportExporter {
    -output_dir: str
    -format: str
    +export_predictions(predictions: dict, path: str) str
    +export_shap_values(explanations: list, path: str) str
    +export_combined(report: dict, path: str) str
  }

  class PipelineOrchestrator {
    -loader: DASS21Loader
    -preprocessor: DataPreprocessor
    -trainer: RandomForestTrainer
    -explainer: SHAPExplainer
    -exporter: ReportExporter
    -state: str
    +run_load(file_path: str) DataFrame
    +run_train() dict
    +run_predict(X: DataFrame) tuple[ndarray, list]
    +run_explain(X: DataFrame) list
    +run_export(path: str) str
    +get_state() str
  }

  class Logger {
    -log_file: str
    -level: str
    +info(message: str) void
    +error(message: str) void
    +warning(message: str) void
    +time(operation: str, duration: float) void
  }

  DASS21Loader      --> DataFrame : produce
  DataPreprocessor  --> DataFrame : consume/produce
  RandomForestTrainer --> SHAPExplainer : provee modelo
  SHAPExplainer     --> RandomForestTrainer : usa modelo
  ReportExporter    --> RandomForestTrainer : lee predicciones
  ReportExporter    --> SHAPExplainer : lee explicaciones

  PipelineOrchestrator *-- DASS21Loader
  PipelineOrchestrator *-- DataPreprocessor
  PipelineOrchestrator *-- RandomForestTrainer
  PipelineOrchestrator *-- SHAPExplainer
  PipelineOrchestrator *-- ReportExporter
  PipelineOrchestrator --> Logger : notifica

  DASS21Loader      --> Logger : registra
  DataPreprocessor  --> Logger : registra
  RandomForestTrainer --> Logger : registra
  SHAPExplainer     --> Logger : registra
  ReportExporter    --> Logger : registra

  note for PipelineOrchestrator "Máquina de estados: IDLE -> CARGANDO -> PREPROCESANDO -> ENTRENANDO -> DIAGNÓSTICO_GENERADO"
```

---

## 4. Descripción de Componentes

### 4.1 PipelineOrchestrator
Orquestador central que coordina el flujo completo del pipeline. Implementa una máquina de estados implícita:
- **IDLE** — Sistema en reposo, esperando carga de datos
- **CARGANDO** — Carga y validación del dataset (RF-06, RF-11)
- **PREPROCESANDO** — Limpieza, codificación y división de datos
- **ENTRENANDO** — Entrenamiento con validación cruzada (RF-04, RF-10)
- **DIAGNÓSTICO_GENERADO** — Modelo listo, explicaciones SHAP disponibles (RF-09)

### 4.2 DASS21Loader
Responsable de la lectura del archivo CSV y validación del esquema (21 columnas de ítems + columnas objetivo). Rechaza archivos que no cumplan con la estructura esperada (RF-11).

### 4.3 DataPreprocessor
Ejecuta limpieza de valores nulos, codificación de respuestas Likert (0-3), división estratificada en conjuntos de entrenamiento y prueba, y escalado opcional de características. Operación automática al cargar datos (RF-06).

### 4.4 RandomForestTrainer
Implementa el clasificador Random Forest de Scikit-Learn. Realiza validación cruzada estratificada con k=5 (RF-04), evalúa el modelo y verifica que el F1-Score cumpla el umbral del 80 % (RF-02, RF-12). Expone métodos para predicción y evaluación.

### 4.5 SHAPExplainer
Utiliza `shap.TreeExplainer` para calcular los valores Shapley de cada predicción (RF-03). Genera gráficos waterfall (locales) para el especialista clínico en estado "Diagnóstico Generado" (RF-09) y summary plots globales opcionales (RF-15). Ver [RNF-06] y [RNF-07] para requisitos de visualización.

### 4.6 ReportExporter
Exporta clasificaciones y explicaciones a formatos CSV y JSON (RF-05).

### 4.7 Logger
Registra eventos del sistema, errores (RF-13) y tiempos de ejecución para monitoreo de rendimiento ([RNF-01] a [RNF-03]).

---

## 5. Flujo de Datos

```
[CSV Kaggle] ──► DASS21Loader ──► DataPreprocessor ──► RandomForestTrainer ──► SHAPExplainer ──► ReportExporter
                      │                    │                     │                     │
                      ▼                    ▼                     ▼                     ▼
                   Logger ◄───────────────┴─────────────────────┴─────────────────────┘
```

| Etapa               | Entrada                        | Salida                          | Requisito     |
| ------------------- | ------------------------------ | ------------------------------- | ------------- |
| Carga               | CSV (Kaggle DASS-21)           | DataFrame (crudo)               | RF-01, RF-11  |
| Preprocesamiento    | DataFrame (crudo)              | X_train, X_test, y_train, y_test | RF-06         |
| Entrenamiento       | X_train, y_train               | Modelo entrenado + métricas      | RF-02, RF-04  |
| Predicción          | X_test / nuevos datos          | Clasificaciones (array)          | RF-08         |
| Explicación (SHAP)  | Modelo + X                     | Valores SHAP + gráficos          | RF-03, RF-09  |
| Exportación         | Clasificaciones + SHAP         | CSV / JSON                       | RF-05         |

---

## 6. Mapeo de Requisitos a Componentes

| Requisito   | Componente(s)                 | Tipo          |
| ----------- | ----------------------------- | ------------- |
| RF-01       | DASS21Loader                  | Ubiquitous    |
| RF-02       | RandomForestTrainer           | Ubiquitous    |
| RF-03       | SHAPExplainer                 | Ubiquitous    |
| RF-04       | RandomForestTrainer           | Ubiquitous    |
| RF-05       | ReportExporter                | Ubiquitous    |
| RF-06       | DASS21Loader, DataPreprocessor | Event-driven  |
| RF-07       | RandomForestTrainer, Logger   | Event-driven  |
| RF-08       | RandomForestTrainer, SHAPExplainer | Event-driven |
| RF-09       | SHAPExplainer, PipelineOrchestrator | State-driven |
| RF-10       | PipelineOrchestrator          | State-driven  |
| RF-11       | DASS21Loader, Logger          | Unwanted      |
| RF-12       | RandomForestTrainer, Logger   | Unwanted      |
| RF-13       | Logger                        | Unwanted      |
| RF-14       | RandomForestTrainer           | Optional      |
| RF-15       | SHAPExplainer                 | Optional      |
| RF-16       | PipelineOrchestrator          | Optional      |

---

## 7. consideraciones Arquitectónicas

| Principio               | Aplicación                                                               |
| ----------------------- | ------------------------------------------------------------------------ |
| **Separación de responsabilidades** | Cada contenedor tiene una única responsabilidad dentro del pipeline. |
| **Inversión de dependencias** | PipelineOrchestrator depende de abstracciones (interfaces) de cada componente. |
| **Pipeline secuencial** | El flujo de datos es unidireccional: Load → Preprocess → Train → Explain → Export. |
| **Estado explícito** | El orquestador mantiene una máquina de estados que controla qué operaciones están permitidas. |
| **Privacidad por diseño** | Todo el procesamiento es local, sin transmisión de datos a servicios externos ([RNF-05]). |
| **Rendimiento presupuestado** | Cada etapa tiene un presupuesto de tiempo definido ([RNF-01] a [RNF-03]). |
