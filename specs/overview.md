# Especificación de Requisitos del Sistema — DASS21-XAI Classifier

| Campo                | Valor                                                                  |
| -------------------- | ---------------------------------------------------------------------- |
| **Proyecto**         | Modelo de Aprendizaje Automático Explicable (XAI) para DASS-21         |
| **Versión**          | 1.0                                                                    |
| **Fecha**            | 2026-06-21                                                             |
| **Autor**            | Gabriel Alejandro Espinza Coronel                                     |
| **Formato**          | EARS (Easy Approach to Requirements Syntax) — Anexo 2                  |

---

## 1. Propósito del Sistema

El propósito del sistema es **mitigar el efecto de caja negra** inherente a los modelos de aprendizaje automático en el ámbito de la psicología clínica. Mediante la integración de **Random Forest** como clasificador y **SHAP (SHapley Additive exPlanations)** como técnica de explicabilidad, el sistema permite a especialistas clínicos comprender las razones detrás de cada clasificación de estrés, ansiedad y depresión a partir del dataset DASS-21. De esta forma se busca aumentar la confianza, transparencia y adopción de herramientas de IA en el diagnóstico psicológico.

---

## 2. Alcance

El sistema cubre el pipeline completo desde la carga del dataset DASS-21 de Kaggle hasta la generación de explicaciones locales (SHAP) por diagnóstico, operando íntegramente en Python sobre macOS.

---

## 3. Requisitos Funcionales (EARS)

### 3.1 Ubiquitous

| ID      | Descripción                                                                                                                |
| ------- | -------------------------------------------------------------------------------------------------------------------------- |
| **RF-01** | El sistema **SHALL** cargar el dataset DASS-21 desde un archivo CSV compatible con el formato publicado en Kaggle.          |
| **RF-02** | El sistema **SHALL** clasificar el nivel de severidad psicológica con un **F1-Score mínimo del 80 %** utilizando un modelo **Random Forest**. |
| **RF-03** | El sistema **SHALL** generar valores SHAP para cada predicción realizada.                                                   |
| **RF-04** | El sistema **SHALL** entrenar el modelo mediante validación cruzada estratificada (k-fold).                                |
| **RF-05** | El sistema **SHALL** exportar los resultados de clasificación y explicaciones a un archivo de reporte (CSV o JSON).         |

### 3.2 Event-driven

| ID      | Evento                                         | Respuesta                                                                                         |
| ------- | ---------------------------------------------- | ------------------------------------------------------------------------------------------------- |
| **RF-06** | **WHEN** el usuario cargue el dataset DASS-21  | **THEN** el sistema **SHALL** preprocesar, limpiar y codificar los datos automáticamente.          |
| **RF-07** | **WHEN** el entrenamiento concluya             | **THEN** el sistema **SHALL** mostrar las métricas de rendimiento (precisión, recall, F1-Score).   |
| **RF-08** | **WHEN** se solicite una predicción            | **THEN** el sistema **SHALL** devolver la clasificación junto con la explicación SHAP asociada.    |

### 3.3 State-driven

| ID      | Estado                        | Acción                                                                                              |
| ------- | ----------------------------- | --------------------------------------------------------------------------------------------------- |
| **RF-09** | **WHILE** el sistema esté en estado de **"Diagnóstico Generado"** | **THEN** el sistema **SHALL** calcular los valores SHAP y renderizar un gráfico explicativo local para el especialista clínico. |
| **RF-10** | **WHILE** el modelo esté en estado de **"Entrenando"** | **THEN** el sistema **SHALL** mostrar una barra de progreso y evitar nuevas solicitudes de predicción. |

### 3.4 Unwanted Behavior

| ID      | Condición anómala                                             | Respuesta                                                                   |
| ------- | ------------------------------------------------------------- | --------------------------------------------------------------------------- |
| **RF-11** | **IF** el dataset cargado no cumple con el esquema esperado   | **THEN** el sistema **SHALL** rechazar la carga y notificar el error.        |
| **RF-12** | **IF** el F1-Score del modelo entrenado sea inferior al 80 %  | **THEN** el sistema **SHALL** emitir una advertencia y no habilitar el modo de explicación. |
| **RF-13** | **IF** ocurra un error durante el cálculo SHAP                | **THEN** el sistema **SHALL** registrar el error en un log y notificar al usuario. |

### 3.5 Optional

| ID      | Descripción                                                                               |
| ------- | ----------------------------------------------------------------------------------------- |
| **RF-14** | El sistema **MAY** permitir la selección manual de hiperparámetros del Random Forest.      |
| **RF-15** | El sistema **MAY** generar gráficos SHAP globales (summary plot, bar plot) adicionales.    |
| **RF-16** | El sistema **MAY** persistir el modelo entrenado en disco para reutilización futura.        |

---

## 4. Requisitos No Funcionales

### 4.1 Rendimiento

| ID      | Descripción                                                                                |
| ------- | ------------------------------------------------------------------------------------------ |
| **RNF-01** | El tiempo de preprocesamiento y carga del dataset **SHALL** ser inferior a **2 segundos**. |
| **RNF-02** | El tiempo total de entrenamiento del modelo **SHALL** ser inferior a **5 segundos**.        |
| **RNF-03** | El tiempo de generación de explicación SHAP por diagnóstico **SHALL** ser inferior a **1 segundo**. |

### 4.2 Privacidad y Seguridad

| ID      | Descripción                                                                                             |
| ------- | ------------------------------------------------------------------------------------------------------- |
| **RNF-04** | El sistema **SHALL** garantizar que los datos utilizados estén anonimizados (sin identificadores personales). |
| **RNF-05** | El sistema **SHALL** operar exclusivamente en entorno local sin transmitir datos a servicios externos.   |

### 4.3 Usabilidad Clínica

| ID      | Descripción                                                                                             |
| ------- | ------------------------------------------------------------------------------------------------------- |
| **RNF-06** | El sistema **SHALL** presentar las explicaciones SHAP en un formato visual intuitivo (gráfico de barras o waterfall). |
| **RNF-07** | El sistema **SHALL** incluir una leyenda o guía breve que explique cómo interpretar los gráficos SHAP.    |
| **RNF-08** | La interfaz **SHALL** estar etiquetada en español (o ser configurable en idioma).                       |

### 4.4 Mantenibilidad

| ID      | Descripción                                                                                             |
| ------- | ------------------------------------------------------------------------------------------------------- |
| **RNF-09** | El código fuente **SHALL** estar documentado con docstrings y seguir el estándar PEP 8.                 |
| **RNF-10** | El sistema **SHALL** incluir pruebas unitarias para las funciones críticas (preprocesamiento, clasificación, SHAP). |

---

## 5. Restricciones Técnicas

| ID    | Descripción                                                                 |
| ----- | --------------------------------------------------------------------------- |
| **RT-01** | El sistema **SHALL** ser implementado en **Python 3.10+**.                   |
| **RT-02** | El modelo clasificador **SHALL** ser **Random Forest** de **Scikit-Learn**.  |
| **RT-03** | Las explicaciones **SHALL** ser generadas con la librería **SHAP**.          |
| **RT-04** | El sistema **SHALL** ser compatible con **macOS** (desarrollo y ejecución).  |
| **RT-05** | El dataset **SHALL** ser el **DASS-21** proveniente de **Kaggle**.           |
| **RT-06** | Las dependencias **SHALL** gestionarse mediante `requirements.txt` o `pyproject.toml`. |

---

## 6. Glosario

| Término         | Definición                                                                           |
| --------------- | ------------------------------------------------------------------------------------ |
| **DASS-21**     | Cuestionario de 21 ítems que mide tres dimensiones: depresión, ansiedad y estrés.    |
| **Random Forest** | Algoritmo de aprendizaje supervisado basado en ensamble de árboles de decisión.     |
| **SHAP**        | Método de explicabilidad basado en valores de Shapley para interpretar predicciones. |
| **F1-Score**    | Media armónica entre precisión y recall; métrica estándar para clasificación.        |
| **XAI**         | Inteligencia Artificial Explicable — campo que busca hacer transparentes los modelos de IA. |
| **Validación cruzada** | Técnica de evaluación que particiona los datos en k subconjuntos para entrenar y validar iterativamente. |
