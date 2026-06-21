## ADDED Requirements

### Requirement: Limpieza de datos
El sistema SHALL limpiar el dataset eliminando filas con valores nulos en las columnas de ítems Q1–Q21 y recortando valores fuera del rango Likert [0, 3].

#### Scenario: Eliminación de nulos
- **WHEN** el dataset contiene filas con valores nulos en columnas Q1–Q21
- **THEN** el sistema SHALL eliminar dichas filas y registrar la cantidad de filas eliminadas

#### Scenario: Recorte de valores fuera de rango
- **WHEN** el dataset contiene valores fuera del rango [0, 3] en columnas Q1–Q21
- **THEN** el sistema SHALL recortar (clip) esos valores a 0 o 3 según corresponda

#### Scenario: Sin datos sucios
- **WHEN** el dataset no contiene nulos ni valores fuera de rango
- **THEN** el sistema SHALL retornar el mismo dataset sin modificaciones

### Requirement: Codificación de datos
El sistema SHALL codificar las columnas de ítems Q1–Q21 como enteros de 8 bits (int8) y las columnas objetivo como tipo categórico.

#### Scenario: Codificación de ítems Likert
- **WHEN** se ejecuta la codificación sobre el dataset limpio
- **THEN** las columnas Q1–Q21 SHALL ser convertidas a tipo np.int8

#### Scenario: Codificación de columnas objetivo
- **WHEN** se ejecuta la codificación y existen columnas objetivo (Depression, Anxiety, Stress)
- **THEN** dichas columnas SHALL ser convertidas a tipo category

### Requirement: División estratificada train/test
El sistema SHALL dividir el dataset en conjuntos de entrenamiento (80 %) y prueba (20 %) utilizando división estratificada cuando sea posible.

#### Scenario: División con estratificación
- **WHEN** todas las clases en la columna objetivo tienen frecuencia mayor a 1
- **THEN** el sistema SHALL realizar un split estratificado preservando la proporción de clases

#### Scenario: División sin estratificación
- **WHEN** alguna clase en la columna objetivo tiene frecuencia igual a 1
- **THEN** el sistema SHALL realizar un split aleatorio simple sin estratificación

#### Scenario: Columnas objetivo ausentes
- **WHEN** las columnas objetivo especificadas no existen en el dataset
- **THEN** el sistema SHALL lanzar ValueError con el mensaje indicando las columnas faltantes

### Requirement: Medición de rendimiento
El sistema SHALL medir y registrar el tiempo de ejecución de cada etapa del preprocesamiento (limpieza, codificación, split) a través del Logger.

#### Scenario: Registro de tiempos
- **WHEN** cada etapa del preprocesamiento finaliza
- **THEN** el Logger SHALL registrar el tiempo transcurrido con el formato "TIMING | <operación> | <duración> s"

#### Scenario: Performance dentro del límite
- **WHEN** se ejecuta el pipeline completo de carga + preprocesamiento sobre 50,000 filas
- **THEN** el tiempo total SHALL ser inferior a 2 segundos (RNF-01)
