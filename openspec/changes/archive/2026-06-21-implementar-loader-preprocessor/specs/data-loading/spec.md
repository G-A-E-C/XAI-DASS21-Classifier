## ADDED Requirements

### Requirement: Carga de dataset DASS-21
El sistema SHALL cargar el dataset DASS-21 desde un archivo CSV compatible con el formato de Kaggle, validando la existencia de las 21 columnas de ítems (Q1–Q21).

#### Scenario: Carga exitosa
- **WHEN** el usuario proporciona una ruta válida a un archivo CSV con las columnas Q1–Q21
- **THEN** el sistema SHALL cargar los datos en un DataFrame de pandas y notificar éxito

#### Scenario: Archivo inexistente
- **WHEN** el usuario proporciona una ruta que no corresponde a ningún archivo
- **THEN** el sistema SHALL lanzar FileNotFoundError y registrar el error en el Logger

#### Scenario: Archivo vacío
- **WHEN** el archivo CSV existe pero está vacío
- **THEN** el sistema SHALL lanzar pd.errors.EmptyDataError y registrar el error

### Requirement: Validación de esquema
El sistema SHALL validar que el dataset cargado cumpla con el esquema esperado de DASS-21: 21 columnas numéricas (Q1–Q21) con valores en escala Likert 0–3.

#### Scenario: Validación superada
- **WHEN** el dataset contiene las 21 columnas Q1–Q21 y todas son numéricas
- **THEN** el sistema SHALL retornar True y registrar "Esquema validado correctamente"

#### Scenario: Columnas faltantes
- **WHEN** el dataset no contiene alguna de las columnas Q1–Q21
- **THEN** el sistema SHALL retornar False, registrar las columnas ausentes como error, y la carga SHALL ser rechazada

#### Scenario: Valores fuera de rango
- **WHEN** el dataset contiene valores fuera del rango [0, 3] en columnas Q1–Q21
- **THEN** el sistema SHALL emitir una advertencia por cada columna afectada indicando la cantidad de valores fuera de rango, pero NO rechazar la carga

### Requirement: Notificación de errores vía Logger
El sistema SHALL registrar todos los eventos de carga, validación y errores a través del módulo Logger.

#### Scenario: Registro de carga
- **WHEN** la carga del dataset se completa exitosamente
- **THEN** el Logger SHALL registrar el tiempo de ejecución, número de filas y columnas cargadas

#### Scenario: Registro de error
- **WHEN** ocurre un error durante la carga o validación
- **THEN** el Logger SHALL registrar el mensaje de error con nivel ERROR
