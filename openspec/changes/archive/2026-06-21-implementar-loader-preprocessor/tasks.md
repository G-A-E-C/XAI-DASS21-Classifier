## 1. Logger Utility

- [x] 1.1 Implementar clase Logger con salida a archivo y consola

## 2. Módulo de Carga de Datos

- [x] 2.1 Implementar clase DASS21Loader con carga de CSV
- [x] 2.2 Implementar validación de esquema (21 columnas Q1–Q21 + rango Likert 0–3)
- [x] 2.3 Implementar manejo de errores: archivo inexistente, archivo vacío, esquema inválido

## 3. Módulo de Preprocesamiento

- [x] 3.1 Implementar clase DataPreprocessor con limpieza de nulos y valores fuera de rango
- [x] 3.2 Implementar codificación de ítems (int8) y columnas objetivo (category)
- [x] 3.3 Implementar división estratificada train/test (80/20)

## 4. Dependencias y Estructura del Proyecto

- [x] 4.1 Crear requirements.txt con pandas, numpy, scikit-learn, shap
- [x] 4.2 Verificar performance < 2s para 50,000 filas
