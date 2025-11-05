# Predicción de Rotación Laboral basada en Cultura Organizacional y Satisfacción del Empleado

Proyecto de Machine Learning para predecir la rotación de empleados utilizando técnicas de análisis de datos y modelos de clasificación.

## Descripción

Este proyecto analiza factores relacionados con la cultura organizacional y la satisfacción del empleado para predecir la rotación laboral (attrition). Se implementan múltiples algoritmos de machine learning y se comparan sus resultados.

## Estructura del Proyecto

```
├── exploracion_datos.py          # Exploración inicial de datos
├── limpieza_datos.py             # Limpieza y preprocesamiento de datos
├── transformacion_datos.py       # Transformación y escalado de variables
├── Machine_learning.py           # Entrenamiento y evaluación de modelos
├── scaler.pkl                    # Escalador guardado para reutilización
├── *.csv                         # Datasets y resultados
└── *.txt                         # Reportes generados
```

## Instalación

### Requisitos

```bash
pip install pandas numpy scikit-learn xgboost
```

### Dependencias principales

- pandas
- numpy
- scikit-learn
- xgboost

## Proceso de Análisis

1. Exploración de Datos (`exploracion_datos.py`)
   - Análisis exploratorio inicial
   - Identificación de variables y tipos de datos

2. Limpieza de Datos (`limpieza_datos.py`)
   - Manejo de valores faltantes
   - Detección y tratamiento de outliers
   - Generación de reporte: `reporte_limpieza.txt`

3. Transformación de Datos (`transformacion_datos.py`)
   - Encoding de variables categóricas
   - Creación de características (features engineering)
   - Escalado de variables numéricas
   - División en conjuntos de entrenamiento y prueba
   - Guardado del escalador: `scaler.pkl`

4. Machine Learning (`Machine_learning.py`)
   - Entrenamiento de múltiples modelos:
     - Regresión Logística
     - Random Forest
     - XGBoost
     - Support Vector Machine (SVM)
     - Red Neuronal (MLP)
   - Evaluación con métricas: Accuracy, Precision, Recall, F1-Score, ROC-AUC
   - Generación de reporte: `reporte_ml.txt`

## Archivos Generados

- `WA_Fn-UseC_-HR-Employee-Attrition-LIMPIO.csv` - Dataset limpio
- `WA_Fn-UseC_-HR-Employee-Attrition-TRANSFORMADO.csv` - Dataset transformado
- `X_train.csv`, `X_test.csv` - Características de entrenamiento y prueba
- `y_train.csv`, `y_test.csv` - Variables objetivo de entrenamiento y prueba
- `scaler.pkl` - Escalador guardado para reutilización
- `comparacion_modelos.csv` - Comparación de resultados de modelos
- `cross_validation_results.csv` - Resultados de validación cruzada
- `informacion_variables.csv` - Información sobre las variables

## Uso

### Ejecutar el pipeline completo:

```bash
python exploracion_datos.py
python limpieza_datos.py
python transformacion_datos.py
python Machine_learning.py
```

## Resultados

Los resultados de los modelos se guardan en:
- `comparacion_modelos.csv` - Comparación de métricas
- `cross_validation_results.csv` - Validación cruzada
- `reporte_ml.txt` - Reporte detallado

## Notas

- El archivo `scaler.pkl` contiene el escalador entrenado y debe ser usado para escalar nuevos datos antes de hacer predicciones
- Los modelos se entrenan con balanceo de clases para manejar el desbalance en la variable objetivo

