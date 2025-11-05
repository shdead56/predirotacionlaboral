import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
import pickle

print("="*60)
print("PROCESO DE TRANSFORMACIÓN DE DATOS")
print("="*60)

# Cargar dataset limpio
print("\n[1/7] Cargando dataset limpio...")
df = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition-LIMPIO.csv")
print(f"✓ Dataset cargado: {df.shape}")

# Identificar columnas
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

# Variable objetivo
target_col = 'Attrition'
if target_col in categorical_cols:
    categorical_cols.remove(target_col)

print(f"\nColumnas categóricas: {len(categorical_cols)}")
print(f"Columnas numéricas: {len(numeric_cols)}")
print(f"Variable objetivo: {target_col}")

# ============================================================
# PASO 1: CREAR COPIA PARA TRANSFORMACIÓN
# ============================================================
print("\n[2/7] Creando copia para transformación...")
df_transformed = df.copy()

# ============================================================
# PASO 2: ENCODING DE VARIABLES CATEGÓRICAS
# ============================================================
print("\n[3/7] Transformando variables categóricas...")

# Opción 1: Label Encoding para variables con pocas categorías
print("\n--- Aplicando Label Encoding ---")
label_encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df_transformed[col] = le.fit_transform(df_transformed[col])
    label_encoders[col] = le
    print(f"  ✓ {col}: {len(le.classes_)} categorías")

# Encoding de variable objetivo (Attrition: Yes=1, No=0)
print("\n--- Encoding de variable objetivo ---")
if target_col in df_transformed.columns:
    le_target = LabelEncoder()
    df_transformed[target_col] = le_target.fit_transform(df_transformed[target_col])
    label_encoders[target_col] = le_target
    print(f"  ✓ {target_col}: {le_target.classes_}")

# Verificar distribución de la variable objetivo
if target_col in df_transformed.columns:
    print(f"\nDistribución de {target_col}:")
    print(df_transformed[target_col].value_counts())
    print(f"Porcentaje de rotación: {df_transformed[target_col].mean()*100:.2f}%")

# ============================================================
# PASO 3: FEATURE ENGINEERING
# ============================================================
print("\n[4/7] Creando nuevas características...")

# Ratio de satisfacción laboral promedio
if 'JobSatisfaction' in df_transformed.columns and 'EnvironmentSatisfaction' in df_transformed.columns:
    df_transformed['SatisfactionScore'] = (
        df_transformed['JobSatisfaction'] + df_transformed['EnvironmentSatisfaction']
    ) / 2
    print("  ✓ Creó SatisfactionScore")

# Ratio de ingreso mensual por año de experiencia
if 'MonthlyIncome' in df_transformed.columns and 'TotalWorkingYears' in df_transformed.columns:
    df_transformed['IncomePerYear'] = df_transformed['MonthlyIncome'] / (df_transformed['TotalWorkingYears'] + 1)
    print("  ✓ Creó IncomePerYear")

# Proporción de años en el rol actual
if 'YearsInCurrentRole' in df_transformed.columns and 'TotalWorkingYears' in df_transformed.columns:
    df_transformed['RoleStabilityRatio'] = (
        df_transformed['YearsInCurrentRole'] / (df_transformed['TotalWorkingYears'] + 1)
    )
    print("  ✓ Creó RoleStabilityRatio")

# Indicador de promoción reciente
if 'YearsSinceLastPromotion' in df_transformed.columns:
    df_transformed['RecentPromotion'] = (df_transformed['YearsSinceLastPromotion'] <= 3).astype(int)
    print("  ✓ Creó RecentPromotion")

# Indicador de horas extras frecuentes
if 'OverTime' in df_transformed.columns:
    print("  ✓ Variable OverTime ya codificada")

# Indicador de alto esfuerzo laboral
if 'JobInvolvement' in df_transformed.columns and 'PerformanceRating' in df_transformed.columns:
    df_transformed['HighPerformance'] = (
        (df_transformed['JobInvolvement'] >= 3) & 
        (df_transformed['PerformanceRating'] >= 3)
    ).astype(int)
    print("  ✓ Creó HighPerformance")

# Ratio de balance trabajo-vida
if 'WorkLifeBalance' in df_transformed.columns:
    df_transformed['PoorWorkLifeBalance'] = (df_transformed['WorkLifeBalance'] <= 2).astype(int)
    print("  ✓ Creó PoorWorkLifeBalance")

print(f"\nNuevas características creadas. Forma del dataset: {df_transformed.shape}")

# ============================================================
# PASO 4: ESCALADO DE VARIABLES NUMÉRICAS
# ============================================================
print("\n[5/7] Escalando variables numéricas...")

# Identificar columnas numéricas (sin incluir la variable objetivo)
numeric_features = [col for col in df_transformed.select_dtypes(include=[np.number]).columns 
                    if col != target_col]

# Aplicar StandardScaler (media=0, std=1)
print("  Aplicando StandardScaler...")
scaler = StandardScaler()

# Guardar información antes del escalado
df_transformed[numeric_features] = scaler.fit_transform(df_transformed[numeric_features])
print(f"  ✓ Escaladas {len(numeric_features)} variables numéricas")

# Guardar el scaler
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("  ✓ Scaler guardado como 'scaler.pkl'")

# ============================================================
# PASO 5: INFORMACIÓN SOBRE VARIABLES
# ============================================================
print("\n[6/7] Generando información de variables...")

# Crear DataFrame con información de todas las variables
variables_info = []

for col in df_transformed.columns:
    if col != target_col:
        var_info = {
            'Variable': col,
            'Tipo': 'Numérica' if df_transformed[col].dtype in ['float64', 'int64'] else 'Categórica',
            'Media': df_transformed[col].mean() if df_transformed[col].dtype in ['float64', 'int64'] else None,
            'Std': df_transformed[col].std() if df_transformed[col].dtype in ['float64', 'int64'] else None,
            'Min': df_transformed[col].min() if df_transformed[col].dtype in ['float64', 'int64'] else None,
            'Max': df_transformed[col].max() if df_transformed[col].dtype in ['float64', 'int64'] else None,
            'Nulos': df_transformed[col].isnull().sum()
        }
        variables_info.append(var_info)

variables_df = pd.DataFrame(variables_info)
variables_df.to_csv('informacion_variables.csv', index=False)
print("  ✓ Información guardada en 'informacion_variables.csv'")

# ============================================================
# PASO 6: GUARDAR DATASET TRANSFORMADO
# ============================================================
print("\n[7/7] Guardando dataset transformado...")

# Guardar dataset completo transformado
df_transformed.to_csv('WA_Fn-UseC_-HR-Employee-Attrition-TRANSFORMADO.csv', index=False)
print("  ✓ Dataset transformado guardado como 'WA_Fn-UseC_-HR-Employee-Attrition-TRANSFORMADO.csv'")

# Separar features y target
X = df_transformed.drop(columns=[target_col])
y = df_transformed[target_col]

# Guardar separados
X.to_csv('X_features.csv', index=False)
y.to_csv('y_target.csv', index=False)
print("  ✓ Features guardadas como 'X_features.csv'")
print("  ✓ Target guardado como 'y_target.csv'")

# ============================================================
# PASO 7: DIVIDIR EN TRAIN Y TEST (OPCIONAL)
# ============================================================
print("\n[7.1/7] Dividiendo en conjuntos de entrenamiento y prueba...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42, 
    stratify=y  # Mantener proporción de clases
)

# Guardar conjuntos
X_train.to_csv('X_train.csv', index=False)
X_test.to_csv('X_test.csv', index=False)
y_train.to_csv('y_train.csv', index=False)
y_test.to_csv('y_test.csv', index=False)

print(f"  ✓ Train: {X_train.shape[0]} muestras")
print(f"  ✓ Test: {X_test.shape[0]} muestras")
print("  ✓ Conjuntos guardados como X_train.csv, X_test.csv, y_train.csv, y_test.csv")

# ============================================================
# RESUMEN FINAL
# ============================================================
print("\n" + "="*60)
print("RESUMEN DE TRANSFORMACIÓN")
print("="*60)
print(f"\nDataset original: {df.shape}")
print(f"Dataset transformado: {df_transformed.shape}")
print(f"Variable objetivo: {target_col}")
print(f"\nCaracterísticas generadas: {df_transformed.shape[1] - df.shape[1]}")
print(f"\nConjuntos creados:")
print(f"  - Train: {X_train.shape}")
print(f"  - Test: {X_test.shape}")

print("\nArchivos generados:")
print("  ✓ WA_Fn-UseC_-HR-Employee-Attrition-TRANSFORMADO.csv")
print("  ✓ X_features.csv")
print("  ✓ y_target.csv")
print("  ✓ X_train.csv, X_test.csv, y_train.csv, y_test.csv")
print("  ✓ informacion_variables.csv")
print("  ✓ scaler.pkl")

print("\n" + "="*60)
print("TRANSFORMACIÓN COMPLETADA")
print("="*60)


