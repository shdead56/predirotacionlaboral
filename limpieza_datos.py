import pandas as pd
import numpy as np

# Cargar el dataset
df = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")

print("="*60)
print("RESUMEN INICIAL DEL DATASET")
print("="*60)
print(f"Forma del dataset: {df.shape}")
print(f"Memoria usada: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

# ============================================================
# PASO 1: ANÁLISIS DE VALORES FALTANTES
# ============================================================
print("\n" + "="*60)
print("PASO 1: ANÁLISIS DE VALORES FALTANTES")
print("="*60)

missing_values = df.isnull().sum()
missing_percentage = (missing_values / len(df)) * 100
missing_df = pd.DataFrame({
    'Valores Faltantes': missing_values,
    'Porcentaje (%)': missing_percentage
})
missing_df = missing_df[missing_df['Valores Faltantes'] > 0].sort_values('Porcentaje (%)', ascending=False)

if len(missing_df) > 0:
    print("\nColumnas con valores faltantes:")
    print(missing_df)
else:
    print("\n✓ No hay valores faltantes en el dataset")

# ============================================================
# PASO 2: ANÁLISIS DE DUPLICADOS
# ============================================================
print("\n" + "="*60)
print("PASO 2: ANÁLISIS DE DUPLICADOS")
print("="*60)

num_duplicates = df.duplicated().sum()
print(f"\nNúmero de filas duplicadas: {num_duplicates}")

if num_duplicates > 0:
    print(f"Porcentaje de duplicados: {(num_duplicates/len(df))*100:.2f}%")
    # Eliminar duplicados
    df_clean = df.drop_duplicates()
    print(f"Filas después de eliminar duplicados: {len(df_clean)}")
else:
    print("✓ No hay filas duplicadas")
    df_clean = df.copy()

# ============================================================
# PASO 3: ANÁLISIS DE VALORES EXTRAÑOS EN COLUMNAS NUMÉRICAS
# ============================================================
print("\n" + "="*60)
print("PASO 3: ANÁLISIS DE VALORES EXTRAÑOS")
print("="*60)

numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
print(f"\nColumnas numéricas: {len(numeric_cols)}")

# Detectar valores negativos en columnas que no deberían tenerlos
columns_to_check = ['Age', 'DistanceFromHome', 'MonthlyIncome', 'PercentSalaryHike', 
                    'TotalWorkingYears', 'YearsAtCompany', 'YearsInCurrentRole', 
                    'YearsSinceLastPromotion', 'YearsWithCurrManager']

for col in columns_to_check:
    if col in df_clean.columns:
        negative_count = (df_clean[col] < 0).sum()
        if negative_count > 0:
            print(f"⚠ {col}: {negative_count} valores negativos")

# Detectar posibles outliers usando IQR (Interquartile Range)
print("\n--- Análisis de Outliers usando IQR ---")
outliers_info = []

for col in numeric_cols:
    Q1 = df_clean[col].quantile(0.25)
    Q3 = df_clean[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers = ((df_clean[col] < lower_bound) | (df_clean[col] > upper_bound)).sum()
    outliers_percentage = (outliers / len(df_clean)) * 100
    
    if outliers > 0:
        outliers_info.append({
            'Columna': col,
            'Outliers': outliers,
            'Porcentaje (%)': outliers_percentage.round(2),
            'Lower Bound': lower_bound,
            'Upper Bound': upper_bound
        })

if outliers_info:
    outliers_df = pd.DataFrame(outliers_info)
    print("\nColumnas con outliers significativos (>5%):")
    significant_outliers = outliers_df[outliers_df['Porcentaje (%)'] > 5]
    if len(significant_outliers) > 0:
        print(significant_outliers[['Columna', 'Outliers', 'Porcentaje (%)']])
    else:
        print("✓ No hay columnas con más del 5% de outliers")
else:
    print("✓ No se detectaron outliers")

# ============================================================
# PASO 4: ANÁLISIS DE COLUMNAS CATEGÓRICAS
# ============================================================
print("\n" + "="*60)
print("PASO 4: ANÁLISIS DE COLUMNAS CATEGÓRICAS")
print("="*60)

categorical_cols = df_clean.select_dtypes(include=['object']).columns.tolist()
print(f"\nColumnas categóricas: {categorical_cols}")

for col in categorical_cols:
    unique_values = df_clean[col].nunique()
    print(f"\n{col}:")
    print(f"  - Valores únicos: {unique_values}")
    print(f"  - Frecuencia de categorías:")
    value_counts = df_clean[col].value_counts()
    for idx, (val, count) in enumerate(value_counts.items()):
        if idx < 5:  # Mostrar solo las primeras 5
            print(f"    '{val}': {count} ({count/len(df_clean)*100:.2f}%)")

# ============================================================
# PASO 5: ANÁLISIS DE CONSISTENCIA DE DATOS
# ============================================================
print("\n" + "="*60)
print("PASO 5: ANÁLISIS DE CONSISTENCIA")
print("="*60)

# Verificar inconsistencias lógicas
print("\n--- Verificando inconsistencias lógicas ---")

# 1. TotalWorkingYears debería ser >= YearsAtCompany
if 'TotalWorkingYears' in df_clean.columns and 'YearsAtCompany' in df_clean.columns:
    inconsistent = (df_clean['TotalWorkingYears'] < df_clean['YearsAtCompany']).sum()
    if inconsistent > 0:
        print(f"⚠ Años totales de trabajo < Años en la compañía: {inconsistent} casos")
    else:
        print("✓ TotalWorkingYears vs YearsAtCompany: consistente")

# 2. YearsAtCompany debería ser >= YearsInCurrentRole
if 'YearsAtCompany' in df_clean.columns and 'YearsInCurrentRole' in df_clean.columns:
    inconsistent = (df_clean['YearsAtCompany'] < df_clean['YearsInCurrentRole']).sum()
    if inconsistent > 0:
        print(f"⚠ Años en la compañía < Años en el rol actual: {inconsistent} casos")
    else:
        print("✓ YearsAtCompany vs YearsInCurrentRole: consistente")

# 3. YearsAtCompany debería ser >= YearsWithCurrManager
if 'YearsAtCompany' in df_clean.columns and 'YearsWithCurrManager' in df_clean.columns:
    inconsistent = (df_clean['YearsAtCompany'] < df_clean['YearsWithCurrManager']).sum()
    if inconsistent > 0:
        print(f"⚠ Años en la compañía < Años con el manager actual: {inconsistent} casos")
    else:
        print("✓ YearsAtCompany vs YearsWithCurrManager: consistente")

# ============================================================
# PASO 6: RESUMEN FINAL Y GUARDAR DATASET LIMPIO
# ============================================================
print("\n" + "="*60)
print("PASO 6: RESUMEN DE LIMPIEZA")
print("="*60)

print(f"\nForma inicial: {df.shape}")
print(f"Forma final: {df_clean.shape}")
print(f"Filas eliminadas: {df.shape[0] - df_clean.shape[0]}")
print(f"Columnas: {df_clean.shape[1]} (sin cambios)")

# Guardar el dataset limpio
output_file = "WA_Fn-UseC_-HR-Employee-Attrition-LIMPIO.csv"
df_clean.to_csv(output_file, index=False)
print(f"\n✓ Dataset limpio guardado como: {output_file}")

# Guardar un reporte de limpieza
with open("reporte_limpieza.txt", "w", encoding="utf-8") as f:
    f.write("="*60 + "\n")
    f.write("REPORTE DE LIMPIEZA DE DATOS\n")
    f.write("="*60 + "\n\n")
    f.write(f"Fecha de análisis: {pd.Timestamp.now()}\n\n")
    f.write(f"Forma inicial: {df.shape}\n")
    f.write(f"Forma final: {df_clean.shape}\n")
    f.write(f"Filas eliminadas: {df.shape[0] - df_clean.shape[0]}\n")
    f.write(f"Duplicados encontrados: {num_duplicates}\n")
    if len(missing_df) > 0:
        f.write("\n--- Valores Faltantes ---\n")
        f.write(missing_df.to_string())

print("\n✓ Reporte guardado como: reporte_limpieza.txt")
print("\n" + "="*60)
print("LIMPIEZA COMPLETADA")
print("="*60)


