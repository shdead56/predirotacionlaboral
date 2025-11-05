import pandas as pd

# Cargar dataset
df = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")

# Ver las primeras filas
print(df.head())

# Info general (tipos de variables y valores nulos)
print(df.info())

# Ver estadísticas generales
print(df.describe())
# Columnas categóricas
cat_cols = df.select_dtypes(include=['object']).columns.tolist()

# Columnas numéricas
num_cols = df.select_dtypes(exclude=['object']).columns.tolist()

print("Categóricas:", cat_cols)
print("--------------------------------")
print("Numéricas:", num_cols)
print("--------------------------------")
