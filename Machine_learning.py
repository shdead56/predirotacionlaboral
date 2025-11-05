import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Modelos
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import cross_val_score

# Métricas
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix

# Importar XGBoost si está disponible
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    print("⚠ XGBoost no está instalado. Instalando...")
    import subprocess
    subprocess.check_call(['pip', 'install', 'xgboost'])
    import xgboost as xgb
    XGBOOST_AVAILABLE = True

print("="*80)
print("MODELOS DE MACHINE LEARNING - ROTACIÓN DE EMPLEADOS")
print("="*80)

# Cargar datos transformados
print("\n[1/7] Cargando datos de entrenamiento y prueba...")
X_train = pd.read_csv('X_train.csv')
X_test = pd.read_csv('X_test.csv')
y_train = pd.read_csv('y_train.csv').values.ravel()
y_test = pd.read_csv('y_test.csv').values.ravel()

print(f"✓ Datos cargados:")
print(f"  - Training set: {X_train.shape}")
print(f"  - Test set: {X_test.shape}")
print(f"  - Distribución de clases en test: {np.bincount(y_test)}")

# ============================================================
# FUNCIÓN PARA EVALUAR MODELOS
# ============================================================
def evaluate_model(model, name, X_train, X_test, y_train, y_test):
    """Evalúa un modelo y retorna las métricas"""
    # Entrenar
    model.fit(X_train, y_train)
    
    # Predecir
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
    
    # Calcular métricas
    metrics = {
        'Modelo': name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-Score': f1_score(y_test, y_pred),
        'ROC-AUC': roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else np.nan
    }
    
    return metrics, y_pred, model

# ============================================================
# MODELO 1: REGRESIÓN LOGÍSTICA
# ============================================================
print("\n" + "="*80)
print("MODELO 1: REGRESIÓN LOGÍSTICA")
print("="*80)

lr = LogisticRegression(
    max_iter=1000,
    random_state=42,
    class_weight='balanced'  # Manejo de clases desbalanceadas
)

lr_metrics, lr_pred, lr_model = evaluate_model(lr, "Logistic Regression", X_train, X_test, y_train, y_test)

print(f"\n✓ Accuracy: {lr_metrics['Accuracy']:.4f}")
print(f"✓ Precision: {lr_metrics['Precision']:.4f}")
print(f"✓ Recall: {lr_metrics['Recall']:.4f}")
print(f"✓ F1-Score: {lr_metrics['F1-Score']:.4f}")
print(f"✓ ROC-AUC: {lr_metrics['ROC-AUC']:.4f}")

# ============================================================
# MODELO 2: RANDOM FOREST
# ============================================================
print("\n" + "="*80)
print("MODELO 2: RANDOM FOREST")
print("="*80)

rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    class_weight='balanced',
    n_jobs=-1
)

rf_metrics, rf_pred, rf_model = evaluate_model(rf, "Random Forest", X_train, X_test, y_train, y_test)

print(f"\n✓ Accuracy: {rf_metrics['Accuracy']:.4f}")
print(f"✓ Precision: {rf_metrics['Precision']:.4f}")
print(f"✓ Recall: {rf_metrics['Recall']:.4f}")
print(f"✓ F1-Score: {rf_metrics['F1-Score']:.4f}")
print(f"✓ ROC-AUC: {rf_metrics['ROC-AUC']:.4f}")

# Mostrar importancia de características (Top 10)
print("\n--- Top 10 Características Más Importantes ---")
feature_importance = pd.DataFrame({
    'Feature': X_train.columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False).head(10)

for idx, row in feature_importance.iterrows():
    print(f"{row['Feature']}: {row['Importance']:.4f}")

# ============================================================
# MODELO 3: XGBOOST
# ============================================================
print("\n" + "="*80)
print("MODELO 3: XGBOOST")
print("="*80)

xgb_model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    random_state=42,
    eval_metric='logloss'
)

xgb_metrics, xgb_pred, xgb_model_trained = evaluate_model(
    xgb_model, "XGBoost", X_train, X_test, y_train, y_test
)

print(f"\n✓ Accuracy: {xgb_metrics['Accuracy']:.4f}")
print(f"✓ Precision: {xgb_metrics['Precision']:.4f}")
print(f"✓ Recall: {xgb_metrics['Recall']:.4f}")
print(f"✓ F1-Score: {xgb_metrics['F1-Score']:.4f}")
print(f"✓ ROC-AUC: {xgb_metrics['ROC-AUC']:.4f}")

# Mostrar importancia de características (Top 10)
print("\n--- Top 10 Características Más Importantes ---")
xgb_importance = pd.DataFrame({
    'Feature': X_train.columns,
    'Importance': xgb_model_trained.feature_importances_
}).sort_values('Importance', ascending=False).head(10)

for idx, row in xgb_importance.iterrows():
    print(f"{row['Feature']}: {row['Importance']:.4f}")

# ============================================================
# MODELO 4: SUPPORT VECTOR MACHINE (SVM)
# ============================================================
print("\n" + "="*80)
print("MODELO 4: SUPPORT VECTOR MACHINE (SVM)")
print("="*80)

print("\n⚠ Nota: SVM puede tomar varios minutos en entrenar...")

svm = SVC(
    kernel='rbf',
    probability=True,
    random_state=42,
    class_weight='balanced',
    C=1.0,
    gamma='scale'
)

svm_metrics, svm_pred, svm_model = evaluate_model(svm, "SVM", X_train, X_test, y_train, y_test)

print(f"\n✓ Accuracy: {svm_metrics['Accuracy']:.4f}")
print(f"✓ Precision: {svm_metrics['Precision']:.4f}")
print(f"✓ Recall: {svm_metrics['Recall']:.4f}")
print(f"✓ F1-Score: {svm_metrics['F1-Score']:.4f}")
print(f"✓ ROC-AUC: {svm_metrics['ROC-AUC']:.4f}")

# ============================================================
# MODELO 5: MLP (MULTILAYER PERCEPTRON)
# ============================================================
print("\n" + "="*80)
print("MODELO 5: MULTILAYER PERCEPTRON (MLP)")
print("="*80)

mlp = MLPClassifier(
    hidden_layer_sizes=(100, 50),
    activation='relu',
    solver='adam',
    max_iter=500,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=10
)

mlp_metrics, mlp_pred, mlp_model = evaluate_model(mlp, "MLP Neural Network", X_train, X_test, y_train, y_test)

print(f"\n✓ Accuracy: {mlp_metrics['Accuracy']:.4f}")
print(f"✓ Precision: {mlp_metrics['Precision']:.4f}")
print(f"✓ Recall: {mlp_metrics['Recall']:.4f}")
print(f"✓ F1-Score: {mlp_metrics['F1-Score']:.4f}")
print(f"✓ ROC-AUC: {mlp_metrics['ROC-AUC']:.4f}")

# ============================================================
# COMPARACIÓN DE MODELOS
# ============================================================
print("\n" + "="*80)
print("COMPARACIÓN DE MODELOS")
print("="*80)

# Crear DataFrame con todas las métricas
results = pd.DataFrame([
    lr_metrics,
    rf_metrics,
    xgb_metrics,
    svm_metrics,
    mlp_metrics
])

# Ordenar por F1-Score
results = results.sort_values('F1-Score', ascending=False).reset_index(drop=True)

print("\n📊 RANKING DE MODELOS (ordenados por F1-Score):")
print("="*80)
for idx, row in results.iterrows():
    print(f"\n{idx + 1}. {row['Modelo']}")
    print(f"   Accuracy:  {row['Accuracy']:.4f}")
    print(f"   Precision: {row['Precision']:.4f}")
    print(f"   Recall:    {row['Recall']:.4f}")
    print(f"   F1-Score:  {row['F1-Score']:.4f}")
    print(f"   ROC-AUC:   {row['ROC-AUC']:.4f}")

# Guardar resultados en CSV (mantener para referencia)
results.to_csv('comparacion_modelos.csv', index=False)

# ============================================================
# ANÁLISIS DETALLADO DEL MEJOR MODELO
# ============================================================
print("\n" + "="*80)
print("ANÁLISIS DETALLADO DEL MEJOR MODELO")
print("="*80)

mejor_modelo_nombre = results.iloc[0]['Modelo']
print(f"\n🏆 Mejor modelo: {mejor_modelo_nombre}")

# Seleccionar el mejor modelo
modelos = {
    'Logistic Regression': lr_model,
    'Random Forest': rf_model,
    'XGBoost': xgb_model_trained,
    'SVM': svm_model,
    'MLP Neural Network': mlp_model
}

mejor_modelo = modelos[mejor_modelo_nombre]

# Reporte detallado
print("\n--- Classification Report ---")
if mejor_modelo_nombre == 'Logistic Regression':
    report = classification_report(y_test, lr_pred)
elif mejor_modelo_nombre == 'Random Forest':
    report = classification_report(y_test, rf_pred)
elif mejor_modelo_nombre == 'XGBoost':
    report = classification_report(y_test, xgb_pred)
elif mejor_modelo_nombre == 'SVM':
    report = classification_report(y_test, svm_pred)
else:
    report = classification_report(y_test, mlp_pred)

print(report)

# Matriz de confusión
print("\n--- Confusion Matrix ---")
if mejor_modelo_nombre == 'Logistic Regression':
    cm = confusion_matrix(y_test, lr_pred)
elif mejor_modelo_nombre == 'Random Forest':
    cm = confusion_matrix(y_test, rf_pred)
elif mejor_modelo_nombre == 'XGBoost':
    cm = confusion_matrix(y_test, xgb_pred)
elif mejor_modelo_nombre == 'SVM':
    cm = confusion_matrix(y_test, svm_pred)
else:
    cm = confusion_matrix(y_test, mlp_pred)

print(cm)
print(f"\nVerdaderos Negativos: {cm[0,0]}")
print(f"Falsos Positivos: {cm[0,1]}")
print(f"Falsos Negativos: {cm[1,0]}")
print(f"Verdaderos Positivos: {cm[1,1]}")

# ============================================================
# CROSS-VALIDATION (VALIDACIÓN CRUZADA)
# ============================================================
print("\n" + "="*80)
print("VALIDACIÓN CRUZADA (5-FOLD)")
print("="*80)

print("\nEjecutando validación cruzada...")
cv_results = {}

for nombre, modelo in modelos.items():
    print(f"\n✓ {nombre}...")
    cv_scores = cross_val_score(modelo, X_train, y_train, cv=5, scoring='f1')
    cv_results[nombre] = {
        'Mean F1': cv_scores.mean(),
        'Std F1': cv_scores.std(),
        'Scores': cv_scores
    }
    print(f"  Mean F1: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

# Guardar resultados de CV en CSV (mantener para referencia)
cv_df = pd.DataFrame([{
    'Modelo': k,
    'Mean F1': v['Mean F1'],
    'Std F1': v['Std F1']
} for k, v in cv_results.items()])
cv_df = cv_df.sort_values('Mean F1', ascending=False)
cv_df.to_csv('cross_validation_results.csv', index=False)

# ============================================================
# GENERAR REPORTE COMPLETO EN TXT
# ============================================================
print("\n" + "="*80)
print("GENERANDO REPORTE COMPLETO")
print("="*80)

# Obtener información completa de todos los modelos
modelos_info = {
    'Logistic Regression': (lr_model, lr_pred),
    'Random Forest': (rf_model, rf_pred),
    'XGBoost': (xgb_model_trained, xgb_pred),
    'SVM': (svm_model, svm_pred),
    'MLP Neural Network': (mlp_model, mlp_pred)
}

# Crear reporte completo en texto
reporte = []

reporte.append("="*100)
reporte.append("REPORTE COMPLETO DE MODELOS DE MACHINE LEARNING")
reporte.append("Predicción de Rotación Laboral basada en Cultura Organizacional")
reporte.append("="*100)
reporte.append("")
reporte.append(f"Fecha de análisis: {pd.Timestamp.now()}")
reporte.append(f"Total de modelos evaluados: 5")
reporte.append("")

# SECCIÓN 1: EXPLICACIÓN DE MÉTRICAS
reporte.append("="*100)
reporte.append("1. EXPLICACIÓN DE MÉTRICAS DE EVALUACIÓN")
reporte.append("="*100)
reporte.append("")
reporte.append("Las siguientes métricas se utilizan para evaluar el rendimiento de los modelos:")
reporte.append("")
reporte.append("• ACCURACY (Precisión Global):")
reporte.append("  - Porcentaje de predicciones correctas sobre el total")
reporte.append("  - Fórmula: (Verdaderos Positivos + Verdaderos Negativos) / Total")
reporte.append("  - Interpretación: Valores más altos (cercanos a 1) indican mejor rendimiento general")
reporte.append("")
reporte.append("• PRECISION (Precisión):")
reporte.append("  - De todos los casos predichos como 'rotación', cuántos realmente renunciaron")
reporte.append("  - Fórmula: Verdaderos Positivos / (Verdaderos Positivos + Falsos Positivos)")
reporte.append("  - Importancia: Crítica cuando los falsos positivos son costosos")
reporte.append("")
reporte.append("• RECALL (Sensibilidad):")
reporte.append("  - De todos los que realmente renunciaron, cuántos logramos identificar")
reporte.append("  - Fórmula: Verdaderos Positivos / (Verdaderos Positivos + Falsos Negativos)")
reporte.append("  - Importancia: Crítica cuando los falsos negativos son costosos")
reporte.append("")
reporte.append("• F1-SCORE:")
reporte.append("  - Media armónica de Precisión y Recall")
reporte.append("  - Fórmula: 2 × (Precision × Recall) / (Precision + Recall)")
reporte.append("  - Importancia: Útil cuando se busca un equilibrio entre ambas métricas")
reporte.append("")
reporte.append("• ROC-AUC:")
reporte.append("  - Mide la capacidad del modelo de distinguir entre clases")
reporte.append("  - Interpretación: Valores cercanos a 1 indican excelente capacidad discriminativa")
reporte.append("")

# SECCIÓN 2: COMPARACIÓN
reporte.append("="*100)
reporte.append("2. COMPARACIÓN DE MODELOS")
reporte.append("="*100)
reporte.append("")
reporte.append("📊 RANKING DE MODELOS (ordenados por F1-Score):")
reporte.append("")
for idx, row in results.iterrows():
    reporte.append(f"{idx + 1}. {row['Modelo']}")
    reporte.append(f"   • Accuracy:  {row['Accuracy']:.4f} ({row['Accuracy']*100:.2f}%)")
    reporte.append(f"   • Precision: {row['Precision']:.4f}")
    reporte.append(f"   • Recall:    {row['Recall']:.4f}")
    reporte.append(f"   • F1-Score:  {row['F1-Score']:.4f}")
    reporte.append(f"   • ROC-AUC:   {row['ROC-AUC']:.4f}")
    reporte.append("")

# SECCIÓN 3: MEJOR MODELO
reporte.append("="*100)
reporte.append("3. ANÁLISIS DETALLADO DEL MEJOR MODELO")
reporte.append("="*100)
reporte.append("")
mejor = results.iloc[0]
reporte.append(f"🏆 MEJOR MODELO: {mejor['Modelo']}")
reporte.append("")
reporte.append(f"• Accuracy:  {mejor['Accuracy']:.4f} ({mejor['Accuracy']*100:.2f}%)")
reporte.append(f"• Precision: {mejor['Precision']:.4f}")
reporte.append(f"• Recall:    {mejor['Recall']:.4f}")
reporte.append(f"• F1-Score:  {mejor['F1-Score']:.4f}")
reporte.append(f"• ROC-AUC:   {mejor['ROC-AUC']:.4f}")
reporte.append("")

# Obtener detalles del mejor modelo
for nombre, (modelo, pred) in modelos_info.items():
    if nombre == mejor['Modelo']:
        cm = confusion_matrix(y_test, pred)
        report = classification_report(y_test, pred)
        
        reporte.append("--- REPORTE DE CLASIFICACIÓN ---")
        reporte.append("")
        reporte.append(report)
        reporte.append("")
        reporte.append("--- MATRIZ DE CONFUSIÓN ---")
        reporte.append("")
        reporte.append(f"                     Predicción")
        reporte.append(f"                No Rotación  Rotación")
        reporte.append(f"  Real No Rot   {cm[0,0]:8d}  {cm[0,1]:8d}")
        reporte.append(f"  Real Rot      {cm[1,0]:8d}  {cm[1,1]:8d}")
        reporte.append("")
        reporte.append(f"• Verdaderos Negativos: {cm[0,0]}")
        reporte.append(f"• Falsos Positivos: {cm[0,1]}")
        reporte.append(f"• Falsos Negativos: {cm[1,0]}")
        reporte.append(f"• Verdaderos Positivos: {cm[1,1]}")
        break

# SECCIÓN 4: VALIDACIÓN CRUZADA
reporte.append("")
reporte.append("="*100)
reporte.append("4. VALIDACIÓN CRUZADA (5-FOLD)")
reporte.append("="*100)
reporte.append("")
reporte.append("La validación cruzada divide los datos en 5 partes, entrenando en 4 y")
reporte.append("probando en 1. Este proceso se repite 5 veces para obtener una evaluación")
reporte.append("más robusta del rendimiento del modelo.")
reporte.append("")
reporte.append("RESULTADOS:")
reporte.append("")
for idx, row in cv_df.iterrows():
    reporte.append(f"{idx + 1}. {row['Modelo']}")
    reporte.append(f"   • F1-Score promedio: {row['Mean F1']:.4f}")
    reporte.append(f"   • Desviación estándar: {row['Std F1']:.4f}")
    reporte.append("")

# SECCIÓN 5: RECOMENDACIONES
reporte.append("="*100)
reporte.append("5. INTERPRETACIÓN Y RECOMENDACIONES")
reporte.append("="*100)
reporte.append("")
best_f1 = mejor['F1-Score']
reporte.append(f"MEJOR MODELO: {mejor['Modelo']}")
reporte.append(f"F1-Score: {best_f1:.4f}")
reporte.append("")
if best_f1 >= 0.7:
    reporte.append("INTERPRETACIÓN: EXCELENTE - El modelo tiene un rendimiento muy bueno.")
elif best_f1 >= 0.5:
    reporte.append("INTERPRETACIÓN: BUENO - El modelo tiene un rendimiento aceptable.")
elif best_f1 >= 0.4:
    reporte.append("INTERPRETACIÓN: REGULAR - El modelo necesita mejoras.")
else:
    reporte.append("INTERPRETACIÓN: BAJO - El modelo requiere mejoras significativas.")
reporte.append("")
reporte.append("RECOMENDACIONES:")
reporte.append("• Recolectar más datos si el dataset es pequeño")
reporte.append("• Ajustar hiperparámetros con GridSearch")
reporte.append("• Considerar técnicas de balanceo de clases (SMOTE)")
reporte.append("• Implementar modelos ensemble")
reporte.append("")

# RESUMEN FINAL
reporte.append("="*100)
reporte.append("RESUMEN FINAL")
reporte.append("="*100)
reporte.append("")
reporte.append(f"✓ Modelos entrenados: 5")
reporte.append(f"✓ Mejor modelo: {mejor['Modelo']}")
reporte.append(f"✓ F1-Score: {best_f1:.4f}")
reporte.append(f"✓ Dataset: {len(X_train) + len(X_test):,} registros")
reporte.append("")
reporte.append("ARCHIVOS GENERADOS:")
reporte.append("• reporte_ml.txt - Este reporte")
reporte.append("• comparacion_modelos.csv")
reporte.append("• cross_validation_results.csv")
reporte.append("")
reporte.append("="*100)

# Escribir reporte
with open('reporte_ml.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(reporte))

print("✓ Reporte completo guardado en 'reporte_ml.txt'")

# ============================================================
# RESUMEN FINAL
# ============================================================
print("\n" + "="*80)
print("RESUMEN FINAL")
print("="*80)

print(f"\n✓ 5 modelos entrenados y evaluados")
print(f"✓ Mejor modelo: {mejor_modelo_nombre}")
print(f"✓ Mejor F1-Score: {results.iloc[0]['F1-Score']:.4f}")
print(f"\n📄 Archivos generados:")
print("  ✓ reporte_ml.txt - Reporte completo con explicaciones")
print("  ✓ comparacion_modelos.csv - Métricas en formato CSV")
print("  ✓ cross_validation_results.csv - Resultados de validación cruzada")
print("\n" + "="*80)
print("PROCESO COMPLETADO")
print("="*80)

