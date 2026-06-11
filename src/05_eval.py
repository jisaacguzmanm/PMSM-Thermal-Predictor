"""
05_eval_colab_accuracy.py
Evaluación final: métricas, alertas y exactitud del modelo.
"""
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    confusion_matrix,
    accuracy_score
)

FEAT_PATH = "data/dataset/features.parquet"
MODEL_PATH = "models/thermal_pipeline.joblib"
ISO_PATH = "models/iso_resid.joblib"

T_ALERT = 120.0     # Umbral de temperatura de alerta (°C)
T_TOL   = 5.0       # Margen de tolerancia en regresión (°C) -> para "exactitud" de regresión

def load():
    Xy = pd.read_parquet(FEAT_PATH)
    pipe = joblib.load(MODEL_PATH)
    iso = None
    try:
        iso = joblib.load(ISO_PATH)
    except Exception:
        iso = None
    return Xy, pipe, iso

def main():
    Xy, pipe, iso = load()
    X = Xy.drop(columns=['T_target'])
    y = Xy['T_target']

    # Predicción
    y_pred = pipe.predict(X)

    # === MÉTRICAS DE REGRESIÓN ===
    mae = mean_absolute_error(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    print(f"MAE: {mae:.3f}, RMSE: {rmse:.3f}")

    # Exactitud de regresión: % de predicciones dentro del margen ±T_TOL
    within_tol = np.abs(y - y_pred) <= T_TOL
    acc_reg = 100 * np.mean(within_tol)
    print(f"Regresión - Exactitud (±{T_TOL}°C): {acc_reg:.2f}% de las predicciones dentro del margen")

    # === MÉTRICAS DE ALERTA ===
    y_alert = (y > T_ALERT).astype(int)
    ypred_alert = (y_pred > T_ALERT).astype(int)

    precision = precision_score(y_alert, ypred_alert, zero_division=0)
    recall = recall_score(y_alert, ypred_alert, zero_division=0)
    acc_alert = accuracy_score(y_alert, ypred_alert) * 100
    print(f"Alertas - Precisión: {precision:.3f}, Recall: {recall:.3f}, Exactitud: {acc_alert:.2f}%")

    # Matriz de confusión visual
    cm = confusion_matrix(y_alert, ypred_alert)
    plt.figure(figsize=(4,3))
    plt.imshow(cm, interpolation='nearest', cmap='Blues')
    plt.title("Matriz de confusión (alertas)")
    plt.colorbar()
    ticks = [0,1]
    plt.xticks(ticks, ['No alerta','Alerta'])
    plt.yticks(ticks, ['No alerta','Alerta'])
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i,j], ha='center', va='center', color='black')
    plt.xlabel('Predicho')
    plt.ylabel('Real')
    plt.tight_layout()
    plt.show()

    # === ANOMALÍAS (si hay IsolationForest) ===
    if iso is not None:
        resid = (y - y_pred).values.reshape(-1,1)
        anom = (iso.predict(resid) == -1).astype(int)
        print("Número de anomalías detectadas:", int(anom.sum()))
    else:
        print("No se cargó IsolationForest (iso is None).")

    # === GRÁFICO DE PREDICCIÓN VS REAL ===
    n_show = 2000
    plt.figure(figsize=(12,4))
    plt.plot(y.values[:n_show], label='Real', linewidth=1)
    plt.plot(y_pred[:n_show], label='Predicho', linewidth=1)
    plt.title(f"Predicción vs Real (primeras {n_show} muestras)\nExactitud global: {acc_reg:.2f}% (±{T_TOL}°C)")
    plt.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
