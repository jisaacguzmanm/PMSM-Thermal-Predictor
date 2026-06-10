"""
01_eda_colab.py
Exploración inicial: carga, resumen estadístico y visualización directa en Colab.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# === Ruta del archivo (ajústala según tu ubicación en Colab) ===
DATA_PATH = "data/measures_v2.csv"

def load_data(path):
    df = pd.read_csv(path)

    # detectar timestamp
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.set_index('timestamp').sort_index()
    else:
        # fallback: crear índice de tiempo con muestreo arbitrario (1s)
        df.index = pd.RangeIndex(len(df))
    return df

def main():
    df = load_data(DATA_PATH)

    # === Resumenes básicos ===
    print("🔹 Head:\n", df.head())
    print("\n🔹 Dtypes:\n", df.dtypes)
    print("\n🔹 Describe:\n", df.describe().T)

    # === Missing values ===
    missing = df.isna().sum()
    print("\n🔹 Missing values per column:\n", missing)

    # === Correlación ===
    corr = df.corr(numeric_only=True)
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag")
    plt.title("Correlation Matrix", fontsize=14)
    plt.tight_layout()
    plt.show()  # 👈 Mostrar directamente

    # === Temperaturas ===
    cols_plot = ['stator_winding','stator_tooth','stator_yoke','coolant']
    cols_plot = [c for c in cols_plot if c in df.columns]
    if cols_plot:
        df[cols_plot].plot(subplots=True, figsize=(10, 2*len(cols_plot)), title="Temperaturas")
        plt.tight_layout()
        plt.show()  # 👈 Mostrar directamente

    # === Señales eléctricas / operativas ===
    sigs = ['u_q','u_d','i_q','i_d','motor_speed','pm']
    sigs = [c for c in sigs if c in df.columns]
    if sigs:
        df[sigs].plot(subplots=True, figsize=(10, 2*len(sigs)), title="Señales eléctricas/operativas")
        plt.tight_layout()
        plt.show()  # 👈 Mostrar directamente

    print("\n✅ EDA completado — gráficas mostradas en Colab.")

if __name__ == "__main__":
    main()
