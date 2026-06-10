"""
03_feature_engineering.py
Genera features temporales y el target (stator_winding a horizonte H)
Guarda features en data/features.parquet
Ejecutar: python src/03_feature_engineering.py
"""
import pandas as pd
import numpy as np
import os

DATA_IN = r"C:\Users\jisaa\Desktop\Proyecto_PMSM_Thermal\data\measures_v2_preprocessed.csv"
OUT_F = "data/features.parquet"

# Ajusta horizon en segundos/pasos según tu frecuencia. Si el índice es datetime y RESAMPLE_FREQ en 02_preprocessing
HORIZON = 30  # número de pasos en el futuro (si tus datos son 1s -> 30s)
LAGS = [1,2,3,5,10]
ROLLS = [3,10,30]  # ventanas en pasos
BASE_SIGNALS = ['u_q','u_d','i_q','i_d','motor_speed','pm','coolant']

def load_data(path):
    df = pd.read_csv(path, index_col=0)
    # si índice es convertible
    try:
        df.index = pd.to_datetime(df.index)
    except Exception:
        pass
    return df

def create_features(df, horizon=HORIZON, lags=LAGS, rolls=ROLLS):
    df = df.copy()
    features = pd.DataFrame(index=df.index)
    # Lags
    for sig in BASE_SIGNALS:
        if sig in df.columns:
            for lag in lags:
                features[f'{sig}_lag{lag}'] = df[sig].shift(lag)
            # rolling stats
            for r in rolls:
                features[f'{sig}_rmean{r}'] = df[sig].rolling(window=r, min_periods=1).mean().shift(1)
                features[f'{sig}_rstd{r}'] = df[sig].rolling(window=r, min_periods=1).std().shift(1).fillna(0)
            # derivative
            features[f'{sig}_delta1'] = df[sig].diff().shift(1).fillna(0)
    # potencia estimada
    if all(x in df.columns for x in ['u_q','i_q','u_d','i_d']):
        features['p_est'] = (df['u_q']*df['i_q'] + df['u_d']*df['i_d']).shift(1)
        features['p_est_rmean3'] = features['p_est'].rolling(window=3, min_periods=1).mean().fillna(0)
    # si hay motor_speed: indicador de arranque
    if 'motor_speed' in df.columns:
        features['speed'] = df['motor_speed'].shift(1)
        features['is_startup'] = ((df['motor_speed'].diff() > 0).astype(int)).shift(1).fillna(0)
    # target: stator_winding en t + horizon
    if 'stator_winding' in df.columns:
        features['T_target'] = df['stator_winding'].shift(-horizon)
    else:
        raise ValueError("No se encuentra 'stator_winding' en el dataset. Necesario como target.")
    features = features.dropna()
    return features

def main():
    os.makedirs(os.path.dirname(OUT_F), exist_ok=True)
    df = load_data(DATA_IN)
    feats = create_features(df)
    feats.to_parquet(OUT_F)
    print(f"Features saved to {OUT_F}")
    print("Features shape:", feats.shape)
    print("Columns example:", feats.columns.tolist()[:30])

if __name__ == "__main__":
    main()
