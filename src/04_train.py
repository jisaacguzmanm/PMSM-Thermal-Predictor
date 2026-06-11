"""
04_train.py
Entrena el pipeline (scaler + HistGradientBoostingRegressor), CV temporal y guarda pipeline.
"""
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

FEAT_PATH = "data/dataset/features.parquet"
MODEL_OUT = "models/thermal_pipeline.joblib"
ISO_OUT = "models/iso_resid.joblib"
N_SPLITS = 5
RANDOM_STATE = 42

def load_feats(path):
    df = pd.read_parquet(path)
    df = df.sort_index()
    X = df.drop(columns=['T_target'])
    y = df['T_target']
    return X, y

def main():
    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    X, y = load_feats(FEAT_PATH)
    print("X shape:", X.shape)
    print("y shape:", y.shape)

    # quick checks
    if not np.isfinite(X.values).all() or not np.isfinite(y.values).all():
        print("Advertencia: hay NaN/inf en X o y. Haciendo fill/clip.")
        X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
        y = y.replace([np.inf, -np.inf], np.nan).fillna(method='ffill').fillna(method='bfill').fillna(0)

    # pipeline
    model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_depth=6, random_state=RANDOM_STATE)
    pipe = Pipeline([('scaler', StandardScaler()), ('model', model)])

    # Time series CV
    tscv = TimeSeriesSplit(n_splits=N_SPLITS)
    maes, rmses, r2s = [], [], []
    split = 0
    for train_idx, test_idx in tscv.split(X):
        split += 1
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        # CORRECCIÓN: calcular RMSE como sqrt(MSE) para compatibilidad de versión
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        print(f"Split {split} -> MAE: {mae:.3f}, RMSE: {rmse:.3f}, R2: {r2:.3f}")
        maes.append(mae); rmses.append(rmse); r2s.append(r2)

    print("CV mean MAE:", np.mean(maes))
    print("CV mean RMSE:", np.mean(rmses))
    print("CV mean R2:", np.mean(r2s))

    # Fit final sobre todo y guardar
    pipe.fit(X, y)
    joblib.dump(pipe, MODEL_OUT)
    print(f"Saved model pipeline to {MODEL_OUT}")

    # Guardar IsolationForest sobre residuos (opcional)
    try:
        from sklearn.ensemble import IsolationForest
        y_pred_all = pipe.predict(X)
        resid = (y - y_pred_all).values.reshape(-1,1)
        iso = IsolationForest(contamination=0.01, random_state=RANDOM_STATE)
        iso.fit(resid)
        joblib.dump(iso, ISO_OUT)
        print(f"Saved isolation forest to {ISO_OUT}")
    except Exception as e:
        print("No se pudo entrenar IsolationForest:", e)

if __name__ == "__main__":
    main()
