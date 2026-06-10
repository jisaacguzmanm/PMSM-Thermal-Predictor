"""
app_fastapi.py
API REST con FastAPI que expone /predict
Arrancar: uvicorn app.app_fastapi:app --reload --port 8000
"""
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
import numpy as np
import os
import traceback

MODEL_PATH = "models/thermal_pipeline.joblib"
ISO_PATH = "models/iso_resid.joblib"
HORIZON = 30  # debe coincidir con el usado en 03_feature_engineering

app = FastAPI(title="PMSM Thermal Predictor")

class WindowPayload(BaseModel):
    window: list  # lista de dicts: timestamp,u_q,u_d,i_q,i_d,motor_speed,pm,coolant,...

# Cargar modelos
PIPE = None
ISO = None
if os.path.exists(MODEL_PATH):
    PIPE = joblib.load(MODEL_PATH)
try:
    if os.path.exists(ISO_PATH):
        ISO = joblib.load(ISO_PATH)
except:
    ISO = None

def create_features_from_window(df_window):
    """
    Reusar la lógica simple de create_features (ventana) para obtener la última fila de features.
    """
    df = df_window.copy()
    if 'timestamp' in df.columns:
        try:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df = df.set_index('timestamp').sort_index()
        except:
            pass
    # importar la misma función mínima (evitar dependencia circular)
    BASE_SIGNALS = ['u_q','u_d','i_q','i_d','motor_speed','pm','coolant']
    LAGS = [1,2,3,5,10]
    ROLLS = [3,10,30]
    feats = pd.DataFrame(index=df.index)
    for sig in BASE_SIGNALS:
        if sig in df.columns:
            for lag in LAGS:
                feats[f'{sig}_lag{lag}'] = df[sig].shift(lag)
            for r in ROLLS:
                feats[f'{sig}_rmean{r}'] = df[sig].rolling(window=r, min_periods=1).mean().shift(1)
                feats[f'{sig}_rstd{r}'] = df[sig].rolling(window=r, min_periods=1).std().shift(1).fillna(0)
            feats[f'{sig}_delta1'] = df[sig].diff().shift(1).fillna(0)
    if all(x in df.columns for x in ['u_q','i_q','u_d','i_d']):
        feats['p_est'] = (df['u_q']*df['i_q'] + df['u_d']*df['i_d']).shift(1)
        feats['p_est_rmean3'] = feats['p_est'].rolling(window=3, min_periods=1).mean().fillna(0)
    if 'motor_speed' in df.columns:
        feats['speed'] = df['motor_speed'].shift(1)
        feats['is_startup'] = ((df['motor_speed'].diff() > 0).astype(int)).shift(1).fillna(0)
    # target not set here (we predict T_future)
    feats = feats.dropna()
    return feats

@app.post("/predict")
def predict(payload: WindowPayload):
    try:
        df = pd.DataFrame(payload.window)
        if df.shape[0] < 10:
            return {"error": "window too short; need more samples"}
        feats = create_features_from_window(df)
        if feats.shape[0] == 0:
            return {"error": "no features could be generated from the provided window"}
        X_latest = feats.drop(columns=[c for c in feats.columns if c.startswith('T_target')], errors='ignore').iloc[-1:]
        T_pred = float(PIPE.predict(X_latest)[0]) if PIPE is not None else None
        is_anom = False
        if ISO is not None:
            # obtener resid; si no hay target, usar resid=0 para evaluar anomalia no ideal
            resid_val = 0.0
            try:
                # si la ventana contiene stator_winding, podemos estimar resid true-last - pred
                if 'stator_winding' in df.columns:
                    true_last = float(df['stator_winding'].iloc[-1])
                    resid_val = true_last - T_pred
            except:
                resid_val = 0.0
            is_anom = (ISO.predict([[resid_val]])[0] == -1)
        alert = (T_pred is not None and T_pred > 120.0) or is_anom
        return {"T_pred": T_pred, "alert": bool(alert), "is_anomaly": bool(is_anom)}
    except Exception as e:
        tb = traceback.format_exc()
        return {"error": str(e), "traceback": tb}
