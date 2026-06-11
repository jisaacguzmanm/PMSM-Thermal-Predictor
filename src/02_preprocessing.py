"""
02_preprocessing.py
Alinea, limpia e interpola el dataset; guarda un CSV preprocesado.
Ejecutar: python src/02_preprocessing.py
"""
import pandas as pd
import os

DATA_IN = "data/raw/measures_v2.csv"
DATA_OUT = "data/dataset/measures_v2_preprocessed.csv"
RESAMPLE_FREQ = None  # p.ej. '1S' o '100L' ; si None, mantiene índice original

def load_and_align(path):
    df = pd.read_csv(path)
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.set_index('timestamp').sort_index()
        if RESAMPLE_FREQ:
            df = df.resample(RESAMPLE_FREQ).mean().interpolate()
        else:
            # fill small gaps
            df = df.interpolate(method='time', limit_direction='both')
    else:
        df.index = pd.RangeIndex(len(df))
        df = df.interpolate().fillna(method='bfill').fillna(method='ffill')
    return df

def main():
    os.makedirs(os.path.dirname(DATA_OUT), exist_ok=True)
    df = load_and_align(DATA_IN)
    # Eliminar columnas totalmente nulas
    df = df.dropna(axis=1, how='all')
    df.to_csv(DATA_OUT)
    print(f"Preprocessed data saved to {DATA_OUT}")
    print(f"Columns: {df.columns.tolist()}")
    print(f"Shape: {df.shape}")

if __name__ == "__main__":
    main()
