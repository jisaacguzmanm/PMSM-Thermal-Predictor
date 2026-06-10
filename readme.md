# Proyecto_PMSM_Thermal

Objetivo: Predicción térmica (stator_winding) y detección temprana de sobrecalentamiento.

Estructura:
- data/: CSV original y salidas.
- models/: pipeline entrenado (.joblib)
- src/: scripts para EDA, preprocess, features, train, eval y deploy helpers
- app/: FastAPI para predicciones

Requisitos:
$ pip install -r requirements.txt

Flujo recomendado:
1. CSV en data/measures_v2.csv
2. EDA:
   $ python src/01_eda.py
3. Preprocess:
   $ python src/02_preprocessing.py
   -> Genera data/measures_v2_preprocessed.csv
4. Feature engineering:
   $ python src/03_feature_engineering.py
   -> Genera data/features.parquet
5. Entrenamiento:
   $ python src/04_train.py
   -> Guarda models/thermal_pipeline.joblib
6. Evaluación:
   $ python src/05_eval.py
7. Levantar API:
   $ uvicorn app.app_fastapi:app --reload --port 8000
8. Test API (ejemplo):
   $ python src/06_deploy_app.py

Notas:
- Ajusta HORIZON en src/03_feature_engineering.py y app/app_fastapi.py si deseas otro horizonte.
- Ajusta T_ALERT en src/05_eval.py según la especificación de tu motor.
- Si tu CSV no tiene columna 'timestamp', los scripts trabajan con índice por fila (supone muestreo uniforme).
