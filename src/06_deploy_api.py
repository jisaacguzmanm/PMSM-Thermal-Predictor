from flask import Flask, request, jsonify
import joblib
import numpy as np
import datetime

    # Cargar el modelo entrenado (pipeline)
model = joblib.load("models/thermal_pipeline.joblib")

app = Flask(__name__)

@app.route('/')
def home():
    return "✅ PMSM Thermal Prediction API is running"

@app.route('/predict', methods=['POST'])
def predict():
    """
    Espera datos en formato JSON:
    {
    "features": [Vdc, Iq, Id, Speed, Torque, AmbientTemp, ...]
    }
    """
    data = request.get_json(force=True)
    features = np.array(data['features']).reshape(1, -1)

    # Predicción del modelo
    pred_temp = model.predict(features)[0]

    # Umbral de seguridad
    threshold = 120.0
    alert = pred_temp > threshold

    result = {
        "timestamp": datetime.datetime.now().isoformat(),
        "predicted_temp": float(pred_temp),
        "alert": bool(alert),
        "message": "⚠️ Sobrecalentamiento detectado" if alert else "✅ Operación normal"
    }
    return jsonify(result)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
