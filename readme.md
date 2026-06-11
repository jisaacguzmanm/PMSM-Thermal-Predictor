# PMSM Thermal Predictor

> **End-to-end Machine Learning framework for thermal prediction and condition monitoring of Permanent Magnet Synchronous Motors (PMSM).**  
> Predice la temperatura futura del bobinado del estátor con un horizonte de 30 segundos y detecta anomalías térmicas en tiempo real.

<p align="center">
  <img src="notebooks/public/asset/imagen1.png" width="900">
</p>
<p align="center">
  <img src="notebooks/public/asset/imagen2.png" width="900">
</p>
<p align="center">
  <img src="notebooks/public/asset/imagen3.png" width="900">
</p>


<p align="center">
  <em></em>
</p>


---

## 📋 Tabla de contenidos

1. [Descripción del proyecto](#descripción-del-proyecto)
2. [Arquitectura del sistema](#arquitectura-del-sistema)
3. [Dataset](#dataset)
4. [Estructura del proyecto](#estructura-del-proyecto)
5. [Pipeline paso a paso](#pipeline-paso-a-paso)
6. [Resultados](#resultados)
7. [API REST](#api-rest)
8. [Instalación y uso](#instalación-y-uso)
9. [Requisitos](#requisitos)
10. [Notas sobre imágenes para el README](#notas-sobre-imágenes-para-el-readme)

---

## Descripción del proyecto

Los motores síncronos de imanes permanentes (PMSM) son ampliamente utilizados en aplicaciones de alta eficiencia como vehículos eléctricos, robótica y accionamientos industriales. El sobrecalentamiento del bobinado del estátor es una de las principales causas de fallo, por lo que predecir la temperatura con anticipación permite:

- **Prevenir daños** antes de que ocurran.
- **Reducir paradas no planificadas** mediante mantenimiento predictivo.
- **Optimizar el control** del motor (corrientes, refrigeración) en tiempo real.

Este proyecto implementa un framework completo que va desde la exploración de datos hasta un servicio de predicción en producción:

1. Análisis exploratorio (EDA) de las señales eléctricas y térmicas del motor.
2. Preprocesamiento e interpolación de series temporales.
3. Ingeniería de características (lags, promedios móviles, derivadas, potencia estimada).
4. Entrenamiento con validación cruzada temporal (`TimeSeriesSplit`).
5. Evaluación con métricas de regresión y detección de alertas.
6. Detección de anomalías con `IsolationForest` sobre residuos.
7. API REST con FastAPI lista para producción.

---

## Arquitectura del sistema

<!-- 🖼️ IMAGEN SUGERIDA: Diagrama de arquitectura del pipeline -->
<!-- Ubicación: esta sección -->
<!-- Qué poner: diagrama de bloques con las etapas: CSV → EDA → Preprocessing → Feature Engineering → Train (HGB + IsolationForest) → Eval → FastAPI /predict -->
<!-- Herramienta: draw.io, Mermaid, o cualquier diagrama generado durante el desarrollo -->

```
measures_v2.csv
      │
      ▼
┌─────────────────────┐
│  01 · EDA           │  Estadísticas, correlación, visualización de señales
└──────────┬──────────┘
           │
      ▼
┌─────────────────────┐
│  02 · Preprocessing │  Interpolación temporal, limpieza de NaN
└──────────┬──────────┘
           │
      ▼
┌─────────────────────┐
│  03 · Feature Eng.  │  Lags, rolling stats, delta, p_est, is_startup → features.parquet
└──────────┬──────────┘
           │
      ▼
┌─────────────────────────────────────────────┐
│  04 · Training                              │
│  StandardScaler + HistGradientBoosting      │
│  TimeSeriesSplit (5 folds) → CV metrics     │
│  IsolationForest sobre residuos             │
└──────────┬──────────────────────────────────┘
           │
      ▼
┌─────────────────────┐
│  05 · Evaluation    │  MAE, RMSE, exactitud ±5°C, alertas, matriz confusión
└──────────┬──────────┘
           │
      ▼
┌─────────────────────┐
│  FastAPI /predict   │  Endpoint REST: ventana de señales → T_pred + alerta + anomalía
└─────────────────────┘
```

---

## Dataset

El proyecto utiliza el dataset público **[Electric Motor Temperature](https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature)** de Kaggle (`measures_v2.csv`), que contiene mediciones de un motor PMSM en banco de pruebas bajo condiciones de carga variadas.

<!-- 🖼️ IMAGEN SUGERIDA: Matriz de correlación de las variables del dataset -->
<!-- Ubicación: esta sección, justo después de la tabla de señales -->
<!-- Qué poner: el heatmap generado por 01_eda_colab.py (sns.heatmap de la correlación) -->
<!-- Cómo obtenerlo: ejecutar 01_eda_colab.py y guardar la figura como PNG -->
<p align="center">
  <img src="notebooks/public/score/output.png" width="900">
</p>

<p align="center">
  <em></em>
</p>

### Señales disponibles

| Columna | Tipo | Descripción |
|---|---|---|
| `u_q` | Eléctrica | Tensión en eje q (V) |
| `u_d` | Eléctrica | Tensión en eje d (V) |
| `i_q` | Eléctrica | Corriente en eje q (A) |
| `i_d` | Eléctrica | Corriente en eje d (A) |
| `motor_speed` | Mecánica | Velocidad angular (rpm) |
| `pm` | Mecánica | Temperatura de imanes permanentes (°C) |
| `coolant` | Térmica | Temperatura del refrigerante (°C) |
| `stator_winding` | **Target** | Temperatura del bobinado del estátor (°C) |
| `stator_tooth` | Térmica | Temperatura del diente del estátor (°C) |
| `stator_yoke` | Térmica | Temperatura del yugo del estátor (°C) |

<!-- 🖼️ IMAGEN SUGERIDA: Gráficas de series temporales de las señales del motor -->
<!-- Ubicación: debajo de la tabla anterior -->
<!-- Qué poner: subplots de temperaturas (stator_winding, stator_tooth, stator_yoke, coolant) y señales eléctricas (u_q, u_d, i_q, i_d, motor_speed, pm), generados por 01_eda_colab.py -->
<p align="center">
  <img src="notebooks/public/score/output1.png" width="900">
</p>
<p align="center">
  <img src="notebooks/public/score/output2.png" width="900">
</p>
<p align="center">
  <em></em>
</p>

---

## Estructura del proyecto

```
PMSM-Thermal-Predictor/
│
├── src/
│   ├── 01_eda_colab.py            # Análisis exploratorio de datos
│   ├── 02_preprocessing.py        # Limpieza e interpolación temporal
│   ├── 03_feature_engineering.py  # Generación de features y target
│   ├── 04_train.py                # Entrenamiento, CV temporal, guardado de modelos
│   └── 05_eval_colab_accuracy.py  # Evaluación final con métricas y alertas
│
├── app/
│   └── app_fastapi.py             # API REST con FastAPI
│
├── data/
│   ├── measures_v2.csv            # Dataset crudo (Kaggle)
│   ├── measures_v2_preprocessed.csv  # Dataset procesado (generado por 02)
│   └── features.parquet           # Features + target (generado por 03)
│
├── models/
│   ├── thermal_pipeline.joblib    # Pipeline StandardScaler + HistGradientBoosting
│   └── iso_resid.joblib           # IsolationForest sobre residuos
│
├── Pmsm.ipynb                     # Notebook completo (Colab)
├── requirements.txt
└── README.md
```

---

## Pipeline paso a paso

### Paso 1 — Análisis Exploratorio (`01_eda_colab.py`)

Carga `measures_v2.csv`, muestra estadísticas descriptivas, valores faltantes y genera:
- Mapa de correlación entre todas las variables.
- Subplots de señales térmicas y eléctricas en el tiempo.

```bash
python src/01_eda_colab.py
```

<!-- 🖼️ IMAGEN SUGERIDA: Heatmap de correlación -->
<!-- Ubicación: justo debajo de este bloque de código -->
<p align="center">
  <img src="notebooks/public/score/output3.png" width="900">
</p>
---

### Paso 2 — Preprocesamiento (`02_preprocessing.py`)

- Parsea la columna `timestamp` como índice temporal.
- Interpola gaps temporales con `method='time'`.
- Elimina columnas completamente nulas.
- Guarda el resultado en `data/measures_v2_preprocessed.csv`.

```bash
python src/02_preprocessing.py
```

---

### Paso 3 — Ingeniería de características (`03_feature_engineering.py`)

A partir de las señales base (`u_q, u_d, i_q, i_d, motor_speed, pm, coolant`) genera automáticamente:

| Tipo de feature | Descripción | Ejemplo |
|---|---|---|
| **Lags** | Valor retardado k pasos | `i_q_lag1`, `i_q_lag5` |
| **Rolling mean** | Promedio móvil | `u_q_rmean10` |
| **Rolling std** | Desviación estándar móvil | `motor_speed_rstd30` |
| **Delta** | Derivada discreta (diferencia) | `coolant_delta1` |
| **Potencia estimada** | `p_est = u_q·i_q + u_d·i_d` | `p_est`, `p_est_rmean3` |
| **Indicador arranque** | Velocidad en aumento | `is_startup` |

**Target:** `T_target = stator_winding[t + 30]` (temperatura en 30 pasos al futuro).

Salida: `data/features.parquet` con 88 columnas predictoras + 1 columna objetivo.

```bash
python src/03_feature_engineering.py
```

---

### Paso 4 — Entrenamiento (`04_train.py`)

#### Modelo

Pipeline de scikit-learn con dos etapas:
1. `StandardScaler` — normalización de features.
2. `HistGradientBoostingRegressor` — regresor de gradient boosting basado en histogramas (eficiente y tolerante a NaN).

```python
Pipeline([
    ('scaler', StandardScaler()),
    ('model', HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.05, max_depth=6
    ))
])
```

#### Validación cruzada temporal

Se usa `TimeSeriesSplit(n_splits=5)` para respetar el orden temporal y evitar data leakage:

```
Split 1: |──train──|──test──|
Split 2: |────train────|──test──|
Split 3: |──────train──────|──test──|
Split 4: |────────train────────|──test──|
Split 5: |──────────train──────────|──test──|
```

<!-- 🖼️ IMAGEN SUGERIDA: Esquema visual de TimeSeriesSplit -->
<!-- Ubicación: debajo del bloque anterior -->
<!-- Qué poner: diagrama de barras mostrando los 5 folds temporales (puedes generarlo con matplotlib o usar una imagen exportada del notebook) -->

#### Detección de anomalías

Tras entrenar el regresor, se ajusta un `IsolationForest(contamination=0.01)` sobre los residuos `(y_true - y_pred)`. Esto permite detectar en producción puntos donde el modelo falla de forma inusual, lo que puede indicar condiciones de falla reales del motor.

```bash
python src/04_train.py
```

---

### Paso 5 — Evaluación (`05_eval_colab_accuracy.py`)

Calcula métricas sobre el conjunto completo de features:

#### Métricas de regresión

| Métrica | Descripción |
|---|---|
| **MAE** | Error absoluto medio (°C) |
| **RMSE** | Raíz del error cuadrático medio (°C) |
| **Exactitud ±5°C** | % de predicciones dentro del margen de ±5°C |

#### Métricas de alerta (umbral: 120°C)

| Métrica | Descripción |
|---|---|
| **Precisión** | Fracción de alertas predichas que son correctas |
| **Recall** | Fracción de alertas reales que fueron detectadas |
| **Exactitud** | Exactitud binaria de la clasificación alerta/no-alerta |

<!-- 🖼️ IMAGEN SUGERIDA: Gráfica Predicción vs Real -->
<!-- Ubicación: debajo de las tablas de métricas -->
<!-- Qué poner: la gráfica de 2000 muestras de y_true vs y_pred generada por 05_eval_colab_accuracy.py -->
<!-- Cómo obtenerla: guardar la figura con plt.savefig("docs/pred_vs_real.png") antes del plt.show() -->

<!-- 🖼️ IMAGEN SUGERIDA: Matriz de confusión de alertas -->
<!-- Ubicación: al lado o debajo de la gráfica anterior -->
<!-- Qué poner: la confusion matrix generada por 05_eval_colab_accuracy.py (heatmap 2×2: No alerta / Alerta) -->
<p align="center">
  <img src="notebooks/public/score/output4.png" width="900">
</p>

```bash
python src/05_eval_colab_accuracy.py
```

---

## Resultados

<!-- 🖼️ IMAGEN SUGERIDA: Tabla o captura de los resultados de CV -->
<!-- Ubicación: esta sección -->
<!-- Qué poner: la salida en consola del 04_train.py con los 5 splits (MAE, RMSE, R²) y los promedios, formateada como imagen o como tabla Markdown con los valores reales -->

A continuación se muestra un ejemplo representativo de los resultados del modelo:

| Split | MAE (°C) | RMSE (°C) | R² |
|---|---|---|---|
| 1 | ~X.X | ~X.X | ~0.XX |
| 2 | ~X.X | ~X.X | ~0.XX |
| 3 | ~X.X | ~X.X | ~0.XX |
| 4 | ~X.X | ~X.X | ~0.XX |
| 5 | ~X.X | ~X.X | ~0.XX |
| **Promedio** | **~X.X** | **~X.X** | **~0.XX** |

> **Nota:** Rellena esta tabla con los valores reales obtenidos al ejecutar `04_train.py` en tu entorno. El split 2 puede mostrar métricas más bajas si hay cambios bruscos de régimen en esa porción temporal del dataset.

**Exactitud de regresión:** ~XX% de predicciones dentro de ±5°C  
**Anomalías detectadas:** X puntos marcados por IsolationForest (≈1% del dataset)

---

## API REST

La API expone un endpoint para predicción en tiempo real dado una ventana de señales recientes del motor.

### Iniciar el servidor

```bash
uvicorn app.app_fastapi:app --reload --port 8000
```

La documentación interactiva está disponible en: `http://localhost:8000/docs`

<!-- 🖼️ IMAGEN SUGERIDA: Captura de pantalla de la documentación Swagger -->
<!-- Ubicación: debajo del comando anterior -->
<!-- Qué poner: screenshot de http://localhost:8000/docs mostrando el endpoint /predict -->

### Endpoint `POST /predict`

**Request body:**
```json
{
  "window": [
    {
      "timestamp": "2021-01-01T00:00:00",
      "u_q": 120.5,
      "u_d": -30.2,
      "i_q": 15.3,
      "i_d": -2.1,
      "motor_speed": 3200.0,
      "pm": 65.4,
      "coolant": 25.0
    },
    { "...": "al menos 10 muestras" }
  ]
}
```

**Response:**
```json
{
  "T_pred": 87.34,
  "alert": false,
  "is_anomaly": false
}
```

| Campo | Tipo | Descripción |
|---|---|---|
| `T_pred` | float | Temperatura predicha del bobinado en t+30s (°C) |
| `alert` | bool | `true` si `T_pred > 120°C` o se detecta anomalía |
| `is_anomaly` | bool | `true` si IsolationForest detecta residuo anómalo |

### Lógica interna del endpoint

1. Recibe la ventana de señales (mínimo 10 muestras).
2. Aplica la misma ingeniería de características que `03_feature_engineering.py`.
3. Toma la **última fila** de features para representar el estado actual.
4. Predice `T_pred` con el pipeline entrenado.
5. Evalúa si el residuo estimado es anómalo con `IsolationForest`.
6. Retorna la predicción, la alerta y el flag de anomalía.

---

## Instalación y uso

### Prerrequisitos

- Python 3.9 o superior
- Dataset `measures_v2.csv` descargado desde [Kaggle](https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature)

### Instalación

```bash
# Clonar el repositorio
git clone https://github.com/jisaacguzmanm/PMSM-Thermal-Predictor.git
cd PMSM-Thermal-Predictor

# Crear entorno virtual (recomendado)
python -m venv venv
source venv/bin/activate        # Linux/macOS
# venv\Scripts\activate         # Windows

# Instalar dependencias
pip install -r requirements.txt
```

### Ejecución completa del pipeline

```bash
# 1. Análisis exploratorio
python src/01_eda_colab.py

# 2. Preprocesamiento
python src/02_preprocessing.py

# 3. Ingeniería de características
python src/03_feature_engineering.py

# 4. Entrenamiento
python src/04_train.py

# 5. Evaluación
python src/05_eval_colab_accuracy.py

# 6. Levantar API
uvicorn app.app_fastapi:app --reload --port 8000
```

### Uso en Google Colab

El notebook `Pmsm.ipynb` contiene todos los pasos integrados y puede ejecutarse directamente en Google Colab. Asegúrate de subir `measures_v2.csv` al entorno de Colab o montarlo desde Google Drive.

```python
from google.colab import drive
drive.mount('/content/drive')
```

---

## Requisitos

Ver [`requirements.txt`](requirements.txt) para la lista completa de dependencias.

**Dependencias principales:**

| Paquete | Versión mínima | Uso |
|---|---|---|
| `pandas` | ≥1.5 | Carga y manipulación de datos |
| `numpy` | ≥1.23 | Operaciones numéricas |
| `scikit-learn` | ≥1.2 | Modelos, pipeline, métricas, CV |
| `joblib` | ≥1.2 | Serialización de modelos |
| `pyarrow` | ≥11.0 | Lectura/escritura de Parquet |
| `matplotlib` | ≥3.6 | Visualización |
| `seaborn` | ≥0.12 | Heatmaps y estadísticas visuales |
| `fastapi` | ≥0.100 | API REST |
| `uvicorn` | ≥0.22 | Servidor ASGI |
| `pydantic` | ≥2.0 | Validación de esquemas de la API |
| `pyngrok` | ≥6.0 | Túnel para exponer la API desde Colab |

---

## Notas sobre imágenes para el README

A continuación se indican exactamente **qué imágenes generar**, **dónde colocarlas** en el README y **cómo obtenerlas**:

| # | Sección | Imagen | Cómo obtenerla |
|---|---|---|---|
| 1 | Portada (título) | Diagrama de flujo del pipeline completo o foto del motor | draw.io / matplotlib / foto propia |
| 2 | Arquitectura del sistema | Diagrama de bloques del pipeline | draw.io o Mermaid |
| 3 | Dataset | Heatmap de correlación | `01_eda_colab.py` → `plt.savefig("docs/correlation.png")` |
| 4 | Dataset | Subplots series temporales (temperaturas + eléctricas) | `01_eda_colab.py` → `plt.savefig("docs/timeseries.png")` |
| 5 | Entrenamiento | Esquema visual de TimeSeriesSplit (5 folds) | matplotlib o imagen estándar de sklearn docs |
| 6 | Evaluación | Gráfica Predicción vs Real (2000 muestras) | `05_eval_colab_accuracy.py` → `plt.savefig("docs/pred_vs_real.png")` |
| 7 | Evaluación | Matriz de confusión de alertas | `05_eval_colab_accuracy.py` → `plt.savefig("docs/confusion_matrix.png")` |
| 8 | API REST | Captura de Swagger UI (`/docs`) | Screenshot del navegador al tener la API corriendo |

Para guardar cualquier figura del notebook, añade antes del `plt.show()`:
```python
plt.savefig("docs/nombre_figura.png", dpi=150, bbox_inches='tight')
```
Luego referencia la imagen en el README con:
```markdown
![Descripción](docs/nombre_figura.png)
```

---

## Licencia

Este proyecto se distribuye bajo la licencia MIT. Ver el archivo `LICENSE` para más detalles.

---

## Créditos

- Dataset: [Electric Motor Temperature — Kaggle (W. Kirgsn)](https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature)
- Desarrollado por: [jisaacguzmanm](https://github.com/jisaacguzmanm)
