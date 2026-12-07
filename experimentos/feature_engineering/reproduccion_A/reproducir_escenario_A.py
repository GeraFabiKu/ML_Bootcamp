"""Reproducción aislada del escenario A (baseline) de feature engineering.

Implementación independiente, basada en la lógica de src/notebooks/modelos/02_modelos.ipynb
(celdas 6, 9, 13, 15 y 24). No ejecuta el notebook ni carga test.csv. No escribe archivos
y no realiza búsqueda de hiperparámetros: C = 0,1 fijo.
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
import joblib
import scipy
import sklearn
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DATA = os.path.join(REPO, "src", "data", "IBM-hr-attrition-limpio.csv")
TRAIN_CSV = os.path.join(REPO, "src", "data", "train.csv")
REF_CV = 0.831216385

# 1. Entorno
print("=== Reproducción escenario A ===")
print(f"Python {sys.version.split()[0]} | scikit-learn {sklearn.__version__} | pandas {pd.__version__} | "
      f"numpy {np.__version__} | scipy {scipy.__version__} | joblib {joblib.__version__}")

# 2. Datos y split idéntico al de 02 (celdas 6 y 9)
df = pd.read_csv(DATA)
assert "Abandono" in df.columns and "Estado" in df.columns, "columnas de objetivo no encontradas"
X = df.drop(columns=["Abandono", "Estado"])
y = df["Abandono"]
VARIABLES_CAT = ["BusinessTravel", "Department", "EducationField", "Gender",
                 "JobRole", "MaritalStatus", "OverTime"]
VARIABLES_NUM = [c for c in X.columns if c not in VARIABLES_CAT]

X_train, X_descartado, y_train, y_descartado = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
# Los conjuntos resultantes del split que no son de entrenamiento se descartan de inmediato.
del X_descartado, y_descartado

# 3. Comprobaciones estructurales
estructura = {
    "filas_dataset": int(X.shape[0]),
    "predictores": int(X.shape[1]),
    "numericas": len(VARIABLES_NUM),
    "categoricas": len(VARIABLES_CAT),
    "filas_train": int(X_train.shape[0]),
    "abandono_train_proporcion": round(float(y_train.mean()), 3),
}
assert estructura["predictores"] == 30 and estructura["numericas"] == 23 and estructura["categoricas"] == 7
assert estructura["filas_train"] == 1176

# Comparación fila a fila con train.csv (archivo de entrenamiento, no de test)
tr_csv = pd.read_csv(TRAIN_CSV)
estructura["train_csv_filas_columnas"] = list(tr_csv.shape)
estructura["train_csv_coincide_X"] = bool(
    tr_csv.drop(columns="Abandono").reset_index(drop=True).equals(X_train.reset_index(drop=True)))
estructura["train_csv_coincide_y"] = bool(np.array_equal(tr_csv["Abandono"].values, y_train.values))

# 4. Preprocesado idéntico al de 02 (celda 15), ajustado solo con train
preprocesado = ColumnTransformer([
    ("num", StandardScaler(), VARIABLES_NUM),
    ("cat", OneHotEncoder(handle_unknown="ignore"), VARIABLES_CAT),
])
columnas_tras_prep = int(preprocesado.fit(X_train).transform(X_train).shape[1])
estructura["columnas_tras_preprocesado"] = columnas_tras_prep
assert columnas_tras_prep == 51, f"columnas tras preprocesado = {columnas_tras_prep}"

# 5. Modelo fijo (escenario A, C = 0,1) y validación cruzada idéntica a 02
pipeline = Pipeline([
    ("prep", preprocesado),
    ("model", LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced")),
])
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

pliegues = []
for i, (idx_tr, idx_va) in enumerate(cv.split(X_train, y_train), start=1):
    pliegues.append({"pliegue": i, "filas_entrenamiento": int(len(idx_tr)),
                     "filas_validacion": int(len(idx_va)),
                     "positivos_validacion": int(y_train.iloc[idx_va].sum())})

scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc")
for p, s in zip(pliegues, scores):
    p["roc_auc"] = float(s)

media = float(scores.mean())
desv_muestral = float(scores.std(ddof=1))

# 6. Salida informativa
print(f"Estructura: {estructura}")
for p in pliegues:
    print(f"Pliegue {p['pliegue']}: train={p['filas_entrenamiento']} val={p['filas_validacion']} "
          f"positivos_val={p['positivos_validacion']} ROC AUC={p['roc_auc']:.6f}")
print(f"Media ROC AUC CV = {media:.6f} | desviación típica muestral = {desv_muestral:.6f}")
print(f"Referencia = {REF_CV} | diferencia = {media - REF_CV:+.12e}")
