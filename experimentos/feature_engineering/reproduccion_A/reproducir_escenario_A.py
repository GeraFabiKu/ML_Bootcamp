"""Reproducción aislada del escenario A (baseline) de feature engineering.

Implementación independiente, basada en la lógica de src/notebooks/modelos/02_modelos.ipynb
(celdas 6, 9, 13, 15 y 24). No ejecuta el notebook. No carga test.csv como conjunto analítico: sus bytes se leen solo para calcular su SHA-256 de integridad. No escribe fuera de
esta carpeta y no realiza búsqueda de hiperparámetros: C = 0,1 fijo.
"""
import hashlib, json, os, platform, subprocess, sys, warnings
import numpy as np
import pandas as pd
import joblib, scipy, sklearn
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
REF_CV = 0.831216

# Archivos originales vigilados. test.csv solo se hashea por bytes; su contenido no se abre.
ORIGINALES = [
    "src/data/IBM-hr-attrition-limpio.csv", "src/data/train.csv", "src/data/test.csv",
    "src/model/production/modelo_final.joblib", "src/notebooks/modelos/02_modelos.ipynb",
    "src/utils/funciones.py", "requirements.txt",
]

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()

def git(*args):
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    return subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True, env=env).stdout.strip()

informe = {"entorno": {}, "git": {}, "hashes_antes": {}, "hashes_despues": {}, "estructura": {}, "pliegues": [], "resultado": {}}
log = []
def say(msg=""):
    print(msg); log.append(str(msg))

# 1. Entorno y git
informe["entorno"] = {
    "python": sys.version.split()[0], "plataforma": platform.platform(),
    "scikit-learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__,
    "scipy": scipy.__version__, "joblib": joblib.__version__, "ejecutable": sys.executable,
}
informe["git"] = {"commit": git("rev-parse", "HEAD"), "rama": git("rev-parse", "--abbrev-ref", "HEAD"),
                  "estado_no_vacio": git("status", "--short")}
informe["hashes_antes"] = {p: sha(os.path.join(REPO, p)) for p in ORIGINALES}

# 2. Datos y split idéntico al de 02 (celdas 6 y 9)
df = pd.read_csv(DATA)
assert "Abandono" in df.columns and "Estado" in df.columns, "columnas de objetivo no encontradas"
X = df.drop(columns=["Abandono", "Estado"])
y = df["Abandono"]
VARIABLES_CAT = ["BusinessTravel", "Department", "EducationField", "Gender",
                 "JobRole", "MaritalStatus", "OverTime"]
VARIABLES_NUM = [c for c in X.columns if c not in VARIABLES_CAT]

X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
# Los conjuntos de test resultantes del split se descartan de inmediato y no se usan.
del _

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
estructura["train_csv_coincide_X"] = bool(tr_csv.drop(columns="Abandono").reset_index(drop=True).equals(X_train.reset_index(drop=True)))
estructura["train_csv_coincide_y"] = bool(np.array_equal(tr_csv["Abandono"].values, y_train.values))

# 4. Preprocesado idéntico al de 02 (celda 15), ajustado solo con train
preprocesado = ColumnTransformer([
    ("num", StandardScaler(), VARIABLES_NUM),
    ("cat", OneHotEncoder(handle_unknown="ignore"), VARIABLES_CAT),
])
columnas_tras_prep = int(preprocesado.fit(X_train).transform(X_train).shape[1])
estructura["columnas_tras_preprocesado"] = columnas_tras_prep
assert columnas_tras_prep == 51, f"columnas tras preprocesado = {columnas_tras_prep}"
informe["estructura"] = estructura

# 5. Modelo fijo (escenario A, C = 0,1) y validación cruzada idéntica a 02
pipeline = Pipeline([
    ("prep", preprocesado),
    ("model", LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced")),
])
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for i, (idx_tr, idx_va) in enumerate(cv.split(X_train, y_train), start=1):
    informe["pliegues"].append({"pliegue": i, "filas_entrenamiento": int(len(idx_tr)),
                                "filas_validacion": int(len(idx_va)),
                                "positivos_validacion": int(y_train.iloc[idx_va].sum())})

scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc")
for i, s in enumerate(scores):
    informe["pliegues"][i]["roc_auc"] = float(s)

media = float(scores.mean())
desv_muestral = float(scores.std(ddof=1))
informe["resultado"] = {
    "roc_auc_por_pliegue": [float(s) for s in scores],
    "media": media,
    "desviacion_tipica_muestral": desv_muestral,
    "referencia_publicada": REF_CV,
    "diferencia_media_menos_referencia": media - REF_CV,
}

# 6. Hashes después y comprobación de no alteración
informe["hashes_despues"] = {p: sha(os.path.join(REPO, p)) for p in ORIGINALES}
informe["alteracion_originales"] = [p for p in ORIGINALES if informe["hashes_antes"][p] != informe["hashes_despues"][p]]
informe["git"]["estado_despues"] = git("status", "--short")
informe["git"]["commit_despues"] = git("rev-parse", "HEAD")

with open(os.path.join(HERE, "resultado_reproduccion_A.json"), "w", encoding="utf-8") as f:
    json.dump(informe, f, ensure_ascii=False, indent=2)

say("=== Reproducción escenario A ===")
say(f"Python {informe['entorno']['python']} | scikit-learn {informe['entorno']['scikit-learn']} | pandas {informe['entorno']['pandas']} | numpy {informe['entorno']['numpy']} | scipy {informe['entorno']['scipy']} | joblib {informe['entorno']['joblib']}")
say(f"Estructura: {estructura}")
for p in informe["pliegues"]:
    say(f"Pliegue {p['pliegue']}: train={p['filas_entrenamiento']} val={p['filas_validacion']} positivos_val={p['positivos_validacion']} ROC AUC={p['roc_auc']:.6f}")
say(f"Media ROC AUC CV = {media:.6f} | desviación típica muestral = {desv_muestral:.6f}")
say(f"Referencia = {REF_CV} | diferencia = {media - REF_CV:+.6f}")
say(f"Archivos originales alterados: {informe['alteracion_originales'] or 'ninguno'}")
with open(os.path.join(HERE, "log_reproduccion_A.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(log) + "\n")
