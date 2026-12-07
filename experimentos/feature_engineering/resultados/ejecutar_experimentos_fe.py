"""Ejecución controlada de A, B, C y D (solo validación cruzada sobre train.csv).

- Usa train.csv, que coincide con el entrenamiento del escenario A. test.csv no se carga como conjunto analítico ni se utiliza para entrenar, seleccionar variables, ajustar hiperparámetros o evaluar; sus bytes se leen solo para calcular su SHA-256. No genera particiones de test.
- Modelo fijo: LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000).
- Validación principal: StratifiedKFold(5, shuffle=True, random_state=42). Robustez: semillas 43 a 46, por separado.
- Los transformadores se ajustan dentro de cada pliegue, solo con su entrenamiento.
- No modifica archivos originales. Escribe solo en esta carpeta.
"""
import hashlib, importlib.util, json, os, platform, subprocess, sys, warnings
import numpy as np
import pandas as pd
import joblib, scipy, sklearn
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
TRAIN = os.path.join(REPO, "src", "data", "train.csv")
TR_PATH = os.path.join(REPO, "src", "utils", "feature_engineering", "transformadores.py")
REF_A = 0.831216385  # media de validación cruzada de A, usada como referencia del control
MI, JR, IRPN, LOGN = "MonthlyIncome", "JobRole", "IngresoRelativoPuesto", "LogIngreso"
CAT = ["BusinessTravel", "Department", "EducationField", "Gender", "JobRole", "MaritalStatus", "OverTime"]
SEEDS_ROBUSTEZ = [43, 44, 45, 46]
SEED_PRINCIPAL = 42
ORIGINALES = [
    "src/data/IBM-hr-attrition-limpio.csv", "src/data/train.csv", "src/data/test.csv",
    "src/model/production/modelo_final.joblib", "src/notebooks/modelos/02_modelos.ipynb",
    "src/utils/funciones.py", "requirements.txt",
]

spec = importlib.util.spec_from_file_location("transformadores", TR_PATH)
tr_mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(tr_mod)
LogIngreso, IRP, UMBRAL = tr_mod.LogIngreso, tr_mod.IngresoRelativoPuesto, tr_mod.UMBRAL_MINIMO

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def git(*a):
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    return subprocess.run(["git", "-C", REPO, *a], capture_output=True, text=True, env=env).stdout.strip()

LOG = []
def say(m=""):
    print(m); LOG.append(str(m))

def fallo(msg):
    say("ERROR: " + msg)
    with open(os.path.join(HERE, "log_ejecucion.txt"), "w", encoding="utf-8") as f: f.write("\n".join(LOG) + "\n")
    sys.exit(1)

hashes_antes = {p: sha(os.path.join(REPO, p)) for p in ORIGINALES}
git_antes = {"commit": git("rev-parse", "HEAD"), "rama": git("rev-parse", "--abbrev-ref", "HEAD")}

# ---------------- datos (solo train) ----------------
tr = pd.read_csv(TRAIN)
y_all = tr["Abandono"].astype(int)
X_all = tr.drop(columns=["Abandono"])
NUM = [c for c in X_all.columns if c not in CAT]

# ---------------- comprobaciones previas ----------------
prev = {}
prev["columnas_predictoras"] = int(X_all.shape[1])
prev["numericas"] = len(NUM); prev["categoricas"] = len(CAT)
assert X_all.shape[1] == 30 and len(NUM) == 23 and set(CAT) <= set(X_all.columns), "estructura de columnas"
assert "Estado" not in tr.columns and "Abandono" not in X_all.columns, "objetivo o Estado en predictores"
prev["nombres_columnas_ok"] = True
prev["filas_train"] = int(len(X_all))
prev["abandono_proporcion"] = round(float(y_all.mean()), 4)
prev["MonthlyIncome_positivo_finito"] = bool(np.isfinite(X_all[MI]).all() and (X_all[MI] > 0).all())
prev["JobRole_tipos"] = sorted({type(v).__name__ for v in X_all[JR]})
prev["JobRole_nulos"] = int(X_all[JR].isna().sum())
if not prev["MonthlyIncome_positivo_finito"] or prev["JobRole_nulos"]:
    fallo("MonthlyIncome o JobRole inválidos")

def ct(num):
    return ColumnTransformer([("num", StandardScaler(), num), ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])

NUM_B = [LOGN if c == MI else c for c in NUM]   # sustitución en la misma posición

def build(esc):
    if esc == "A":
        pasos = [("prep", ct(NUM))]
    elif esc == "B":
        pasos = [("log", LogIngreso(sustituir=True)), ("prep", ct(NUM_B))]
    elif esc == "C":
        pasos = [("irp", IRP()), ("prep", ct(NUM + [IRPN]))]
    elif esc == "D":
        pasos = [("irp", IRP()), ("log", LogIngreso(sustituir=True)), ("prep", ct(NUM_B + [IRPN]))]
    else:
        raise ValueError(esc)
    return Pipeline(pasos + [("lr", LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000))])

# estructura de cada escenario (antes de entrenar)
estructura = {}
for esc in ["A", "B", "C", "D"]:
    p = build(esc)
    orden = [n for n, _ in p.steps]
    ct_obj = p.named_steps["prep"]
    dentro = [type(t).__name__ for _, t, _ in ct_obj.transformers]
    irp_dentro = any(isinstance(t, IRP) for _, t, _ in ct_obj.transformers)
    if irp_dentro: fallo(f"IRP dentro del ColumnTransformer en {esc}")
    estructura[esc] = {"orden_pasos": orden, "bloques_ColumnTransformer": dentro,
                       "irp_antes_de_ColumnTransformer": ("irp" not in orden) or orden.index("irp") < orden.index("prep"),
                       "irp_dentro_de_ColumnTransformer": irp_dentro,
                       "log_antes_de_ColumnTransformer": ("log" not in orden) or orden.index("log") < orden.index("prep")}
prev["estructura_escenarios"] = estructura
for esc in ["B", "D"]:
    assert MI not in NUM_B and LOGN in NUM_B, "B/D: MonthlyIncome debe sustituirse"
assert IRPN not in NUM and IRPN in (NUM + [IRPN])

# ---------------- ejecución ----------------
def registro_irp(irp, Xtr, Xva, esc, seed, k):
    glob = float(np.median(Xtr[MI]))
    if abs(irp.mediana_global_ - glob) > 1e-9: fallo(f"mediana global no coincide {esc} s{seed} p{k}")
    roles_tr = Xtr[JR]
    cnt = {str(a): int(b) for a, b in roles_tr.value_counts().items()}
    if cnt != {str(a): int(b) for a, b in irp.n_por_puesto_.items()}: fallo("conteos por puesto no coinciden con el entrenamiento")
    if sum(irp.n_por_puesto_.values()) != len(Xtr): fallo("conteos incluyen filas que no son de entrenamiento")
    esperadas = {}
    for puesto, n in cnt.items():
        m = glob if n < UMBRAL else float(Xtr.loc[roles_tr == puesto, MI].median())
        esperadas[puesto] = m
        if abs(irp.medianas_[puesto] - m) > 1e-9: fallo(f"mediana de {puesto} no coincide")
    roles_va = Xva[JR]
    no_vistos = irp.puestos_no_vistos(Xva)
    resp_val_mask = roles_va.isin(list(irp.respaldo_.keys())) | ~roles_va.isin(list(irp.medianas_.keys()))
    out = irp.transform(Xva)[IRPN].to_numpy()
    esp = Xva[MI].to_numpy() / np.array([irp.medianas_.get(r, glob) for r in roles_va])
    if not np.allclose(out, esp): fallo("transform de IRP no coincide con la regla")
    return {"escenario": esc, "semilla": seed, "pliegue": k,
            "mediana_global": glob, "medianas_por_puesto": {p: float(v) for p, v in esperadas.items()},
            "n_por_puesto": cnt, "puestos_con_respaldo": {p: n for p, n in cnt.items() if n < UMBRAL},
            "filas_train_con_respaldo": int(sum(n for n in cnt.values() if n < UMBRAL)),
            "puestos_no_vistos_en_validacion": no_vistos,
            "filas_validacion_con_respaldo": int(resp_val_mask.sum()),
            "verificacion_mediana_desde_entrenamiento": True}

def ejecutar(esc, seed):
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(X_all, y_all))
    filas, regs = [], []
    for k, (itr, iva) in enumerate(folds, start=1):
        Xtr, ytr = X_all.iloc[itr], y_all.iloc[itr]
        Xva, yva = X_all.iloc[iva], y_all.iloc[iva]
        if esc == "A" and seed == SEED_PRINCIPAL:
            pass
        p = build(esc)
        p.fit(Xtr, ytr)
        proba = p.predict_proba(Xva)[:, 1]
        pred = (proba >= 0.5).astype(int)
        Xt = p[:-1].transform(Xva)
        filas.append({"escenario": esc, "semilla": seed, "pliegue": k, "n_train": int(len(itr)), "n_val": int(len(iva)),
                      "positivos_val": int(yva.sum()), "predictores": 30,
                      "columnas_transformadas": int(Xt.shape[1]),
                      "roc_auc": float(roc_auc_score(yva, proba)), "pr_auc": float(average_precision_score(yva, proba)),
                      "recall_0_5": float(recall_score(yva, pred, zero_division=0)),
                      "precision_0_5": float(precision_score(yva, pred, zero_division=0)),
                      "f1_0_5": float(f1_score(yva, pred, zero_division=0))})
        if esc in ("C", "D"):
            regs.append(registro_irp(p.named_steps["irp"], Xtr, Xva, esc, seed, k))
    return filas, regs

ESC = ["A", "B", "C", "D"]
say("=== Experimento de Feature Engineering ===")
say(f"Comprobaciones previas: {json.dumps({k: v for k, v in prev.items() if k != 'estructura_escenarios'}, ensure_ascii=False, default=str)}")
for esc in ESC:
    say(f"Estructura {esc}: {estructura[esc]}")

principal, reg_principal = {}, {}
for esc in ESC:
    principal[esc], reg_principal[esc] = ejecutar(esc, SEED_PRINCIPAL)
    say(f"{esc} (semilla 42): ROC AUC por pliegue = {[round(r['roc_auc'], 6) for r in principal[esc]]}")

media_A = float(np.mean([r["roc_auc"] for r in principal["A"]]))
say(f"Control de reproducción: media A = {media_A:.9f}, referencia = {REF_A:.9f}, diferencia = {media_A - REF_A:+.2e}")
if abs(media_A - REF_A) > 1e-6: fallo("A no reproduce la referencia previa de validación cruzada; se detiene")

def serie(esc, campo, filas):
    return np.array([r[campo] for r in filas])

def comparar(esc_b, esc_a="A"):
    d = serie(esc_b, "roc_auc", principal[esc_b]) - serie(esc_a, "roc_auc", principal[esc_a])
    dp = serie(esc_b, "pr_auc", principal[esc_b]) - serie(esc_a, "pr_auc", principal[esc_a])
    return d, dp

media_roc = {e: float(serie(e, "roc_auc", principal[e]).mean()) for e in ESC}
sd_roc = {e: float(serie(e, "roc_auc", principal[e]).std(ddof=1)) for e in ESC}
media_pr = {e: float(serie(e, "pr_auc", principal[e]).mean()) for e in ESC}
sd_pr = {e: float(serie(e, "pr_auc", principal[e]).std(ddof=1)) for e in ESC}

d_B, dp_B = comparar("B"); d_C, dp_C = comparar("C"); d_D, dp_D = comparar("D")
best_ind = "B" if media_roc["B"] >= media_roc["C"] else "C"   # empate exacto: B
d_DB = serie("D", "roc_auc", principal["D"]) - serie(best_ind, "roc_auc", principal[best_ind])

def resumen(nombre, d, dp=None):
    out = {"comparacion": nombre, "diferencias_roc_por_pliegue": [float(x) for x in d],
           "media_roc": float(d.mean()), "sd_muestral_roc": float(d.std(ddof=1)),
           "positivas_de_5": int((d > 0).sum()),
           "sensibilidad": {"media_>=_0.002": bool(d.mean() >= 0.002), "media_>=_0.010": bool(d.mean() >= 0.010)}}
    if dp is not None:
        out["diferencias_pr_por_pliegue"] = [float(x) for x in dp]
        out["media_pr"] = float(dp.mean())
        out["criterio_PR_no_deterioro"] = bool(dp.mean() >= -0.005)
    return out

R_B = resumen("B - A", d_B, dp_B)
R_C = resumen("C - A", d_C, dp_C)
R_D = resumen("D - A", d_D, dp_D)
R_DB = resumen(f"D - {best_ind}", d_DB)

crit_B = (R_B["positivas_de_5"] >= 4 and R_B["media_roc"] >= 0.005 and R_B["criterio_PR_no_deterioro"])
crit_C = (R_C["positivas_de_5"] >= 4 and R_C["media_roc"] >= 0.005 and R_C["criterio_PR_no_deterioro"])
crit_D = (R_D["positivas_de_5"] >= 4 and R_D["media_roc"] >= 0.005 and R_D["criterio_PR_no_deterioro"])
mejora_D_vs_mejor = bool(R_DB["media_roc"] >= 0.005)
cumple = {"B": crit_B, "C": crit_C}
if crit_D and mejora_D_vs_mejor:
    seleccion, motivo = "D", "D cumple criterios frente a A y mejora al mejor individual en >= 0,005"
else:
    ok = [e for e in ["B", "C"] if cumple[e]]
    if ok:
        mejor_ok = "B" if (("B" in ok) and (not ("C" in ok) or media_roc["B"] >= media_roc["C"])) else "C"
        seleccion, motivo = mejor_ok, f"D no se selecciona; {mejor_ok} es el mejor individual que cumple criterios"
    else:
        seleccion, motivo = "A", "ningún escenario B, C o D cumple criterios: prevalece A por parsimonia"
decision = {"escenario_seleccionado": seleccion, "motivo": motivo,
            "mejor_individual_BC": best_ind, "criterios": {"B": crit_B, "C": crit_C, "D": crit_D},
            "D_mejora_frente_mejor_individual_ge_0_005": mejora_D_vs_mejor}
say(f"Decisión (regla aprobada): {decision}")

# ---------------- robustez (por separado) ----------------
robustez = {}
for s in SEEDS_ROBUSTEZ:
    robustez[s] = {}
    for esc in ESC:
        filas, _ = ejecutar(esc, s)
        robustez[s][esc] = filas
rob_resumen = []
for s in SEEDS_ROBUSTEZ:
    mA = np.mean([r["roc_auc"] for r in robustez[s]["A"]])
    for esc in ["B", "C", "D"]:
        m = np.mean([r["roc_auc"] for r in robustez[s][esc]])
        d = np.array([r["roc_auc"] for r in robustez[s][esc]]) - np.array([r["roc_auc"] for r in robustez[s]["A"]])
        rob_resumen.append({"semilla": s, "escenario": esc, "media_roc": float(m), "media_roc_A": float(mA),
                            "diferencia_media_vs_A": float(d.mean()), "positivas_de_5": int((d > 0).sum())})
    say(f"Robustez semilla {s}: A={mA:.6f}  " + "  ".join(f"{r['escenario']} d={r['diferencia_media_vs_A']:+.4f} ({r['positivas_de_5']}/5+)" for r in rob_resumen if r['semilla'] == s))

# ---------------- verificación final de originales ----------------
hashes_despues = {p: sha(os.path.join(REPO, p)) for p in ORIGINALES}
alterados = [p for p in ORIGINALES if hashes_antes[p] != hashes_despues[p]]
git_despues = {"commit": git("rev-parse", "HEAD"), "rama": git("rev-parse", "--abbrev-ref", "HEAD")}
if alterados: fallo(f"archivos originales alterados: {alterados}")

# ---------------- escritura de resultados (solo en esta carpeta) ----------------
def jdump(obj, nombre):
    with open(os.path.join(HERE, nombre), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

pd.DataFrame([r for esc in ESC for r in principal[esc]]).to_csv(os.path.join(HERE, "resultados_por_pliegue.csv"), index=False, float_format="%.10f")
pd.DataFrame([r for s in SEEDS_ROBUSTEZ for esc in ESC for r in robustez[s][esc]]).to_csv(os.path.join(HERE, "robustez_semillas_43_46_por_pliegue.csv"), index=False, float_format="%.10f")
pd.DataFrame(rob_resumen).to_csv(os.path.join(HERE, "robustez_semillas_43_46_resumen.csv"), index=False, float_format="%.6f")
jdump({"escenarios": {e: {"media_roc_auc": media_roc[e], "sd_muestral_roc_auc": sd_roc[e], "media_pr_auc": media_pr[e], "sd_muestral_pr_auc": sd_pr[e],
                          "recall_media": float(serie(e, "recall_0_5", principal[e]).mean()),
                          "precision_media": float(serie(e, "precision_0_5", principal[e]).mean()),
                          "f1_media": float(serie(e, "f1_0_5", principal[e]).mean()),
                          "columnas_transformadas": principal[e][0]["columnas_transformadas"], "predictores_originales": 30}
                      for e in ESC},
       "comparaciones_pareadas": {"B_vs_A": R_B, "C_vs_A": R_C, "D_vs_A": R_D, f"D_vs_{best_ind}": R_DB},
       "decision": decision}, "comparativa_escenarios.json")
jdump({"principal": {e: reg_principal[e] for e in ["C", "D"]},
       "nota": "Registros por pliegue de IRP. Las medianas se verificaron recalculándolas solo con el entrenamiento de cada pliegue."},
      "registro_irp.json")
jdump({"fecha_ejecucion": "2026-12-04", "datos": "src/data/train.csv", "train_sha256": sha(TRAIN),
       "test_consultado": False, "modelo": {"clase": "LogisticRegression", "C": 0.1, "class_weight": "balanced", "max_iter": 2000},
       "validacion_principal": {"splitter": "StratifiedKFold", "n_splits": 5, "shuffle": True, "random_state": SEED_PRINCIPAL},
       "robustez": {"semillas": SEEDS_ROBUSTEZ, "separada_de_la_decision": True},
       "umbral_UMBRAL_MINIMO": UMBRAL, "escenarios": estructura,
       "entorno": {"python": sys.version.split()[0], "scikit-learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__, "scipy": scipy.__version__, "joblib": joblib.__version__, "plataforma": platform.platform()},
       "git_antes": git_antes, "git_despues": git_despues,
       "hashes_antes": hashes_antes, "hashes_despues": hashes_despues, "alterados": alterados,
       "comprobaciones_previas": {k: v for k, v in prev.items() if k != "estructura_escenarios"}},
     "configuracion_experimental.json")
with open(os.path.join(HERE, "log_ejecucion.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(LOG) + "\n")
say("Resultados escritos en resultados/. Originales sin alterar.")
