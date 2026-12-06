"""Pruebas unitarias de LogIngreso e IngresoRelativoPuesto.

Usan solo datos sintéticos generados aquí. No leen ningún CSV del proyecto ni test.csv.
Ejecución: python -B -I test_transformadores.py  (sin escribir __pycache__).
"""
import importlib.util
import os
import unittest

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

HERE = os.path.dirname(os.path.abspath(__file__))
MODULO = os.path.abspath(os.path.join(HERE, "..", "..", "..", "src", "utils", "feature_engineering", "transformadores.py"))
_spec = importlib.util.spec_from_file_location("transformadores", MODULO)
tr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tr)
LogIngreso, IRP, UMBRAL = tr.LogIngreso, tr.IngresoRelativoPuesto, tr.UMBRAL_MINIMO


def datos_sinteticos(n_por_puesto, seed=0):
    rng = np.random.default_rng(seed)
    filas = []
    for puesto, n in n_por_puesto.items():
        base = {"A": 3000, "B": 6000, "C": 9000}.get(puesto, 5000)
        for ingreso in rng.uniform(0.5, 1.5, size=n) * base:
            filas.append({"MonthlyIncome": float(ingreso), "JobRole": puesto, "Otra": 1.0})
    return pd.DataFrame(filas)


class TestLogIngreso(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({"MonthlyIncome": [1000.0, np.e, 1.0], "JobRole": ["A", "B", "C"], "Otra": [1, 2, 3]})

    def test_resultado_matematico(self):
        out = LogIngreso().fit_transform(self.df)
        np.testing.assert_allclose(out["LogIngreso"].to_numpy(), np.log([1000.0, np.e, 1.0]))

    def test_valores_positivos_aceptados(self):
        LogIngreso().fit(self.df)  # no debe lanzar

    def test_rechaza_ceros(self):
        with self.assertRaises(ValueError):
            LogIngreso().fit(pd.DataFrame({"MonthlyIncome": [1000.0, 0.0]}))

    def test_rechaza_negativos(self):
        with self.assertRaises(ValueError):
            LogIngreso().fit(pd.DataFrame({"MonthlyIncome": [1.0]})).transform(pd.DataFrame({"MonthlyIncome": [-5.0]}))

    def test_rechaza_ausentes(self):
        with self.assertRaises(ValueError):
            LogIngreso().fit(pd.DataFrame({"MonthlyIncome": [1.0, np.nan]}))

    def test_columna_inexistente(self):
        with self.assertRaises(KeyError):
            LogIngreso().fit(pd.DataFrame({"Otra": [1.0]}))

    def test_conserva_otras_columnas_y_no_destruye_original(self):
        antes = self.df.copy()
        out = LogIngreso().fit_transform(self.df)
        self.assertEqual(list(out.columns), ["MonthlyIncome", "JobRole", "Otra", "LogIngreso"])
        pd.testing.assert_frame_equal(self.df, antes)  # entrada intacta
        np.testing.assert_array_equal(out["Otra"].to_numpy(), self.df["Otra"].to_numpy())

    def test_sustitucion_en_misma_posicion_sin_ambas(self):
        out = LogIngreso(sustituir=True).fit_transform(self.df)
        self.assertNotIn("MonthlyIncome", out.columns)
        self.assertEqual(list(out.columns), ["LogIngreso", "JobRole", "Otra"])
        np.testing.assert_allclose(out["LogIngreso"].to_numpy(), np.log([1000.0, np.e, 1.0]))

    def test_sin_estado_aprendido(self):
        t = LogIngreso().fit(self.df)
        otro = pd.DataFrame({"MonthlyIncome": [10.0, 20.0], "JobRole": ["X", "Y"], "Otra": [0, 0]})
        a = t.transform(otro)
        b = LogIngreso().fit(otro).transform(otro)
        pd.testing.assert_frame_equal(a, b)

    def test_clone_y_pipeline(self):
        pipe = Pipeline([("log", LogIngreso(sustituir=True)), ("lr", LogisticRegression())])
        clonado = clone(pipe)
        self.assertIsInstance(clonado.steps[0][1], LogIngreso)
        self.assertTrue(clonado.steps[0][1].sustituir)
        X = pd.DataFrame({"MonthlyIncome": [1000.0, 2000.0, 3000.0, 4000.0], "Otra": [0.0, 1.0, 0.0, 1.0]})
        y = [0, 1, 0, 1]
        pipe.fit(X, y)
        self.assertEqual(len(pipe.predict(X)), 4)


class TestIngresoRelativoPuesto(unittest.TestCase):
    def test_medianas_por_puesto_y_cociente(self):
        df = datos_sinteticos({"A": 40, "B": 40})
        t = IRP().fit(df)
        for puesto in ("A", "B"):
            esperada = df.loc[df.JobRole == puesto, "MonthlyIncome"].median()
            self.assertAlmostEqual(t.medianas_[puesto], esperada, places=9)
        out = t.transform(df)
        esperado = df["MonthlyIncome"] / df["JobRole"].map(t.medianas_)
        np.testing.assert_allclose(out["IngresoRelativoPuesto"].to_numpy(), esperado.to_numpy())

    def test_ajuste_exclusivo_en_fit_y_transform_no_recalcula(self):
        train = datos_sinteticos({"A": 40, "B": 40}, seed=1)
        t = IRP().fit(train)
        medianas_antes = dict(t.medianas_)
        global_antes = t.mediana_global_
        otro = datos_sinteticos({"A": 40, "B": 40}, seed=2)
        otro["MonthlyIncome"] = otro["MonthlyIncome"] * 50  # cambia mucho las medianas reales de otro
        t.transform(otro)
        t.transform(train)
        self.assertEqual(t.medianas_, medianas_antes)
        self.assertEqual(t.mediana_global_, global_antes)

    def test_puestos_con_menos_de_30_usan_mediana_global(self):
        df = datos_sinteticos({"A": 40, "B": UMBRAL - 1})  # B tiene 29
        t = IRP().fit(df)
        self.assertEqual(t.respaldo_, {"B": UMBRAL - 1})
        self.assertAlmostEqual(t.medianas_["B"], t.mediana_global_, places=9)
        self.assertNotAlmostEqual(t.medianas_["A"], t.mediana_global_, places=3)

    def test_umbral_exacto_30_no_es_respaldo(self):
        df = datos_sinteticos({"A": 40, "B": UMBRAL})
        t = IRP().fit(df)
        self.assertNotIn("B", t.respaldo_)
        self.assertAlmostEqual(t.medianas_["B"], df.loc[df.JobRole == "B", "MonthlyIncome"].median(), places=9)

    def test_mediana_global_de_respaldo(self):
        df = datos_sinteticos({"A": 40, "B": 5})
        t = IRP().fit(df)
        self.assertAlmostEqual(t.mediana_global_, float(np.median(df["MonthlyIncome"])), places=9)

    def test_registro_de_respaldo(self):
        df = datos_sinteticos({"A": 40, "B": 5, "C": 12})
        t = IRP().fit(df)
        self.assertEqual(t.respaldo_, {"B": 5, "C": 12})
        self.assertEqual(t.n_por_puesto_, {"A": 40, "B": 5, "C": 12})

    def test_puesto_no_visto_usa_mediana_global_y_se_registra(self):
        df = datos_sinteticos({"A": 40, "B": 40})
        t = IRP().fit(df)
        nuevo = pd.DataFrame({"MonthlyIncome": [2000.0, 4000.0], "JobRole": ["Z", "A"], "Otra": [0.0, 0.0]})
        out = t.transform(nuevo)
        self.assertAlmostEqual(out["IngresoRelativoPuesto"].iloc[0], 2000.0 / t.mediana_global_, places=9)
        self.assertEqual(t.puestos_no_vistos(nuevo), {"Z": 1})
        self.assertEqual(t.medianas_.keys(), {"A", "B"})  # no se modifica el estado

    def test_rechaza_datos_invalidos(self):
        base = datos_sinteticos({"A": 40})
        t = IRP().fit(base)
        malos = {
            "cero": base.assign(MonthlyIncome=0.0),
            "negativo": base.assign(MonthlyIncome=-1.0),
            "ausente_ingreso": base.assign(MonthlyIncome=np.nan),
            "ausente_puesto": base.assign(JobRole=None),
            "infinito": base.assign(MonthlyIncome=np.inf),
        }
        for nombre, datos in malos.items():
            with self.subTest(caso=nombre):
                with self.assertRaises(ValueError):
                    t.transform(datos)
        with self.assertRaises(KeyError):
            t.transform(base.drop(columns="JobRole"))
        with self.assertRaises(TypeError):
            t.transform(np.zeros((3, 2)))

    def test_fit_vacio_falla(self):
        with self.assertRaises(ValueError):
            IRP().fit(pd.DataFrame({"MonthlyIncome": [], "JobRole": []}))

    def test_clone_y_pipeline(self):
        clonado = clone(IRP())
        self.assertFalse(hasattr(clonado, "medianas_"))
        self.assertEqual(clonado.get_params(), IRP().get_params())
        df = datos_sinteticos({"A": 40, "B": 40}, seed=3)
        seleccion = ColumnTransformer([("num", "passthrough", ["IngresoRelativoPuesto", "Otra"])])
        pipe = Pipeline([("irp", IRP()), ("sel", seleccion), ("lr", LogisticRegression(class_weight="balanced"))])
        objetivo = (df["MonthlyIncome"] > df["MonthlyIncome"].median()).astype(int)
        pipe.fit(df, objetivo)
        self.assertEqual(len(pipe.predict(df)), len(df))
        self.assertAlmostEqual(pipe.named_steps["irp"].mediana_global_, float(np.median(df["MonthlyIncome"])), places=9)

    def test_no_depende_del_objetivo_ni_de_columnas_objetivo(self):
        base = datos_sinteticos({"A": 40, "B": 40}, seed=4)
        y1 = pd.Series(np.arange(len(base)) % 2)
        y2 = pd.Series(np.random.default_rng(9).integers(0, 2, len(base)))
        a = IRP().fit(base, y1)
        b = IRP().fit(base, y2)
        self.assertEqual(a.medianas_, b.medianas_)
        conObjetivo = base.assign(Abandono=y1, Attrition=y1, Estado=y1)
        c = IRP().fit(conObjetivo)
        self.assertEqual(a.medianas_, c.medianas_)
        salida_sin = a.transform(base)["IngresoRelativoPuesto"]
        salida_con = c.transform(conObjetivo)["IngresoRelativoPuesto"]
        pd.testing.assert_series_equal(salida_sin, salida_con)

    def test_rechaza_columna_objetivo_como_entrada(self):
        for prohibida in ("Abandono", "Attrition", "Estado"):
            with self.subTest(columna=prohibida):
                with self.assertRaises(ValueError):
                    IRP(columna_valor=prohibida).fit(datos_sinteticos({"A": 40}).assign(**{prohibida: 1.0}))

    def test_prueba_critica_contra_fuga_validacion(self):
        """Modificar solo los valores de validación no cambia las medianas aprendidas en fit()."""
        train = datos_sinteticos({"A": 40, "B": 40}, seed=5)
        valid = datos_sinteticos({"A": 40, "B": 40}, seed=6)
        t = IRP().fit(train)
        medianas_fit = dict(t.medianas_)
        global_fit = t.mediana_global_
        valid_mod = valid.copy()
        valid_mod["MonthlyIncome"] = valid_mod["MonthlyIncome"] * 1000.0
        valid_mod["JobRole"] = valid_mod["JobRole"].map({"A": "B", "B": "A"})
        t.transform(valid_mod)
        self.assertEqual(t.medianas_, medianas_fit)
        self.assertEqual(t.mediana_global_, global_fit)
        # Y si se reajustara con la validación modificada, las medianas sí cambiarían: la prueba es sensible.
        otro = IRP().fit(valid_mod)
        self.assertNotEqual(otro.medianas_, medianas_fit)

    def test_no_muta_entrada_ni_orden_de_columnas(self):
        df = datos_sinteticos({"A": 40, "B": 40}, seed=7)
        antes = df.copy()
        out = IRP().fit_transform(df)
        pd.testing.assert_frame_equal(df, antes)
        self.assertEqual(list(out.columns), list(df.columns) + ["IngresoRelativoPuesto"])

    def test_feature_names_out(self):
        df = datos_sinteticos({"A": 40})
        names = IRP().fit(df).get_feature_names_out()
        self.assertEqual(list(names), ["MonthlyIncome", "JobRole", "Otra", "IngresoRelativoPuesto"])


# ---------------------------------------------------------------------------
# Validación cruzada con Pipeline completo (datos sintéticos)
# ---------------------------------------------------------------------------

class IRPEspia(IRP):
    """Instrumentación: registra en una lista de clase lo que aprende cada fit()."""
    REGISTRO = []

    def fit(self, X, y=None):
        super().fit(X, y)
        IRPEspia.REGISTRO.append({
            "indices": list(X.index),
            "medianas": dict(self.medianas_),
            "global": self.mediana_global_,
            "n": dict(self.n_por_puesto_),
            "respaldo": dict(self.respaldo_),
        })
        return self


def datos_cv(seed=11):
    """200 observaciones sintéticas. A: 120, B: 35 (respaldo en casi todos los pliegues), C: 44, Z: 1."""
    rng = np.random.default_rng(seed)
    filas = []
    for puesto, n, base in (("A", 120, 3000), ("B", 35, 6000), ("C", 44, 9000)):
        for v in rng.uniform(0.5, 1.5, n) * base:
            filas.append((float(v), puesto))
    filas.append((float(rng.uniform(0.5, 1.5) * 4000), "Z"))
    X = pd.DataFrame(filas, columns=["MonthlyIncome", "JobRole"])
    X["Otra"] = rng.normal(size=len(X))
    y = pd.Series(rng.integers(0, 2, len(X)))
    return X, y


def pipeline_irp():
    seleccion = ColumnTransformer([("num", "passthrough", ["IngresoRelativoPuesto", "Otra"])])
    return Pipeline([("irp", IRPEspia()), ("sel", seleccion),
                     ("lr", LogisticRegression(class_weight="balanced"))])


def mediana_esperada(X_tr, puesto, umbral=UMBRAL):
    """Regla aprobada, calculada de forma independiente sobre los datos de entrenamiento del pliegue."""
    global_ = float(np.median(X_tr["MonthlyIncome"]))
    n = int((X_tr["JobRole"] == puesto).sum())
    if n == 0:
        return global_, "no_visto"
    if n < umbral:
        return global_, "respaldo"
    return float(X_tr.loc[X_tr["JobRole"] == puesto, "MonthlyIncome"].median()), "puesto"


class TestValidacionCruzadaIRP(unittest.TestCase):
    def setUp(self):
        IRPEspia.REGISTRO.clear()
        self.X, self.y = datos_cv()
        self.cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        self.folds = list(self.cv.split(self.X, self.y))

    def _registro_de_pliegue(self, tr):
        """Localiza el fit() registrado para un pliegue por sus índices de entrenamiento."""
        coincidencias = [r for r in IRPEspia.REGISTRO if set(r["indices"]) == set(tr)]
        self.assertEqual(len(coincidencias), 1, "debe haber exactamente un ajuste por pliegue")
        return coincidencias[0]

    def test_ajuste_solo_con_indices_de_entrenamiento_de_cada_pliegue(self):
        cross_validate(pipeline_irp(), self.X, self.y, cv=self.cv, scoring="roc_auc")
        self.assertEqual(len(IRPEspia.REGISTRO), 5)
        for tr, va in self.folds:
            reg = self._registro_de_pliegue(tr)
            self.assertEqual(set(reg["indices"]), set(tr))
            self.assertEqual(set(reg["indices"]) & set(va), set())

    def test_medianas_aprendidas_corresponden_a_su_entrenamiento(self):
        cross_validate(pipeline_irp(), self.X, self.y, cv=self.cv, scoring="roc_auc")
        for tr, _ in self.folds:
            reg = self._registro_de_pliegue(tr)
            X_tr = self.X.iloc[tr]
            self.assertAlmostEqual(reg["global"], float(np.median(X_tr["MonthlyIncome"])), places=9)
            for puesto, mediana in reg["medianas"].items():
                esperada, tipo = mediana_esperada(X_tr, puesto)
                self.assertAlmostEqual(mediana, esperada, places=9, msg=f"puesto {puesto} ({tipo})")

    def test_validacion_no_participa_en_las_medianas(self):
        """Una prueba sensible: si la validación participara, las medianas coincidirían con el conjunto completo."""
        cross_validate(pipeline_irp(), self.X, self.y, cv=self.cv, scoring="roc_auc")
        diferencias = 0
        for tr, va in self.folds:
            reg = self._registro_de_pliegue(tr)
            global_todo = float(np.median(self.X["MonthlyIncome"]))
            if abs(reg["global"] - global_todo) > 1e-9:
                diferencias += 1
        self.assertGreaterEqual(diferencias, 1, "las medianas de entrenamiento deben diferir de las del conjunto completo")

    def test_modificar_validacion_no_cambia_medianas_de_entrenamiento(self):
        base = cross_validate(pipeline_irp(), self.X, self.y, cv=self.cv, scoring="roc_auc", return_estimator=True)
        for k, (tr, va) in enumerate(self.folds):
            X_mod = self.X.copy()
            X_mod.loc[va, "MonthlyIncome"] = X_mod.loc[va, "MonthlyIncome"] * 1000.0
            X_mod.loc[va, "JobRole"] = "Q"  # puesto nuevo solo en validación
            mod = cross_validate(pipeline_irp(), X_mod, self.y, cv=self.cv, scoring="roc_auc", return_estimator=True)
            irp_base = base["estimator"][k].named_steps["irp"]
            irp_mod = mod["estimator"][k].named_steps["irp"]
            self.assertEqual(irp_base.medianas_, irp_mod.medianas_, f"pliegue {k + 1}")
            self.assertAlmostEqual(irp_base.mediana_global_, irp_mod.mediana_global_, places=9)

    def test_pliegues_distintos_pueden_aprender_medianas_distintas(self):
        res = cross_validate(pipeline_irp(), self.X, self.y, cv=self.cv, scoring="roc_auc", return_estimator=True)
        medianas_A = [round(e.named_steps["irp"].medianas_["A"], 6) for e in res["estimator"]]
        globales = [round(e.named_steps["irp"].mediana_global_, 6) for e in res["estimator"]]
        self.assertGreater(len(set(medianas_A)), 1, f"medianas de A por pliegue: {medianas_A}")
        self.assertGreater(len(set(globales)), 1, f"medianas globales por pliegue: {globales}")

    def test_respaldo_por_pliegue_usa_mediana_global_del_entrenamiento(self):
        res = cross_validate(pipeline_irp(), self.X, self.y, cv=self.cv, scoring="roc_auc", return_estimator=True)
        usos_respaldo = 0
        for k, (tr, _) in enumerate(self.folds):
            X_tr = self.X.iloc[tr]
            irp = res["estimator"][k].named_steps["irp"]
            n_B = int((X_tr["JobRole"] == "B").sum())
            if n_B < UMBRAL:
                usos_respaldo += 1
                self.assertIn("B", irp.respaldo_)
                self.assertEqual(irp.respaldo_["B"], n_B)
                self.assertAlmostEqual(irp.medianas_["B"], float(np.median(X_tr["MonthlyIncome"])), places=9)
            else:
                self.assertNotIn("B", irp.respaldo_)
                self.assertAlmostEqual(irp.medianas_["B"], float(X_tr.loc[X_tr["JobRole"] == "B", "MonthlyIncome"].median()), places=9)
        self.assertGreaterEqual(usos_respaldo, 1, "el caso de respaldo debe aparecer en algún pliegue")

    def test_puesto_no_visto_usa_respaldo_global_de_su_entrenamiento(self):
        res = cross_validate(pipeline_irp(), self.X, self.y, cv=self.cv, scoring="roc_auc", return_estimator=True)
        z_idx = self.X.index[self.X["JobRole"] == "Z"][0]
        for k, (tr, va) in enumerate(self.folds):
            irp = res["estimator"][k].named_steps["irp"]
            if z_idx in va:
                X_va = self.X.iloc[va]
                self.assertEqual(irp.puestos_no_vistos(X_va), {"Z": 1})
                salida = irp.transform(X_va)
                fila = salida.loc[z_idx, "IngresoRelativoPuesto"]
                esperado = self.X.loc[z_idx, "MonthlyIncome"] / float(np.median(self.X.iloc[tr]["MonthlyIncome"]))
                self.assertAlmostEqual(fila, esperado, places=9)
                self.assertNotIn("Z", irp.medianas_)
            else:
                self.assertIn("Z", irp.respaldo_)  # una sola observación: siempre respaldo

    def test_cross_val_score_con_pipeline_completo(self):
        scores = cross_val_score(pipeline_irp(), self.X, self.y, cv=self.cv, scoring="roc_auc")
        self.assertEqual(len(scores), 5)
        self.assertTrue(np.all(np.isfinite(scores)))

    def test_clone_crea_instancias_independientes(self):
        p = pipeline_irp()
        c = clone(p)
        self.assertIsNot(c.named_steps["irp"], p.named_steps["irp"])
        self.assertIsNot(c.named_steps["lr"], p.named_steps["lr"])
        c.fit(self.X, self.y)
        self.assertFalse(hasattr(p.named_steps["irp"], "medianas_"), "el original no debe quedar ajustado")

    def test_no_se_comparte_estado_entre_pliegues(self):
        res = cross_validate(pipeline_irp(), self.X, self.y, cv=self.cv, scoring="roc_auc", return_estimator=True)
        irps = [e.named_steps["irp"] for e in res["estimator"]]
        for i in range(len(irps)):
            for j in range(i + 1, len(irps)):
                self.assertIsNot(irps[i], irps[j])
                self.assertIsNot(irps[i].medianas_, irps[j].medianas_)
                self.assertIsNot(irps[i].n_por_puesto_, irps[j].n_por_puesto_)
        # Mutar el estado de un pliegue no altera los demás.
        antes = dict(irps[1].medianas_)
        irps[0].medianas_["A"] = -1.0
        self.assertEqual(irps[1].medianas_, antes)

    def test_fit_registrado_una_vez_por_pliegue_y_no_en_el_original(self):
        p = pipeline_irp()
        cross_validate(p, self.X, self.y, cv=self.cv, scoring="roc_auc")
        self.assertEqual(len(IRPEspia.REGISTRO), 5)
        self.assertFalse(hasattr(p.named_steps["irp"], "medianas_"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
