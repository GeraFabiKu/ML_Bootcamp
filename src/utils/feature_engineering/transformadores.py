"""Transformadores de Feature Engineering.

- LogIngreso: log(MonthlyIncome). Sin estado aprendido.
- IngresoRelativoPuesto (IRP): MonthlyIncome / mediana de MonthlyIncome por JobRole.
  Las medianas se aprenden solo en fit(). transform() aplica las medianas aprendidas.
  Regla de respaldo: si un JobRole tiene menos de UMBRAL_MINIMO observaciones en el
  entrenamiento de fit(), se usa la mediana global de MonthlyIncome de ese mismo entrenamiento.
  Las categorías no vistas en fit() usan también esa mediana global.

Ninguno de los dos transformadores usa Abandono, Attrition, Estado ni JobLevel.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

COLUMNA_INGRESO = "MonthlyIncome"
COLUMNA_PUESTO = "JobRole"
COLUMNAS_OBJETIVO = frozenset({"Abandono", "Attrition", "Estado"})
UMBRAL_MINIMO = 30  # fijado antes de ejecutar. No es parámetro: no debe variarse.


def _validar_dataframe(X, nombre):
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"{nombre} requiere un pandas.DataFrame; se recibió {type(X).__name__}.")


def _validar_columna(X, columna):
    if columna not in X.columns:
        raise KeyError(f"La columna '{columna}' no existe en los datos recibidos.")


def _validar_ingresos(serie, nombre):
    if not pd.api.types.is_numeric_dtype(serie):
        raise TypeError(f"'{nombre}' debe ser numérica.")
    valores = serie.to_numpy(dtype=float)
    if np.isnan(valores).any():
        raise ValueError(f"'{nombre}' contiene valores ausentes.")
    if not np.isfinite(valores).all():
        raise ValueError(f"'{nombre}' contiene valores infinitos.")
    if (valores <= 0).any():
        raise ValueError(f"'{nombre}' contiene valores no positivos (cero o negativos).")
    return valores


def _validar_puestos(serie, nombre):
    if serie.isna().any():
        raise ValueError(f"'{nombre}' contiene valores ausentes.")


class LogIngreso(BaseEstimator, TransformerMixin):
    """Añade log(MonthlyIncome) como 'LogIngreso'.

    sustituir=False: conserva MonthlyIncome y añade LogIngreso al final.
    sustituir=True: elimina MonthlyIncome y coloca LogIngreso en su misma posición.
    En ningún caso ambas variables aparecen a la vez si sustituir=True.
    """

    NOMBRE_SALIDA = "LogIngreso"

    def __init__(self, columna=COLUMNA_INGRESO, sustituir=False):
        self.columna = columna
        self.sustituir = sustituir

    def fit(self, X, y=None):
        _validar_dataframe(X, "LogIngreso")
        _validar_columna(X, self.columna)
        _validar_ingresos(X[self.columna], self.columna)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "n_features_in_")
        _validar_dataframe(X, "LogIngreso")
        _validar_columna(X, self.columna)
        if self.NOMBRE_SALIDA in X.columns:
            raise ValueError(f"Ya existe una columna '{self.NOMBRE_SALIDA}' en los datos.")
        valores = _validar_ingresos(X[self.columna], self.columna)
        logaritmo = np.log(valores)
        salida = X.copy()
        if self.sustituir:
            posicion = salida.columns.get_loc(self.columna)
            salida = salida.drop(columns=self.columna)
            salida.insert(posicion, self.NOMBRE_SALIDA, logaritmo)
        else:
            salida[self.NOMBRE_SALIDA] = logaritmo
        return salida

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "n_features_in_")
        nombres = list(self.feature_names_in_ if input_features is None else input_features)
        if self.sustituir:
            nombres = [self.NOMBRE_SALIDA if c == self.columna else c for c in nombres]
        else:
            nombres.append(self.NOMBRE_SALIDA)
        return np.asarray(nombres, dtype=object)


class IngresoRelativoPuesto(BaseEstimator, TransformerMixin):
    """Añade IRP = MonthlyIncome / mediana(MonthlyIncome | JobRole) como 'IngresoRelativoPuesto'.

    Atributos aprendidos en fit():
      medianas_         mediana aplicada a cada puesto visto (la propia o la global, si hay respaldo).
      mediana_global_   mediana de MonthlyIncome de todo el entrenamiento de fit().
      n_por_puesto_     número de observaciones de cada puesto en el entrenamiento.
      respaldo_         puestos con menos de UMBRAL_MINIMO observaciones y su número de observaciones.
    """

    NOMBRE_SALIDA = "IngresoRelativoPuesto"

    def __init__(self, columna_valor=COLUMNA_INGRESO, columna_puesto=COLUMNA_PUESTO):
        self.columna_valor = columna_valor
        self.columna_puesto = columna_puesto

    def _validar_configuracion(self):
        for columna in (self.columna_valor, self.columna_puesto):
            if columna in COLUMNAS_OBJETIVO:
                raise ValueError(f"'{columna}' es una variable del objetivo y no puede usarse.")
        if self.columna_valor == self.columna_puesto:
            raise ValueError("columna_valor y columna_puesto deben ser distintas.")

    def fit(self, X, y=None):
        # y se ignora de forma intencionada: el transformador no debe depender del objetivo.
        _validar_dataframe(X, "IngresoRelativoPuesto")
        self._validar_configuracion()
        for columna in (self.columna_valor, self.columna_puesto):
            _validar_columna(X, columna)
        if len(X) == 0:
            raise ValueError("fit() requiere al menos una observación.")
        valores = _validar_ingresos(X[self.columna_valor], self.columna_valor)
        _validar_puestos(X[self.columna_puesto], self.columna_puesto)

        datos = pd.DataFrame({"puesto": X[self.columna_puesto].to_numpy(), "valor": valores})
        self.mediana_global_ = float(np.median(valores))
        grupos = datos.groupby("puesto")["valor"]
        self.n_por_puesto_ = {puesto: int(n) for puesto, n in grupos.size().items()}
        medianas_puesto = grupos.median()

        self.medianas_ = {}
        self.respaldo_ = {}
        for puesto, n in self.n_por_puesto_.items():
            if n < UMBRAL_MINIMO:
                self.respaldo_[puesto] = n
                self.medianas_[puesto] = self.mediana_global_
            else:
                self.medianas_[puesto] = float(medianas_puesto[puesto])

        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "medianas_")
        self._validar_configuracion()
        _validar_dataframe(X, "IngresoRelativoPuesto")
        for columna in (self.columna_valor, self.columna_puesto):
            _validar_columna(X, columna)
        if self.NOMBRE_SALIDA in X.columns:
            raise ValueError(f"Ya existe una columna '{self.NOMBRE_SALIDA}' en los datos.")
        valores = _validar_ingresos(X[self.columna_valor], self.columna_valor)
        _validar_puestos(X[self.columna_puesto], self.columna_puesto)

        puestos = X[self.columna_puesto]
        medianas = puestos.map(self.medianas_).astype(float)
        # Puestos no vistos en fit(): se usa la mediana global aprendida (regla de respaldo).
        medianas = medianas.fillna(self.mediana_global_)

        salida = X.copy()
        salida[self.NOMBRE_SALIDA] = valores / medianas.to_numpy()
        return salida

    def puestos_no_vistos(self, X):
        """Diagnóstico: puestos de X ausentes en fit() y su número de registros. No modifica el estado."""
        check_is_fitted(self, "medianas_")
        _validar_dataframe(X, "IngresoRelativoPuesto")
        _validar_columna(X, self.columna_puesto)
        no_vistos = X.loc[~X[self.columna_puesto].isin(self.medianas_.keys()), self.columna_puesto]
        return {str(k): int(v) for k, v in no_vistos.value_counts().items()}

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "medianas_")
        nombres = list(self.feature_names_in_ if input_features is None else input_features)
        nombres.append(self.NOMBRE_SALIDA)
        return np.asarray(nombres, dtype=object)
