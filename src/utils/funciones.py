"""Funciones auxiliares del proyecto de rotación de personal."""

import os

import matplotlib.pyplot as plt

# Nombres en español para las categorías del dataset
ETIQUETAS = {
    "Yes": "Sí", "No": "No",
    "Travel_Frequently": "Viaja con frecuencia", "Travel_Rarely": "Viaja poco",
    "Non-Travel": "No viaja",
    "Single": "Soltero/a", "Married": "Casado/a", "Divorced": "Divorciado/a",
    "Sales Representative": "Representante de ventas",
    "Laboratory Technician": "Técnico de laboratorio",
    "Human Resources": "Recursos Humanos",
    "Sales Executive": "Ejecutivo de ventas",
    "Research Scientist": "Científico de investigación",
    "Manufacturing Director": "Director de producción",
    "Healthcare Representative": "Representante sanitario",
    "Manager": "Manager",
    "Research Director": "Director de investigación",
}


def guardar_figura(fig, carpeta, nombre):
    """Guarda una figura en PNG para usarla en la memoria y en la presentación."""
    os.makedirs(carpeta, exist_ok=True)
    fig.savefig(os.path.join(carpeta, f"{nombre}.png"), dpi=150, bbox_inches="tight")


def contar_outliers_iqr(serie):
    """Cuenta los valores fuera de 1,5 veces el rango intercuartílico (IQR)."""
    q1, q3 = serie.quantile([0.25, 0.75])
    iqr = q3 - q1
    return int(((serie < q1 - 1.5 * iqr) | (serie > q3 + 1.5 * iqr)).sum())


def barras_tasa(ax, df, columna, titulo, media_global, color):
    """Dibuja el % de abandono de cada categoría de una variable."""
    tasa = df.groupby(columna)["Abandono"].mean().sort_values()
    nombres = [ETIQUETAS.get(str(i), str(i)) for i in tasa.index]
    ax.barh(nombres, tasa.values * 100, color=color)
    ax.axvline(media_global * 100, color="gray", ls="--",
               label=f"Media global ({media_global:.0%})")
    for i, v in enumerate(tasa.values):
        ax.text(v * 100 + 0.5, i, f"{v:.0%}", va="center")
    ax.set_title(titulo)
    ax.set_xlabel("% que abandona")
    ax.set_ylabel("")
    ax.set_xlim(0, tasa.max() * 100 * 1.25)
    ax.legend(loc="lower right")
