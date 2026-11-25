# Predicción de la rotación de personal con Machine Learning

Proyecto del módulo de Machine Learning del bootcamp de Data Science + IA (The Bridge).

**Pregunta:** ¿qué factores hacen que un empleado abandone la empresa, y podemos anticiparlo con un modelo de clasificación?

**Dataset:** IBM HR Analytics Employee Attrition (dataset público de ejemplo). 1.470 empleados, 35 variables. Variable objetivo: `Attrition`, convertida en `Abandono` (1 / 0).

## Resultados principales
- **Modelo elegido:** regresión logística (ROC AUC 0,81 en test; 0,83 en validación cruzada).
- **Detección:** identifica el 68 % de los empleados que abandonan (32 de 47 en test), con una precisión del 38 %.
- **Factores más influyentes:** hacer horas extra (el más fuerte), viajar con frecuencia, ser soltero, puestos de técnico de laboratorio o representante de ventas, y pocos años de experiencia.

## Estructura del proyecto

```
Proyecto ML/
├── src/
│   ├── utils/
│   │   └── funciones.py                  # funciones auxiliares (gráficas, outliers)
│   ├── data/
│   │   ├── IBM-hr-attrition-dataset.csv  # datos originales
│   │   ├── IBM-hr-attrition-limpio.csv   # datos tras la limpieza (01)
│   │   ├── train.csv                     # 80 % para entrenar (02)
│   │   └── test.csv                      # 20 % para evaluar (02)
│   ├── notebooks/
│   │   ├── limpieza_de_datos/
│   │   │   └── 01_EDA_limpieza.ipynb     # limpieza y análisis exploratorio
│   │   └── modelos/
│   │       └── 02_modelos.ipynb          # entrenamiento, evaluación e interpretación
│   ├── model/
│   │   ├── regresion_logistica.joblib    # modelos entrenados
│   │   ├── arbol_de_decision.joblib
│   │   ├── random_forest.joblib
│   │   ├── gradient_boosting.joblib
│   │   ├── production/
│   │   │   └── modelo_final.joblib       # modelo elegido para producción
│   │   └── readmes/                      # resumen de cada modelo
│   ├── resources/
│   │   └── img/                          # gráficas del EDA y de los modelos
│   └── memoria.ipynb                     # memoria del proyecto
├── Notebook/
│   ├── Idea/
│   │   └── Definicion_ML.ipynb           # definición del proyecto
│   └── Guia ML/                          # material del curso (no se sube)
├── Presentación/
│   └── Presentacion_Rotacion_Personal.pptx
├── requirements.txt
└── README.md
```

## Cómo reproducir el proyecto
1. Instalar las dependencias: `pip install -r requirements.txt`
2. Ejecutar `src/notebooks/limpieza_de_datos/01_EDA_limpieza.ipynb` (genera el dataset limpio).
3. Ejecutar `src/notebooks/modelos/02_modelos.ipynb` (divide train/test, entrena los modelos y guarda el modelo final).

Versiones verificadas en la auditoría (entorno `auditoria_ml313`): Python 3.13.18, scikit-learn 1.9.1, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1 (no fijado en `requirements.txt`) y joblib 1.6.0. Con estas versiones se reproducen las métricas publicadas.

Los notebooks usan rutas relativas, así que deben ejecutarse desde su propia carpeta (Jupyter lo hace automáticamente al abrirlos).

## Modelos probados

| Modelo | Resumen |
|---|---|
| [Regresión logística](src/model/readmes/README_regresion_logistica.md) | Modelo final. Mejor detección y muy interpretable. |
| [Árbol de decisión](src/model/readmes/README_arbol_decision.md) | Reglas sencillas, pero el rendimiento más bajo. |
| [Random Forest](src/model/readmes/README_random_forest.md) | Muy buena precisión, pero detecta menos abandonos. |
| [Gradient Boosting](src/model/readmes/README_gradient_boosting.md) | Mejor F1, rendimiento similar a la logística y menos interpretable. |

## Limitaciones
- Dataset pequeño y de ejemplo: los resultados no deben extrapolarse sin validarlos con datos reales de una empresa.
- La precisión del modelo (38 %) implica falsas alarmas; el umbral de decisión debe fijarse según el coste de negocio.
