# Predicción de la rotación de personal con Machine Learning

Proyecto del módulo de Machine Learning del bootcamp de Data Science + IA (The Bridge).

**Pregunta:** ¿qué factores hacen que un empleado abandone la empresa, y podemos anticiparlo con un modelo de clasificación?

**Dataset:** IBM HR Analytics Employee Attrition (dataset público de ejemplo). 1.470 empleados, 35 variables. Variable objetivo: `Attrition`, convertida en `Abandono` (1 / 0).

**Fuente de datos:** IBM HR Analytics Employee Attrition & Performance. Fuente de descarga identificada: Kaggle, https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset. Los cuatro CSV de `src/data/` se incluyen para cumplir los requisitos de reproducibilidad y entrega académica. Para las condiciones de uso de los datos, consultar la ficha de Kaggle.

## Resultados principales
- **Modelo elegido:** regresión logística (ROC AUC 0,81 en test; 0,83 en validación cruzada).
- **Detección:** identifica el 68 % de los empleados que abandonan (32 de 47 en test), con una precisión del 38 %.
- **Factores más influyentes:** hacer horas extra (el más fuerte), viajar con frecuencia, ser soltero, puestos de técnico de laboratorio o representante de ventas, y pocos años de experiencia.

## Estructura del proyecto

```
Proyecto ML/
├── src/
│   ├── utils/
│   │   ├── funciones.py                  # funciones auxiliares (gráficas, outliers)
│   │   └── feature_engineering/          # transformadores de la etapa FE (complementaria)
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
│   │   ├── árbol_de_decision.joblib
│   │   ├── random_forest.joblib
│   │   ├── gradient_boosting.joblib
│   │   ├── production/
│   │   │   └── modelo_final.joblib       # modelo elegido para producción
│   │   └── readmes/                      # resumen de cada modelo
│   ├── resources/
│   │   └── img/                          # gráficas del EDA y de los modelos
│   └── memoria.ipynb                     # memoria del proyecto
├── experimentos/
│   └── feature_engineering/              # etapa FE complementaria (experimental; ver sección propia)
├── Notebook/
│   ├── Idea/
│   │   └── Definicion_ML.ipynb           # definición del proyecto
│   └── Guia ML/                          # material del curso (no se sube)
├── Presentación/
│   └── Presentacion_People_Analytics_Defensa_Final.pptx   # presentación oficial (v4)
├── requirements.txt
└── README.md
```

## Cómo reproducir el proyecto
1. Instalar las dependencias: `pip install -r requirements.txt`
2. Ejecutar `src/notebooks/limpieza_de_datos/01_EDA_limpieza.ipynb` (genera el dataset limpio).
3. Ejecutar `src/notebooks/modelos/02_modelos.ipynb` (divide train/test, entrena los modelos y guarda el modelo final).

Las dependencias del proyecto están especificadas en `requirements.txt`. En el entorno `auditoria_ml313` se verificaron las versiones instaladas de las principales bibliotecas utilizadas y se comprobó que no existían dependencias incompatibles mediante `pip check`.

Los notebooks usan rutas relativas, así que deben ejecutarse desde su propia carpeta (Jupyter lo hace automáticamente al abrirlos).

## Modelos probados

| Modelo | Resumen |
|---|---|
| [Regresión logística](src/model/readmes/README_regresion_logistica.md) | Modelo final. Mejor detección y muy interpretable. |
| [Árbol de decisión](src/model/readmes/README_arbol_decision.md) | Reglas sencillas, pero el rendimiento más bajo. |
| [Random Forest](src/model/readmes/README_random_forest.md) | Muy buena precisión, pero detecta menos abandonos. |
| [Gradient Boosting](src/model/readmes/README_gradient_boosting.md) (`HistGradientBoostingClassifier`) | Mejor F1, rendimiento similar a la logística y menos interpretable. |

## Feature Engineering (etapa complementaria, experimental)

Se estudiaron dos transformaciones del ingreso mensual: el logaritmo del ingreso (`LogIngreso`) y el ingreso relativo a la mediana de su puesto (`IngresoRelativoPuesto`). Se ejecutaron cuatro escenarios (A, B, C y D) de forma independiente, en `experimentos/feature_engineering/`, con validación cruzada de cinco pliegues sobre el conjunto de entrenamiento y una regla de decisión fijada antes de ejecutar.

- El escenario **B** (con `LogIngreso`) fue el seleccionado por esa regla, con una mejora pequeña frente al escenario A (+0,005 de ROC AUC medio). La selección se hizo con validación cruzada sobre el conjunto de entrenamiento, según los criterios definidos antes de ejecutar.
- Ese resultado es experimental: **no sustituye a la regresión logística original**, que sigue siendo el modelo de producción (`src/model/production/modelo_final.joblib`). No es una mejora confirmatoria evaluada de forma independiente, porque el conjunto de test ya se había consultado (ver Limitaciones).
- Código, pruebas, resultados e informes: ver `src/utils/feature_engineering/` y `experimentos/feature_engineering/` (README propio).

## Limitaciones
- Dataset pequeño y de ejemplo: los resultados no deben extrapolarse sin validarlos con datos reales de una empresa.
- La precisión del modelo (38 %) implica falsas alarmas; el umbral de decisión debe fijarse según el coste de negocio.
- El conjunto de test ya se había consultado en análisis anteriores. No se usó para elegir modelos ni hiperparámetros, pero sí para evaluar, analizar umbrales e importancia por permutación; por eso no se trata como un conjunto intacto.
