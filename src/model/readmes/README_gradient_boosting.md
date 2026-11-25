# Gradient Boosting

## Qué hace
Construye árboles pequeños de forma secuencial: cada árbol nuevo intenta corregir los errores de los anteriores. Al final, todos los árboles suman su contribución a la probabilidad de abandono.

Usamos `HistGradientBoostingClassifier`, una versión más rápida de Gradient Boosting que admite `class_weight`.

## Configuración
- `learning_rate = 0.03` (aprendizaje lento, más estable)
- `max_iter = 300` árboles
- `max_depth = 2` (árboles muy simples)
- `min_samples_leaf = 20` (valor predeterminado de `HistGradientBoostingClassifier`; no se ajustó con GridSearchCV, que solo buscó `learning_rate`, `max_depth` y `max_iter`)
- `class_weight = "balanced"`

## Resultados (conjunto de test)

| Métrica | Valor |
|---|---|
| ROC AUC (validación cruzada) | 0,812 |
| ROC AUC | 0,802 |
| Recall | 0,681 |
| Precisión | 0,421 |
| F1 | 0,520 |
| Accuracy | 0,799 |

## Puntos fuertes
- **F1 más alto (0,52)** de los cuatro modelos, aunque solo supera a la regresión logística (0,49) en 0,03: buen equilibrio entre detectar abandonos y no generar falsas alarmas.
- Muy buen rendimiento, casi igual al de la regresión logística.
- Capta relaciones no lineales e interacciones entre variables.

## Puntos débiles
- **Menos interpretable:** es una suma de cientos de árboles; hay que recurrir a importancias por permutación.
- Más sensible a los hiperparámetros (tasa de aprendizaje, número de árboles).
- No supera de forma clara a la regresión logística, que es más sencilla de explicar. Por eso no es el modelo final.

## Qué se observa
- Las variables más influyentes son **horas extra** (con mucha diferencia), **stock options**, **salario mensual**, **número de empresas anteriores** y **viajes de trabajo**.
- Es un buen candidato si en el futuro se añaden más datos y se quiere capturar más interacciones.
