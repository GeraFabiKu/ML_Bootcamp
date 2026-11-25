# Random Forest

## Qué hace
Entrena 300 árboles de decisión, cada uno con una muestra distinta de empleados y un subconjunto de variables. La predicción final es el promedio de los 300 árboles, lo que reduce el sobreajuste de un árbol individual.

## Configuración
- `n_estimators = 300`
- `max_depth = None` y `min_samples_leaf = 1` (la búsqueda no encontró mejora con límites más estrictos)
- `class_weight = "balanced"`

## Resultados (conjunto de test)

| Métrica | Valor |
|---|---|
| ROC AUC (validación cruzada) | 0,810 |
| ROC AUC | 0,791 |
| Recall | 0,362 |
| Precisión | 0,500 |
| F1 | 0,420 |
| Accuracy | 0,840 |

## Puntos fuertes
- **Muy buena precisión (50 %)**: cuando marca a alguien como riesgo, acierta más que el resto de modelos.
- Robusto frente a ruido y sobreajuste; funciona bien sin ajustar mucho.
- Permite medir la importancia de cada variable.

## Puntos débiles
- **Recall bajo (36 %):** detecta menos de la mitad de los abandonos. Para retención esto es un problema.
- Menos interpretable que la regresión logística: son 300 árboles.
- Con el umbral de 0,5 tiende a ser conservador; habría que bajar el umbral para detectar más casos.

## Qué se observa
- Por importancia por permutación, la variable más influyente es de lejos **horas extra**, seguida de **satisfacción laboral**, **stock options**, **estado civil** y **satisfacción con el entorno**.
- Su accuracy alta (84 %) se debe en parte a que acierta mucho en los que se quedan; por eso no se elige solo por esta métrica.
