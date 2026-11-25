# Árbol de decisión

## Qué hace
Hace una serie de preguntas sobre el empleado ("¿hace horas extra?", "¿tiene menos de X años de antigüedad?") y, al final de cada rama, asigna una probabilidad de abandono según los empleados de entrenamiento que caen ahí.

## Configuración
- `max_depth = 3` (árbol poco profundo, para evitar memorizar los datos)
- `min_samples_leaf = 10`
- `class_weight = "balanced"`

## Resultados (conjunto de test)

| Métrica | Valor |
|---|---|
| ROC AUC (validación cruzada) | 0,710 |
| ROC AUC | 0,715 |
| Recall | 0,638 |
| Precisión | 0,330 |
| F1 | 0,435 |
| Accuracy | 0,735 |

## Puntos fuertes
- **Muy fácil de explicar:** se puede dibujar y leer como un diagrama de decisiones.
- No necesita escalar los datos ni codificar de forma especial las variables.
- Captura relaciones no lineales (por ejemplo, el efecto de las horas extra depende del puesto).

## Puntos débiles
- **Es el modelo con peor rendimiento** de los cuatro (AUC 0,715): con una sola estructura de árbol se pierde mucha información.
- Muy inestable: pequeños cambios en los datos pueden cambiar las ramas.
- Su precisión (33 %) es la más baja.

## Qué se observa
- La primera división es por **años de experiencia total**; después aparecen **edad**, **horas extra**, **nivel del puesto** y **número de empresas anteriores**. Coincide en buena parte con el análisis exploratorio.
- Sirve sobre todo como **referencia de explicación**, no como modelo final.
