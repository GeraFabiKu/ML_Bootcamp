# Regresión logística

**Modelo elegido para producción.**

## Qué hace
Calcula una puntuación lineal a partir de todas las variables del empleado y la convierte en una probabilidad de abandono entre 0 y 1. Cada variable suma o resta un peso (coeficiente), lo que permite leer el efecto de cada factor.

## Configuración
- `C = 0.1` (regularización moderada)
- `class_weight = "balanced"` (compensa que solo el 16 % abandona)
- Preprocesado: variables numéricas estandarizadas + categóricas en columnas 0/1

## Resultados (conjunto de test)

| Métrica | Valor |
|---|---|
| ROC AUC (validación cruzada) | 0,831 |
| ROC AUC | 0,812 |
| Recall | 0,681 (detecta 32 de 47 abandonos) |
| Precisión | 0,381 |
| F1 | 0,489 |
| Accuracy | 0,772 |

## Puntos fuertes
- **Mejor capacidad de detección** entre los cuatro modelos probados (AUC más alto y recall al nivel de los mejores).
- **Muy interpretable:** se puede explicar a RRHH qué factor sube o baja el riesgo y en cuánto.
- **Rápido** de entrenar y de usar; estable frente a pequeños cambios en los datos.

## Puntos débiles
- **Precisión moderada (38 %):** muchas alertas son falsas alarmas.
- Supone una relación lineal entre variables y riesgo; no capta interacciones complejas por sí sola.
- Sensible a variables muy correlacionadas (antigüedad, salario y nivel del puesto).

## Qué se observa
- **Aumentan el riesgo:** hacer horas extra (el factor más fuerte), viajar con frecuencia, ser soltero, puestos de técnico de laboratorio o representante de ventas, más años desde la última promoción y haber cambiado muchas veces de empresa.
- **Reducen el riesgo:** más años de experiencia total, buena satisfacción con el entorno y el trabajo, y llevar tiempo con el mismo manager.
