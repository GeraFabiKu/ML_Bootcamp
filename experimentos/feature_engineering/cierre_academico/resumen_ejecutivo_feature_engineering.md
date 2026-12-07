# Resumen ejecutivo: Feature Engineering para la predicción de abandono

**Proyecto:** People Analytics AI. Predicción de rotación de empleados.
**Datos:** IBM HR Analytics, conjunto ficticio de 1.470 registros. Entrenamiento de 1.176 registros, con 190 positivos (16,16 %).
**Fecha:** 2026-12-04. **Trazabilidad histórica:** experimento desarrollado inicialmente en la rama `feature/feature-engineering`, con commit base `3f4d878`.

## Problema

El modelo de regresión logística de referencia usa el ingreso mensual tal cual. El ingreso tiene una distribución asimétrica, y la comparación entre personas de distintos puestos puede no reflejar su posición salarial real. Se planteó estudiar si dos transformaciones del ingreso mejoran la predicción de abandono.

## Propuesta

- **LogIngreso:** logaritmo del ingreso mensual, que sustituye a la variable original y no se añade a ella.
- **IngresoRelativoPuesto (IRP):** ingreso dividido por la mediana del salario de su puesto, calculada solo con el entrenamiento de cada pliegue. Es una aproximación experimental, no un compa-ratio oficial.

Se compararon cuatro escenarios: A (referencia), B (LogIngreso), C (IRP) y D (LogIngreso más IRP).

## Método

- Regresión logística con `class_weight="balanced"` y C = 0,1 fijo en todos los escenarios.
- Validación cruzada estratificada de cinco pliegues, con semilla 42. Las semillas 43 a 46 se analizan por separado como robustez.
- Métrica principal: ROC AUC. Secundaria: PR AUC. Recall, precisión y F1 son descriptivos, con umbral 0,5.
- Prevención de fuga de preprocesamiento: transformadores dentro de un `Pipeline`, medianas de IRP aprendidas solo con el entrenamiento de cada pliegue, y 36 pruebas unitarias y de validación cruzada.
- Regla de decisión fijada antes de ejecutar. El conjunto de test no se usó para decidir. Ya se había observado en análisis previos, y su evaluación final no se ha ejecutado.

## Resultados

| Escenario | ROC AUC medio | PR AUC medio | Columnas |
|---|---:|---:|---:|
| A | 0,831216 | 0,629988 | 51 |
| B | 0,836338 | 0,637543 | 51 |
| C | 0,828732 | 0,627071 | 52 |
| D | 0,835187 | 0,636978 | 52 |

- **B** mejora a A en +0,005122 de media de ROC AUC, con cuatro de cinco pliegues positivos. Supera el umbral de 0,005 por solo 0,000122.
- **C** no mejora a A (−0,002485, dos pliegues positivos).
- **D** no mejora a B en el umbral exigido (−0,001152 frente a B).
- La robustez con las semillas 43 a 46 confirma el signo de las diferencias de B, aunque su magnitud es algo menor.

## Decisión

Se selecciona **B** por aplicación de la regla registrada. C no cumple los criterios, y D no mejora al mejor individual en el umbral exigido. IRP queda como candidata experimental y no como variable definitiva.

## Conclusión y limitaciones

La transformación logarítmica del ingreso es la única que cumple los criterios aprobados, pero la mejora es pequeña. Los pliegues no son independientes, con solo 190 positivos, y no se afirma significación estadística. Con el umbral de sensibilidad de 0,010 ningún escenario cumple. El conjunto de test ya se había observado en análisis previos, y la evaluación final será confirmatoria. El dataset es ficticio y no tiene fechas, por lo que no puede verificarse el momento del salario respecto al abandono.

Se seleccionó B conforme a las reglas definidas antes de ejecutar los experimentos. La decisión está adoptada, pero la mejora frente a A es modesta, está próxima al umbral de 0,005 y no equivale a una validación externa. No se ha evaluado el modelo final sobre `test.csv`. Los resultados negativos de C y D se documentan, no se ocultan.
