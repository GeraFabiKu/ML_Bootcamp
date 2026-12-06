# Resultados de A, B, C y D y decisión

**Estado:** resultados de validación cruzada sobre `train.csv`. **No se ha ejecutado el test final.** Pendiente de revisión antes de cualquier evaluación de test.

## Comprobaciones previas

- 30 predictores (23 numéricos, 7 categóricos), 1.176 filas de entrenamiento, `Estado` no es predictor.
- `MonthlyIncome` positivo y finito; `JobRole` sin nulos y de tipo texto en todo el entrenamiento.
- Escenarios A, B, C y D: transformadores antes del `ColumnTransformer`; `IngresoRelativoPuesto` nunca dentro de él (verificado en código).
- Columnas transformadas: A y B 51; C y D 52.
- Control de reproducción: media de A = 0,831216385, igual a la referencia previa de A (diferencia +6,4·10⁻¹¹).

## Datos de validación

- Entrenamiento: 1.176 registros, con 190 positivos (proporción positiva del 16,16 %).
- Cada pliegue de validación contiene 235 o 236 registros y **38 positivos**. Los cinco pliegues suman los 190 positivos; cada registro se valida una sola vez por escenario.
- Cada pliegue de entrenamiento contiene 940 o 941 registros.

## Procedimiento de cálculo de métricas

- ROC AUC y PR AUC se calculan por pliegue y se presentan mediante sus medias y desviaciones típicas muestrales (n−1).
- Recall, precisión y F1 se calculan individualmente en cada pliegue con umbral 0,5, fijado a priori.
- Los valores de Recall, Precisión y F1 de la tabla son **medias de los cinco pliegues**.
- **No se calcularon agrupando las predicciones fuera de pliegue.** Las predicciones individuales fuera de pliegue no se conservaron, por lo que esa métrica agrupada no puede calcularse a posteriori.
- Por ese motivo, el F1 de la tabla no coincide con el F1 obtenido a partir de las medias de recall y precisión (para A, 0,4945 frente a 0,4962).

## Validación principal (semilla 42, cinco pliegues)

| Escenario | Media ROC AUC | SD muestral | Media PR AUC | SD PR AUC | Recall | Precisión | F1 | Columnas |
|---|---|---|---|---|---|---|---|---|
| A | 0.831216 | 0.032409 | 0.629988 | 0.063226 | 0.7368 | 0.3741 | 0.4945 | 51 |
| B | 0.836338 | 0.031620 | 0.637543 | 0.065005 | 0.7421 | 0.3864 | 0.5060 | 51 |
| C | 0.828732 | 0.033855 | 0.627071 | 0.065249 | 0.7368 | 0.3698 | 0.4901 | 52 |
| D | 0.835187 | 0.034237 | 0.636978 | 0.065619 | 0.7421 | 0.3873 | 0.5068 | 52 |

Recall, precisión y F1 son medias de los cinco pliegues, con umbral 0,5 fijado a priori (véase el procedimiento anterior). Los cinco pliegues no son observaciones independientes.

## Comparaciones pareadas por pliegue

| Comparación | Diferencias ROC AUC por pliegue | Media | Positivas (de 5) | Media Δ PR AUC | Cumple criterio PR (≥ −0,005) |
|---|---|---|---|---|---|
| B vs A | +0.00744, +0.00267, -0.00254, +0.00828, +0.00975 | +0.00512 | 4 | +0.00755 | True |
| C vs A | +0.00013, -0.00107, -0.00374, +0.00040, -0.00815 | -0.00248 | 2 | -0.00292 | True |
| D vs A | +0.01023, +0.00200, -0.00067, +0.00975, -0.00147 | +0.00397 | 3 | +0.00699 | True |
| D vs B | +0.00279, -0.00067, +0.00187, +0.00147, -0.01122 | -0.00115 | 3 | — | — |
| C vs B | -0.00731, -0.00374, -0.00120, -0.00788, -0.01790 | -0.00761 | 0 | -0.01047 | — |

La comparación C − B es negativa en los cinco pliegues (media −0,007607): C no mejora a B en ninguno.

**Sensibilidad informativa** (no cambia la decisión): media ≥ 0,002 y media ≥ 0,010.

- B vs A: ≥0,002 → True; ≥0,010 → False
- C vs A: ≥0,002 → False; ≥0,010 → False
- D vs A: ≥0,002 → True; ≥0,010 → False
- D vs B: ≥0,002 → False; ≥0,010 → False

## Decisión según la regla aprobada

- Escenario seleccionado: **B**.
- Motivo: D no se selecciona; B es el mejor individual que cumple criterios.
- Criterios generales frente a A: B = True, C = False, D = False.
- Mejor escenario individual entre B y C: B. D mejora al mejor individual en ≥ 0,005: False.

**Advertencia de margen:** B supera el umbral de 0,005 por 0,000122. Su diferencia media es +0,005122 y tiene una fold negativa (−0,00254). Con el umbral de sensibilidad 0,010, ninguno de los escenarios supera el criterio. La decisión es frágil y debe leerse con esa salvedad.

## Robustez (semillas 43 a 46, por separado, no decisoria)

| Semilla | Escenario | Media ROC AUC | Media A | Δ media vs A | Positivas (de 5) |
|---|---|---|---|---|---|
| 43 | B | 0.833865 | 0.830316 | +0.00355 | 4 |
| 43 | C | 0.829782 | 0.830316 | -0.00053 | 1 |
| 43 | D | 0.834694 | 0.830316 | +0.00438 | 5 |
| 44 | B | 0.832180 | 0.827058 | +0.00512 | 4 |
| 44 | C | 0.825459 | 0.827058 | -0.00160 | 2 |
| 44 | D | 0.830495 | 0.827058 | +0.00344 | 3 |
| 45 | B | 0.839060 | 0.834165 | +0.00489 | 4 |
| 45 | C | 0.834086 | 0.834165 | -0.00008 | 2 |
| 45 | D | 0.839244 | 0.834165 | +0.00508 | 4 |
| 46 | B | 0.839109 | 0.834764 | +0.00434 | 4 |
| 46 | C | 0.834229 | 0.834764 | -0.00053 | 2 |
| 46 | D | 0.839455 | 0.834764 | +0.00469 | 4 |

B tiene Δ media positiva en las cuatro semillas, pero por debajo de 0,005 en tres de ellas. Estas comprobaciones no cambian la decisión principal.

## IRP: respaldo global

- Mediana global y medianas por puesto: calculadas solo con el entrenamiento de cada pliegue. El script las verifica con una comprobación interna.
- Respaldo (menos de 30 observaciones en el entrenamiento): solo `Human Resources` en el pliegue 3. Tiene 28 observaciones de entrenamiento y se utiliza la mediana global de 5.055,0. El respaldo afecta a 28 filas de entrenamiento y 13 de validación.
- Puestos no vistos en validación: ninguno.
- Observaciones de `Human Resources` en el entrenamiento de cada pliegue: 37, 33, 28, 35 y 31 (`registro_irp.json`). El respaldo solo se aplica en el pliegue 3.
- Interpretación: en ese pliegue IRP mide la posición frente a la mediana global, no frente a la mediana de `Human Resources`.

## Limitaciones metodológicas

- Los pliegues no son observaciones independientes: comparten datos de entrenamiento, por lo que las diferencias pareadas no son independientes.
- La diferencia de B frente a A es moderada: media +0,005122, frente a una desviación típica entre pliegues de ROC AUC cercana a 0,03.
- La mejora de B supera el umbral mínimo de 0,005 por solo 0,000122.
- Con el umbral de sensibilidad de 0,010 ningún escenario cumple.
- No se puede calcular una métrica agrupada fuera de pliegue porque no se guardaron las predicciones individuales.
- La selección de B no constituye una demostración de significación estadística.
- Con 190 positivos en total, la potencia es limitada.
- Un solo dataset ficticio. Resultados válidos solo para este conjunto.
- El test ya fue observado en análisis previos y su evaluación final no se ha ejecutado.

## Archivos

- `resultados_por_pliegue.csv`, `robustez_semillas_43_46_por_pliegue.csv`, `robustez_semillas_43_46_resumen.csv`
- `comparativa_escenarios.json`, `registro_irp.json`, `configuracion_experimental.json`, `log_ejecucion.txt`

## Integridad

- **Archivos originales protegidos** (`train.csv`, dataset limpio, modelo de producción, notebook original, `funciones.py`, `requirements.txt`): sus hashes coinciden con la línea base previa a la ejecución.
- **Archivos de resultados:** no existe una línea base de hashes anterior a la ejecución, así que su integridad posterior no puede certificarse mediante hashes históricos. Sus fechas de modificación son anteriores a este informe.
- `test.csv` no se cargó como conjunto de datos analítico.
- No se utilizó para entrenar.
- No se utilizó para seleccionar variables.
- No se utilizó para ajustar hiperparámetros.
- No se utilizó para evaluar modelos.
- Sus bytes sí se leyeron para calcular SHA-256 y comprobar la integridad del archivo.
