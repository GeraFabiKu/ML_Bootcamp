# Experimento de Feature Engineering (NO OFICIAL)

**Estado:** reproducción de A completada; escenarios A, B, C y D ejecutados con validación cruzada de cinco pliegues sobre `train.csv`; escenario B seleccionado conforme a la regla fijada antes de ejecutar; la mejora es modesta y no equivale a una validación externa. El test ya se había observado en análisis previos; no se usó para seleccionar escenarios y su evaluación final no se ha ejecutado. La documentación de cierre académico está disponible en `cierre_academico/`.
**Rama:** `feature/feature-engineering`, creada desde `main` en el commit `3f4d878ac1d0271ab99d8c48425881327735da02`.
**Fecha de creación de esta carpeta:** 2026-12-04. **Última actualización documental:** 2026-12-06.

## Qué es esta carpeta

Documenta un experimento independiente para evaluar si dos variables derivadas aportan valor al modelo de predicción de abandono:

- **`LogIngreso`** (aprobada): sustituye a `MonthlyIncome` por su logaritmo. Nunca se incorporan ambas a la vez.
- **`IngresoRelativoPuesto`** (IRP, aprobada como **candidata experimental**, no como variable definitiva): posición del salario frente a la mediana de su puesto.
- **`NuncaPromocionado`** (**descartada**, registro D-010): no se implementa ni se incluye en ningún escenario.

El experimento responde a la carencia de creación de variables recogida en el requisito de Feature Engineering del enunciado (*«Feature engineering: transformación y creación de nuevas variables»*). `LogIngreso` cubre la transformación; IRP es la única variable nueva candidata.

## Qué NO es

- **No es el modelo oficial.** El modelo de producción sigue siendo `src/model/production/modelo_final.joblib` (regresión logística, `class_weight="balanced"`, C = 0,1).
- **No sustituye** a `01_EDA_limpieza.ipynb`, `02_modelos.ipynb`, la memoria, el README principal ni la presentación oficial.
- **No reemplaza** las métricas publicadas. Si un resultado cambia, se documenta como versión nueva y la anterior se conserva.
- **No incluye Control 3**, que queda excluido del proyecto, la experimentación y la documentación.

## Estructura

| Ruta | Contenido |
|---|---|
| `src/notebooks/feature_engineering/` | Sin notebooks: solo contiene este README. No se ha creado ni ejecutado ningún notebook experimental; los experimentos se ejecutaron con un script |
| `src/utils/feature_engineering/` | Transformadores propios `LogIngreso` e `IngresoRelativoPuesto`, con pruebas unitarias |
| `experimentos/feature_engineering/` | Documentación, registro de decisiones, script y resultados (este directorio); documentación de cierre en `cierre_academico/` |

## Reglas de aislamiento

1. Los notebooks originales (`01` y `02`) no se modifican.
2. Los experimentos no reescriben `src/data/train.csv`, `src/data/test.csv` ni `src/data/IBM-hr-attrition-limpio.csv`.
3. Las figuras experimentales se guardan en `experimentos/feature_engineering/figuras/`, nunca en `src/resources/img/`.
4. Los modelos experimentales no se guardan en `src/model/` ni en `src/model/production/`.
5. El conjunto de test no se usa para seleccionar variables, fórmulas ni escenarios.
6. Ningún resultado se presenta como mejora sin la comparación pareada por pliegues y la regla de decisión registrada antes de ejecutar.
7. Ninguna variable se construye con `Attrition`, `Abandono`, `Estado` ni con ninguna variable derivada del objetivo. IRP no usa `JobLevel`.

## Escenarios aprobados

| Escenario | Diseño | Predictoras | Columnas tras codificar |
|---|---|---|---|
| **A** | Modelo original, con `MonthlyIncome` | 30 | 51 |
| **B** | `MonthlyIncome` **sustituida** por `LogIngreso` (nunca ambas) | 30 | 51 |
| **C** | Modelo original más `IngresoRelativoPuesto` (`MonthlyIncome` se conserva) | 31 | 52 |
| **D** | Escenario B más `IngresoRelativoPuesto` | 31 | 52 |

No se incorporan otras variables nuevas. Detalle en `hipotesis_y_escenarios.md`.

## Condiciones comunes

- **Algoritmo:** regresión logística, `class_weight="balanced"`, **C = 0,1 fijo** en el experimento principal. No se realiza ninguna búsqueda de hiperparámetros en esta fase. La rejilla de `02_modelos.ipynb` no se usa aquí.
- **Split:** estratificado, 80/20, `random_state=42`, igual que en `02_modelos.ipynb`.
- **Validación cruzada principal:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` sobre el conjunto de entrenamiento.
- **Preprocesado:** dentro del pipeline. Los transformadores con estado se ajustan solo con el entrenamiento de cada pliegue.
- **IRP:** la mediana por `JobRole` se calcula solo con el entrenamiento de cada pliegue. Si un puesto tiene menos de 30 observaciones en ese entrenamiento, se usa la mediana global de `MonthlyIncome` de ese mismo entrenamiento. Se registran los puestos afectados y su número de registros. El umbral de 30 se fijó antes de ejecutar y **no garantiza por sí solo la estabilidad de la mediana**. Cuando un puesto tiene menos de 30 observaciones en el entrenamiento del pliegue y se usa la mediana global, IRP deja de representar estrictamente la posición salarial relativa dentro de ese puesto. En esos casos representa la posición salarial respecto a la mediana global del entrenamiento. Esta circunstancia se registra y se tiene en cuenta al interpretar los resultados. La regla aprobada no cambia.

## Validación y criterios de decisión

**Validación principal (decide):**
- Cinco diferencias pareadas por escenario frente a A, una por pliegue, con la semilla 42.
- **Mejora práctica:** al menos 4 de las 5 diferencias son positivas y la media de ROC AUC es ≥ 0,005.
- **PR AUC:** la media de las diferencias no es inferior a −0,005.
- **Sensibilidad:** se informa también con umbrales de 0,002 y 0,010.
- **Empates:** si |media de la diferencia| < 0,005, se mantiene A por parsimonia.
**Regla de selección final entre A, B, C y D:**
1. Se evalúan A, B, C y D con las mismas particiones y los mismos criterios de la validación principal.
2. Se identifica el mejor escenario individual entre B y C según su ROC AUC medio, aunque ninguno alcance el umbral de mejora. Si B y C tienen el mismo ROC AUC medio, se prefiere B, que mantiene el número de predictoras de A.
3. D solo puede seleccionarse si cumple los criterios generales frente a A (al menos 4 de 5 diferencias positivas, media de ROC AUC ≥ 0,005 y PR AUC no inferior a −0,005) y mejora al mejor escenario individual en al menos 0,005.
4. Si D no cumple ambas condiciones, no se selecciona.
5. Si D no se selecciona y B o C cumplen los criterios generales frente a A, se selecciona el mejor de ellos según el punto 2.
6. Si ningún escenario B, C o D cumple sus criterios, prevalece A por parsimonia.

El test no se utiliza en ninguna de estas decisiones.
- **Métricas descriptivas:** recall, precisión y F1 con umbral 0,5 fijado a priori. No deciden.
- **Significación estadística:** no se afirma. Los pliegues comparten datos de entrenamiento y no son observaciones independientes. Si en algún momento se quisiera afirmar significación, se necesitaría una prueba corregida para validación cruzada repetida (por ejemplo, Nadeau y Bengio). No se aplica en esta fase.

**Análisis complementario de robustez (no decide):**
- El mismo procedimiento con las semillas 43, 44, 45 y 46, presentado **por separado** de la validación principal.
- Sirve para evaluar la sensibilidad de las conclusiones ante diferentes particiones.
- No se consideran observaciones independientes ni sustituyen un resultado desfavorable de la validación principal.

**Regla general:** si una variable no cumple los criterios, se documenta el resultado negativo y se descarta. No se buscan otras fórmulas hasta conseguir una mejora.

**Test:** se evalúa una sola vez, al final, solo para el escenario seleccionado por la validación principal. El test ya fue observado en análisis previos, así que la evaluación final es confirmatoria. La reproducción del escenario A solo comprobó la validación cruzada y su ROC AUC de referencia (0,831216). No se han recalculado las métricas de test. Las métricas históricas de test se conservan como referencia documental, pero no se utilizan para seleccionar escenarios ni para modificar el diseño experimental.

## Registro para futuras ejecuciones

Los resultados futuros deberán registrar: commit de código, hash del dataset, semilla, configuración de CV, hiperparámetros, versiones de dependencias (`requirements.txt`), fecha de ejecución, y para IRP, los puestos y el número de registros que usaron el valor de respaldo en cada pliegue.

## Estado del experimento

- Reproducción de A frente a la referencia de validación cruzada: completada (ROC AUC medio de referencia 0,831216; diferencia de +6,4·10⁻¹¹). Solo se comprobó la validación cruzada; no se recalcularon las métricas de test.
- Experimento principal (escenarios A, B, C y D) y análisis de robustez: ejecutados. Resultados en `resultados/informe_resultados_y_decision.md`.

## Resultados y limitaciones

**Resultados (validación cruzada de cinco pliegues, semilla 42, sobre `train.csv`):**
- Escenario B seleccionado por la regla aprobada antes de ejecutar (D-017). La decisión está adoptada; sus limitaciones se describen a continuación.
- Mejora de B frente a A modesta y cercana al umbral de 0,005: +0,005122 de media, con un margen de 0,000122. Con el umbral de sensibilidad de 0,010, ningún escenario cumple.
- C no se selecciona: no mejora a A (−0,002485) y no cumple los criterios.
- D no se selecciona: mejora a A (+0,003970), pero no supera a B en el umbral exigido (−0,001152 frente a B).
- Las semillas 43 a 46 se presentan por separado como robustez y no deciden.

Este experimento no constituye una mejora concluyente ni una validación externa. Se realizó sobre un único dataset ficticio. El conjunto de test ya se había observado en análisis previos; no se usó para seleccionar escenarios y su evaluación final no se ha ejecutado.

**Limitaciones pendientes:**
- Los cinco pliegues comparten datos de entrenamiento. Sus diferencias no son independientes y no se afirma significación estadística.
- Solo hay 190 casos positivos en entrenamiento, con potencia limitada.
- No se calculó una métrica agrupada fuera de pliegue, porque no se conservaron las predicciones individuales.
- El dataset no tiene fechas: no puede verificarse que el salario observado precede al abandono.
- En IRP, Human Resources usa la mediana global de respaldo en el pliegue 3 (28 observaciones de entrenamiento).
- El test ya fue observado en análisis previos. Cualquier evaluación final será confirmatoria y está pendiente.
- Técnicas: el transformador no valida el tipo de `JobRole`, acepta booleanos como valores numéricos y debe colocarse antes del `ColumnTransformer`. Los archivos del proyecto no registran el motivo de esa disposición.
- La comprobación de control negativo realizada durante el desarrollo no se conserva como archivo del repositorio.

Documentación de cierre académico: `cierre_academico/` (memoria, resumen ejecutivo y matriz de trazabilidad).
