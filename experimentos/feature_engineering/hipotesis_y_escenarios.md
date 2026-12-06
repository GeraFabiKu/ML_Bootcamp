# Hipótesis y escenarios

**Fecha de creación:** 2026-12-04. **Última actualización:** 2026-12-04.
**Estado:** las hipótesis se formularon antes de la ejecución y se conservan sin cambios. Los resultados se recogen en la sección «Estado tras la ejecución». **Las hipótesis no son resultados.**

---

## Hipótesis

### H1 · `NuncaPromocionado` — DESCARTADA (decisión D-010)

- **Hipótesis inicial:** definición 1 si `YearsAtCompany` ≥ 1 y `YearsSinceLastPromotion` = `YearsAtCompany`; 0 en otro caso. Se suponía que la igualdad marcaba a quienes no habían sido promocionados desde su contratación, y que esa ausencia de promoción podía asociarse con estancamiento profesional.
- **Comprobaciones que impiden defender esa interpretación** (sobre el dataset limpio, 1.470 registros, sin entrenar modelos):
  - La igualdad `YearsSinceLastPromotion` = `YearsAtCompany` aparece en el 37,9 % de los empleados con 1 o 2 años de antigüedad, en ningún tramo de 3 a 5 años, y en el 3,2 % de los de más de 5 años.
  - En la antigüedad de 3 a 5 años no aparece ningún caso de igualdad, aunque sí en 1 y 2 años. El indicador funciona sobre todo como tramo de antigüedad corta.
  - Los 44 recién llegados (`YearsAtCompany` = 0) quedan codificados con 0, igual que los promocionados. Eso contradice la regla de exclusión que la hipótesis declaraba.
  - La correlación con `YearsAtCompany` es −0,22. Con `YearsSinceLastPromotion` es 0,06, de modo que aporta poca información nueva frente a la antigüedad.
  - No es posible verificar si el registro de promociones del origen de datos sigue esa convención.
- **Decisión:** se descarta después de analizar la distribución real. La igualdad entre ambas variables no representa de forma consistente el fenómeno que se pretendía medir. **No se implementa y no forma parte de ningún escenario.**
- **Corrección:** la recomendación inicial, que la consideraba imprescindible, queda sin efecto.

### H2 · `LogIngreso` — APROBADA como sustitución

- **Definición:** `log(MonthlyIncome)`, sustituyendo a `MonthlyIncome`. Nunca se incorporan ambas variables a la vez.
- **Fundamento:** la distribución salarial tiene cola larga. En el dataset limpio, la asimetría baja de 0,34 a 0,08 tras la transformación. Como proxy de la distribución, es un indicio, no una prueba.
- **Relación con la variable original:** correlación de 0,944 entre `MonthlyIncome` y su logaritmo. Por eso se sustituye y no se añade: conservar ambas introduciría redundancia y coeficientes inestables.
- **Hipótesis predictiva:** la transformación mejora el ajuste lineal de la regresión logística al salario. El efecto se espera modesto.
- **Riesgos:** No se identifican problemas de dominio matemático, dado que `MonthlyIncome` es siempre positivo. No obstante, la utilidad predictiva de la transformación está pendiente de evaluación experimental.
- **Interpretación:** el coeficiente expresa el efecto de un cambio en el logaritmo del salario.

### H3 · `IngresoRelativoPuesto` (IRP) — CANDIDATA EXPERIMENTAL (decisión D-012)

- **Definición:** `IRP = MonthlyIncome / mediana(MonthlyIncome | JobRole)`, con la mediana calculada solo con el entrenamiento de cada pliegue. Escala lineal.
- **Regla de respaldo:** si un puesto tiene menos de 30 observaciones en el entrenamiento del pliegue, se usa la mediana global de `MonthlyIncome` de ese mismo entrenamiento. Se registran los puestos afectados.
- **Justificación conceptual:** es un proxy del *compa-ratio*, una medida habitual de compensación. El compa-ratio compara el salario de una persona con el punto medio de la banda salarial de su puesto, y mide si cobra por encima o por debajo de sus pares.
- **Mediana observada frente a banda oficial:** la mediana de los datos describe el salario típico de cada puesto en este conjunto. La banda oficial es una decisión de política salarial de la organización, con límites definidos. Por tanto, IRP mide posición relativa observada, no cumplimiento de una política.
- **Naturaleza del dataset:** IBM HR Analytics es un conjunto de datos **ficticio** y no representa una empresa real. Las conclusiones son metodológicas y no describen una organización concreta.
- **Dependencia:** IRP depende solo de `MonthlyIncome` y `JobRole`. No usa `JobLevel`, ni variables derivadas del objetivo.
- **Aportación potencial:** `MonthlyIncome` más las variables de puesto ya permiten recuperar una diferencia de nivel medio entre puestos, pero no que la pendiente del salario varíe entre puestos. IRP sí permite esa variación, porque escala el salario por la mediana de cada puesto. Es una interacción entre salario y puesto. Se espera un aporte pequeño, y un resultado nulo es coherente con la teoría.
- **Descripción observada (exploratoria, sobre todo el dataset, no usada para decidir):** mediana 1,00 por construcción; media 1,10; rango de 0,35 a 3,47; percentil 95 de 1,89. Aproximadamente la mitad de los casos quedan por encima de 1 y la mitad por debajo. Por encima de 1 indica un salario superior a la mediana de su puesto (1,5 equivale a un 50 % por encima); por debajo de 1, uno inferior.
- **Escala lineal:** se mantiene la escala lineal aprobada. La cola superior domina el efecto en esa escala. No se aplica logaritmo en esta fase, y cualquier cambio requeriría una nueva decisión documentada.
- **Limitación temporal:** el dataset no tiene fechas. No permite verificar si el salario observado corresponde a un momento anterior al abandono. Es la misma limitación que ya afecta a `MonthlyIncome`, pero aquí afecta también a la interpretación de la posición relativa.
- **Puestos pequeños:** Human Resources tiene 52 registros en total y unos 33 en el entrenamiento de cada pliegue, cerca del umbral de 30. Algunos pliegues pueden quedar por debajo. Lo registrado figura en «Estado tras la ejecución». El umbral de 30 se fijó antes de ejecutar y no garantiza la estabilidad de la mediana. Cuando un puesto tiene menos de 30 observaciones en el entrenamiento del pliegue y se usa la mediana global, IRP deja de representar estrictamente la posición salarial relativa dentro de ese puesto. En esos casos representa la posición salarial respecto a la mediana global del entrenamiento. Esta circunstancia se registra y se tiene en cuenta al interpretar los resultados. La regla aprobada no cambia.
- **Disponibilidad en predicción real:** requiere el salario actual del empleado y una tabla de medianas por puesto congelada en el entrenamiento. Si cambian las bandas o los puestos, la tabla debe recalcularse y el modelo reentrenarse. Un puesto ausente de la tabla necesita un valor de respaldo documentado.
- **Riesgos:** aporte pequeño con potencia limitada (unos 190 positivos en entrenamiento); estabilidad de la mediana en puestos pequeños; posible confusión con una medida de jerarquía, dado que IRP se calcula dentro del puesto y no del nivel.
- **Estado:** aprobada como candidata experimental, **no como variable definitiva del modelo**.

---

## Escenarios

| Escenario | Diseño | Predictoras | Columnas tras codificar | Pipeline |
|---|---|---|---|---|
| **A** | Modelo original, con `MonthlyIncome` | 30 | 51 | Igual que `02_modelos.ipynb` |
| **B** | `MonthlyIncome` sustituida por `LogIngreso` | 30 | 51 | Transformación dentro del pipeline; sin estado |
| **C** | A más `IngresoRelativoPuesto`; `MonthlyIncome` se conserva | 31 | 52 | IRP con estado, ajustada en cada pliegue |
| **D** | B más `IngresoRelativoPuesto` | 31 | 52 | `LogIngreso` sin estado; IRP con estado |

**Escala:** las variables numéricas nuevas entran en el grupo de numéricas escaladas. `LogIngreso` ocupa la posición de `MonthlyIncome` en ese grupo.

**Fuera de alcance:** `NuncaPromocionado`; IRP por `JobLevel`; IRP en logaritmo; búsqueda de C; cualquier variable adicional; Control 3.

---

## Condiciones comunes

- Regresión logística, `class_weight="balanced"`, C = 0,1 fijo. No hay búsqueda de hiperparámetros en esta fase.
- Split 80/20, estratificado, `random_state=42`.
- Validación cruzada principal: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` sobre el entrenamiento.
- Mismas particiones para todos los escenarios, con comparación pareada por pliegue.

---

## Métricas

- **Principal:** ROC AUC medio en validación cruzada, con la diferencia pareada por pliegue frente a A.
- **Secundaria:** PR AUC.
- **Descriptivas:** recall, precisión y F1 con umbral 0,5 fijado a priori. No deciden.

---

## Regla de decisión (vigente)

La regla vigente sustituye al borrador inicial (D-003). Se detalla en `README.md`.

- **Validación principal:** cinco diferencias pareadas por escenario frente a A, con la semilla 42.
- **Mejora práctica:** al menos 4 de 5 diferencias positivas y media de ROC AUC ≥ 0,005.
- **PR AUC:** media de las diferencias ≥ −0,005.
- **Sensibilidad:** umbrales de 0,002 y 0,010, informados sin cambiar la decisión.
- **Empates:** si |media| < 0,005, se mantiene A.
**Regla de selección final entre A, B, C y D:**
1. Se evalúan A, B, C y D con las mismas particiones y los mismos criterios de la validación principal.
2. Se identifica el mejor escenario individual entre B y C según su ROC AUC medio, aunque ninguno alcance el umbral de mejora. Si B y C tienen el mismo ROC AUC medio, se prefiere B, que mantiene el número de predictoras de A.
3. D solo puede seleccionarse si cumple los criterios generales frente a A (al menos 4 de 5 diferencias positivas, media de ROC AUC ≥ 0,005 y PR AUC no inferior a −0,005) y mejora al mejor escenario individual en al menos 0,005.
4. Si D no cumple ambas condiciones, no se selecciona.
5. Si D no se selecciona y B o C cumplen los criterios generales frente a A, se selecciona el mejor de ellos según el punto 2.
6. Si ningún escenario B, C o D cumple sus criterios, prevalece A por parsimonia.

El test no se utiliza en ninguna de estas decisiones.
- **Significación:** no se afirma. Requeriría una prueba corregida para validación cruzada repetida.

**Análisis complementario de robustez (semillas 43 a 46):** se presenta por separado y sirve para evaluar la sensibilidad de las conclusiones a las particiones. No es observación independiente y no sustituye un resultado desfavorable de la validación principal.

---

## Test

Se evalúa una sola vez, al final, solo para el escenario seleccionado por la validación principal (D-004). El test ya fue observado en análisis previos, así que esa evaluación es confirmatoria. La reproducción del escenario A solo comprobó la validación cruzada y su ROC AUC de referencia (0,831216). No se han recalculado las métricas de test. Las métricas históricas de test se conservan como referencia documental, pero no se utilizan para seleccionar escenarios ni para modificar el diseño experimental.

---

## Estado tras la ejecución

Las formulaciones de H1 a H3 y la regla de decisión se conservan sin cambios. Esta sección recoge lo que los experimentos han dejado resuelto. Detalle en `resultados/informe_resultados_y_decision.md`.

**Resultados obtenidos (validación cruzada de cinco pliegues, semilla 42, sobre `train.csv`):**
- B frente a A: ROC AUC medio +0,005122; cuatro de cinco pliegues positivos.
- C frente a A: ROC AUC medio −0,002485; dos de cinco pliegues positivos.
- D frente a A: ROC AUC medio +0,003970; tres de cinco pliegues positivos.
- D frente a B: ROC AUC medio −0,001152.

**Decisión final:** escenario B, seleccionado conforme a la regla de selección aprobada antes de ejecutar (D-017). La decisión está adoptada; la mejora supera el umbral de 0,005 por 0,000122, es modesta, no equivale a una validación externa y, con el umbral de sensibilidad de 0,010, ningún escenario cumple.

**Estado de cada hipótesis:**
- **H1 (`NuncaPromocionado`):** descartada antes de la ejecución (D-010). Sin cambios.
- **H2 (`LogIngreso`):** respaldada de forma modesta en validación cruzada. No es concluyente ni demuestra significación estadística.
- **H3 (`IngresoRelativoPuesto`):** no respaldada como mejora. C no mejora a A. D mejora a A, pero no supera a B en el umbral exigido, así que IRP no entra en el escenario seleccionado. Permanece como candidata experimental (D-012).

**Hipótesis descartadas o no respaldadas:** H1, descartada antes de ejecutar; y la mejora atribuida a IRP, que no se sostiene en C ni en D frente a B.

**Pendiente:** la evaluación de test no se ha ejecutado. Cualquier evaluación posterior será confirmatoria, porque el test ya fue observado en análisis previos.
