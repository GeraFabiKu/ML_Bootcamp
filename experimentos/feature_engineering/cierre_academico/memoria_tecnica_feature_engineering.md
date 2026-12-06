# Memoria técnica: Feature Engineering para la predicción de abandono

**Proyecto:** People Analytics AI. Predicción de rotación de empleados.
**Tipo de documento:** cierre académico del experimento.
**Fecha:** 2026-12-04.
**Rama:** `feature/feature-engineering`, creada desde `main` en el commit `3f4d878`.
**Carácter:** experimento independiente y no oficial. El modelo de producción no se ha modificado.
**Datos:** IBM HR Analytics, conjunto de datos ficticio con 1.470 registros. Las conclusiones son metodológicas y no describen una organización real.

---

## 1. Objeto y alcance

Esta memoria recoge el estudio de dos transformaciones de variables relacionadas con el ingreso mensual: `LogIngreso` e `IngresoRelativoPuesto` (IRP). Documenta por qué se plantearon, cómo se implementaron, cómo se evitó la fuga de información en el preprocesamiento, qué experimentos se ejecutaron, qué resultados se obtuvieron y por qué se seleccionó el escenario B.

El estudio es exclusivamente de validación cruzada sobre el conjunto de entrenamiento. El conjunto de test ya se había observado en análisis previos, pero no se ha utilizado para seleccionar variables, transformaciones ni escenarios, y su evaluación final no se ha ejecutado.

Quedan fuera de alcance: la variable `NuncaPromocionado`, la búsqueda de hiperparámetros, otras variables derivadas y Control 3, que está excluido del proyecto.

## 2. Fuentes consultadas

- `experimentos/feature_engineering/registro_decisiones.md` (decisiones D-001 a D-019).
- `experimentos/feature_engineering/hipotesis_y_escenarios.md` (hipótesis H1 a H3, escenarios y regla de decisión).
- `experimentos/feature_engineering/README.md`.
- `experimentos/feature_engineering/resultados/informe_resultados_y_decision.md`.
- `experimentos/feature_engineering/resultados/resultados_por_pliegue.csv`, `robustez_semillas_43_46_por_pliegue.csv` y `robustez_semillas_43_46_resumen.csv`.
- `experimentos/feature_engineering/resultados/comparativa_escenarios.json`, `registro_irp.json`, `configuracion_experimental.json` y `log_ejecucion.txt`.
- `src/utils/feature_engineering/transformadores.py`.
- `experimentos/feature_engineering/tests/test_transformadores.py`.
- `experimentos/feature_engineering/resultados/ejecutar_experimentos_fe.py`.

Las cifras de esta memoria se han contrastado con los CSV y JSON de la ejecución.

## 3. Justificación del Feature Engineering

El Feature Engineering agrupa tres operaciones que conviene distinguir:

- **Transformación de variables existentes.** Se aplica una función a una variable ya disponible, sin añadir información. Ejemplo: el logaritmo de `MonthlyIncome`.
- **Creación de nuevas variables.** Se construye una variable nueva a partir de otras, con una hipótesis sobre su significado. Ejemplo: IRP, que compara el ingreso con la mediana de su puesto.
- **Selección de variables.** Se eliminan o se escogen predictoras según un criterio. En este estudio no se ha realizado selección: los cuatro escenarios usan los mismos predictores originales, con una sustitución o una adición controladas.

El preprocesamiento original de `02_modelos.ipynb` ya incluía `StandardScaler` para las variables numéricas y `OneHotEncoder` para las categóricas. Esas transformaciones forman parte del diseño original y no se presentan aquí como aportación de este estudio. Lo que se investiga es si una transformación adicional del ingreso y una variable derivada aportan información útil al modelo de regresión logística.

El dataset tiene 30 predictores: 23 numéricos y 7 categóricos. Tras la codificación, el escenario A genera 51 columnas.

## 4. LogIngreso

**Definición.**

$$
\text{LogIngreso} = \ln(\text{MonthlyIncome})
$$

**Motivación.** La distribución del ingreso tiene cola larga. En el dataset limpio, la asimetría baja de 0,34 a 0,08 tras aplicar el logaritmo (H2). Se trata de un indicio sobre la distribución, no de una prueba de mejora predictiva.

**Qué problema aborda.** Según H2, la distribución del ingreso tiene cola larga: unos pocos valores muy altos pueden pesar de forma desproporcionada en una relación lineal con el abandono. El logaritmo reduce ese efecto.

**Sustitución y no adición.** La correlación entre `MonthlyIncome` y su logaritmo es de 0,944. Conservar ambas introduciría redundancia y coeficientes inestables. Por eso `LogIngreso` sustituye a `MonthlyIncome` y nunca aparecen ambas en el mismo escenario (D-011).

**Implementación.** El transformador `LogIngreso` está en `src/utils/feature_engineering/transformadores.py`. No tiene estado aprendido: su salida no depende de los datos de entrenamiento. Con `sustituir=True`, elimina `MonthlyIncome` y coloca `LogIngreso` en la misma posición del vector de variables numéricas. Valida que la columna sea numérica, finita y estrictamente positiva.

**Evaluación en el Pipeline.** El orden del Pipeline en el escenario B es `LogIngreso → ColumnTransformer → LogisticRegression`. En el escenario D es `IngresoRelativoPuesto → LogIngreso → ColumnTransformer → LogisticRegression`. En D, `LogIngreso` no es el primer paso. Ambos transformadores van antes del `ColumnTransformer` de escalado y codificación, según la función `build()` de `ejecutar_experimentos_fe.py`.

**Resultado.** En validación cruzada, B mejora a A con una media de ROC AUC de +0,005122 y cuatro de cinco pliegues positivos (sección 9).

**Por qué se seleccionó.** B es el mejor escenario individual que cumple los criterios aprobados. La decisión se sostiene sobre la regla de selección, no sobre una mejora amplia (sección 10).

## 5. IngresoRelativoPuesto (IRP)

**Definición.**

$$
\text{IRP} = \frac{\text{MonthlyIncome}}{\text{Mediana}(\text{MonthlyIncome} \mid \text{JobRole})}
$$

**Hipótesis.** Un modelo lineal con `MonthlyIncome` y `JobRole` por separado captura una diferencia media entre puestos, pero no que la pendiente del salario varíe entre puestos. IRP escala el salario por la mediana de su puesto y permite esa interacción. Se espera un aporte pequeño (H3, D-012).

**Interpretación.** IRP es una aproximación experimental de la remuneración relativa, inspirada en el compa-ratio. No es un compa-ratio salarial oficial. El compa-ratio compara el salario con el punto medio de una banda salarial definida por la organización. IRP compara con la mediana observada en los datos, que no es una banda oficial. Por tanto, mide posición relativa observada y no cumplimiento de una política salarial (H3).

**Por qué se eligió `JobRole`.** La documentación (H3 y D-012) justifica usar `JobRole` como aproximación experimental a la remuneración relativa o compa-ratio, con el puesto como referencia de comparación. El registro no recoge una comparación con otras agrupaciones. La agrupación por `JobLevel` quedó fuera de esta fase y no se estudió.

**Umbral mínimo de 30 observaciones.** Si un puesto tiene menos de 30 observaciones en el entrenamiento del pliegue, se usa la mediana global de `MonthlyIncome` de ese mismo entrenamiento (D-013). El umbral se fijó antes de ejecutar. No garantiza por sí solo la estabilidad de la mediana, y así se documenta.

**Puestos afectados.** Human Resources tiene 52 registros en total. En el entrenamiento de cada pliegue tiene 37, 33, 28, 35 y 31 observaciones, según el registro IRP. Solo el pliegue 3 queda por debajo de 30. En ese pliegue, el puesto usa la mediana global de 5.055,0, y el respaldo afecta a 28 filas de entrenamiento y 13 de validación. Esto corrige la aproximación «unas 33 observaciones» del registro D-013 y D-018: la cifra exacta por pliegue es la del registro IRP.

**Interpretación del respaldo.** En los puestos que usan la mediana global, IRP deja de representar la posición dentro del puesto y pasa a representar la posición frente a la mediana global del entrenamiento (D-018). Esta circunstancia se registra en cada pliegue y se tiene en cuenta al interpretar los resultados.

**Puestos desconocidos.** En validación no aparece ningún puesto ausente del entrenamiento. Si apareciera, el transformador aplicaría la mediana global aprendida. El método `puestos_no_vistos()` permite identificar esos casos a posteriori. Esa regla es la misma que el respaldo.

**Implementación.** La clase `IngresoRelativoPuesto` aprende en `fit()` las medianas por puesto, la mediana global y el número de observaciones de cada puesto. `transform()` aplica las medianas aprendidas sin recalcularlas. Ignora el objetivo de forma intencionada, y rechaza `Abandono`, `Attrition` y `Estado` cuando se configuran como columna de valor o columna de puesto, pero no necesariamente cuando están presentes como columnas adicionales del DataFrame. No usa `JobLevel`.

**Evitación de la fuga.** Las medianas se ajustan solo con el entrenamiento de cada pliegue. La validación se transforma con esas medianas, sin modificarlas. Las pruebas de ajuste y validación cruzada de IRP citadas en esta sección comprueban, con datos sintéticos, que las medianas dependen solo del entrenamiento de cada pliegue y que la validación no las modifica. Las demás pruebas de la sección no verifican esa propiedad, y ninguna prueba demuestra por sí sola la ausencia de fuga de información.

**Por qué no se incorporó al escenario seleccionado.** C, que añade IRP sobre A, no cumple los criterios: su media de ROC AUC es −0,002485 y solo dos pliegues son positivos. D, que combina IRP y LogIngreso, tampoco cumple los criterios generales frente a A, y además no mejora a B en 0,005: la diferencia es −0,001152. Por la regla de decisión, D no se selecciona (D-017). IRP queda como candidata experimental y no como variable definitiva del modelo (D-012).

## 6. Diseño experimental

| Escenario | Descripción | Predictoras | Columnas tras codificar |
|---|---|---|---|
| A | Referencia original, con `MonthlyIncome` | 30 | 51 |
| B | `MonthlyIncome` sustituida por `LogIngreso` | 30 | 51 |
| C | A más `IngresoRelativoPuesto`; `MonthlyIncome` se conserva | 31 | 52 |
| D | B más `IngresoRelativoPuesto` | 31 | 52 |

**Condiciones comunes:**
- Regresión logística con `class_weight="balanced"` y `C=0,1`, fijo en todos los escenarios. No hay búsqueda de hiperparámetros. Esto aísla el efecto de las variables: la búsqueda de C en cada escenario habría mezclado ese efecto con el de las variables (D-015).
- Validación cruzada estratificada de cinco pliegues, `StratifiedKFold(5, shuffle=True, random_state=42)`, sobre el entrenamiento de 1.176 registros.
- Los cuatro escenarios usan las mismas particiones, con comparación pareada por pliegue.
- Métrica principal: ROC AUC medio. Métrica secundaria: PR AUC medio. Métricas descriptivas: recall, precisión y F1 con umbral 0,5, fijado a priori.
- Semilla principal 42. Las semillas 43 a 46 se analizan por separado como robustez (D-014).

## 7. Prevención de la fuga de información

**Qué se controló.** La fuga de preprocesamiento: que la información de validación influya en el ajuste de los transformadores. Se controló mediante:

1. **Pipeline.** Todos los pasos, incluidos los transformadores con estado, están dentro de un `Pipeline`. `cross_validate` lo ajusta en cada pliegue solo con su entrenamiento.
2. **Ajuste independiente por pliegue.** Las medianas de IRP se aprenden en `fit()` con el entrenamiento de cada pliegue. Pueden diferir entre pliegues, y así se verifica.
3. **Aplicación a validación.** La validación se transforma con las medianas aprendidas, sin recalcularlas.
4. **Pruebas unitarias.** `test_transformadores.py` contiene 36 pruebas: 10 para `LogIngreso`, 15 para `IngresoRelativoPuesto` y 11 de validación cruzada.
5. **Prueba de sensibilidad.** `test_prueba_critica_contra_fuga_validacion` modifica solo los valores de validación y comprueba que las medianas no cambian. Después reajusta con los datos modificados y comprueba que sí cambian, para demostrar que la prueba es sensible.
6. **Prueba de validación cruzada.** `test_modificar_validacion_no_cambia_medianas_de_entrenamiento` reproduce el análisis en los cinco pliegues con datos sintéticos. Modifica los valores y los puestos de validación, y comprueba que las medianas aprendidas de cada pliegue no cambian.
7. **Instrumentación.** La clase `IRPEspia` registra lo que aprende cada `fit()`. Permite comprobar que cada pliegue se ajusta exactamente una vez, con sus índices de entrenamiento.

**Control negativo.** Durante el desarrollo de los transformadores se comprobó, sin generar un archivo, que una variante deliberadamente contaminada, que ajusta con validación, sí es detectada por las pruebas. Esa comprobación no se conservó como archivo del repositorio, por lo que no puede repetirse con los archivos actuales. Debe presentarse como comprobación previa realizada durante el desarrollo y no como prueba permanente del repositorio.

**Limitaciones del control de fuga.** El control se refiere a la fuga de preprocesamiento. No afirma que el dataset esté libre de fuga conceptual o temporal (sección 11).

La lectura del código identificó además tres puntos que la memoria debe conocer:
- En los escenarios C y D, `IngresoRelativoPuesto` se aplica como paso anterior al `ColumnTransformer`, según `build()`. Los archivos del proyecto no registran una comparación con la disposición alternativa dentro del `ColumnTransformer`.
- Si `JobRole` tuviera un tipo distinto del entrenamiento, `puestos.map` no encontraría coincidencias y el transformador aplicaría la mediana global en silencio. La validación solo comprueba valores ausentes, no el tipo de la columna.
- `_validar_ingresos` acepta valores booleanos como numéricos, porque pandas los considera numéricos. Un booleano se trataría como 0 o 1.

Estos puntos no afectan a los resultados presentados en la medida en que el tipo de `JobRole` es texto en el entrenamiento, según la comprobación previa del script. No se ha comprobado de forma explícita la ausencia de valores booleanos en `MonthlyIncome`; la comprobación de positividad no la excluye, porque `True` se trata como 1. Quedan como limitaciones del transformador y no se han corregido.

## 8. Protocolo de ejecución

- Los experimentos cargaron exclusivamente `src/data/train.csv`. El archivo `test.csv` no se utilizó para entrenar, seleccionar variables, ajustar hiperparámetros ni evaluar modelos. Sus bytes sí se leyeron exclusivamente para calcular su SHA-256 y verificar la integridad del archivo, sin utilizar su contenido como datos analíticos.
- La ejecución se hizo con Python 3.13.18 en un entorno aislado creado fuera del proyecto, con scikit-learn 1.9.1, pandas 3.0.5, numpy 2.5.3, scipy 1.18.1 y joblib 1.6.0.
- Antes de ejecutar, el script comprobó la estructura de columnas, la ausencia de `Estado` y `Abandono` entre los predictores, la positividad de `MonthlyIncome` y la ausencia de nulos en `JobRole`.
- La reproducción de A coincide con la referencia previa de validación cruzada (diferencia de 6,4·10⁻¹¹).
- Los archivos originales del proyecto no se modificaron. Sus hashes coinciden con los registrados antes de la ejecución.
- La decisión la calculó el script con la regla registrada antes de ejecutar (D-017), y coincide con la decisión documentada.

## 9. Resultados

### 9.1. Validación principal (semilla 42)

Las medias de ROC AUC y PR AUC son las de los cinco pliegues. Las desviaciones típicas son muestrales (n−1). Recall, precisión y F1 son medias de los cinco pliegues con umbral 0,5.

| Escenario | ROC AUC medio | Desv. típica ROC AUC | PR AUC medio | Recall | Precisión | F1 | Columnas |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 0,831216 | 0,032409 | 0,629988 | 0,7368 | 0,3741 | 0,4945 | 51 |
| B | 0,836338 | 0,031620 | 0,637543 | 0,7421 | 0,3864 | 0,5060 | 51 |
| C | 0,828732 | 0,033855 | 0,627071 | 0,7368 | 0,3698 | 0,4901 | 52 |
| D | 0,835187 | 0,034237 | 0,636978 | 0,7421 | 0,3873 | 0,5068 | 52 |

**Cómo se calcularon Recall, Precisión y F1.** Cada métrica se calculó en cada pliegue con umbral 0,5. La tabla presenta sus medias. No se calcularon agrupando las predicciones fuera de pliegue, porque las predicciones individuales no se conservaron. Por eso el F1 de la tabla no coincide con el obtenido desde las medias de recall y precisión (para A, 0,4945 frente a 0,4962).

### 9.2. Comparaciones pareadas frente a A

| Comparación | Diferencias ROC AUC por pliegue | Media | Positivas de 5 | Media ΔPR AUC |
|---|---|---:|---:|---:|
| B − A | +0,00744; +0,00267; −0,00254; +0,00828; +0,00975 | +0,005122 | 4 | +0,007555 |
| C − A | +0,00013; −0,00107; −0,00374; +0,00040; −0,00815 | −0,002485 | 2 | −0,002916 |
| D − A | +0,01023; +0,00200; −0,00067; +0,00975; −0,00147 | +0,003970 | 3 | +0,006990 |

**Comparación de los escenarios entre sí.**
- D − B: media −0,001152, tres de cinco pliegues positivos.
- C − B: media −0,007607, cinco de cinco pliegues negativos.

**Sensibilidad.** Con umbral de 0,002, cumplen B − A y D − A. Con umbral de 0,010, ningún escenario cumple. Estos umbrales se informan sin cambiar la decisión.

### 9.3. Robustez con semillas 43 a 46

Se presenta por separado y no tiene función decisoria. Cada semilla genera sus propias particiones.

| Semilla | Media A | B: Δ media (positivas) | C: Δ media (positivas) | D: Δ media (positivas) |
|---|---:|---|---|---|
| 43 | 0,830316 | +0,003549 (4) | −0,000534 (1) | +0,004378 (5) |
| 44 | 0,827058 | +0,005122 (4) | −0,001599 (2) | +0,003437 (3) |
| 45 | 0,834165 | +0,004894 (4) | −0,000080 (2) | +0,005078 (4) |
| 46 | 0,834764 | +0,004345 (4) | −0,000535 (2) | +0,004691 (4) |

B es positivo en las cuatro semillas, aunque por debajo de 0,005 en tres de ellas. C es negativo en las cuatro medias. D es positivo en las cuatro, con magnitudes similares a B. La robustez confirma el signo de las diferencias, pero no su tamaño.

## 10. Decisión

**Regla aplicada (D-017).**
1. Se evalúan A, B, C y D con las mismas particiones y criterios.
2. Se identifica el mejor escenario individual entre B y C según su ROC AUC medio. Si hay empate exacto, se prefiere B.
3. D solo puede seleccionarse si cumple los criterios generales frente a A y mejora al mejor individual en al menos 0,005.
4. Si D no cumple ambas condiciones, no se selecciona.
5. Si D no se selecciona y B o C cumplen los criterios generales, se selecciona el mejor de ellos.
6. Si ninguno cumple, prevalece A por parsimonia.

**Aplicación.**
- Criterios generales de B: se cumplen (cuatro pliegues positivos, media de +0,005122, PR AUC de +0,007555).
- C no cumple.
- D no cumple: su mejora frente a B es −0,001152, por debajo de 0,005.
- El mejor individual entre B y C es B.

**Resultado: escenario B.**

**Lectura de la decisión.** La selección de B se apoya en la regla registrada antes de ejecutar, no en una mejora amplia. La mejora supera el umbral de 0,005 por solo 0,000122, y con el umbral de sensibilidad de 0,010 ningún escenario cumple. La decisión está adoptada conforme a la regla registrada antes de ejecutar. Sus resultados son modestos y frágiles, con las limitaciones descritas en esta sección, y no constituyen una validación externa.

**Por qué no se seleccionó D.** La razón decisiva es la regla 3: D no mejora a B en el umbral exigido. La parsimonia aparece en la regla 2, como criterio de desempate entre B y C, porque B mantiene el número de predictoras de A. La documentación no recoge una regla de parsimonia entre B y D independiente de esa comparación. Por eso la razón principal es la mejora exigida, no la simplicidad.

## 11. Limitaciones

- **Mejora pequeña.** La diferencia media de B frente a A es de +0,005122, moderada frente a la dispersión entre pliegues (desviación típica de ROC AUC cercana a 0,03).
- **Margen sobre el umbral.** B supera el umbral mínimo de 0,005 por 0,000122.
- **Sensibilidad.** Con el umbral de 0,010 ningún escenario cumple.
- **Pliegues no independientes.** Los cinco pliegues comparten datos de entrenamiento. Las diferencias pareadas no son independientes, y no se afirma significación estadística. Una prueba adecuada para validación cruzada repetida (por ejemplo, la de Nadeau y Bengio) requeriría un análisis específico que no se ha realizado.
- **Potencia limitada.** Solo hay 190 positivos entre los 1.176 registros de entrenamiento (16,16 %), con 38 positivos en cada pliegue de validación.
- **Dependencia del umbral.** Recall, precisión y F1 dependen del umbral 0,5 fijado a priori. Esas métricas son descriptivas y no deciden.
- **Sin métrica agrupada.** No se puede calcular una métrica agrupada fuera de pliegue, porque no se conservaron las predicciones individuales.
- **Test ya observado.** El conjunto de test se observó en análisis previos. La afirmación de que no se han tomado decisiones de diseño a partir de esas observaciones se basa en el registro del responsable del diseño y no puede verificarse de forma exhaustiva (D-004). La evaluación final, cuando se haga, será confirmatoria.
- **Dataset (hecho documentado).** El dataset es ficticio y no dispone de fechas que permitan reconstruir una fecha común de predicción. Por eso no puede verificarse si el salario observado corresponde a un momento anterior al abandono. Esta limitación afecta a `MonthlyIncome` y, en particular, a la interpretación de IRP.
- **Riesgo metodológico (no demostrado).** Algunas variables de antigüedad podrían contener información próxima al momento de salida. Es una hipótesis de riesgo conceptual, no una fuga demostrada, y el dataset no permite contrastarla.
- **Respaldo de IRP.** Solo el pliegue 3 usa respaldo, con 28 observaciones de Human Resources. Ese pliegue tiene una lectura distinta de IRP (sección 5).
- **Limitaciones de los transformadores.** Las observaciones de la sección 7 (tipo de `JobRole` y booleanos) no están corregidas.
- **Fuga temporal o conceptual.** El control de fuga cubre el preprocesamiento. No se afirma que el dataset esté libre de fuga conceptual o temporal.

## 12. Decisiones descartadas y criterio profesional

- **`NuncaPromocionado` (D-010).** Se descartó tras analizar la distribución. La igualdad entre `YearsSinceLastPromotion` y `YearsAtCompany` aparece en el 37,9 % de los empleados con uno o dos años de antigüedad, en ningún caso de tres a cinco años y en el 3,2 % de los de más de cinco. Los 44 recién llegados quedan con valor 0, igual que los promocionados, lo que contradice la exclusión declarada. No es posible verificar la convención de registro de promociones. Estos datos proceden del registro D-010 y no se han recalculado en esta fase.
- **IRP en el escenario final.** No se incorporó porque C no cumple los criterios y D no mejora a B en el umbral exigido. Además, IRP es una candidata experimental y no una variable definitiva (D-012).
- **D.** No se selecciona, por la regla de la sección 10.
- **Selección de B frente a D.** La razón decisiva es que D no cumplía el criterio de mejora de 0,005 frente a B. La parsimonia solo interviene como criterio de desempate entre B y C (sección 10).

El criterio profesional que sostiene el estudio es la disciplina previa. Los umbrales, la regla de decisión, el uso de la semilla 42 y la restricción del test se fijaron antes de ejecutar (D-003, D-014, D-016 y D-017). Cuando una variable no cumple, se documenta el resultado negativo y no se buscan otras fórmulas hasta obtener una mejora. El estudio no ha ocultado ningún resultado negativo.

## 13. Reproducibilidad y trazabilidad

- **Código de transformadores:** `src/utils/feature_engineering/transformadores.py`.
- **Pruebas:** `experimentos/feature_engineering/tests/test_transformadores.py` (36 pruebas).
- **Script de ejecución:** `experimentos/feature_engineering/resultados/ejecutar_experimentos_fe.py`.
- **Resultados:** `experimentos/feature_engineering/resultados/`.
- **Informe:** `experimentos/feature_engineering/resultados/informe_resultados_y_decision.md`.
- **Commit base:** `3f4d878`, rama `feature/feature-engineering`.

## 14. Nota de consistencia documental

Las cifras y el estado de los documentos de esta carpeta corresponden a la fecha de cierre del experimento. Si algún documento anterior no coincide con los archivos de resultados o de pruebas, prevalece lo indicado en esos archivos:

- El número de pruebas unitarias y de validación cruzada es 36 (`experimentos/feature_engineering/tests/test_transformadores.py`).
- Las observaciones de Human Resources por pliegue son 37, 33, 28, 35 y 31 (`resultados/registro_irp.json`). La cifra de unas 33 observaciones que aparece en el registro de decisiones es una estimación previa a la ejecución.
- La cifra de un cambio de hasta un 14 % en la mediana con submuestras del 80 % procede del registro de decisiones y no se ha recalculado.
- La reproducción de A, la ejecución de los escenarios A, B, C y D y el análisis de robustez están completados. La evaluación final en test está pendiente.
