# Registro de decisiones: Feature Engineering

Formato por decisión: identificador, fecha, hipótesis, alternativas, evidencia, resultado, decisión, justificación e impacto.
Las decisiones de descarte también se registran. Las decisiones que revisan otra anterior indican cuál sustituyen; no se borran las versiones previas.
**Ninguna decisión se toma a partir de resultados de test.** Ninguna de estas decisiones se ha tomado a partir de resultados experimentales, porque aún no se ha ejecutado ningún experimento.

---

## D-001 · 2026-12-04 · Repositorio canónico
- **Hipótesis:** el repositorio del proyecto es la referencia funcional.
- **Alternativas:** carpetas de trabajo sin control de versiones.
- **Evidencia:** el repositorio contiene `.git`, remoto `origin` y la estructura del enunciado (`src/`, `README.md`, `requirements.txt`).
- **Resultado:** no aplica.
- **Decisión:** el repositorio del proyecto es la base de todo el trabajo experimental.
- **Impacto:** todo el trabajo experimental se hace en esta carpeta.

## D-002 · 2026-12-04 · Candidatas iniciales (revisada)
- **Hipótesis:** dos transformaciones justificadas (`LogIngreso`, `NuncaPromocionado`) pueden aportar información sin introducir fuga.
- **Alternativas:** `IngresoRelativoPuesto`, `MovilidadProfesional`, `ProporcionTiempoEnPuesto`, `CargaLaboral`, `IndicadorBienestar`, tramos de edad y otras (descritas en el análisis inicial).
- **Evidencia (versión inicial):** análisis estructural del dataset limpio y revisión de riesgo temporal.
- **Revisión:**
  - `NuncaPromocionado` **descartada** (D-010). La justificación inicial «menor riesgo de fuga» y «mayor justificación de RR. HH.» queda sin efecto, porque la distribución observada no sostiene su interpretación.
  - `LogIngreso` **aprobada** como sustitución de `MonthlyIncome` (D-011).
  - `IngresoRelativoPuesto` **aprobada como candidata experimental** (D-012).
  - `MovilidadProfesional`, `ProporcionTiempoEnPuesto`, `CargaLaboral`, `IndicadorBienestar` y los tramos de edad quedan como reserva, sin estudiar ni implementar.
- **Decisión vigente:** escenarios A, B, C y D, con `LogIngreso` como sustitución e `IngresoRelativoPuesto` como candidata.
- **Impacto:** el experimento no incluye `NuncaPromocionado`.

## D-003 · 2026-12-04 · Regla de decisión (revisada)
- **Versión inicial (borrador):** conservar una variable si la diferencia pareada de ROC AUC era positiva en al menos 4 de 5 pliegues, con media ≥ 0,005, y la PR AUC no empeoraba más de 0,005. Estado: pendiente de confirmación.
- **Versión vigente (sustituye al borrador):**
  - Validación principal: `StratifiedKFold(5, shuffle=True, random_state=42)`, cinco diferencias pareadas por escenario frente a A.
  - Mejora práctica: al menos 4 de 5 diferencias positivas y media ≥ 0,005.
  - PR AUC: media de las diferencias ≥ −0,005.
  - Sensibilidad con umbrales de 0,002 y 0,010.
  - Empates: si |media| < 0,005, se mantiene A.
  - Selección final entre A, B, C y D: ver D-017.
  - Significación: no se afirma. Requeriría una prueba corregida para validación cruzada repetida.
  - Robustez con semillas 43 a 46: análisis complementario, presentado por separado, sin función decisoria.
- **Decisión:** se aprueba la versión vigente.
- **Justificación:** se eligió la semilla 42 como principal para mantener la comparabilidad con `02_modelos.ipynb`. Las cinco diferencias de una sola partición no son independientes, así que la regla no afirma significación. La robustez se evalúa por separado para no inflar el número de observaciones.
- **Impacto:** condiciona la etapa de decisión del experimento.

## D-004 · 2026-12-04 · Test (aclarada)
- **Hipótesis:** el test ya ha sido observado en análisis previos, así que debe protegerse para la evaluación final.
- **Alternativas:** usar el test para seleccionar; evaluar el test en cada escenario.
- **Evidencia:** las observaciones sobre el test están registradas en el análisis previo (H-02). No se han identificado decisiones de diseño tomadas a partir de ellas. Esta afirmación se basa en el registro de decisiones del responsable del diseño y no puede verificarse de forma exhaustiva.
- **Resultado:** no aplica.
- **Decisión:** el test se evalúa **una sola vez**, al final, solo para el escenario que la validación principal seleccione (D-003).
- **Impacto:** cualquier consulta adicional del test se registra como nueva observación. Las métricas históricas de test no se usan para seleccionar escenarios ni modificar el diseño (ver D-017).

## D-005 · 2026-12-04 · Alcance del experimento
- **Hipótesis:** no aplica.
- **Alternativas:** integrar material externo al proyecto.
- **Evidencia:** alcance fijado por el responsable del proyecto.
- **Resultado:** no aplica.
- **Decisión:** el experimento se limita a los datos y artefactos del proyecto; no se incorpora material externo.
- **Impacto:** ninguno sobre este experimento.

## D-006 · 2026-12-04 · Copia de seguridad y verificación
- **Hipótesis:** es posible preservar el estado funcional original con verificación independiente.
- **Alternativas:** confiar solo en Git; no respaldar.
- **Evidencia:** copia del repositorio antes de la ejecución, con verificación de hashes de los archivos.
- **Resultado:** verificado.
- **Decisión:** la copia se conserva como punto de restauración del estado previo al experimento.
- **Impacto:** permite restaurar el estado original si la ejecución falla.

## D-007 · 2026-12-04 · Creación de la rama experimental
- **Hipótesis:** la rama aísla los cambios experimentales de `main`.
- **Alternativas:** trabajar directamente en `main`.
- **Evidencia:** decisión del responsable del proyecto.
- **Resultado:** rama `feature/feature-engineering` creada desde `3f4d878`.
- **Decisión:** los cambios experimentales se realizan en esta rama. No se fusionan con `main` sin autorización.
- **Impacto:** `main` permanece en el estado funcional original.

## D-008 · 2026-12-04 · Estructura experimental
- **Hipótesis:** separar código, notebooks y documentación evita mezclar lo experimental con lo oficial.
- **Alternativas:** colocar todo en `src/`; colocar los resultados en `src/resources/`.
- **Evidencia:** el enunciado admite notebooks de iteraciones en `src/notebooks/`, y `src/resources/img/` contiene figuras oficiales con nombres ya usados.
- **Resultado:** estructura creada.
- **Decisión:** `src/notebooks/feature_engineering/`, `src/utils/feature_engineering/`, `experimentos/feature_engineering/`.
- **Impacto:** los archivos oficiales no se modifican.

## D-009 · 2026-12-04 · Ruta de figuras experimentales (corregida)
- **Hipótesis:** `guardar_figura` escribe por nombre y las figuras `08` a `14` ya existen en `src/resources/img/`.
- **Alternativas:** reutilizar `src/resources/img/`; usar nombres nuevos en la misma carpeta.
- **Evidencia:** `funciones.py` y las celdas 37 a 51 de `02_modelos.ipynb`. La versión anterior citaba las celdas 37 a 49; la figura 14 se genera en la celda 51.
- **Resultado:** no aplica.
- **Decisión:** las figuras experimentales irán a `experimentos/feature_engineering/figuras/`.
- **Impacto:** evita sobrescribir figuras oficiales.

## D-010 · 2026-12-04 · Descarte de `NuncaPromocionado`
- **Hipótesis inicial:** la igualdad entre `YearsSinceLastPromotion` y `YearsAtCompany` marca a quienes no han sido promocionados desde la contratación, y esa ausencia puede asociarse con estancamiento.
- **Alternativas:** mantenerla con limitación documentada; sustituirla por `IngresoRelativoPuesto`; eliminarla.
- **Evidencia (análisis de distribución, sin modelos entrenados):**
  - La igualdad aparece en el 37,9 % de los empleados con 1 o 2 años de antigüedad, en ningún tramo de 3 a 5 años, y en el 3,2 % de los de más de 5 años.
  - Los 44 recién llegados (antigüedad 0) quedan con valor 0, igual que los promocionados, lo que contradice la exclusión declarada en la hipótesis.
  - Correlación con `YearsAtCompany` de −0,22. Con `YearsSinceLastPromotion` de 0,06.
  - No es posible verificar en el dataset la convención de registro de promociones.
- **Resultado:** la interpretación no está garantizada.
- **Decisión:** **descartada.** No se implementa y no se incluye en ningún escenario.
- **Justificación:** la decisión se tomó después de analizar la distribución real y detectar que la igualdad no representa de forma consistente el fenómeno que se pretendía medir. No se mantiene una variable cuya justificación de negocio no puede garantizarse.
- **Corrección:** la recomendación inicial que la consideraba imprescindible queda sin efecto.
- **Impacto:** escenarios C y D de la versión anterior se sustituyen por los escenarios vigentes.

## D-011 · 2026-12-04 · `LogIngreso` como sustitución
- **Hipótesis:** la transformación logarítmica mejora el ajuste lineal al salario.
- **Alternativas:** A, sustituir `MonthlyIncome` por `LogIngreso`; B, mantener ambas.
- **Evidencia:** correlación de 0,944 entre ambas variables; la asimetría baja de 0,34 a 0,08 tras la transformación. Conservar ambas introduce redundancia y coeficientes inestables.
- **Resultado:** no aplica.
- **Decisión:** aprobada la alternativa de sustitución. Nunca se incorporan ambas en el mismo escenario.
- **Justificación:** el objetivo es evaluar el efecto de la transformación sin introducir redundancia.
- **Impacto:** escenario B definido como sustitución; escenario D parte de B.

## D-012 · 2026-12-04 · `IngresoRelativoPuesto` como candidata experimental
- **Hipótesis:** la posición del salario frente a la mediana de su puesto aporta una interacción entre salario y puesto que el modelo lineal no captura con `MonthlyIncome` y `JobRole` por separado.
- **Alternativas:** no incluir ninguna variable nueva; estudiar IRP por `JobLevel`; IRP en logaritmo.
- **Evidencia:** revisión conceptual (proxy de compa-ratio), comprobaciones descriptivas sobre el dataset (mediana 1,00 por construcción; rango de 0,35 a 3,47), tamaños de puesto y la dependencia de `JobRole`.
- **Resultado:** no aplica.
- **Decisión:** aprobada como **candidata experimental**, no como variable definitiva. Se usa `MonthlyIncome` / mediana del puesto, calculada solo con el entrenamiento de cada pliegue, con escala lineal. No se estudia por `JobLevel` en esta fase y no se transforma a logaritmo.
- **Justificación:** es un proxy de la posición salarial relativa, con un significado claro. Se reconocen dos limitaciones: el dataset es ficticio y no permite verificar la temporalidad del salario respecto al abandono.
- **Impacto:** escenarios C y D.

## D-013 · 2026-12-04 · Regla de respaldo para puestos con menos de 30 observaciones
- **Hipótesis:** puestos con pocos registros producen medianas inestables.
- **Alternativas:** no usar IRP; usar mediana por `JobLevel`; usar la mediana global del entrenamiento.
- **Evidencia:** Human Resources tiene 52 registros en total y unos 33 en el entrenamiento de cada pliegue. Con submuestras del 80 %, la mediana de un puesto llegó a cambiar hasta un 14 %. Aclaración: la cifra de unos 33 es una estimación previa a la ejecución. Las cifras exactas por pliegue, documentadas en `resultados/registro_irp.json`, son 37, 33, 28, 35 y 31.
- **Resultado:** no aplica.
- **Decisión:** si un puesto tiene menos de 30 observaciones en el entrenamiento del pliegue, se usa la mediana global de `MonthlyIncome` de ese mismo entrenamiento. Se registran los puestos afectados y su número de registros.
- **Justificación:** el umbral se fija antes de ejecutar. No garantiza por sí solo la estabilidad de la mediana, y así se documenta.
- **Impacto:** puede afectar a Human Resources en algunos pliegues.

## D-014 · 2026-12-04 · Validación principal y análisis de robustez
- **Hipótesis:** la comparación debe usar las mismas particiones que el proyecto para ser comparable.
- **Alternativas:** (a) principal con semilla 42 y robustez con semillas 43 a 46; (b) cinco semillas como principal.
- **Evidencia:** con una sola semilla hay cinco diferencias pareadas por escenario. Con cinco semillas habría 25, pero no son independientes y cambiaría el esquema de validación de `02_modelos.ipynb`.
- **Resultado:** no aplica.
- **Decisión:** opción (a), confirmada por el responsable del diseño.
- **Justificación:** mantiene la comparabilidad con `02_modelos.ipynb`, evita inflar el número de observaciones y permite evaluar la sensibilidad a las particiones por separado.
- **Impacto:** la decisión principal se basa en cinco diferencias. El análisis de robustez no decide.

## D-015 · 2026-12-04 · Hiperparámetro fijo en el experimento principal
- **Hipótesis:** la comparación debe aislar el efecto del Feature Engineering.
- **Alternativas:** repetir la búsqueda de C en cada escenario; optimizar C como experimento separado.
- **Evidencia:** la rejilla de `02_modelos.ipynb` (C ∈ {0,01; 0,1; 1; 10}) se diseñó para el modelo original.
- **Resultado:** no aplica.
- **Decisión:** C = 0,1 fijo en todos los escenarios. No hay búsqueda de hiperparámetros en esta fase. Una optimización independiente de C, si se estudia, será un experimento complementario separado.
- **Justificación:** mezclar la búsqueda de C con el efecto de las variables impediría atribuir la diferencia al Feature Engineering.
- **Impacto:** la rejilla de 02 no se usa en el experimento principal.

## D-016 · 2026-12-04 · Criterios de evaluación heredados
- **Hipótesis:** la regla debe fijarse antes de ejecutar para evitar decisiones posteriores a los resultados.
- **Alternativas:** adaptar la regla después de ver resultados.
- **Evidencia:** requisitos de diseño fijados antes de la ejecución.
- **Resultado:** no aplica.
- **Decisión:** se mantienen ROC AUC como métrica principal, PR AUC como secundaria, recall, precisión y F1 como descriptivas, y umbral de mejora práctica de 0,005. Si una variable no cumple, se documenta el resultado negativo y se descarta, sin buscar otras fórmulas hasta conseguir mejora.
- **Justificación:** evita elegir la regla según el resultado.
- **Impacto:** aplica a toda la etapa de ejecución.

## D-017 · 2026-12-04 · Selección final entre A, B, C y D
- **Hipótesis:** la selección de escenarios debe ser inequívoca, reproducible y sin uso del test.
- **Alternativas:** descartar D automáticamente si B y C no alcanzan el umbral; dejar implícito el caso en que D falla y B o C cumplen; no definir el empate entre B y C.
- **Evidencia:** la regla aprobada define D por comparación con el mejor escenario individual, y el test ya fue observado en análisis previos (H-02).
- **Resultado:** no aplica.
- **Decisión (regla vigente):**
  1. Se evalúan A, B, C y D con las mismas particiones y criterios.
  2. Se identifica el mejor escenario individual entre B y C según su ROC AUC medio, aunque ninguno alcance el umbral de mejora. En caso de empate exacto, se prefiere B por parsimonia (mantiene el número de predictoras de A).
  3. D solo puede seleccionarse si cumple los criterios generales frente a A y mejora al mejor escenario individual en al menos 0,005.
  4. Si D no cumple ambas condiciones, no se selecciona.
  5. Si D no se selecciona y B o C cumplen los criterios generales frente a A, se selecciona el mejor de ellos según el punto 2.
  6. Si ningún escenario B, C o D cumple sus criterios, prevalece A por parsimonia.
  - El test no se utiliza en ninguna de estas decisiones. Las métricas históricas de test son referencia documental.
- **Versión anterior:** indicaba que D se comparaba con el mejor individual y que, si no cumplía, prevalecía el individual «siempre que cumpla los criterios frente a A». No aclaraba el empate entre B y C ni la selección de B o C cuando D no se selecciona. Esta versión lo aclara sin cambiar umbrales.
- **Justificación:** no descartar D automáticamente permite que una combinación con mejora real se evalúe. Exigir la mejora de 0,005 frente al mejor individual evita seleccionar D solo por tener más variables.
- **Impacto:** aplica a la etapa de decisión y a la reproducción de A.

## D-018 · 2026-12-04 · Limitación del respaldo de IRP
- **Hipótesis:** la regla de respaldo afecta a la interpretación de IRP.
- **Alternativas:** no aplicar respaldo; cambiar el umbral. Se descartan porque la regla aprobada no cambia.
- **Evidencia:** Human Resources tiene unas 33 observaciones en el entrenamiento de cada pliegue, cerca del umbral de 30. Aclaración: cifra estimada antes de la ejecución. Las cifras exactas por pliegue son 37, 33, 28, 35 y 31 (`resultados/registro_irp.json`); solo el pliegue 3 queda por debajo de 30.
- **Resultado:** no aplica.
- **Decisión:** cuando un puesto usa la mediana global, IRP representa la posición salarial respecto a la mediana global del entrenamiento y no dentro del puesto. Esta circunstancia se registra en cada pliegue y se tiene en cuenta al interpretar los resultados. La regla aprobada no cambia.
- **Justificación:** evita interpretar como posición dentro del puesto una variable que, en esos casos, es otra cosa.
- **Impacto:** afecta a la interpretación de IRP en los escenarios C y D.

## D-019 · 2026-12-04 · Redacción de riesgos de LogIngreso
- **Hipótesis:** la redacción anterior («sin riesgos relevantes») era demasiado categórica.
- **Alternativas:** mantenerla.
- **Evidencia:** `MonthlyIncome` es siempre positivo (mínimo 1.009), por lo que el logaritmo está definido; la utilidad predictiva no ha sido evaluada.
- **Resultado:** no aplica.
- **Decisión:** «No se identifican problemas de dominio matemático, dado que `MonthlyIncome` es siempre positivo. No obstante, la utilidad predictiva de la transformación está pendiente de evaluación experimental.»
- **Justificación:** separa lo que se puede verificar (dominio) de lo que no se ha evaluado (utilidad).
- **Impacto:** ninguno sobre la regla de decisión.
