# Transformadores de Feature Engineering (experimental)

Transformadores propios del experimento de Feature Engineering.

**Estado:** implementado en `transformadores.py`. Pruebas unitarias y de validación cruzada en `experimentos/feature_engineering/tests/test_transformadores.py`: 36 pruebas con datos sintéticos. Los escenarios B, C y D se ejecutaron con estos transformadores.

**Transformadores implementados:**
- `LogIngreso`: sin estado. Sustituye a `MonthlyIncome` por su logaritmo (escenarios B y D).
- `IngresoRelativoPuesto` (IRP): con estado. La mediana por `JobRole` se ajusta solo con el entrenamiento de cada pliegue, con la regla de respaldo para puestos con menos de 30 observaciones (escenarios C y D).

**Descartado:** `NuncaPromocionado`. No se implementa (D-010).

**Reglas:**
- `src/utils/funciones.py` no se modifica.
- Las transformaciones deben ser compatibles con `Pipeline`.
- No pueden usar `Attrition`, `Abandono`, `Estado` ni ninguna variable derivada del objetivo.
- IRP no usa `JobLevel`.
- Las transformaciones con estado se ajustan solo con el entrenamiento de cada pliegue, nunca con validación ni test.

Documentación: `../../../experimentos/feature_engineering/hipotesis_y_escenarios.md`.

**Compatibilidad con Pipeline y ajuste por pliegue:**
- Ambos transformadores se usan dentro de un `Pipeline` y son compatibles con `clone`.
- `IngresoRelativoPuesto` aprende las medianas solo en `fit()`, con el entrenamiento de cada pliegue. `transform()` las aplica sin recalcularlas.
- Las pruebas de validación cruzada comprueban, con datos sintéticos, que las medianas dependen solo del entrenamiento de cada pliegue. No demuestran por sí solas la ausencia de fuga de información.

**Ubicación de experimentos y resultados:**
- Script de ejecución: `experimentos/feature_engineering/resultados/ejecutar_experimentos_fe.py`.
- Resultados, informe y registro IRP: `experimentos/feature_engineering/resultados/`.
- Documentación de cierre académico: `experimentos/feature_engineering/cierre_academico/`.

**Limitaciones conocidas:**
- Si `JobRole` cambia de tipo respecto al entrenamiento, el transformador no lo detecta y aplica la mediana global sin avisar. La validación solo comprueba valores ausentes.
- `_validar_ingresos` acepta booleanos como valores numéricos, porque pandas los considera numéricos.
- `IngresoRelativoPuesto` debe colocarse antes del `ColumnTransformer`, no dentro de él. Los archivos del proyecto no registran el motivo de esa disposición.
