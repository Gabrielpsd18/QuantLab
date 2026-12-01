# Evaluación de cierre de QuantLab ML frente a la reformulación V2

Fecha: 18 de noviembre de 2026 (America/Lima).

## Dictamen

El proyecto implementa buena parte de la infraestructura de investigación, pero no está cerrado como sistema V2 integrado y validado. Hay errores en el simulador, selección temporal inadecuada del encoder para una evaluación externa y exposición histórica del periodo propuesto como test final. Estos problemas obligan a revisar la evidencia antes de añadir complejidad o interpretar rendimientos.

Se asume uso académico local por una persona. Un cierre académico puede documentar una hipótesis no confirmada; no exige fabricar una ventaja predictiva. Un cierre funcional completo sí requiere integrar los componentes comprometidos, probarlos y delimitar sus salidas. Una afirmación de superioridad requiere evaluación independiente después de congelar el diseño.

## Qué se comprobó

- Se contrastaron Reformulacion/v2, README, los informes de resultados y los flujos de representación, replay, especialistas, validación, arbitraje, pronóstico, evaluación y diario. La revisión profundizó en temporalidad y cálculo de resultados; no constituye lectura exhaustiva de cada módulo.
- Se confirmó la presencia de 80 modelos especialistas, 12 checkpoints por fold/escala y 12 catálogos. Presencia no equivale a corrección ni a validación.
- Se consultaron las bases SQLite en modo de solo lectura: 1.571.392 registros entre cuatro diarios; 78.695 sin embedding (5,0 %). Son registros por fold, no 1.571.392 episodios independientes únicos.
- Se recorrieron las 507.590 filas del archivo OOF: 73.945 episodios cortos resueltos; 73.889 coinciden con la fórmula recíproca y difieren del retorno lineal sobre el nocional de entrada. Este conteo incluye candidatos resueltos, no solamente operaciones seleccionadas por una cartera.
- Se reprodujeron tres casos con los métodos actuales del simulador extraídos mediante AST y un contenedor mínimo de barras: retorno corto, censura prematura y extremos posteriores al cierre. Esta comprobación aislada no sustituye pruebas con pandas.
- Se analizaron por AST 88 archivos Python sin errores sintácticos; se localizaron 76 funciones test. Esto no acredita que los tests pasen.
- `python -m pytest -q -p no:cacheprovider` falló porque falta pytest. `python scripts/preflight_v2_pipeline.py` falló porque falta pandas. El Python activo es 3.12.10 y no dispone de numpy, scipy, sklearn, torch, lightgbm, hdbscan ni streamlit. No se encontró un entorno virtual en la raíz. Los cachés recibidos incluyen nombres de Python 3.14; no documentan un entorno reproducible.
- No se ejecutó entrenamiento ni test final, no se instalaron paquetes y no se modificaron código, modelos ni resultados. Solo se añade este informe.

## Problemas que deben corregirse

### H1 — Retornos cortos incompatibles con el nocional de entrada (alta)

Fuentes: `src/simulator/episode_engine.py:161`, `:229`; `src/evaluation/v2_policy_evaluation.py:587`, `:698`, `:947`.

El simulador usa `entry / exit - 1` para el corto; la cartera multiplica ese resultado por el nocional asignado a la entrada. Para esa convención lineal debe usarse `(entry - exit) / entry`. La fórmula actual corresponde a otro denominador y no es equivalente.

Caso reproducido sin costos: entrar a 100 y cerrar a 90 produce +11,111 % y +1,111 R con stop del 10 %, en lugar de +10 % y +1 R. Cerrar a 110 produce -9,091 % en lugar de -10 %. El sesgo favorece ambas ramas del corto. Un ejemplo guardado es BCHUSDT, BreakoutExpert, 2021-01-27: entrada 377,25, salida 446,1; retorno guardado -15,4338 %, retorno lineal -18,2505 %.

Corrección mínima: acordar la convención del instrumento y corregir retorno, MAE/MFE y contrafactuales de forma coherente; añadir casos numéricos conocidos para largos/cortos, stop, objetivo y gap. Regenerar episodios, especialistas OOF, diarios de resultados, matrices y evaluaciones dependientes. No basta con recalcular el CSV final: el entrenamiento usa los resultados en R.

### H2 — El encoder selecciona el checkpoint con el año evaluado externamente (alta)

Fuentes: `scripts/train_representation_engine.py` (preparación de ventanas y llamada a `trainer.fit`); `src/representation_engine/trainer.py:115`; los 12 `training_metadata.json`.

Los metadatos F1–F4 fijan train hasta 2020/2021/2022/2023 y validation hasta 2021/2022/2023/2024. El entrenador selecciona pesos y ajusta learning rate por la pérdida de esa validation. Es el mismo año que luego se trata como validación externa del fold. Por ejemplo, el encoder de F3 se selecciona usando todo 2023 antes de asignar escenarios de 2023.

Aunque no use etiquetas de retorno, la selección ya incorpora información del periodo externo. El clustering ajustado solo en train no elimina esa exposición del encoder.

Corrección mínima: reservar una validación interna cronológica dentro del periodo de entrenamiento de cada fold; seleccionar allí el encoder y congelarlo antes del primer día externo. Añadir una comprobación de fechas del checkpoint en los consumidores. Reentrenar representación y regenerar embeddings, catálogos, vecinos y matrices dependientes. Los especialistas base no usan escenarios; su regeneración se requiere por H1/H3, no por una dependencia directa del encoder.

### H3 — Censura y huecos consultados antes de resolver el episodio (alta)

Fuente: `src/simulator/episode_engine.py:78` y `:95`.

Se exige tener todo el horizonte antes de recorrer las velas; también se rechaza la operación si existe cualquier vela imputada en ese horizonte. Así se descarta un episodio que pudo haber terminado antes de agotar los datos o antes del hueco.

Caso reproducido: con una sola vela posterior que toca el objetivo, horizonte 1 devuelve resolved y horizonte 3 devuelve censored sin revisar ese objetivo. El escaneo previo de huecos introduce el mismo problema si el hueco está después del cierre.

Corrección mínima: recorrer el historial disponible en orden; resolver en el primer cierre válido; censurar únicamente si sigue abierto cuando faltan datos y detener por hueco cuando ese hueco se alcanza con la operación abierta. Añadir regresiones y regenerar resultados afectados.

### H4 — MAE/MFE incluyen precios posteriores al cierre (media-alta)

Fuente: `src/simulator/episode_engine.py:153` a `:180`.

Los extremos completos de la vela se acumulan antes de comprobar si la posición salió en su apertura. Caso reproducido: entrada 100, stop 95 y apertura siguiente en 90; se cierra a 90 por stop_gap. Si después la vela alcanza 120 y 50, el código registra MFE +4 R y MAE -10 R, aunque esos extremos son posteriores al cierre. La pérdida al cierre es -2 R; el máximo favorable observado antes era +0,2 R.

Corrección mínima: resolver gaps en apertura antes de añadir extremos del resto de la vela. Para cierres intravela, definir qué puede afirmarse con OHLC diario y qué requiere 4H; conservar la incertidumbre cuando el orden sigue sin conocerse. Añadir regresiones y actualizar diarios y diagnósticos.

### H5 — 2025 ya fue consultado históricamente (alta para validación confirmatoria)

Fuentes: `reports/baseline/baseline_results.md` (prueba 2024-05-26 a 2025-12-24), `reports/baseline/horizon_grid_3_90_report.md` (métricas test hasta 2025-12-31), `reports/experts/specialist_models_report.md` (OOS 2024-05 a 2025-12), `reports/representation/representation_report.md` (consulta BTC de septiembre de 2025).

No existe el registro `experiments/validation/final_test_v2_consumed.json`; eso solo demuestra ausencia de ese registro local. No demuestra que el periodo no se haya observado. Los informes históricos ya contienen métricas de 2025. No se afirma que V2 haya entrenado con 2025; sí que no puede llamarse periodo nunca consultado del proyecto.

Corrección mínima: documentar la exposición, revisar qué decisiones se tomaron tras observarla y definir un periodo confirmatorio realmente no consultado antes de ejecutar la versión congelada. La fecha concreta requiere comprobar disponibilidad y exposición; no se presupone que todo 2026 esté libre. No ampliar una prueba final automáticamente ni reinterpretar resultados históricos como confirmatorios.

### H6 — Entorno y reproducibilidad incompletos (bloqueo de ejecución local)

Fuentes: `requirements.txt`, ausencia de entorno local, salidas de los comandos anteriores y `scripts/train_representation_engine.py`.

La copia recibida tiene datos y modelos, pero no un entorno ejecutable configurado en el Python activo. requirements usa límites mínimos, no fija versiones exactas y tampoco declara pytest. El entrypoint del encoder no fija semillas de Python/numpy/PyTorch ni registra una configuración completa de ejecución reproducible; inicialización, dropout y barajado pueden variar.

Corrección mínima: preparar un entorno aislado con versiones compatibles, dependencias de prueba y versión de Python documentada; registrar semillas, parámetros, versiones y huellas de entradas/modelos. Ejecutar la suite y el preflight antes de regenerar artefactos. La evaluación no autoriza descargar o instalar herramientas y aquí no se hizo.

### H7 — Falta cerrar el contrato entre señales cortas y mercado Spot (pendiente de diseño)

Fuentes: `README.md:11`, replay y evaluación bidireccionales.

El mercado declarado es Binance Spot, pero los retornos de cartera incorporan cortos sintéticos. Eso puede servir como experimento direccional, pero no describe por sí mismo operaciones ejecutables de la cuenta Spot declarada.

Corrección mínima: declarar si el prototipo muestra pronósticos direccionales, simula solo largos/efectivo, o modela otro instrumento con sus restricciones y costos. Separar las métricas experimentales de cualquier resultado que se presente como ejecución Spot. No es necesario conectar una cuenta ni ejecutar operaciones para resolver este contrato.

### H8 — El caso LUNC no cubre el colapso que se pretende estudiar (limitación de datos)

Fuentes: `README.md` (caso Terra de mayo de 2022) y `reports/data_quality/dataset_v1_quality_report.md` (LUNCUSDT inicia 2022-09-09).

La serie disponible empieza después del colapso de mayo de 2022. Incluir el símbolo no demuestra haber evaluado ese episodio.

Corrección mínima: aportar una serie histórica adecuada con trazabilidad de la transición o limitar explícitamente la afirmación al periodo posterior disponible. No fusionar activos o periodos sin documentar cómo se mantiene la continuidad.

## Criterios de cierre por etapa

Las etapas corresponden a la hoja de ruta del módulo 10; los módulos 11–14 son transversales.

| Etapa / módulos | Evaluación actual | Trabajo necesario | Criterio verificable de cierre |
|---|---|---|---|
| 0. Entorno y protocolo | Bloqueo transversal | Resolver H5/H6; declarar alcance e instrumento de H7; congelar métricas y splits. | Instalación documentada y compatible; suite y preflight ejecutables; protocolo con fechas, activos, costos, semillas, criterios y exposición histórica. |
| 1. Datos / 01 | Base existente; revisar alcance histórico | Verificar manifiesto/hashes y auditoría; tratar huecos y activos excluidos; resolver H8; separar calidad de admisión operativa. | Inventario reproducible, procedencia y fechas verificadas, sin errores críticos; excepciones y cobertura de colapsos documentadas honestamente. |
| 2. Features y técnicas / 02, 05b | Implementadas; horizontes parcialmente sustentados | Verificar causalidad; conservar trazabilidad técnica-variable; decidir alcance de 7/14 y tratamiento exploratorio de 30/90. | Pruebas de causalidad y alineación aprobadas; baseline honesto; horizontes y reglas declarados antes de la nueva evaluación. |
| 2b. Simulador / 12 | Reabrir por H1/H3/H4 | Corregir retornos y recorrido causal; probar casos conocidos; definir política intravela, contrafactuales y unidades. | Casos de referencia pasan; R/costos/MAE/MFE reconciliados; episodios regenerados con versión y huella de configuración. |
| 2b. División y protección / 13 | Infraestructura existente; protocolo externo incompleto | Resolver H2/H5; separar fit, validación interna, calibración y evaluación externa; proteger todos los entrypoints. | Ninguna selección usa el periodo externo; reservas excluidas; evaluación independiente registrada y diseño congelado. |
| 2b. Diario y admisión / 14 | Bases construidas; integración parcial | Actualizar resultados tras replay; explicar 5 % sin vector por fold/horizonte; validar liquidez; integrar retrieval causal si se mantiene el compromiso. | Consultas sin fuga; política explícita de cobertura; admisión reproducible; análisis de errores y efecto del retrieval medidos. Un stop tocado no demuestra por sí solo que el stop era demasiado corto. |
| 3. Representación / 03, N1/N2 | Reabrir por H2 | Validación interna, semillas y nuevo entrenamiento; revisar advertencia de identidad y estabilidad. | Checkpoints congelados antes del periodo externo; reconstrucción y pruebas diagnósticas con criterios predefinidos; artefactos versionados. |
| 4. Escenarios / 04 | Catálogos presentes; evidencia condicionada | Regenerar con encoder corregido; revisar 5 estabilidades altas, 4 moderadas y 3 bajas; validar soporte OOD y datos usados en perfiles. | Catálogos admitidos por criterios previos; desconocidos/OOD conservan abstención; perfiles de futuro se usan solo como evaluación. |
| 5. Especialistas / 05 | Ejecutados; deben regenerarse tras corregir replay | Reentrenar; revisar cuatro modelos sin calibrador y ocho filas de métricas sin operaciones; evaluar por fold, activo, horizonte y régimen. | OOF temporal verificable; política para modelos sin calibración; probabilidades comparadas con baseline y resultados en R correctos con incertidumbre. |
| 6. Orquestador / 06 | A/C parcial; cero celdas factibles | Reconstruir matrices con resultados y escenarios corregidos; evaluar soporte y potencia; integrar contratos y probar abstención. | A/C auditables; decisiones integradas sin fuga y comparación contra baselines. Si no hay evidencia, cierre académico como abstención/hipótesis no confirmada; gating B requiere justificación adicional. |
| 7. Forecast / 07 | Prototipo probabilístico; sin mejora consistente | Nueva hipótesis, soporte de calibración, validación independiente y adaptador al orquestador. | Cuantiles/probabilidades coherentes y calibración evaluada fuera de selección; salida completa/parcial/abstención trazable; mejora solo si se demuestra. |
| 8. Evaluación integral / 08 | Exploratoria; necesita repetir resultados afectados | Recalcular tras H1–H5; mantener protocolo común de comparación; reportar variación, incertidumbre y resultados negativos. | Informe reproducible del sistema congelado, con baselines comparables, test independiente y afirmaciones proporcionales a la evidencia. |
| 9. Riesgo y backtest / 09 | Backtest mínimo | Valorización diaria de posiciones abiertas, riesgo por correlación/volatilidad, sensibilidad a costos y coherencia del instrumento. | P&L reconciliado; exposición y drawdown sobre equity total; límites y escenarios de costos comprobados sin seleccionar el más favorable. |
| 10. Dashboard y entrega | Panel agregado existente | Probar arranque; integrar consulta de activo, admisión, datos, escenarios, expertos, plan y forecast; mostrar abstención y procedencia; preparar demo. | Un flujo completo repetible desde datos disponibles hasta resultado explicable; demo/documentación consistente con los artefactos vigentes. |

## Qué ideas V2 siguen sin completarse

- Espera acotada y planes condicionales con revisiones aprendidas: el replay tiene mecanismos parciales, pero los playbooks actuales son fijos.
- Resolución con 4H: tener archivos 4H no equivale a usarlos para resolver el orden intravela. Incluso 4H puede dejar ambigüedad; debe persistir la regla definida para esos casos.
- Diario como aprendizaje: persistencia/retrieval no demuestran currículo de casos, ajuste del experto por vecinos ni mejora atribuible al uso de casos. La taxonomía automática actual es heurística; no usarla como causa comprobada de un fallo.
- Gating neuronal B y especialistas neuronales V3: pendientes. N3 contrastivo, N7 GRU/LSTM y N8 Transformer son extensiones condicionadas a demostrar aporte, no requisitos automáticos para cerrar el núcleo.
- Pronósticos a 30/90 días: los expertos se entrenaron a esos horizontes, pero el forecast y el comparador recientes se evaluaron en 7/14. No presentar cobertura completa de los cuatro horizontes.
- Ensayo día a día e integración end-to-end: pendientes; requieren versión congelada y protocolo válido.

## Orden de trabajo recomendado

1. Preparar el entorno y congelar alcance/protocolo: reproducibilidad, instrumento, horizontes y tratamiento de la exposición de 2025.
2. Corregir y verificar el simulador antes de generar nuevas métricas. Empezar con pruebas de regresión numéricas pequeñas.
3. Corregir la validación interna del encoder. Regenerar representación/escenarios por fold. Regenerar replay/especialistas/diarios por la rama afectada; después reconstruir matrices y evaluaciones.
4. Revisar los resultados corregidos. No asumir que desaparecerán los problemas de calibración o que aparecerán celdas factibles. No bajar umbrales para producir señales.
5. Completar riesgo e integrar el prototipo con abstención como resultado válido. Medir cualquier añadido mediante comparación predefinida.
6. Ejecutar la evaluación independiente acordada una vez congelado el diseño; preparar informe y demo. Si la hipótesis no se confirma, documentar ese resultado y sus límites.

## Diferencia entre cerrar el trabajo y demostrar superioridad

El trabajo académico puede cerrarse con objetivos, implementación reproducible, pruebas, experimentos correctos y una conclusión negativa bien sustentada. El estado `not_confirmed` es un resultado válido. Sin embargo, los errores de cálculo y la exposición temporal deben corregirse o delimitarse expresamente: no se sustituyen con una interfaz o una red más compleja.

Para cerrar toda la visión V2, las funciones comprometidas deben implementarse y probarse o quedar como extensiones explícitamente acordadas. La propuesta de priorizar 7/14 días y posponer redes experimentales es una recomendación de alcance, no una modificación ya aprobada.

## Documentación que debe reconciliarse

README afirma en su tabla que OOF V2 ya se ejecutó y en el bloque histórico dice que falta ejecutarlo; el resumen de arquitectura marca 07–09 pendientes pese a que existen incrementos mínimos. El módulo 13 conserva frases que niegan la existencia de un primer incremento del orquestador. Es necesario que la entrega señale una versión vigente y archive los resultados históricos sin mezclar sus protocolos.

## Límites de esta evaluación

No se pudo ejecutar la suite, el preflight, entrenamiento o interfaz por falta de dependencias en el Python activo. No se verificaron por red la fuente Binance ni condiciones de ejecución de un servicio; las observaciones son sobre código y archivos locales. No se accedió a cuentas ni se realizaron operaciones. No se auditaron exhaustivamente todas las fórmulas de indicadores ni cada ruta de descarga. Las métricas históricas citadas se conservan como resultados reportados y no se consideran revalidadas por esta revisión.
