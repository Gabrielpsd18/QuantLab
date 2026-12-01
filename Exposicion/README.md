# Material para “Acerca de”

Esta carpeta prepara el contenido de una presentación vertical, formal y desplazable para la sección **Acerca de** de QuantLab ML. Los cuatro archivos numerados son los cuatro bloques de la presentación: deben mostrarse en este orden y separarse visualmente con una línea horizontal (`---`).

## Orden y reparto

| Bloque | Archivo | Expositor | Tiempo orientativo |
|---|---|---:|---:|
| 1. Proyecto y arquitectura | [01_proyecto_y_arquitectura.md](./01_proyecto_y_arquitectura.md) | 1 | 3 min |
| 2. Datos y escenarios | [02_datos_y_escenarios.md](./02_datos_y_escenarios.md) | 2 | 3 min |
| 3. Especialistas y orquestador | [03_especialistas_y_orquestador.md](./03_especialistas_y_orquestador.md) | 3 y 4 | 5–6 min |
| 4. Conclusiones, ética y app | [04_conclusiones_etica_y_app.md](./04_conclusiones_etica_y_app.md) | 5 | 2 min |

La tercera parte se comparte entre dos personas sin crear una quinta sección visual: el expositor 3 explica especialistas y selección de escenarios; el expositor 4 explica el orquestador neuronal, la cartera experimental y el estado de validación.

## Criterio de ensamblaje

- Conservar cuatro bloques y tres separadores `---`; cada bloque debe ocupar una pantalla/etapa reconocible al desplazarse.
- Usar los diagramas Mermaid de estos archivos como especificaciones visuales. Antes de llevarlos a Streamlit, convertirlos en diagramas SVG o en una visualización compatible con la versión instalada; no asumir que Streamlit renderiza Mermaid de forma nativa.
- Mantener en pantalla solo la idea, el esquema y los datos imprescindibles. El texto bajo **Guion oral** es apoyo para el equipo, no texto que deba copiarse completo en la interfaz.
- Mostrar los resultados históricos solo con su periodo, método y advertencia visible. No llamarlos resultados en vivo, rentabilidad esperada ni prueba de que el sistema sea seguro para operar.
- La eliminación/ocultamiento de las páginas de Laboratorio pertenece a una tarea posterior de navegación. En la app actual todavía existen esas páginas; este material no las cambia.

## Fuentes de trabajo

- Hipótesis y problema: [Fundamento_Idea.md](./Fundamento_Idea.md).
- Datos, variables, representación y escenarios: [01_data_engine.md](../Reformulacion/v3/01_data_engine.md), [02_feature_engine.md](../Reformulacion/v3/02_feature_engine.md), [03_representation_engine.md](../Reformulacion/v3/03_representation_engine.md) y [04_scenario_engine.md](../Reformulacion/v3/04_scenario_engine.md).
- Expertos, meta-modelo, evaluación y hoja de ruta: [05_specialist_models.md](../Reformulacion/v3/05_specialist_models.md), [06_meta_model.md](../Reformulacion/v3/06_meta_model.md), [08_evaluacion_validacion.md](../Reformulacion/v3/08_evaluacion_validacion.md), [10_roadmap_repositorio.md](../Reformulacion/v3/10_roadmap_repositorio.md) y [11_redes_neuronales.md](../Reformulacion/v3/11_redes_neuronales.md).
- Implementación del replay neuronal: [temporal_neural_orchestrator.py](../src/meta_model/temporal_neural_orchestrator.py) y [evaluate_temporal_neural_orchestrator.py](../scripts/evaluate_temporal_neural_orchestrator.py).
- Resultados y estados: [temporal_neural_orchestrator_walkforward.json](../reports/validation/temporal_neural_orchestrator_walkforward.json), [decision.json](../reports/validation/e10/decision.json) e [informe integrado de V3](../reports/validation/integrated_20261125T002006461907/report.json).

**Regla editorial:** cuando una idea aparezca como diseño en la documentación pero no como capacidad validada, describirla como diseño, experimento o pendiente. No presentarla como una función ya aprobada.
