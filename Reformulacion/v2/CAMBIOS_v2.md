# Cambios de v1 a v2

## Nuevos módulos
| Módulo | Contenido |
|---|---|
| `12_episodios_y_simulador.md` | Episodio de cuatro fases, plan condicional, corte causal, replay día a día, "pedir un día más" con tope, orden intra-vela, ejecución, contrafactuales, etapas de aprendizaje, punto de equilibrio $p^*$ |
| `13_division_de_datos_y_validacion.md` | Fechas globales + walk-forward + monedas reservadas, purga por replay, calendario anidado expertos→orquestador, modo prueba vs uso real, ensayo en vivo, estadística por bloques |
| `14_diario_de_casos_y_admision.md` | Diario de casos reales indexados (esquema, taxonomía de errores, currículo, retrieval, anti-fuga) y admisión de monedas del usuario |

## Cambios en módulos existentes
| Módulo | Cambio |
|---|---|
| `QuantLab_ML.md` | Reescrito: horizontes 7/14/30/90, ventanas por escala, episodio, división de datos, admisión, advertencias actualizadas |
| `01_data_engine` | Admisión de monedas y uso de 4H para resolver el orden intra-vela |
| `03_representation_engine` | Ventanas 30/60/120 por escala |
| `04_scenario_engine` | Bibliotecas por escala; horizontes 7/14/30/90; biblioteca ajustada solo con train |
| `05_specialist_models` | Corte causal (ven la estructura, no los resultados del clúster); aprendizaje por episodios; contrato con plan condicional y espera |
| `06_meta_model` | Entrenamiento con salidas OOF y calendario anidado; simulador para calibrar umbrales y tamaño; sin optimizar ganancia directamente |
| `07_forecast_engine` | Horizontes 7/14/30/90, rejilla de confirmación, magnitud esperada, umbral lateral escalado por σ·√h |
| `08_evaluacion_validacion` | Separación sustituida por el protocolo del módulo 13; métricas en R |
| `09_riesgo_backtesting_visualizacion` | Motor de replay, orden intra-vela, ensayo en vivo, dibujo del plan |
| `10_roadmap_repositorio` | Etapa 2b (simulador y división), carpetas `simulator/` y `validation/` |
| `11_redes_neuronales` | Ventanas por escala, horizontes, etapas de aprendizaje por episodios, separación de datos |

## Sin cambios sustanciales
`02_feature_engine` (solo ventana mínima), `05b_catalogo_tecnicas_trading`.

## Decisiones tentativas a validar con datos
- Horizontes 7/14/30/90 (rejilla 3–90 d).
- Fechas de los pliegues y del calendario anidado.
- Número y selección de monedas reservadas (~5 de 25).
- Umbrales de admisión de monedas.
- Regla de caso peor intra-vela (hasta resolver con 4H).
