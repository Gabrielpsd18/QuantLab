# Evaluación de políticas V2

## Conclusión

El ensemble de expertos calibrados no supera de forma consistente los baselines en
ninguna de las ocho celdas (F3/F4 × validation/reserved_validation × 7/14 días).
En todas ellas, el límite inferior del intervalo pareado del exceso diario medio
anualizado es negativo tanto frente al baseline largo rolling como frente a las
reglas de playbook. Por el criterio definido antes de ejecutar la evaluación,
el resultado es **not_confirmed**: no hay evidencia para avanzar a una revisión
confirmatoria ni para habilitar uso operativo.

La matriz A/C abrió cero operaciones: ninguna señal alcanzó una celda factible.
Esto concuerda con la matriz de decisión actual y no debe interpretarse como una
validación del modelo.

## Resultados del ensemble

Retorno total observado y diferencia en puntos porcentuales frente a cada
baseline. El baseline `buy_and_hold` del CSV es un largo rolling con entrada en
la apertura siguiente y salida al horizonte indicado; no es buy & hold clásico.

| Fold | Partición | Horizonte | Ensemble | Reglas disparadas | Largo rolling | Δ vs reglas | Δ vs largo |
|---|---|---:|---:|---:|---:|---:|---:|
| F3 | validation | 7d | 37.9% | 47.5% | 86.9% | -9.6 pp | -49.0 pp |
| F3 | reserved_validation | 7d | 41.6% | 46.9% | 70.3% | -5.3 pp | -28.7 pp |
| F4 | validation | 7d | 78.4% | 60.4% | 63.1% | +18.0 pp | +15.3 pp |
| F4 | reserved_validation | 7d | 15.6% | 18.3% | 24.0% | -2.7 pp | -8.4 pp |
| F3 | validation | 14d | 53.7% | 38.5% | 96.7% | +15.2 pp | -43.0 pp |
| F3 | reserved_validation | 14d | 36.0% | 46.8% | 64.3% | -10.8 pp | -28.3 pp |
| F4 | validation | 14d | 29.7% | 11.3% | 68.2% | +18.4 pp | -38.5 pp |
| F4 | reserved_validation | 14d | 8.1% | 6.6% | 23.3% | +1.5 pp | -15.2 pp |

Hay mejoras puntuales frente a reglas, y una frente al largo rolling en F4
validation a 7 días, pero no se replican entre folds, particiones y horizontes.
Los retornos observados por sí solos no bastan para declarar superioridad; los
intervalos pareados por bloques son amplios y sus límites inferiores permanecen
bajo cero en todas las celdas.

## Alcance y cautelas

- Se evaluaron F3/F4, validation/reserved_validation y horizontes de 7/14 días.
- La selección del experto usa únicamente folds anteriores `validation`; el fold
  objetivo y los activos reservados no participan en esa selección.
- Intervalos pareados mediante 1.000 réplicas bootstrap de bloques de 30 días.
  Los intervalos son del exceso diario medio anualizado, no del retorno compuesto.
- Se excluyeron resultados no resueltos/imputados y se aplicaron costos registrados.
- Tamaño nocional objetivo del 10% por activo y exposición bruta máxima del 100%
  al abrir posiciones. No hay liquidación forzada si las pérdidas elevan después
  la exposición sobre el límite.
- El drawdown es de equity realizada, no mark-to-market intratrade. No se modelan
  límites por correlación ni sensibilidad a costos.
- El test final de 2025 no se leyó ni se usó.

Los resultados completos por política están en [`v2_policy_comparison.csv`](./v2_policy_comparison.csv).
Para regenerar el CSV, ejecutar `python scripts/evaluate_v2_policies.py`; para
explorarlo, ejecutar `streamlit run apps/v2_evaluation_dashboard.py`.

## Siguiente decisión

La atribución por activo/régimen y las ablaciones de salida son diagnósticos
exploratorios; véanse
[`v2_policy_attribution.md`](./v2_policy_attribution.md) y
[`v2_exit_management_ablation.md`](./v2_exit_management_ablation.md) y
[`v2_portfolio_exit_ablation.md`](./v2_portfolio_exit_ablation.md). La
comparación a nivel de cartera vuelve a calcular solapamiento y capacidad, pero
sigue usando equity realizada y datos ya consultados. No avanzar aún a gating B
ni al Forecast Engine. Formular una hipótesis confirmatoria y validarla en datos
no consultados antes de reconsiderar esos módulos. El test final 2025 permanece
intacto.
