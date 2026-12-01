"""
Script de ejecución de la Fase 2: Motor de Características y Línea Base.
Plataforma de investigación QuantLab ML.

Ejecuta de extremo a extremo:
1. Extracción de características normalizadas (precio, tendencia, momentum, volatilidad, volumen, estructura).
2. Cálculo del contexto del activo (volatilidad a 90 días, correlación móvil con BTC, rango de volumen).
3. Cálculo de etiquetas de rendimiento futuro a 7d, 14d, 30d y 90d.
4. Consolidación del conjunto de datos en data/features/crypto/features_consolidated.csv.
5. Entrenamiento y evaluación de la línea base con purga temporal (60/20/20).
6. Evaluación OOS de la rejilla v2 3/5/7/10/14/21/30/45/60/90 días.
7. Generación de reportes en reports/baseline/.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.feature_engine.pipeline import FeaturePipeline
from src.feature_engine.baseline import run_baseline
from src.feature_engine.horizon_grid import run_horizon_grid


def main():
    print("=" * 70)
    print("QUANTLAB ML — FASE 2: MOTOR DE CARACTERÍSTICAS Y LÍNEA BASE")
    print("=" * 70)

    # 1. Flujo de características
    print("\n>>> ETAPA 1: COMPUTACIÓN Y CONSOLIDACIÓN DE CARACTERÍSTICAS")
    pipeline = FeaturePipeline()
    results, consolidated_df = pipeline.run_pipeline()

    # 2. Evaluación de Línea Base
    print("\n>>> ETAPA 2: ENTRENAMIENTO Y EVALUACIÓN DE LÍNEA BASE SIMPLE")
    features_path = pipeline.output_dir / "features_consolidated.csv"
    report_path = PROJECT_ROOT / "reports" / "baseline" / "baseline_results.md"

    baseline_res = run_baseline(
        features_path=features_path,
        report_path=report_path,
    )

    # 3. Confirmación OOS de horizontes y predicción de magnitud
    print("\n>>> ETAPA 3: EVALUACIÓN PURGADA DE LA REJILLA DE HORIZONTES 3–90 DÍAS")
    grid_result = run_horizon_grid(
        features_path=features_path,
        csv_path=PROJECT_ROOT / "reports" / "baseline" / "horizon_grid_3_90.csv",
        report_path=PROJECT_ROOT / "reports" / "baseline" / "horizon_grid_3_90_report.md",
    )
    print(f"Horizontes conservados por validación: {grid_result['selected_horizons']}")
    print(f"Informe de rejilla: {grid_result['report_path']}")

    print("\n" + "=" * 70)
    print("FASE 2 COMPLETADA CON ÉXITO")
    print(f"Total activos procesados: {len(results)}")
    print(f"Dataset consolidado: {features_path}")
    print(f"Reporte de línea base: {report_path}")
    print(f"Reporte de rejilla: {grid_result['report_path']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
