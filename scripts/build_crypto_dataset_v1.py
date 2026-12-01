"""Flujo principal de ejecución de la Fase 1: motor de datos cripto.

Ejecuta de extremo a extremo:
1. Descarga de datos históricos desde Binance Spot (universo principal + casos de supervivencia).
2. Unificación de Polygon (MATIC → POL).
3. Normalización y calendario uniforme UTC (conjunto de datos v1.0: 2018-01-01 a 2025-12-31).
4. Validación exhaustiva de calidad matemática y detección de anomalías.
5. Generación de informes de inventario y calidad.
"""

import sys
from pathlib import Path

# Agregar raíz del proyecto al sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_engine.collectors.binance_collector import BinanceDataCollector
from src.data_engine.processors.series_processor import CryptoSeriesProcessor
from src.data_engine.validators.quality_validator import CryptoQualityValidator
from src.data_engine.validators.coin_admission import CoinAdmissionReporter


def run_phase_1_pipeline():
    print("=" * 70)
    print("QUANTLAB ML — FASE 1: MOTOR DE DATOS CRIPTO (DATASET v1.0)")
    print("=" * 70)

    # 1. Descarga
    print("\n>>> ETAPA 1: DESCARGA DE HISTORIALES CRIPTO DESDE BINANCE SPOT")
    collector = BinanceDataCollector(max_cutoff_date="2025-12-31 23:59:59")
    collector.download_all(interval="1d")
    collector.download_all(interval="4h")

    # 2. Procesamiento y calendario uniforme
    print("\n>>> ETAPA 2: PROCESAMIENTO, UNIFICACIÓN DE TICKERS Y CALENDARIO UTC")
    processor = CryptoSeriesProcessor(
        v1_start_date="2018-01-01",
        cutoff_date="2025-12-31",
    )
    _, daily_inventory = processor.process_all()
    _, intraday_inventory = processor.process_intraday_all()

    # 3. Validación y auditoría de calidad
    print("\n>>> ETAPA 3: AUDITORÍA DE CALIDAD Y GENERACIÓN DE REPORTES")
    validator = CryptoQualityValidator()
    results = validator.validate_all(interval="1d")
    intraday_results = validator.validate_all(interval="4h")

    print("\n>>> ETAPA 4: INFORMES DE HISTORIAL, CALIDAD Y LIQUIDEZ")
    admission_reporter = CoinAdmissionReporter(processed_dir=processor.processed_dir)
    admission_reports = []
    for metadata in daily_inventory:
        symbol = metadata["symbol"]
        report_path = admission_reporter.write_report(symbol)
        admission_reports.append(report_path)

    print("\n" + "=" * 70)
    print("FASE 1 COMPLETADA CON ÉXITO")
    print(f"Total activos en Dataset v1.0: {len(results)}")
    print(f"Total activos con datos 4H procesados: {len(intraday_results)}")
    print(f"Informes de admisión generados: {len(admission_reports)}")
    print("Ubicación de datos procesados: data/processed/crypto/")
    print("Ubicación de informes de calidad: reports/data_quality/")
    print("Ubicación de informes de admisión: reports/data_quality/coin_admission/")
    print("=" * 70)


if __name__ == "__main__":
    run_phase_1_pipeline()
