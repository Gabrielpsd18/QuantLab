"""
Script de ejecución de la Fase 3: Motor de Representación del Mercado.
Plataforma de investigación QuantLab ML.

Ejecuta de extremo a extremo, por cada escala temporal solicitada:
1. Preparación de secuencias deslizantes (30, 60 o 120 velas x características normalizadas).
2. Entrenamiento del autoencoder temporal (CNN1D/TCN) con detención temprana y reducción de LR.
3. Evaluación en varias particiones: entrenamiento, validación, prueba (temporal) y reserva (activos no vistos).
4. Extracción y persistencia de representaciones z_t (32 dimensiones).
5. Ejecución de la prueba de fuga de identidad del activo.
6. Generación de un informe independiente por escala en reports/representation/.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.feature_engine.labels import HORIZON_WINDOWS
from src.representation_engine.dataset import prepare_sliding_windows
from src.representation_engine.models import TemporalAutoencoder
from src.representation_engine.trainer import RepresentationTrainer
from src.representation_engine.embeddings import EmbeddingExtractor
from src.representation_engine.validation import validate_identity_leakage, find_nearest_neighbors
from src.data_engine.reserved_assets import load_reserved_assets
from src.validation.splits import DEFAULT_WALK_FORWARD_FOLDS


def train_scale(
    window_size,
    holdout_assets,
    fold_id,
    train_end_date,
    val_end_date,
    output_root,
    seed,
):
    print("=" * 70)
    print(f"QUANTLAB ML — FASE 3: REPRESENTACIÓN (VENTANA {window_size})")
    print("=" * 70)

    features_dir = PROJECT_ROOT / "data" / "features" / "crypto"
    reports_dir = output_root / "reports" / "representation" / f"fold_{fold_id}"
    reports_dir.mkdir(parents=True, exist_ok=True)
    print(f"Activos reservados según manifiesto v2: {', '.join(holdout_assets)}")

    # 1. Preparar ventanas deslizantes con escalado ajustado exclusivamente en train.
    print("\n>>> ETAPA 1: GENERACIÓN DE SECUENCIAS DESLIZANTES MULTIACTIVO")
    datasets = prepare_sliding_windows(
        features_dir=features_dir,
        window_size=window_size,
        train_end_date=train_end_date,
        val_end_date=val_end_date,
        holdout_assets=holdout_assets,
        selection_days=180,
    )
    if any(not len(datasets[part]) for part in ("train", "selection", "val")):
        raise ValueError(f"W={window_size}: se requieren ventanas en fit, selección interna y validación externa.")

    scale_dir = (
        output_root / "experiments" / "representation_engine"
        / f"fold_{fold_id}" / f"window_{window_size}"
    )
    embeddings_dir = (
        output_root / "data" / "scenarios" / "embeddings"
        / f"fold_{fold_id}" / f"window_{window_size}"
    )
    scale_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        scale_dir / "scaler.npz",
        mean=datasets["scaler_mean"],
        std=datasets["scaler_std"],
        feature_cols=np.asarray(datasets["feature_cols"]),
    )
    metadata = {
        "window_size": window_size,
        "fold_id": fold_id,
        "horizons_days": datasets["horizons"],
        "minimum_history_days": datasets["minimum_history_days"],
        "train_end_date": train_end_date,
        "fit_end_date": datasets["fit_end_date"],
        "selection_end_date": train_end_date,
        "validation_end_date": val_end_date,
        "seed": seed,
        "reserved_assets": holdout_assets,
        "feature_cols": datasets["feature_cols"],
    }
    (scale_dir / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    num_features = len(datasets["feature_cols"])
    latent_dim = 32

    # 2. Inicializar modelo
    print(f"\n>>> ETAPA 2: INICIALIZACIÓN DEL AUTOENCODER TEMPORAL (F={num_features}, dimensión latente={latent_dim})")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = TemporalAutoencoder(
        num_features=num_features,
        latent_dim=latent_dim,
        dropout=0.2,
        window_size=window_size,
    )

    # 3. Entrenar
    print("\n>>> ETAPA 3: ENTRENAMIENTO Y OPTIMIZACIÓN (PÉRDIDA SMOOTH L1 / ADAMW)")
    trainer = RepresentationTrainer(
        model=model,
        device="cpu",
        learning_rate=1e-3,
        weight_decay=1e-4,
        checkpoint_dir=scale_dir,
    )

    history = trainer.fit(
        train_dataset=datasets["train"],
        val_dataset=datasets["selection"],
        epochs=15,
        batch_size=128,
        patience=4,
        checkpoint_metadata=metadata,
    )

    # 4. Extraer embeddings
    print("\n>>> ETAPA 4: EXTRACCIÓN Y PERSISTENCIA DE EMBEDDINGS LATENTES")
    extractor = EmbeddingExtractor(
        model=model,
        device="cpu",
        output_dir=embeddings_dir,
    )
    df_embeddings = extractor.extract_and_save_all(datasets)
    (embeddings_dir / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 5. Validación y prueba de fuga de identidad
    print("\n>>> ETAPA 5: PRUEBA DE FUGA DE IDENTIDAD Y COHERENCIA DE VECINOS")
    if df_embeddings.empty:
        raise ValueError(f"W={window_size}: no se generaron embeddings para validar.")
    train_embeddings = df_embeddings[df_embeddings["partition"] == "train"].copy()
    validation_embeddings = df_embeddings[df_embeddings["partition"] == "val"].copy()
    if train_embeddings.empty or validation_embeddings.empty:
        raise ValueError(f"W={window_size}: train y validation deben tener embeddings.")
    leakage_metrics = validate_identity_leakage(train_embeddings)
    print(f"  Total símbolos evaluados: {leakage_metrics['n_symbols_evaluated']}")
    print(f"  Precisión de azar teórico: {leakage_metrics['random_guess_accuracy']*100:.2f}%")
    print(f"  Precisión del clasificador sobre z_t: {leakage_metrics['classifier_eval_accuracy']*100:.2f}%")
    print(f"  Estado de Fuga de Identidad: {leakage_metrics['leakage_status']}")

    # Muestra de vecinos más cercanos para una ventana de BTC
    btc_rows = validation_embeddings[validation_embeddings["symbol"] == "BTCUSDT"]
    sample_row = btc_rows.iloc[-1] if not btc_rows.empty else validation_embeddings.iloc[-1]
    query_row = sample_row.to_frame().T
    neighbor_source = pd.concat([train_embeddings, query_row], ignore_index=True)
    neighbors = find_nearest_neighbors(
        neighbor_source,
        query_idx=len(neighbor_source) - 1,
        n_neighbors=min(5, len(train_embeddings)),
    )
    print(f"\n  Vecinos más cercanos en el espacio latente para {sample_row['symbol']} ({sample_row['date']}):")
    for _, n_row in neighbors.iterrows():
        print(f"    -> {n_row['neighbor_symbol']} ({n_row['neighbor_date']}) - Similitud: {n_row['similarity']:.4f}")

    # 6. Generar informe formal en Markdown
    report_file = reports_dir / f"representation_window_{window_size}.md"
    report_lines = [
        "# QuantLab ML — Informe del motor de representación del mercado (Fase 3)",
        "",
        "> Evaluación de la compresión temporal (autoencoder CNN1D/TCN), generalización entre activos y prueba de fuga de identidad.",
        "",
        "## 1. Parámetros del modelo y espacio latente",
        "",
        f"- **Longitud de la ventana temporal:** {window_size} velas diarias",
        f"- **Horizontes asociados:** {', '.join(f'{h}d' for h in datasets['horizons']) or 'ninguno'}",
        f"- **Historial mínimo requerido:** {datasets['minimum_history_days']} días",
        f"- **Variables de entrada normalizadas:** {num_features}",
        f"- **Dimensión de la representación latente ($z_t$):** {latent_dim}",
        f"- **Activos reservados (manifiesto v2):** {', '.join(holdout_assets)}",
        f"- **Ventanas de entrenamiento:** {len(datasets['train']):,}",
        f"- **Ventanas de selección interna:** {len(datasets['selection']):,}",
        f"- **Ventanas de validación externa:** {len(datasets['val']):,}",
        f"- **Ventanas de activos no vistos (reserva):** {len(datasets['holdout']):,}",
        "",
        "---",
        "",
        "## 2. Métricas de reconstrucción (pérdida Smooth L1)",
        "",
        f"| Conjunto | Ventanas | Error de reconstrucción (pérdida) |",
        f"|---|---|---|",
        f"| **Entrenamiento** | {len(datasets['train']):,} | {history['train_loss'][-1]:.5f} |",
        f"| **Selección interna** | {len(datasets['selection']):,} | {min(history['val_loss']):.5f} |",
        f"| **Validación externa** | {len(datasets['val']):,} | No usada para elegir pesos |",
        f"| **Reserva (activos nunca vistos)** | {len(datasets['holdout']):,} | Diferida para el protocolo de evaluación |",
        "",
        "> [!NOTE]",
        f"> Ajuste hasta {datasets['fit_end_date']}. Selección interna hasta {train_end_date}. La validación externa llega hasta {val_end_date}.",
        "",
        "---",
        "",
        "## 3. Prueba de fuga de identidad del activo",
        "",
        f"- **Número de activos evaluados:** {leakage_metrics['n_symbols_evaluated']}",
        f"- **Precisión de azar teórico:** {leakage_metrics['random_guess_accuracy']*100:.2f}%",
        f"- **Exactitud del clasificador en train temporal:** {leakage_metrics['classifier_eval_accuracy']*100:.2f}%",
        f"- **Diagnóstico de fuga:** **{leakage_metrics['leakage_status']}**",
        "",
        "> [!TIP]",
        "> La prueba de identidad es diagnóstica; su resultado no demuestra por sí solo generalización a monedas no observadas.",
        "",
        "---",
        "",
        "## 4. Ejemplos de vecinos más cercanos en el espacio latente",
        "",
        f"Consulta de referencia: **{sample_row['symbol']}** ({sample_row['date']})",
        "",
        "| Activo vecino | Fecha del escenario | Similitud coseno | Distancia |",
        "|---|---|---|---|",
    ]

    for _, n_row in neighbors.iterrows():
        report_lines.append(
            f"| **{n_row['neighbor_symbol']}** | {n_row['neighbor_date']} | {n_row['similarity']:.4f} | {n_row['cosine_distance']:.4f} |"
        )

    report_lines.extend([
        "",
        "---",
        "*Informe generado automáticamente por el motor de representación de QuantLab ML.*",
    ])

    report_file.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\n[OK] Informe guardado en: {report_file}")

    print("\n" + "=" * 70)
    print(f"REPRESENTACIÓN W={window_size} COMPLETADA")
    print(f"Embeddings guardados en: {embeddings_dir / 'market_embeddings.csv'}")
    print(f"Checkpoint del modelo: {trainer.best_checkpoint_path}")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entrena un autoencoder por escala temporal.")
    parser.add_argument(
        "--window-sizes",
        nargs="+",
        type=int,
        choices=sorted(set(HORIZON_WINDOWS.values())),
        default=sorted(set(HORIZON_WINDOWS.values())),
        help="Ventanas V2 a entrenar (predeterminado: 30 60 120).",
    )
    parser.add_argument(
        "--fold-id",
        default="F1",
        help="Identificador versionado del pliegue; cada ejecución guarda artefactos independientes.",
    )
    parser.add_argument("--train-end-date")
    parser.add_argument("--validation-end-date")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "experiments" / "v2_corrected")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    fold = next((f for f in DEFAULT_WALK_FORWARD_FOLDS if f.fold_id == args.fold_id), None)
    if fold is None:
        parser.error("--fold-id debe ser un pliegue registrado F1–F4")
    if args.train_end_date not in (None, fold.train_end) or args.validation_end_date not in (None, fold.validation_end):
        parser.error("Las fechas deben coincidir con el calendario del pliegue")
    reserved_assets = load_reserved_assets()
    for selected_window_size in args.window_sizes:
        train_scale(
            selected_window_size,
            reserved_assets,
            args.fold_id,
            fold.train_end,
            fold.validation_end,
            args.output_root,
            args.seed,
        )
