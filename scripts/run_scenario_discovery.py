"""
Script de ejecución de la Fase 4: Motor de Descubrimiento de Escenarios (Scenario Discovery Engine).
Plataforma de investigación cuantitativa QuantLab ML.

Ejecuta el pipeline completo de descubrimiento, validación y catalogación:
1. Carga de representaciones z_t (59,497 ventanas x 32 dimensiones) y características de mercado.
2. Ajuste sin sesgo de anticipación del agrupador (PCA + HDBSCAN + GMM) estrictamente en 'train'.
3. Calibración y diagnóstico del detector fuera de distribución (OOD - Estructura Desconocida).
4. Evaluación de estabilidad entre semillas y particiones bootstrap (Adjusted Rand Index).
5. Perfilado estructural, purga temporal de 90 días y contraste OOS para 7d, 14d, 30d y 90d.
6. Construcción y persistencia de la Biblioteca de Escenarios (JSON y YAML).
7. Generación del informe oficial en reports/scenarios/scenario_discovery_report.md.
"""

import argparse
import json
import re
import sys
from pathlib import Path
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.scenario_engine.clustering import ScenarioClusterer
from src.scenario_engine.ood import OODDetector
from src.scenario_engine.scenario_analysis import (
    ScenarioAnalyzer,
    benjamini_hochberg,
    purge_overlapping_episodes,
)
from src.scenario_engine.scenario_registry import ScenarioRegistry
from src.feature_engine.labels import HORIZONS, HORIZON_LABELS, MAX_HORIZON_DAYS


def _select_retrieval_query(df_merged, validation_start, validation_end):
    dates = pd.to_datetime(df_merged["date"], utc=True)
    evaluation_rows = df_merged[
        df_merged["partition"].isin(("val", "holdout"))
        & (dates >= validation_start)
        & (dates <= validation_end)
    ]
    if evaluation_rows.empty:
        raise ValueError("No hay ventanas de validación/reserva en el periodo configurado.")
    btc_rows = evaluation_rows[evaluation_rows["symbol"] == "BTCUSDT"]
    query_rows = btc_rows if not btc_rows.empty else evaluation_rows
    return query_rows.sort_values(["date", "symbol"]).iloc[-1]


def main():
    parser = argparse.ArgumentParser(description="Descubre escenarios para una escala temporal.")
    parser.add_argument(
        "--window-size",
        type=int,
        choices=(30, 60, 120),
        default=60,
        help="Escala del embedding que se analizará (predeterminado: 60).",
    )
    parser.add_argument("--fold-id", default="F1")
    parser.add_argument("--train-end-date", default="2020-12-31")
    parser.add_argument("--validation-start-date", default="2021-01-01")
    parser.add_argument("--validation-end-date", default="2021-12-31")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "experiments" / "v2_corrected")
    args = parser.parse_args()
    window_size = args.window_size
    fold_id = args.fold_id
    if not re.fullmatch(r"[A-Za-z0-9_-]+", fold_id):
        parser.error("--fold-id solo puede contener letras, números, guion y guion bajo")
    try:
        train_end = pd.Timestamp(args.train_end_date, tz="UTC")
        val_start = pd.Timestamp(args.validation_start_date, tz="UTC")
        val_end = pd.Timestamp(args.validation_end_date, tz="UTC")
    except (TypeError, ValueError) as exc:
        parser.error(f"Fechas de pliegue inválidas: {exc}")
    if not train_end < val_start <= val_end:
        parser.error("Se requiere train-end < validation-start <= validation-end")
    start_time = time.time()
    print("=" * 75)
    print("QUANTLAB ML — FASE 4: MOTOR DE DESCUBRIMIENTO DE ESCENARIOS")
    print("=" * 75)

    scale_name = f"window_{window_size}"
    embeddings_path = (
        args.output_root / "data" / "scenarios" / "embeddings"
        / f"fold_{fold_id}" / scale_name / "market_embeddings.csv"
    )
    features_path = PROJECT_ROOT / "data" / "features" / "crypto" / "features_consolidated.csv"
    scenarios_dir = args.output_root / "data" / "scenarios" / f"fold_{fold_id}" / scale_name
    reports_dir = args.output_root / "reports" / "scenarios" / f"fold_{fold_id}" / scale_name
    metadata = json.loads(embeddings_path.with_name("training_metadata.json").read_text(encoding="utf-8"))
    if (
        metadata["fold_id"] != fold_id
        or metadata["window_size"] != window_size
        or metadata["train_end_date"] != args.train_end_date
        or metadata["validation_end_date"] != args.validation_end_date
        or not pd.Timestamp(metadata["fit_end_date"], tz="UTC")
        < pd.Timestamp(metadata["selection_end_date"], tz="UTC") <= train_end
    ):
        raise ValueError("El encoder debe usar selección interna anterior al periodo externo del pliegue")
    scenarios_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Cargar embeddings y características
    print("\n>>> PASO 1: CARGA DE REPRESENTACIONES LATENTES Y DATOS DE MERCADO")
    print(f"  Cargando embeddings desde: {embeddings_path}")
    df_emb = pd.read_csv(embeddings_path)
    print(f"  Embeddings cargados: {df_emb.shape[0]:,} ventanas x {df_emb.shape[1]} columnas")

    print(f"  Cargando variables técnicas y targets desde: {features_path}")
    df_feat = pd.read_csv(features_path)

    # Columnas relevantes de características para perfilado estructural
    structural_feature_cols = [
        "dist_to_sma_20", "dist_to_sma_50", "dist_to_sma_200",
        "adx_14", "macd_line", "macd_histogram",
        "rsi_14", "roc_10", "stoch_k_14",
        "atr_relative", "volatility_ratio_20", "bollinger_bandwidth", "bollinger_squeeze",
        "volume_relative_20", "taker_buy_ratio", "obv_zscore_60",
        "donchian_width_20", "range_compression_20", "sr_dist_support", "sr_dist_resistance"
    ]
    target_cols = [
        *(f"fwd_return_{horizon}d" for horizon in HORIZONS),
        *(f"fwd_class_{horizon}d" for horizon in HORIZONS),
    ]

    cols_to_merge = ["date", "symbol"] + [c for c in structural_feature_cols + target_cols if c in df_feat.columns]
    df_feat_sub = df_feat[cols_to_merge].drop_duplicates(subset=["date", "symbol"])

    df_merged = pd.merge(df_emb, df_feat_sub, on=["date", "symbol"], how="inner")
    print(f"  Dataset consolidado: {df_merged.shape[0]:,} ventanas alineadas")

    emb_cols = [c for c in df_merged.columns if c.startswith("emb_")]
    z_all = df_merged[emb_cols].values.astype(np.float32)

    train_mask = df_merged["partition"].eq("train").to_numpy()
    if (pd.to_datetime(df_merged.loc[train_mask, "date"], utc=True) > train_end).any():
        raise ValueError("Los embeddings de entrenamiento exceden el corte del pliegue")
    z_train = z_all[train_mask]
    print(f"  Partición train para ajuste sin fuga: {len(z_train):,} ventanas")

    # 2. Ajuste del agrupador de escenarios (PCA + HDBSCAN + GMM)
    print("\n>>> PASO 2: AJUSTE DEL AGRUPADOR (PCA + HDBSCAN + GMM) EN PARTICIÓN DE ENTRENAMIENTO")
    clusterer = ScenarioClusterer(
        min_cluster_size=300,
        min_samples=40,
        pca_components=14,
        n_clusters_gmm=6,  # 6 escenarios representativos para interpretabilidad y suficiencia muestral
        random_state=42,
    )
    clusterer.fit(z_train)
    n_scenarios = len(clusterer.cluster_ids_)
    print(f"  Escenarios descubiertos y modelados: {n_scenarios}")

    # 3. Evaluación de estabilidad del agrupamiento
    print("\n>>> PASO 3: EVALUACIÓN DE ESTABILIDAD DEL CLUSTERING (BOOTSTRAP Y ARI)")
    stability_metrics = clusterer.evaluate_stability(z_train, n_bootstraps=5, subsample_ratio=0.8)
    print(f"  Adjusted Rand Index (ARI) medio: {stability_metrics['mean_ari']:.4f} (± {stability_metrics['std_ari']:.4f})")
    print(f"  Estado de estabilidad: {stability_metrics['stability_status']}")

    # 4. Calibración y diagnóstico de fuera de distribución (OOD)
    print("\n>>> PASO 4: CALIBRACIÓN Y DIAGNÓSTICO FUERA DE DISTRIBUCIÓN (OOD)")
    ood_detector = OODDetector(
        clusterer=clusterer,
        density_quantile=0.04,
        dist_percentile=96.0,
        dist_multiplier=1.25,
    )
    ood_detector.fit(z_train)

    ood_df = ood_detector.score_ood(z_all)
    df_merged = pd.concat([df_merged, ood_df], axis=1)

    embedding_dates = pd.to_datetime(df_merged["date"], utc=True)
    report_mask = (
        (df_merged["partition"].eq("train") & (embedding_dates <= train_end))
        | (
            df_merged["partition"].isin(("val", "holdout"))
            & (embedding_dates >= val_start)
            & (embedding_dates <= val_end)
        )
    )
    report_rows = df_merged.loc[report_mask]
    pct_ood = (report_rows["is_ood"].sum() / len(report_rows)) * 100 if len(report_rows) else 0.0
    print(f"  Umbral de densidad (log-likelihood): {ood_detector.density_threshold_:.2f}")
    print(f"  Umbral de distancia latente: {ood_detector.distance_threshold_:.4f}")
    print(f"  Ventanas identificadas como 'estructura desconocida' (OOD): {df_merged['is_ood'].sum():,} ({pct_ood:.2f}%)")

    # 5. Perfilado de escenarios, purga temporal y validación estadística OOS
    print("\n>>> PASO 5: PERFILADO ESTRUCTURAL, PURGA TEMPORAL Y VALIDACIÓN OOS")
    analyzer = ScenarioAnalyzer(
        min_independent_episodes=30,
        significance_alpha=0.05,
        embargo_days=MAX_HORIZON_DAYS,
    )

    df_train = df_merged[df_merged["partition"] == "train"].copy()
    if df_train.empty:
        raise ValueError(f"No hay observaciones train para la escala W={window_size}.")
    unconditional_means = {
        col: float(df_train[col].mean())
        for col in structural_feature_cols if col in df_merged.columns
    }

    registry = ScenarioRegistry(version="v2.0")
    scenario_profiles = []

    for s_id in clusterer.cluster_ids_:
        profile = analyzer.profile_scenario(
            df_all=df_merged,
            scenario_id=s_id,
            feature_cols=structural_feature_cols,
            unconditional_means=unconditional_means,
            oos_partitions=("val", "holdout"),
            training_data=df_train,
            outcome_cutoff_date=args.train_end_date,
            oos_start_date=args.validation_start_date,
            oos_end_date=args.validation_end_date,
        )
        scenario_profiles.append(profile)

        # Mapear nombre interpretado en el DataFrame
        df_merged.loc[df_merged["primary_scenario"] == s_id, "scenario_name"] = profile["nombre_interpretado"]

        # Registrar en la biblioteca
        registry.register_scenario(
            scenario_id=profile["scenario_id"],
            nombre_interpretado=profile["nombre_interpretado"],
            embedding_centroide=clusterer.centroids_[s_id],
            duracion_media_velas=profile["duracion_media_velas"],
            activos_donde_aparece=profile["distribucion_activos"],
            frecuencia_historica=profile["frecuencia_historica"],
            resultados_posteriores=profile["resultados_posteriores"],
            estabilidad_entre_versiones=stability_metrics["mean_ari"],
            es_valido_oos=profile["es_valido_oos"],
            metadata={
                "episodios_independientes_totales": profile["episodios_independientes_totales"],
                "episodios_independientes_oos": profile["episodios_independientes_oos"],
                "p_valor_diferencia_oos_14d": profile["p_valor_diferencia_oos_14d"],
                "total_observaciones": profile["total_observaciones"],
            },
        )

        val_tag = "candidato OOS (pendiente FDR)" if profile["es_valido_oos"] else "sin evidencia OOS"
        print(f"  [Escenario {s_id:02d}] {profile['nombre_interpretado']}")
        print(f"      Frecuencia: {profile['frecuencia_historica']*100:.2f}% | Episodios OOS: {profile['episodios_independientes_oos']} | {val_tag}")

    adjusted_p_values = benjamini_hochberg(
        [profile["p_valor_diferencia_oos_14d"] for profile in scenario_profiles]
    )
    for profile, adjusted_p in zip(scenario_profiles, adjusted_p_values):
        profile["p_valor_ajustado_oos_14d"] = float(adjusted_p)
        profile["es_valido_oos"] = bool(
            profile["episodios_independientes_oos"] >= analyzer.min_independent_episodes
            and adjusted_p < analyzer.significance_alpha
            and profile.get("activos_presentes", 0) >= 3
        )
        scenario_record = registry.scenarios[profile["scenario_id"]]
        scenario_record["es_valido_oos"] = profile["es_valido_oos"]
        scenario_record["metadata"]["p_valor_ajustado_oos_14d"] = float(adjusted_p)

    df_merged.loc[df_merged["is_ood"], "scenario_name"] = "Estructura Desconocida (OOD)"

    # 6. Guardar registros y dataset catalogado
    print("\n>>> PASO 6: PERSISTENCIA DE ARTEFACTOS Y BIBLIOTECA DE ESCENARIOS")
    registry_json_path = scenarios_dir / "scenario_registry.json"
    registry_yaml_path = scenarios_dir / "scenario_registry.yaml"
    registry.save_json(registry_json_path)
    registry.save_yaml(registry_yaml_path)
    print(f"  Catálogo JSON guardado en: {registry_json_path}")
    print(f"  Catálogo YAML guardado en: {registry_yaml_path}")

    # Guardar base histórica y dataset clasificado
    train_cases = df_merged[df_merged["partition"] == "train"].copy()
    train_dates = pd.to_datetime(train_cases["date"], utc=True)
    for horizon in HORIZONS:
        completed_before_cut = train_dates + pd.Timedelta(days=horizon) <= train_end
        outcome_col = f"fwd_return_{horizon}d"
        class_col = f"fwd_class_{horizon}d"
        if outcome_col in train_cases:
            train_cases.loc[~completed_before_cut, outcome_col] = np.nan
        if class_col in train_cases:
            train_cases.loc[~completed_before_cut, class_col] = np.nan
    registry.set_historical_database(train_cases)
    clustered_csv_path = scenarios_dir / "market_scenarios_clustered.csv"
    save_df = df_merged.copy()
    save_dates = pd.to_datetime(save_df["date"], utc=True)
    train_rows = save_df["partition"].eq("train")
    validation_rows = save_df["partition"].isin(("val", "holdout"))
    for horizon in HORIZONS:
        completed_train = train_rows & (save_dates + pd.Timedelta(days=horizon) <= train_end)
        completed_validation = (
            validation_rows
            & (save_dates >= val_start)
            & (save_dates + pd.Timedelta(days=horizon) <= val_end)
        )
        completed = completed_train | completed_validation
        for column in (f"fwd_return_{horizon}d", f"fwd_class_{horizon}d"):
            if column in save_df:
                save_df.loc[~completed, column] = np.nan
    save_cols = [
        "date", "symbol", "partition", "primary_scenario", "scenario_name",
        "is_ood", "ood_score", "verdict", "confidence"
    ] + [c for c in target_cols if c in df_merged.columns] + emb_cols
    save_df[save_cols].to_csv(clustered_csv_path, index=False)
    print(f"  Dataset clasificado guardado en: {clustered_csv_path} ({len(df_merged):,} filas)")

    # 7. Demostración de recuperación con purga de solapamiento
    print("\n>>> PASO 7: DEMOSTRACIÓN DE RECUPERACIÓN DE CASOS HISTÓRICOS ANÁLOGOS")
    query_row = _select_retrieval_query(df_merged, val_start, val_end)
    q_z = query_row[emb_cols].values.astype(np.float32)
    similar_cases = registry.retrieve_similar_cases(
        query_z=q_z,
        query_symbol=query_row["symbol"],
        query_date=str(query_row["date"]),
        k=5,
        embargo_days=MAX_HORIZON_DAYS,
    )
    print(f"  Consulta: {query_row['symbol']} ({str(query_row['date'])[:10]}) | Escenario: {query_row['scenario_name']}")
    print(f"  Casos análogos recuperados (exclusión temporal de {MAX_HORIZON_DAYS} días en el mismo activo):")
    for _, sc_row in similar_cases.iterrows():
        print(f"    #{sc_row['rank']} {sc_row['symbol']} ({sc_row['date']}) | Sim: {sc_row['similitud_coseno']:.4f} | Escenario {sc_row['escenario_id']} | Ret 14d: {sc_row['fwd_return_14d']}")

    # 8. Generar informe formal Markdown
    print("\n>>> PASO 8: GENERACIÓN DEL INFORME OFICIAL EN MARKDOWN")
    report_path = reports_dir / "scenario_discovery_report.md"

    oos_rows = df_merged[
        df_merged["partition"].isin(("val", "holdout"))
        & (pd.to_datetime(df_merged["date"], utc=True) >= val_start)
        & (pd.to_datetime(df_merged["date"], utc=True) + pd.Timedelta(days=14) <= val_end)
    ]
    unconditional_14d = oos_rows["fwd_return_14d"].dropna()
    unc_mean_14d = float(unconditional_14d.mean()) * 100
    unc_pos_14d = float((unconditional_14d > 0).mean()) * 100

    report_lines = [
        "# QuantLab ML — Informe del Motor de Descubrimiento de Escenarios (Fase 4)",
        "",
        "> Catálogo formal de la biblioteca de escenarios descubiertos en el espacio latente ($z_t \\in \\mathbb{R}^{32}$), validación estadística fuera de muestra con purga temporal y diagnóstico de fuera de distribución.",
        "",
        "## 1. Parámetros del motor de agrupamiento y modelado",
        "",
        f"- **Escala de representación:** {window_size} velas",
        f"- **Ventanas analizadas:** {len(df_merged):,} observaciones multiactivo",
        f"- **Algoritmo de descubrimiento primario:** HDBSCAN (min_cluster_size=300, min_samples=40) + Reducción PCA (14 componentes)",
        f"- **Modelo probabilístico (asignación blanda):** Gaussian Mixture Models (K={n_scenarios})",
        f"- **Estabilidad temporal/semillas (Adjusted Rand Index):** **{stability_metrics['mean_ari']:.4f}** ({stability_metrics['stability_status']})",
        f"- **Horizontes de pronóstico:** {', '.join(f'{h}d ({HORIZON_LABELS[h]})' for h in HORIZONS)}",
        f"- **Umbral de embargo temporal para independencia:** {MAX_HORIZON_DAYS} días (igual al horizonte máximo)",
        f"- **Muestra de referencia incondicional del mercado (14d / 2 semanas):** Retorno medio = {unc_mean_14d:+.2f}%, Prob(Ret > 0) = {unc_pos_14d:.1f}%",
        "",
        "---",
        "",
        "## 2. Diagnóstico de Fuera de Distribución (OOD — Estructura Desconocida)",
        "",
        f"- **Criterio metodológico:** Se declara 'estructura desconocida' si la ventana presenta baja densidad probabilística (percentil 4%) o distancia euclídea latente superior al límite calibrado en entrenamiento.",
        f"- **Umbral de densidad (log-likelihood):** {ood_detector.density_threshold_:.2f}",
        f"- **Umbral de distancia al centroide:** {ood_detector.distance_threshold_:.4f}",
        f"- **Total de ventanas fuera de distribución (OOD):** {df_merged['is_ood'].sum():,} ({pct_ood:.2f}% del mercado)",
        "",
        "> [!IMPORTANT]",
        f"> El sistema marca como OOD el {pct_ood:.2f}% del historial, evitando forzar clasificaciones en estructuras atípicas.",
        "",
        "---",
        "",
        "## 3. Catálogo oficial de la Biblioteca de Escenarios",
        "",
        "| ID | Nombre Interpretado | Frecuencia train | Episodios OOS | Retorno Medio 14d | P(Positivo 14d) | q-valor OOS (14d) | Estado de Validez |",
        "|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]

    for p in scenario_profiles:
        ret_14d = p["resultados_posteriores"].get("14d", {})
        mean_ret_str = f"{ret_14d.get('media', 0.0)*100:+.2f}%"
        prob_pos_str = f"{ret_14d.get('prob_pos', 0.5)*100:.1f}%"
        pval_str = f"{p['p_valor_ajustado_oos_14d']:.4f}"
        val_badge = "**Aprobado (OOS)**" if p["es_valido_oos"] else "No significativo"
        report_lines.append(
            f"| **{p['scenario_id']:02d}** | {p['nombre_interpretado']} | {p['frecuencia_historica']*100:.1f}% | {p['episodios_independientes_oos']} | {mean_ret_str} | {prob_pos_str} | {pval_str} | {val_badge} |"
        )

    report_lines.extend([
        "",
        "---",
        "",
        "## 4. Detalle y perfil cuantitativo de cada escenario",
        "",
    ])

    for p in scenario_profiles:
        report_lines.extend([
            f"### Escenario {p['scenario_id']:02d}: {p['nombre_interpretado']}",
            "",
            f"- **Duración media de permanencia:** {p['duracion_media_velas']} velas",
            f"- **Episodios independientes totales:** {p['episodios_independientes_totales']} (separación mínima de {MAX_HORIZON_DAYS} días)",
            f"- **Activos donde más frecuenta:** {', '.join([f'{k} ({v})' for k, v in list(p['distribucion_activos'].items())[:5]])}",
            f"- **Validez estadística fuera de muestra:** {'CUMPLE TODOS LOS CRITERIOS' if p['es_valido_oos'] else 'Exploratorio'}",
            "",
            "#### Distribución de resultados posteriores por horizonte:",
            "",
            "| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |",
            "|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
        ])
        for horizon in HORIZONS:
            h = f"{horizon}d"
            out = p["resultados_posteriores"].get(h, {})
            report_lines.append(
                f"| **{h} ({HORIZON_LABELS[horizon]})** | {out.get('n', 0)} | {out.get('media', 0.0)*100:+.2f}% | {out.get('mediana', 0.0)*100:+.2f}% | {out.get('p10', 0.0)*100:+.2f}% | {out.get('p90', 0.0)*100:+.2f}% | {out.get('prob_pos', 0.5)*100:.1f}% |"
            )
        report_lines.append("")

    report_lines.extend([
        "---",
        "",
        "## 5. Ejemplo de consulta y recuperación de casos análogos",
        "",
        f"Consulta: **{query_row['symbol']}** en fecha **{str(query_row['date'])[:10]}** (Escenario: *{query_row['scenario_name']}*)",
        "",
        "| Ranking | Activo Recuperado | Fecha Histórica | Similitud Coseno | Escenario | Retorno 14d Posterior |",
        "|:---:|:---|:---:|:---:|:---:|:---:|",
    ])

    for _, sc_row in similar_cases.iterrows():
        ret_14d_formatted = f"{sc_row['fwd_return_14d']*100:+.2f}%" if sc_row['fwd_return_14d'] is not None else "N/A"
        report_lines.append(
            f"| #{sc_row['rank']} | **{sc_row['symbol']}** | {sc_row['date']} | {sc_row['similitud_coseno']:.4f} | {sc_row['escenario_id']} ({sc_row['nombre_escenario']}) | {ret_14d_formatted} |"
        )

    report_lines.extend([
        "",
        "---",
        f"*Informe generado automáticamente por el Motor de Descubrimiento de Escenarios de QuantLab ML en {time.time() - start_time:.1f} segundos.*",
    ])

    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\n[OK] Informe oficial guardado en: {report_path}")

    elapsed = time.time() - start_time
    print("\n" + "=" * 75)
    print(f"FASE 4 COMPLETADA CON ÉXITO EN {elapsed:.1f}s")
    print("=" * 75)


if __name__ == "__main__":
    main()
