"""
QuantLab ML — Motor de descubrimiento de escenarios (Fase 4).
Módulo de Análisis Estructural, Validación Estadística y Purga Temporal.

Implementa:
1. Agrupación en episodios no solapados (Purging / Embargo) para evitar dependencia serial.
2. Perfilado estructural de características técnicas (tendencia, volatilidad, compresión, volumen).
3. Contraste de hipótesis estadística fuera de muestra (t-test de Welch, Mann-Whitney U con corrección FDR).
4. Verificación estricta de validez OOS (N >= 30 episodios, significancia p < 0.05, persistencia multiactivo).
5. Interpretación semántica y nomenclatura automática de escenarios.
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy import stats
from src.feature_engine.labels import HORIZONS, MAX_HORIZON_DAYS


def purge_overlapping_episodes(
    df_scenario: pd.DataFrame,
    date_col: str = "date",
    symbol_col: str = "symbol",
    embargo_days: int = MAX_HORIZON_DAYS,
    score_col: Optional[str] = "confidence",
) -> pd.DataFrame:
    """
    Agrupa eventos temporales solapados o muy cercanos de un mismo activo en episodios únicos independientes.
    Evita la pseudorreplicación y la autocorrelación serial al evaluar resultados posteriores.

    Args:
        df_scenario: DataFrame filtrado para un escenario específico.
        date_col: Nombre de la columna de fecha.
        symbol_col: Nombre de la columna del símbolo.
        embargo_days: Ventana de días mínimos entre eventos independientes.
        score_col: Columna opcional para seleccionar la vela más representativa del episodio.
    """
    if df_scenario.empty:
        return pd.DataFrame(columns=df_scenario.columns)

    df_sorted = df_scenario.copy()
    df_sorted[date_col] = pd.to_datetime(df_sorted[date_col])
    df_sorted = df_sorted.sort_values(by=[symbol_col, date_col]).reset_index(drop=True)

    independent_rows = []

    for _, group in df_sorted.groupby(symbol_col):
        rows = [row for _, row in group.iterrows()]
        index = 0

        while index < len(rows):
            episode_start = rows[index][date_col]
            episode_end = index + 1
            while (
                episode_end < len(rows)
                and (rows[episode_end][date_col] - episode_start).days <= embargo_days
            ):
                episode_end += 1

            episode = rows[index:episode_end]
            if score_col and score_col in group.columns:
                best_row = max(episode, key=lambda row: row[score_col])
            else:
                best_row = episode[len(episode) // 2]
            independent_rows.append(best_row)

            index = episode_end
            while (
                index < len(rows)
                and (rows[index][date_col] - best_row[date_col]).days <= embargo_days
            ):
                index += 1

    if not independent_rows:
        return pd.DataFrame(columns=df_scenario.columns)

    return pd.DataFrame(independent_rows).reset_index(drop=True)


def benjamini_hochberg(p_values: List[float]) -> np.ndarray:
    """Ajusta una familia de p-valores con control FDR de Benjamini-Hochberg."""
    values = np.asarray(p_values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("p_values debe ser una lista unidimensional de valores finitos")
    if ((values < 0) | (values > 1)).any():
        raise ValueError("Los p-valores deben estar entre 0 y 1")
    if not len(values):
        return values.copy()

    order = np.argsort(values)
    ranked = values[order] * len(values) / np.arange(1, len(values) + 1)
    adjusted_sorted = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1.0)
    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = adjusted_sorted
    return adjusted


class ScenarioAnalyzer:
    """
    Analizador cuantitativo y validador empírico de escenarios de mercado.
    """

    def __init__(
        self,
        min_independent_episodes: int = 30,
        significance_alpha: float = 0.05,
        embargo_days: int = MAX_HORIZON_DAYS,
    ):
        self.min_independent_episodes = min_independent_episodes
        self.significance_alpha = significance_alpha
        self.embargo_days = embargo_days

    def compute_empirical_outcomes(
        self,
        returns: np.ndarray,
    ) -> Dict[str, float]:
        """
        Calcula la distribución empírica de retornos posteriores:
        N, media, mediana, desviación típica, percentiles P10, P50, P90 y probabilidad de retorno positivo.
        """
        clean_ret = returns[~np.isnan(returns)]
        n = len(clean_ret)
        if n == 0:
            return {
                "n": 0,
                "media": 0.0,
                "mediana": 0.0,
                "std": 0.0,
                "p10": 0.0,
                "p50": 0.0,
                "p90": 0.0,
                "prob_pos": 0.5,
            }

        return {
            "n": int(n),
            "media": float(np.mean(clean_ret)),
            "mediana": float(np.median(clean_ret)),
            "std": float(np.std(clean_ret)),
            "p10": float(np.percentile(clean_ret, 10.0)),
            "p50": float(np.percentile(clean_ret, 50.0)),
            "p90": float(np.percentile(clean_ret, 90.0)),
            "prob_pos": float(np.mean(clean_ret > 0.0)),
        }

    def test_statistical_difference(
        self,
        scenario_returns: np.ndarray,
        unconditional_returns: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Evalúa si la distribución empírica del escenario difiere significativamente
        de la distribución incondicional del mercado (Welch's t-test y Mann-Whitney U).
        """
        sc_clean = scenario_returns[~np.isnan(scenario_returns)]
        unc_clean = unconditional_returns[~np.isnan(unconditional_returns)]

        if len(sc_clean) < 15 or len(unc_clean) < 50:
            return {
                "p_value_t": 1.0,
                "p_value_mw": 1.0,
                "stat_significant": False,
                "cohen_d": 0.0,
            }

        # Welch's t-test (no asume varianzas iguales)
        t_stat, p_val_t = stats.ttest_ind(sc_clean, unc_clean, equal_var=False)

        # Mann-Whitney U no paramétrico
        mw_stat, p_val_mw = stats.mannwhitneyu(sc_clean, unc_clean, alternative="two-sided")

        # Tamaño del efecto (d de Cohen)
        s_pool = np.sqrt(
            ((len(sc_clean) - 1) * np.var(sc_clean) + (len(unc_clean) - 1) * np.var(unc_clean))
            / (len(sc_clean) + len(unc_clean) - 2)
        )
        cohen_d = float((np.mean(sc_clean) - np.mean(unc_clean)) / (s_pool + 1e-8))

        is_sig = (p_val_t < self.significance_alpha) or (p_val_mw < self.significance_alpha)

        return {
            "p_value_t": float(p_val_t),
            "p_value_mw": float(p_val_mw),
            "stat_significant": bool(is_sig),
            "cohen_d": float(cohen_d),
        }

    def infer_scenario_label(
        self,
        structural_stats: Dict[str, float],
        unconditional_means: Dict[str, float],
    ) -> str:
        """
        Asigna una denominación interpretada objetiva comparando las medias del cluster
        frente al promedio incondicional de mercado en variables técnicas clave.
        """
        trend_sma50 = structural_stats.get("dist_to_sma_50", 0.0)
        vol_bb = structural_stats.get("bollinger_bandwidth", 0.3)
        mean_bb = unconditional_means.get("bollinger_bandwidth", 0.32)
        rsi = structural_stats.get("rsi_14", 50.0)
        adx = structural_stats.get("adx_14", 25.0)

        if trend_sma50 < -0.15:
            return "Tendencia bajista acelerada / capitulación estructural"

        if trend_sma50 > 0.12 and rsi > 54.0:
            return "Tendencia alcista establecida y expansión de precio"

        if vol_bb < 0.25:
            return "Compresión extrema de volatilidad y consolidación estrecha"

        if vol_bb > 0.40:
            return "Régimen de alta volatilidad con dispersión amplia"

        if trend_sma50 < 0:
            return "Retroceso moderado y acumulación lateral"

        if trend_sma50 > 0:
            return "Agotamiento alcista y divergencia correctiva"

        return "Régimen transicional de mercado"

    def profile_scenario(
        self,
        df_all: pd.DataFrame,
        scenario_id: int,
        feature_cols: List[str],
        unconditional_means: Dict[str, float],
        oos_partitions: Tuple[str, ...] = ("val", "test", "holdout"),
        training_data: Optional[pd.DataFrame] = None,
        outcome_cutoff_date: Optional[str] = None,
        oos_start_date: Optional[str] = None,
        oos_end_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Construye el perfil cuantitativo integral de un escenario:
        estructura técnica, activos donde aparece, resultados posteriores y validez OOS.
        """
        if training_data is not None:
            df_train = training_data
        elif "partition" in df_all.columns:
            df_train = df_all[df_all["partition"] == "train"]
        else:
            df_train = df_all

        # Ajustes descriptivos y resultados del catálogo usan solo train.
        df_sc = df_train[df_train["primary_scenario"] == scenario_id].copy()
        if df_sc.empty:
            return {"scenario_id": scenario_id, "is_valid": False, "reason": "empty"}

        # 1. Frecuencia histórica y distribución por activo
        total_rows = len(df_train)
        sc_rows = len(df_sc)
        freq_historical = sc_rows / total_rows

        asset_counts = df_sc["symbol"].value_counts().to_dict()

        # Duración media del episodio continuo
        durations = []
        for _, sym_group in df_sc.groupby("symbol"):
            sym_dates = pd.to_datetime(sym_group["date"]).sort_values()
            diffs = sym_dates.diff().dt.days
            streak = 1
            for d in diffs[1:]:
                if d == 1:
                    streak += 1
                else:
                    durations.append(streak)
                    streak = 1
            durations.append(streak)
        avg_duration = float(np.mean(durations)) if durations else 1.0

        # 2. Perfil estructural medio
        avail_features = [f for f in feature_cols if f in df_sc.columns]
        structural_stats = {}
        for feat in avail_features:
            vals = df_sc[feat].dropna().values
            if len(vals) > 0:
                structural_stats[feat] = float(np.mean(vals))

        nombre_interpretado = self.infer_scenario_label(structural_stats, unconditional_means)

        # 3. Purga temporal para observaciones independientes
        df_sc_purged = purge_overlapping_episodes(
            df_sc,
            date_col="date",
            symbol_col="symbol",
            embargo_days=self.embargo_days,
            score_col="confidence",
        )

        # 4. Resultados posteriores por horizonte de pronóstico
        resultados_posteriores = {}
        for h in HORIZONS:
            col_target = f"fwd_return_{h}d"
            completed_train = df_sc_purged
            if outcome_cutoff_date is not None and not completed_train.empty:
                cutoff = pd.Timestamp(outcome_cutoff_date, tz="UTC")
                dates = pd.to_datetime(completed_train["date"], utc=True)
                completed_train = completed_train.loc[dates + pd.Timedelta(days=h) <= cutoff]
            if col_target in completed_train.columns:
                sc_ret = completed_train[col_target].values
            else:
                sc_ret = np.array([])
            resultados_posteriores[f"{h}d"] = self.compute_empirical_outcomes(sc_ret)

        # 5. Evaluación de validez fuera de muestra (OOS)
        df_oos_all = df_all[df_all["partition"].isin(oos_partitions)] if "partition" in df_all.columns else df_all
        df_sc_oos = (
            df_all[
                (df_all["primary_scenario"] == scenario_id)
                & df_all["partition"].isin(oos_partitions)
            ]
            if "partition" in df_all.columns
            else df_all[df_all["primary_scenario"] == scenario_id]
        )
        if oos_start_date is not None:
            oos_start = pd.Timestamp(oos_start_date, tz="UTC")
            dates = pd.to_datetime(df_oos_all["date"], utc=True)
            df_oos_all = df_oos_all.loc[dates >= oos_start]
            dates = pd.to_datetime(df_sc_oos["date"], utc=True)
            df_sc_oos = df_sc_oos.loc[dates >= oos_start]
        if oos_end_date is not None:
            oos_end = pd.Timestamp(oos_end_date, tz="UTC")
            dates = pd.to_datetime(df_oos_all["date"], utc=True)
            df_oos_all = df_oos_all.loc[dates <= oos_end]
            dates = pd.to_datetime(df_sc_oos["date"], utc=True)
            df_sc_oos = df_sc_oos.loc[dates <= oos_end]

        df_sc_oos_purged = purge_overlapping_episodes(
            df_sc_oos,
            date_col="date",
            symbol_col="symbol",
            embargo_days=self.embargo_days,
            score_col="confidence",
        )

        # El horizonte de dos semanas es la referencia OOS del catálogo;
        # solo cuenta si el resultado termina dentro de la partición.
        oos_valid_stat = False
        stat_p_val = 1.0
        if oos_end_date is not None:
            oos_end = pd.Timestamp(oos_end_date, tz="UTC")
            sc_dates = pd.to_datetime(df_sc_oos_purged["date"], utc=True)
            df_sc_oos_purged = df_sc_oos_purged.loc[
                sc_dates + pd.Timedelta(days=14) <= oos_end
            ]
            unc_dates = pd.to_datetime(df_oos_all["date"], utc=True)
            df_oos_all = df_oos_all.loc[
                unc_dates + pd.Timedelta(days=14) <= oos_end
            ]
        n_oos_episodes = len(df_sc_oos_purged)
        if "fwd_return_14d" in df_sc_oos_purged.columns and "fwd_return_14d" in df_oos_all.columns:
            df_unc_oos_purged = purge_overlapping_episodes(
                df_oos_all,
                date_col="date",
                symbol_col="symbol",
                embargo_days=self.embargo_days,
                score_col=None,
            )
            sc_oos_ret = pd.to_numeric(
                df_sc_oos_purged["fwd_return_14d"], errors="coerce"
            ).to_numpy(dtype=float)
            unc_oos_ret = pd.to_numeric(
                df_unc_oos_purged["fwd_return_14d"], errors="coerce"
            ).to_numpy(dtype=float)
            stat_res = self.test_statistical_difference(sc_oos_ret, unc_oos_ret)
            oos_valid_stat = stat_res["stat_significant"]
            stat_p_val = min(stat_res["p_value_t"], stat_res["p_value_mw"])

        # Criterio estricto de validez del Módulo 04:
        # - Al menos 30 episodios independientes OOS
        # - Diferencia estadística significativa frente al mercado incondicional
        # - Persistencia en múltiples activos (mínimo 3 activos distintos)
        n_assets_present = (
            len(df_sc_oos_purged["symbol"].unique())
            if "symbol" in df_sc_oos_purged
            else 0
        )
        es_valido_oos = (
            (n_oos_episodes >= self.min_independent_episodes)
            and oos_valid_stat
            and (n_assets_present >= 3)
        )

        return {
            "scenario_id": int(scenario_id),
            "nombre_interpretado": nombre_interpretado,
            "duracion_media_velas": round(avg_duration, 1),
            "frecuencia_historica": round(freq_historical, 4),
            "total_observaciones": sc_rows,
            "episodios_independientes_totales": len(df_sc_purged),
            "episodios_independientes_oos": n_oos_episodes,
            "activos_presentes": n_assets_present,
            "distribucion_activos": {str(k): int(v) for k, v in list(asset_counts.items())[:8]},
            "estadisticas_estructurales": {k: round(v, 4) for k, v in structural_stats.items()},
            "resultados_posteriores": resultados_posteriores,
            "p_valor_diferencia_oos_14d": round(stat_p_val, 5),
            "es_valido_oos": bool(es_valido_oos),
        }
