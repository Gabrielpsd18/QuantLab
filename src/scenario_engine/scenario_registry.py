"""
QuantLab ML — Motor de descubrimiento de escenarios (Fase 4).
Módulo de Registro de Escenarios y Motor de Recuperación de Casos Similares.

Implementa:
1. Almacenamiento y serialización del catálogo de escenarios (JSON y YAML).
2. Estructura de registro formal conforme a las especificaciones del Módulo 04.
3. Motor de recuperación por similitud con purga estricta de solapamiento temporal (Embargo).
"""

from typing import Dict, Any, List, Optional
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from src.feature_engine.labels import HORIZONS, MAX_HORIZON_DAYS


class ScenarioRegistry:
    """
    Catálogo oficial y motor de búsqueda de la Biblioteca de Escenarios de QuantLab ML.
    """

    def __init__(self, version: str = "v1.0"):
        self.version = version
        self.scenarios: Dict[int, Dict[str, Any]] = {}
        self.historical_cases_df: Optional[pd.DataFrame] = None
        self.historical_embeddings_: Optional[np.ndarray] = None

    def register_scenario(
        self,
        scenario_id: int,
        nombre_interpretado: str,
        embedding_centroide: np.ndarray,
        duracion_media_velas: float,
        activos_donde_aparece: Dict[str, int],
        frecuencia_historica: float,
        resultados_posteriores: Dict[str, Dict[str, float]],
        estabilidad_entre_versiones: float = 1.0,
        es_valido_oos: bool = True,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Registra formalmente un escenario descubierto en el catálogo.
        """
        record = {
            "scenario_id": int(scenario_id),
            "nombre_interpretado": str(nombre_interpretado),
            "embedding_centroide": [round(float(x), 6) for x in embedding_centroide],
            "duracion_media": round(float(duracion_media_velas), 1),
            "activos_donde_aparece": activos_donde_aparece,
            "frecuencia_historica": round(float(frecuencia_historica), 4),
            "resultados_posteriores": resultados_posteriores,
            "estabilidad_entre_versiones": round(float(estabilidad_entre_versiones), 4),
            "es_valido_oos": bool(es_valido_oos),
            "metadata": metadata or {},
        }
        self.scenarios[int(scenario_id)] = record

    def set_historical_database(
        self,
        df_cases: pd.DataFrame,
        emb_prefix: str = "emb_",
    ) -> None:
        """
        Carga la base de datos histórica de ventanas para la recuperación de casos análogos.
        """
        emb_cols = [c for c in df_cases.columns if c.startswith(emb_prefix)]
        if not emb_cols:
            raise ValueError(f"No se encontraron columnas de embedding con prefijo '{emb_prefix}'")

        self.historical_cases_df = df_cases.copy().reset_index(drop=True)
        self.historical_embeddings_ = df_cases[emb_cols].values.astype(np.float32)

    def retrieve_similar_cases(
        self,
        query_z: np.ndarray,
        query_symbol: Optional[str] = None,
        query_date: Optional[str] = None,
        k: int = 5,
        embargo_days: int = MAX_HORIZON_DAYS,
    ) -> pd.DataFrame:
        """
        Encuentra las k ventanas históricas más similares en el espacio latente.
        
        Aplica purga obligatoria (embargo temporal):
        Excluye observaciones del mismo activo con fechas dentro de [-embargo_days, +embargo_days]
        respecto a query_date para evitar duplicados triviales o autocorrelación serial.
        """
        if self.historical_cases_df is None or self.historical_embeddings_ is None:
            raise RuntimeError("Base histórica no configurada. Ejecute set_historical_database primero.")

        q_vec = np.atleast_2d(query_z)
        if q_vec.shape[1] != self.historical_embeddings_.shape[1]:
            raise ValueError("Dimensión del vector de consulta incompatible con la base histórica.")

        # Distancia euclídea y similitud coseno
        # Normalizar para similitud coseno
        norm_db = np.linalg.norm(self.historical_embeddings_, axis=1, keepdims=True) + 1e-8
        norm_q = np.linalg.norm(q_vec, axis=1, keepdims=True) + 1e-8

        dot_prod = np.dot(self.historical_embeddings_ / norm_db, (q_vec / norm_q).T).flatten()
        cosine_sim = np.clip(dot_prod, -1.0, 1.0)
        euclid_dist = np.linalg.norm(self.historical_embeddings_ - q_vec, axis=1)

        # La recuperación solo consulta casos anteriores del train, nunca ventanas futuras.
        valid_mask = np.ones(len(self.historical_cases_df), dtype=bool)

        if "partition" in self.historical_cases_df.columns:
            valid_mask &= self.historical_cases_df["partition"].eq("train").to_numpy()

        if "date" in self.historical_cases_df.columns:
            if query_date is None:
                raise ValueError("query_date es obligatorio para evitar recuperar casos futuros.")
            q_dt = pd.to_datetime(query_date, utc=True)
            dates = pd.to_datetime(self.historical_cases_df["date"], utc=True)
            valid_mask &= (dates < q_dt).to_numpy()
        else:
            dates = None

        if query_symbol is not None and query_date is not None and dates is not None:
            same_symbol = (self.historical_cases_df["symbol"] == query_symbol).values
            diff_days = np.abs((dates - q_dt) / pd.Timedelta(days=1))

            overlap_mask = same_symbol & (diff_days <= embargo_days)
            valid_mask &= ~overlap_mask

        indices = np.where(valid_mask)[0]
        if len(indices) == 0:
            return pd.DataFrame()

        # Ordenar por máxima similitud coseno
        valid_sim = cosine_sim[indices]
        sorted_rel_order = np.argsort(-valid_sim)

        # Selección de top-k casos garantizando independencia temporal entre eventos
        # (si dos casos del mismo activo caen dentro de la ventana de embargo, solo se toma el más similar)
        records = []
        selected_events_by_symbol = {}

        for rel_idx in sorted_rel_order:
            if len(records) >= k:
                break
            orig_idx = indices[rel_idx]
            row = self.historical_cases_df.iloc[orig_idx]
            sym = row.get("symbol", "N/A")
            dt = pd.to_datetime(row.get("date"))

            # Verificar si ya seleccionamos este activo en una fecha cercana
            if sym in selected_events_by_symbol:
                is_close = any(
                    abs((dt - prev_dt).days) <= embargo_days
                    for prev_dt in selected_events_by_symbol[sym]
                )
                if is_close:
                    continue

            selected_events_by_symbol.setdefault(sym, []).append(dt)
            records.append({
                "rank": len(records) + 1,
                "symbol": sym,
                "date": str(row.get("date", "N/A"))[:10],
                "similitud_coseno": round(float(cosine_sim[orig_idx]), 4),
                "distancia_euclidea": round(float(euclid_dist[orig_idx]), 4),
                "escenario_id": int(row.get("primary_scenario", -1)),
                "nombre_escenario": row.get("scenario_name", "Desconocido"),
                **{
                    f"fwd_return_{horizon}d": (
                        round(float(row[f"fwd_return_{horizon}d"]), 4)
                        if pd.notnull(row.get(f"fwd_return_{horizon}d"))
                        else None
                    )
                    for horizon in HORIZONS
                },
            })

        return pd.DataFrame(records)

    def to_dict(self) -> Dict[str, Any]:
        """Convierte el registro completo a estructura de diccionario serializable."""
        return {
            "version": self.version,
            "total_scenarios": len(self.scenarios),
            "scenarios": self.scenarios,
        }

    def save_json(self, filepath: Path) -> None:
        """Guarda el catálogo en formato JSON."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    def save_yaml(self, filepath: Path) -> None:
        """Guarda el catálogo en formato YAML legible."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"# QuantLab ML — Biblioteca de Escenarios ({self.version})",
            f"version: {self.version}",
            f"total_scenarios: {len(self.scenarios)}",
            "scenarios:",
        ]

        for s_id, s_data in sorted(self.scenarios.items()):
            lines.extend([
                f"  - scenario_id: {s_data['scenario_id']:05d}",
                f"    nombre_interpretado: \"{s_data['nombre_interpretado']}\"",
                f"    duracion_media: {s_data['duracion_media']} velas",
                f"    frecuencia_historica: {s_data['frecuencia_historica'] * 100:.2f}%",
                f"    es_valido_oos: {str(s_data['es_valido_oos']).lower()}",
                f"    estabilidad_entre_versiones: {s_data['estabilidad_entre_versiones']}",
                f"    activos_donde_aparece: {s_data['activos_donde_aparece']}",
                "    resultados_posteriores:",
            ])
            for h, out in s_data["resultados_posteriores"].items():
                lines.append(
                    f"      {h}: {{n: {out.get('n', 0)}, media: {out.get('media', 0):.4f}, mediana: {out.get('mediana', 0):.4f}, p10: {out.get('p10', 0):.4f}, p90: {out.get('p90', 0):.4f}, prob_pos: {out.get('prob_pos', 0):.4f}}}"
                )

        filepath.write_text("\n".join(lines), encoding="utf-8")

    @classmethod
    def load_json(cls, filepath: Path) -> "ScenarioRegistry":
        """Carga un catálogo persistido desde un archivo JSON."""
        filepath = Path(filepath)
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        registry = cls(version=data.get("version", "v1.0"))
        for s_id_str, s_data in data.get("scenarios", {}).items():
            registry.scenarios[int(s_id_str)] = s_data
        return registry
