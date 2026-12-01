"""SQLite case journal with fold-aware, leakage-safe retrieval."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from src.data_engine.reserved_assets import load_reserved_assets


FAILURE_TAXONOMY = {
    "falsa_ruptura",
    "cambio_de_regimen",
    "stop_demasiado_corto",
    "entrada_tardia",
    "tendencia_fuerte_vs_reversion",
    "volumen_insuficiente",
    "evento_extremo",
    "sin_fallo",
}


def _json_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (dict, list, tuple)):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    if isinstance(value, (np.ndarray,)):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if pd.isna(value):
        return None
    return value


class CaseJournal:
    """Persistent episode store and prior-only case retriever."""

    def __init__(self, database_path: Path):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS cases (
                    episode_id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    expert TEXT NOT NULL,
                    technique TEXT NOT NULL,
                    decision_date TEXT NOT NULL,
                    episode_end_date TEXT NOT NULL,
                    horizon_days INTEGER NOT NULL,
                    structure_json TEXT NOT NULL,
                    embedding_json TEXT,
                    scenario_id TEXT,
                    plan_json TEXT NOT NULL,
                    revisions_json TEXT NOT NULL,
                    outcome_json TEXT NOT NULL,
                    operated INTEGER NOT NULL,
                    counterfactual INTEGER NOT NULL,
                    failure_reason TEXT NOT NULL,
                    partition TEXT NOT NULL,
                    fold_id TEXT,
                    reserved_asset INTEGER NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_cases_retrieval "
                "ON cases(partition, expert, horizon_days, decision_date, episode_end_date)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_cases_symbol_date "
                "ON cases(symbol, decision_date)"
            )

    @staticmethod
    def classify_failure(case: Dict[str, Any]) -> str:
        explicit = case.get("failure_reason")
        if explicit in FAILURE_TAXONOMY:
            return str(explicit)
        if case.get("outcome_status") != "resolved":
            return "sin_fallo"
        reason = str(case.get("close_reason", ""))
        if "stop" in reason:
            return "stop_demasiado_corto"
        if "objetivo" in reason or float(case.get("episode_return_R") or 0) > 0:
            return "sin_fallo"
        if float(case.get("volume_relative_20", 1.0) or 1.0) < 1.0:
            return "volumen_insuficiente"
        return "cambio_de_regimen"

    @staticmethod
    def _embedding(case: Dict[str, Any]) -> Optional[List[float]]:
        explicit = case.get("embedding")
        if explicit is not None:
            values = _json_value(explicit)
            array = np.asarray(values, dtype=float)
        else:
            cols = sorted(
                (key for key in case if key.startswith("emb_")),
                key=lambda key: (
                    0 if key[4:].isdigit() else 1,
                    int(key[4:]) if key[4:].isdigit() else key[4:],
                ),
            )
            if not cols:
                return None
            array = np.asarray([case[key] for key in cols], dtype=float)
        if array.ndim != 1 or not array.size or not np.isfinite(array).all():
            raise ValueError("embedding debe ser un vector finito")
        return array.tolist()

    @staticmethod
    def _utc_timestamp(value: Any, field: str) -> pd.Timestamp:
        timestamp = pd.Timestamp(value)
        if pd.isna(timestamp):
            raise ValueError(f"{field} debe ser una fecha válida")
        if timestamp.tzinfo is None:
            return timestamp.tz_localize("UTC")
        return timestamp.tz_convert("UTC")

    def record_cases(
        self,
        episodes: pd.DataFrame,
        partition: str,
        fold_id: Optional[str] = None,
        reserved_assets: Iterable[str] = (),
    ) -> int:
        """Insert episodes atomically; duplicate ids are errors, never silent overwrites."""
        if partition not in {"train", "validation", "test", "reserved"}:
            raise ValueError("partition debe ser train, validation, test o reserved")
        required = {
            "episode_id", "symbol", "expert", "decision_date", "episode_end_date",
            "horizon_days", "plan",
        }
        missing = required.difference(episodes.columns)
        if missing:
            raise ValueError(f"Faltan campos de caso: {sorted(missing)}")
        reserved_set = set(load_reserved_assets()) | set(reserved_assets)
        prepared = []
        for case in episodes.to_dict("records"):
            technique = str(case.get("technique") or case["expert"])
            embedding = self._embedding(case)
            structure = _json_value(case.get("structure") or case.get("playbook_state") or {})
            plan = _json_value(case["plan"])
            revisions = _json_value(case.get("revisions", []))
            outcome = {
                key: _json_value(case.get(key))
                for key in (
                    "outcome_status", "episode_return_R", "MAE_R", "MFE_R",
                    "days_to_resolution", "close_reason", "gross_return",
                    "cost_fraction",
                )
            }
            failure_reason = self.classify_failure(case)
            if failure_reason not in FAILURE_TAXONOMY:
                raise ValueError(f"Motivo de fallo fuera de taxonomía: {failure_reason}")
            symbol = str(case["symbol"])
            if not re.fullmatch(r"[A-Z0-9_]{2,30}", symbol):
                raise ValueError(f"Símbolo no válido para el diario: {symbol}")
            decision_date = self._utc_timestamp(case["decision_date"], "decision_date")
            episode_end_date = self._utc_timestamp(case["episode_end_date"], "episode_end_date")
            if episode_end_date < decision_date:
                raise ValueError(f"{case['episode_id']}: el replay termina antes de la decisión")
            is_reserved = symbol in reserved_set or partition == "reserved"
            prepared.append((
                str(case["episode_id"]),
                symbol,
                str(case["expert"]),
                technique,
                decision_date.isoformat(),
                episode_end_date.isoformat(),
                int(case["horizon_days"]),
                json.dumps(structure, ensure_ascii=False, sort_keys=True),
                None if embedding is None else json.dumps(embedding),
                None if pd.isna(case.get("scenario_id")) else str(case.get("scenario_id")),
                json.dumps(plan, ensure_ascii=False, sort_keys=True),
                json.dumps(revisions or [], ensure_ascii=False, sort_keys=True),
                json.dumps(outcome, ensure_ascii=False, sort_keys=True),
                int(bool(case.get("operated", False))),
                int(bool(case.get("counterfactual", True))),
                failure_reason,
                "reserved" if is_reserved else partition,
                fold_id,
                int(is_reserved),
            ))

        statement = """
            INSERT INTO cases (
                episode_id, symbol, expert, technique, decision_date, episode_end_date,
                horizon_days, structure_json, embedding_json, scenario_id, plan_json,
                revisions_json, outcome_json, operated, counterfactual, failure_reason,
                partition, fold_id, reserved_asset
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        try:
            with self._connect() as connection:
                connection.executemany(statement, prepared)
        except sqlite3.IntegrityError as exc:
            raise ValueError("El lote contiene episode_id duplicado o ya registrado") from exc
        return len(prepared)

    def retrieve(
        self,
        query_embedding: Sequence[float],
        query_symbol: str,
        query_date: Any,
        expert: str,
        horizon_days: int,
        training_end: Any,
        k: int = 5,
        embargo_days: int = 90,
        fold_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Return prior training cases only, excluding reserved assets and nearby self-cases."""
        if k <= 0 or embargo_days < 0:
            raise ValueError("k debe ser positivo y embargo_days no negativo")
        if not fold_id:
            raise ValueError("fold_id es obligatorio para no mezclar espacios latentes entre pliegues")
        query_date = self._utc_timestamp(query_date, "query_date")
        training_end = self._utc_timestamp(training_end, "training_end")
        query = np.asarray(query_embedding, dtype=float)
        if query.ndim != 1 or not np.isfinite(query).all():
            raise ValueError("query_embedding debe ser un vector finito")

        sql = """
            SELECT episode_id, symbol, expert, technique, decision_date, episode_end_date,
                   horizon_days, structure_json, embedding_json, scenario_id, plan_json,
                   revisions_json, outcome_json, operated, counterfactual, failure_reason,
                   partition, fold_id
            FROM cases
            WHERE partition = 'train'
              AND reserved_asset = 0
              AND expert = ?
              AND horizon_days = ?
              AND episode_end_date < ?
              AND episode_end_date <= ?
              AND embedding_json IS NOT NULL
        """
        params: List[Any] = [
            expert,
            int(horizon_days),
            query_date.isoformat(),
            training_end.isoformat(),
        ]
        if fold_id is not None:
            sql += " AND fold_id = ?"
            params.append(fold_id)
        with self._connect() as connection:
            rows = connection.execute(sql, params).fetchall()

        candidates = []
        for row in rows:
            decision_date = self._utc_timestamp(row["decision_date"], "decision_date")
            if row["symbol"] == query_symbol and abs((decision_date - query_date).days) <= embargo_days:
                continue
            vector = np.asarray(json.loads(row["embedding_json"]), dtype=float)
            if vector.shape != query.shape or not np.isfinite(vector).all():
                continue
            candidates.append((row, vector, decision_date))
        if not candidates:
            return []

        matrix = np.vstack([candidate[1] for candidate in candidates])
        euclidean = cdist(query.reshape(1, -1), matrix, metric="euclidean")[0]
        query_norm = np.linalg.norm(query)
        matrix_norm = np.linalg.norm(matrix, axis=1)
        cosine = np.divide(
            matrix @ query,
            matrix_norm * query_norm,
            out=np.zeros(len(matrix), dtype=float),
            where=(matrix_norm * query_norm) > 0,
        )
        order = np.lexsort((euclidean, -cosine))
        results = []
        selected_dates: Dict[str, List[pd.Timestamp]] = {}
        for index in order:
            row, _, decision_date = candidates[index]
            prior_dates = selected_dates.setdefault(row["symbol"], [])
            if any(abs((decision_date - prior).days) <= embargo_days for prior in prior_dates):
                continue
            prior_dates.append(decision_date)
            results.append({
                "episode_id": row["episode_id"],
                "symbol": row["symbol"],
                "expert": row["expert"],
                "technique": row["technique"],
                "decision_date": row["decision_date"],
                "episode_end_date": row["episode_end_date"],
                "horizon_days": row["horizon_days"],
                "structure": json.loads(row["structure_json"]),
                "scenario_id": row["scenario_id"],
                "plan": json.loads(row["plan_json"]),
                "revisions": json.loads(row["revisions_json"]),
                "outcome": json.loads(row["outcome_json"]),
                "operated": bool(row["operated"]),
                "counterfactual": bool(row["counterfactual"]),
                "failure_reason": row["failure_reason"],
                "similarity": float(np.clip(cosine[index], -1.0, 1.0)),
                "distance": float(euclidean[index]),
            })
            if len(results) >= k:
                break
        return results
