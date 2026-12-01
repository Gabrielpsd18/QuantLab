"""Global-date walk-forward folds, replay-aware purging, and test controls."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WalkForwardFold:
    fold_id: str
    train_end: str
    validation_start: str
    validation_end: str

    def __post_init__(self) -> None:
        train_end = pd.Timestamp(self.train_end)
        validation_start = pd.Timestamp(self.validation_start)
        validation_end = pd.Timestamp(self.validation_end)
        if not (train_end < validation_start <= validation_end):
            raise ValueError(f"Fechas inválidas en el pliegue {self.fold_id}")


DEFAULT_WALK_FORWARD_FOLDS = (
    WalkForwardFold("F1", "2020-12-31", "2021-01-01", "2021-12-31"),
    WalkForwardFold("F2", "2021-12-31", "2022-01-01", "2022-12-31"),
    WalkForwardFold("F3", "2022-12-31", "2023-01-01", "2023-12-31"),
    WalkForwardFold("F4", "2023-12-31", "2024-01-01", "2024-12-31"),
)

FINAL_TEST_START = "2025-01-01"
FINAL_TEST_END = "2025-12-31"


def _utc_dates(series: pd.Series, column: str) -> pd.Series:
    try:
        return pd.to_datetime(series, utc=True, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"La columna {column} debe contener fechas válidas") from exc


def split_episode_fold(
    episodes: pd.DataFrame,
    fold: WalkForwardFold,
    reserved_assets: Iterable[str] = (),
    embargo_days: int = 7,
    date_col: str = "decision_date",
    end_date_col: str = "episode_end_date",
    symbol_col: str = "symbol",
) -> Dict[str, pd.DataFrame]:
    """Split one fold using global dates and actual episode completion dates."""
    required = {date_col, end_date_col, symbol_col}
    missing = required.difference(episodes.columns)
    if missing:
        raise ValueError(
            "La purga requiere fecha de decisión y fin real del replay; "
            f"faltan: {sorted(missing)}"
        )
    if embargo_days < 0:
        raise ValueError("embargo_days no puede ser negativo")

    data = episodes.copy()
    decision_dates = _utc_dates(data[date_col], date_col)
    end_dates = _utc_dates(data[end_date_col], end_date_col)
    train_end = pd.Timestamp(fold.train_end, tz="UTC")
    validation_start = pd.Timestamp(fold.validation_start, tz="UTC")
    validation_end = pd.Timestamp(fold.validation_end, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
    embargo_start = validation_start - pd.Timedelta(days=embargo_days)
    reserved = set(reserved_assets)
    is_reserved = data[symbol_col].isin(reserved)

    train_mask = (
        (decision_dates <= train_end)
        & (end_dates <= train_end)
        & (end_dates < embargo_start)
        & ~is_reserved
    )
    validation_mask = (
        (decision_dates >= validation_start)
        & (decision_dates <= validation_end)
        & (end_dates <= validation_end)
        & ~is_reserved
    )
    holdout_mask = (
        (decision_dates >= validation_start)
        & (decision_dates <= validation_end)
        & (end_dates <= validation_end)
        & is_reserved
    )
    train = data.loc[train_mask].copy()
    validation = data.loc[validation_mask].copy()
    holdout = data.loc[holdout_mask].copy()
    train["partition"] = "train"
    validation["partition"] = "validation"
    holdout["partition"] = "reserved_validation"
    return {"train": train, "validation": validation, "reserved_validation": holdout}


def split_final_test(
    episodes: pd.DataFrame,
    reserved_assets: Iterable[str] = (),
    date_col: str = "decision_date",
    end_date_col: str = "episode_end_date",
    symbol_col: str = "symbol",
) -> Dict[str, pd.DataFrame]:
    """Select complete 2025 outcomes; the caller must claim a one-use guard."""
    required = {date_col, end_date_col, symbol_col}
    missing = required.difference(episodes.columns)
    if missing:
        raise ValueError(f"Faltan columnas para el test final: {sorted(missing)}")
    dates = _utc_dates(episodes[date_col], date_col)
    end_dates = _utc_dates(episodes[end_date_col], end_date_col)
    start = pd.Timestamp(FINAL_TEST_START, tz="UTC")
    end = pd.Timestamp(FINAL_TEST_END, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
    mask = (dates >= start) & (dates <= end) & (end_dates <= end)
    if "outcome_status" in episodes:
        mask &= episodes["outcome_status"].eq("resolved")
    selected = episodes.loc[mask].copy()
    reserved = set(reserved_assets)
    selected["partition"] = np.where(
        selected[symbol_col].isin(reserved), "reserved_final_test", "final_test"
    )
    return {
        "final_test": selected[selected["partition"] == "final_test"].copy(),
        "reserved_final_test": selected[
            selected["partition"] == "reserved_final_test"
        ].copy(),
    }


def overlap_sample_weights(
    episodes: pd.DataFrame,
    date_col: str = "decision_date",
    end_date_col: str = "episode_end_date",
    group_cols: Iterable[str] = ("symbol", "expert", "horizon_days"),
) -> pd.Series:
    """Weight overlapping episodes by inverse simultaneous exposure per asset."""
    required = {date_col, end_date_col, *group_cols}
    missing = required.difference(episodes.columns)
    if missing:
        raise ValueError(f"Faltan columnas para ponderar solapamientos: {sorted(missing)}")
    if episodes.empty:
        return pd.Series(dtype=float, index=episodes.index, name="sample_weight")

    original_index = episodes.index
    data = episodes.reset_index(drop=True)
    starts = _utc_dates(data[date_col], date_col)
    ends = _utc_dates(data[end_date_col], end_date_col)
    if (ends < starts).any():
        raise ValueError("Un episodio no puede terminar antes de su decisión")

    weights = pd.Series(1.0, index=original_index, name="sample_weight")
    grouped = data.groupby(list(group_cols), sort=False, dropna=False).indices
    for indices in grouped.values():
        events = []
        for index in indices:
            start = starts.iloc[index]
            end_exclusive = ends.iloc[index] + pd.Timedelta(nanoseconds=1)
            events.append((start, 1, index))
            events.append((end_exclusive, -1, index))
        events.sort(key=lambda event: (event[0], event[1]))
        active = set()
        max_overlap: Dict[int, int] = {int(index): 1 for index in indices}
        for _, change, index in events:
            if change < 0:
                active.discard(index)
            else:
                active.add(index)
                concurrency = len(active)
                for active_index in active:
                    max_overlap[active_index] = max(max_overlap[active_index], concurrency)
        for index, concurrency in max_overlap.items():
            weights.iloc[index] = 1.0 / concurrency
    return weights


def split_train_calibration(
    train_episodes: pd.DataFrame,
    calibration_days: int = 365,
    date_col: str = "decision_date",
    end_date_col: str = "episode_end_date",
) -> Dict[str, pd.DataFrame]:
    """Reserve a trailing chronological block for calibration without label overlap."""
    required = {date_col, end_date_col}
    missing = required.difference(train_episodes.columns)
    if missing:
        raise ValueError(f"Faltan columnas para el corte de calibración: {sorted(missing)}")
    if calibration_days <= 0:
        raise ValueError("calibration_days debe ser positivo")
    if train_episodes.empty:
        raise ValueError("No hay episodios para separar entrenamiento y calibración")

    decisions = _utc_dates(train_episodes[date_col], date_col)
    ends = _utc_dates(train_episodes[end_date_col], end_date_col)
    calibration_start = decisions.max().normalize() - pd.Timedelta(days=calibration_days - 1)
    fit_mask = (decisions < calibration_start) & (ends < calibration_start)
    calibration_mask = decisions >= calibration_start
    fit = train_episodes.loc[fit_mask].copy()
    calibration = train_episodes.loc[calibration_mask].copy()
    if fit.empty or calibration.empty:
        raise ValueError("Los episodios no cubren un bloque separado de calibración")
    return {"fit": fit, "calibration": calibration}


class FinalTestGuard:
    """Persistently claims the final test before it is evaluated."""

    def __init__(self, state_path: Path):
        self.state_path = Path(state_path)

    def consume(
        self,
        test_episodes: pd.DataFrame,
        model_identifier: str,
        confirmed: bool = False,
    ) -> str:
        if not confirmed:
            raise PermissionError("El test final requiere confirmación explícita")
        if test_episodes.empty:
            raise ValueError("No se puede consumir un test final vacío")
        if not model_identifier.strip():
            raise ValueError("model_identifier no puede estar vacío")
        if "episode_id" not in test_episodes:
            raise ValueError("El test final debe tener episode_id estable")

        episode_ids = sorted(test_episodes["episode_id"].astype(str))
        digest = hashlib.sha256(
            (model_identifier + "\n" + "\n".join(episode_ids)).encode("utf-8")
        ).hexdigest()
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.state_path.with_suffix(self.state_path.suffix + ".lock")
        try:
            lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise RuntimeError("Hay otra ejecución o una reserva previa del test final") from exc

        try:
            if self.state_path.exists():
                raise RuntimeError("El test final ya fue consumido; un cambio exige un nuevo test")
            payload = {
                "consumed_at_utc": datetime.now(timezone.utc).isoformat(),
                "model_identifier": model_identifier,
                "episode_count": len(episode_ids),
                "episode_ids_sha256": hashlib.sha256("\n".join(episode_ids).encode("utf-8")).hexdigest(),
                "evaluation_sha256": digest,
            }
            temporary_path = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
            with temporary_path.open("w", encoding="utf-8") as state_file:
                json.dump(payload, state_file, indent=2)
                state_file.flush()
                os.fsync(state_file.fileno())
            os.replace(temporary_path, self.state_path)
            return digest
        finally:
            os.close(lock_fd)
            try:
                lock_path.unlink()
            except FileNotFoundError:
                pass


def block_bootstrap_mean_interval(
    episodes: pd.DataFrame,
    value_col: str = "episode_return_R",
    date_col: str = "decision_date",
    block_days: int = 30,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    random_state: int = 42,
) -> Dict[str, float]:
    """Bootstrap shared contiguous date blocks across all assets."""
    if block_days <= 0 or n_bootstrap <= 0 or not 0 < confidence < 1:
        raise ValueError("Parámetros de bootstrap inválidos")
    if value_col not in episodes or date_col not in episodes:
        raise ValueError(f"Se requieren las columnas {date_col} y {value_col}")
    data = episodes[[date_col, value_col]].copy()
    data[date_col] = _utc_dates(data[date_col], date_col)
    data[value_col] = pd.to_numeric(data[value_col], errors="coerce")
    data = data.dropna()
    if data.empty:
        raise ValueError("No hay resultados válidos para bootstrap")

    origin = data[date_col].min().normalize()
    data["_block"] = ((data[date_col] - origin).dt.days // block_days).astype(int)
    block_ids = data["_block"].unique()
    rng = np.random.default_rng(random_state)
    means = np.empty(n_bootstrap, dtype=float)
    for index in range(n_bootstrap):
        sampled = rng.choice(block_ids, size=len(block_ids), replace=True)
        sampled_values = np.concatenate([
            data.loc[data["_block"] == block_id, value_col].to_numpy()
            for block_id in sampled
        ])
        means[index] = sampled_values.mean()
    alpha = (1.0 - confidence) / 2.0
    return {
        "mean": float(data[value_col].mean()),
        "lower": float(np.quantile(means, alpha)),
        "upper": float(np.quantile(means, 1.0 - alpha)),
        "block_days": int(block_days),
        "n_blocks": int(len(block_ids)),
        "n_observations": int(len(data)),
    }
