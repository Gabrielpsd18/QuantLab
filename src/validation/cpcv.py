"""Combinatorial Purged Cross-Validation (CPCV) para QuantLab ML V3 (Módulo 08).

Implementa:
1. Partición combinatorial de N bloques temporales tomando k bloques de prueba.
2. Purga y embargo adaptados a la duración de los episodios y estilo temporal:
   - Táctico (horas): 24h purga, 2h embargo
   - Swing corto: 7 días purga, 1 día embargo
   - Swing posicional: 30 días purga, 3 días embargo
3. Generación de trayectorias completas de backtest independientes para estimar
   la distribución del rendimiento y evitar sobreajuste por un único pliegue afortunado.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CPCVSplit:
    """Definición de una partición CPCV purgada y embargada."""

    split_id: int
    test_block_indices: Tuple[int, ...]
    train_indices: np.ndarray
    test_indices: np.ndarray
    purged_count: int
    embargoed_count: int


class CombinatorialPurgedCV:
    """Generador de particiones CPCV con purga y embargo estricto."""

    STYLE_SPECS = {
        "tactico": {"purge_hours": 24, "embargo_hours": 2},
        "swing_corto": {"purge_hours": 7 * 24, "embargo_hours": 24},
        "posicional": {"purge_hours": 30 * 24, "embargo_hours": 3 * 24},
        "default": {"purge_hours": 24, "embargo_hours": 6},
    }

    def __init__(
        self,
        n_blocks: int = 6,
        k_test_blocks: int = 2,
        style: str = "tactico",
        purge_hours: Optional[int] = None,
        embargo_hours: Optional[int] = None,
    ):
        if n_blocks <= k_test_blocks:
            raise ValueError(f"n_blocks ({n_blocks}) debe ser mayor que k_test_blocks ({k_test_blocks})")

        self.n_blocks = n_blocks
        self.k_test_blocks = k_test_blocks
        self.style = style.lower().strip()

        style_defaults = self.STYLE_SPECS.get(self.style, self.STYLE_SPECS["default"])
        self.purge_hours = purge_hours if purge_hours is not None else style_defaults["purge_hours"]
        self.embargo_hours = embargo_hours if embargo_hours is not None else style_defaults["embargo_hours"]

    def split(
        self,
        df: pd.DataFrame,
        start_col: str = "date",
        end_col: Optional[str] = None,
    ) -> Iterator[CPCVSplit]:
        """Genera pliegues combinatoriales con purga y embargo a partir de timestamps."""
        n_samples = len(df)
        if n_samples == 0:
            return

        t_start = pd.to_datetime(df[start_col], utc=True)
        if end_col and end_col in df.columns:
            t_end = pd.to_datetime(df[end_col], utc=True)
        else:
            t_end = t_start + pd.Timedelta(hours=self.purge_hours)

        # Assign whole timestamps to the same contiguous block so assets at one
        # decision time cannot be split between train and test.
        unique_times = pd.DatetimeIndex(t_start.unique()).sort_values()
        if len(unique_times) < self.n_blocks:
            raise ValueError(
                f"Se requieren al menos {self.n_blocks} timestamps únicos; se recibieron {len(unique_times)}"
            )
        block_assignments = np.zeros(n_samples, dtype=int)
        time_to_block: Dict[pd.Timestamp, int] = {}
        for b_idx, time_indices in enumerate(np.array_split(np.arange(len(unique_times)), self.n_blocks)):
            for time_index in time_indices:
                time_to_block[unique_times[time_index]] = b_idx
        block_assignments[:] = [time_to_block[pd.Timestamp(timestamp)] for timestamp in t_start]

        # 2. Iterar sobre todas las combinaciones posibles de k bloques de test
        block_combinations = list(itertools.combinations(range(self.n_blocks), self.k_test_blocks))

        purge_delta = pd.Timedelta(hours=self.purge_hours)
        embargo_delta = pd.Timedelta(hours=self.embargo_hours)

        for split_id, test_blocks in enumerate(block_combinations):
            # Identificar índices de test
            test_mask = np.isin(block_assignments, test_blocks)
            test_indices = np.where(test_mask)[0]

            if len(test_indices) == 0:
                continue

            # Candidatos a entrenamiento: bloques que no están en test_blocks
            train_candidates = np.where(~test_mask)[0]
            cand_starts = t_start.iloc[train_candidates]
            cand_ends = t_end.iloc[train_candidates]

            # 3. Purga y Embargo evaluados contra cada bloque de test individual
            overlap_mask = np.zeros(len(train_candidates), dtype=bool)
            embargo_mask = np.zeros(len(train_candidates), dtype=bool)

            for b in test_blocks:
                b_indices = np.where(block_assignments == b)[0]
                if len(b_indices) == 0:
                    continue
                b_start = t_start.iloc[b_indices].min()
                b_end = t_end.iloc[b_indices].max()

                # Solape causal con el bloque de test b
                b_overlap = (cand_starts <= b_end) & (cand_ends >= b_start)
                overlap_mask |= b_overlap

                # Embargo inmediatamente posterior al final del bloque b
                b_embargo_end = b_end + embargo_delta
                b_embargo = (~b_overlap) & (cand_starts >= b_end) & (cand_starts <= b_embargo_end)
                embargo_mask |= b_embargo

            purged_count = int(overlap_mask.sum())
            embargoed_count = int((~overlap_mask & embargo_mask).sum())

            # Máscara final de entrenamiento limpio
            valid_train_mask = ~(overlap_mask | embargo_mask)
            train_indices = train_candidates[valid_train_mask]

            yield CPCVSplit(
                split_id=split_id,
                test_block_indices=test_blocks,
                train_indices=train_indices,
                test_indices=test_indices,
                purged_count=purged_count,
                embargoed_count=embargoed_count,
            )

    @property
    def total_splits(self) -> int:
        """Número total de pliegues combinatoriales generados."""
        from math import comb
        return comb(self.n_blocks, self.k_test_blocks)
