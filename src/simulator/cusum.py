"""Filtro CUSUM simétrico y cálculo de pesos de unicidad muestral (López de Prado).

Módulo V3 para detección de eventos informativos y corrección de dependencia
temporal entre episodios solapados.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple, Union
import numpy as np
import pandas as pd


def cusum_filter(
    prices: Union[pd.Series, np.ndarray],
    threshold: Union[float, pd.Series, np.ndarray],
    expected_return: float = 0.0,
) -> pd.DatetimeIndex | np.ndarray:
    """Aplica el filtro CUSUM simétrico sobre una serie de precios.
    
    Genera un evento cuando el acumulador positivo supera +threshold
    o el acumulador negativo cae por debajo de -threshold.
    
    Args:
        prices: Serie de precios con DatetimeIndex o array de precios.
        threshold: Umbral h (escalar o serie de volatilidad/ATR).
        expected_return: Media esperada de los retornos (típicamente 0).
        
    Returns:
        Índices o fechas de las barras donde se detectó un evento.
    """
    is_series = isinstance(prices, pd.Series)
    index = prices.index if is_series else np.arange(len(prices))
    p_values = prices.values if is_series else np.asarray(prices, dtype=float)

    if len(p_values) < 2:
        return index[:0]

    # Retornos logarítmicos
    log_returns = np.diff(np.log(p_values))

    if isinstance(threshold, pd.Series):
        h_values = threshold.values[1:]
    elif isinstance(threshold, np.ndarray):
        h_values = threshold[1:] if len(threshold) == len(p_values) else threshold
    else:
        h_values = np.full(len(log_returns), float(threshold))

    events: List[int] = []
    s_pos = 0.0
    s_neg = 0.0

    for i, (ret, h) in enumerate(zip(log_returns, h_values)):
        # Retorno centrado
        diff = ret - expected_return
        s_pos = max(0.0, s_pos + diff)
        s_neg = min(0.0, s_neg + diff)

        # Barra del evento corresponde al índice i + 1 en precios
        if s_pos >= h:
            events.append(i + 1)
            s_pos = 0.0
        elif s_neg <= -h:
            events.append(i + 1)
            s_neg = 0.0

    return index[events]


def compute_concurrency_and_uniqueness(
    event_intervals: Sequence[Tuple[pd.Timestamp, pd.Timestamp]],
    time_index: Optional[pd.DatetimeIndex] = None,
    group_labels: Optional[Sequence[object]] = None,
) -> Tuple[np.ndarray, float]:
    """Calcula la unicidad de cada episodio y la unicidad media del dataset (López de Prado).
    
    Args:
        event_intervals: Lista de tuplas (fecha_inicio, fecha_fin) para cada episodio.
        time_index: Opcional, cuadrícula de tiempo común. Si es None, se construye
                    con los puntos de inicio y fin de todos los intervalos.
        group_labels: Opcional. Calcula concurrencia solo entre episodios del mismo
                      grupo, por ejemplo, dentro de cada experto.
                    
    Returns:
        Tupla con (array_unicidad_por_episodio, unicidad_media_global).
    """
    if not event_intervals:
        return np.array([]), 0.0

    n_events = len(event_intervals)
    if group_labels is not None:
        labels = np.asarray(group_labels, dtype=object)
        if len(labels) != n_events:
            raise ValueError("group_labels debe tener la misma longitud que event_intervals")
        group_codes, _ = pd.factorize(labels, sort=False)
        uniqueness = np.zeros(n_events, dtype=float)
        for group_code in np.unique(group_codes):
            indices = np.flatnonzero(group_codes == group_code)
            group_scores, _ = compute_concurrency_and_uniqueness(
                [event_intervals[index] for index in indices],
            )
            uniqueness[indices] = group_scores
        return uniqueness, float(np.mean(uniqueness))

    starts = pd.DatetimeIndex([pd.Timestamp(start) for start, _ in event_intervals])
    ends = pd.DatetimeIndex([pd.Timestamp(end) for _, end in event_intervals])

    if time_index is None:
        grid = starts.append(ends).unique().sort_values()
    else:
        grid = pd.DatetimeIndex(time_index)

    grid_values = grid.asi8
    start_positions = np.searchsorted(grid_values, starts.asi8, side="left")
    end_positions = np.searchsorted(grid_values, ends.asi8, side="right")

    concurrency_delta = np.zeros(len(grid) + 1, dtype=np.int64)
    np.add.at(concurrency_delta, start_positions, 1)
    np.add.at(concurrency_delta, end_positions, -1)
    concurrency = np.cumsum(concurrency_delta[:-1])
    inverse_concurrency = np.divide(
        1.0,
        concurrency,
        out=np.zeros(len(grid), dtype=float),
        where=concurrency > 0,
    )
    inverse_prefix = np.concatenate(([0.0], np.cumsum(inverse_concurrency)))
    covered_points = end_positions - start_positions
    uniqueness = np.ones(n_events, dtype=float)
    valid_ranges = covered_points > 0
    uniqueness[valid_ranges] = (
        inverse_prefix[end_positions[valid_ranges]]
        - inverse_prefix[start_positions[valid_ranges]]
    ) / covered_points[valid_ranges]

    mean_uniqueness = float(np.mean(uniqueness)) if n_events > 0 else 0.0
    return uniqueness, mean_uniqueness


def sample_weights_by_uniqueness(uniqueness_scores: np.ndarray) -> np.ndarray:
    """Normaliza las puntuaciones de unicidad como pesos muestrales (sample_weights)."""
    if len(uniqueness_scores) == 0:
        return np.array([])
    total = np.sum(uniqueness_scores)
    if total <= 0:
        return np.full(len(uniqueness_scores), 1.0 / len(uniqueness_scores))
    return uniqueness_scores / total
