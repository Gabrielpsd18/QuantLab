"""Orquestador Nivel 0: Algoritmos de combinación online para QuantLab ML V3 (Módulo 06 §3).

Implementa:
1. Promedio Simple (Línea base mínima incondicional).
2. Algoritmo Hedge (Multiplicative Weights Update).
3. Algoritmo Fixed Share (Herbster & Warmuth, 1998) con parámetro alfa de cesión
   para adaptarse dinámicamente cuando el mejor experto cambia por deriva de régimen.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence
import numpy as np


class SimpleAverageCombiner:
    """Línea base incondicional de Nivel 0: Ponderación idéntica entre expertos activos."""

    @staticmethod
    def combine(predictions: Sequence[float], active_mask: Optional[Sequence[bool]] = None) -> float:
        preds = np.asarray(predictions, dtype=float)
        if active_mask is not None:
            mask = np.asarray(active_mask, dtype=bool)
            if not np.any(mask):
                return 0.50 # Abstención neutra
            preds = preds[mask]
        return float(np.mean(preds))


class HedgeCombiner:
    """Algoritmo Hedge (Multiplicative Weights) para ponderación adaptativa de expertos."""

    def __init__(self, n_experts: int, learning_rate: float = 0.10):
        if n_experts <= 0:
            raise ValueError("El número de expertos debe ser positivo")
        self.n_experts = n_experts
        self.eta = learning_rate
        self.weights = np.full(n_experts, 1.0 / n_experts)

    def predict(self, expert_predictions: Sequence[float], active_mask: Optional[Sequence[bool]] = None) -> float:
        """Calcula la predicción ponderada."""
        preds = np.asarray(expert_predictions, dtype=float)
        w = self.weights.copy()
        if active_mask is not None:
            mask = np.asarray(active_mask, dtype=bool)
            if not np.any(mask):
                return 0.50
            w[~mask] = 0.0
            if np.sum(w) > 0:
                w /= np.sum(w)
            else:
                return float(np.mean(preds[mask]))
        return float(np.sum(w * preds))

    def update(self, losses: Sequence[float]) -> np.ndarray:
        """Actualiza los pesos multiplicativamente según las pérdidas observadas en [0, 1]."""
        loss_arr = np.clip(np.asarray(losses, dtype=float), 0.0, 1.0)
        # w_i <- w_i * exp(-eta * loss_i)
        self.weights *= np.exp(-self.eta * loss_arr)
        sum_w = np.sum(self.weights)
        if sum_w > 0:
            self.weights /= sum_w
        else:
            self.weights = np.full(self.n_experts, 1.0 / self.n_experts)
        return self.weights.copy()


class FixedShareCombiner:
    """Algoritmo Fixed Share: cede una fracción alfa del peso para seguir al mejor experto cambiante."""

    def __init__(self, n_experts: int, learning_rate: float = 0.10, share_rate: float = 0.05):
        if n_experts <= 0:
            raise ValueError("El número de expertos debe ser positivo")
        if not (0.0 <= share_rate <= 1.0):
            raise ValueError("La tasa de cesión (share_rate) alfa debe estar en [0, 1]")
        self.n_experts = n_experts
        self.eta = learning_rate
        self.alpha = share_rate
        self.weights = np.full(n_experts, 1.0 / n_experts)

    def predict(self, expert_predictions: Sequence[float], active_mask: Optional[Sequence[bool]] = None) -> float:
        """Calcula la predicción ponderada actual."""
        preds = np.asarray(expert_predictions, dtype=float)
        w = self.weights.copy()
        if active_mask is not None:
            mask = np.asarray(active_mask, dtype=bool)
            if not np.any(mask):
                return 0.50
            w[~mask] = 0.0
            if np.sum(w) > 0:
                w /= np.sum(w)
            else:
                return float(np.mean(preds[mask]))
        return float(np.sum(w * preds))

    def update(self, losses: Sequence[float]) -> np.ndarray:
        """Paso de actualización multiplicativa + cesión de peso compartida."""
        loss_arr = np.clip(np.asarray(losses, dtype=float), 0.0, 1.0)

        # 1. Pérdida exponencial (Hedge)
        v = self.weights * np.exp(-self.eta * loss_arr)
        total_v = np.sum(v)
        if total_v > 0:
            v /= total_v
        else:
            v = np.full(self.n_experts, 1.0 / self.n_experts)

        # 2. Fixed Share: redistribución de una fracción alfa
        # w_i = (1 - alpha) * v_i + (alpha / N) * sum(v)
        pool = self.alpha * np.sum(v)
        self.weights = ((1.0 - self.alpha) * v) + (pool / self.n_experts)

        # Normalizar para garantizar suma 1 exacta
        self.weights /= np.sum(self.weights)
        return self.weights.copy()
