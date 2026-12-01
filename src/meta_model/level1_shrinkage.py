"""Orquestador Nivel 1: Contracción Jerárquica (Empirical Bayes) y Régimen HMM (V3).

Implementa (Módulo 06 §4 / Hipótesis H5 y H6):
1. Matriz de competencia 3D: Experto x Escenario x Régimen HMM (3 estados).
2. Contracción jerárquica de Bayes Empírico (Shrinkage de James-Stein):
   Contrae celdas con pocas muestras hacia el prior del régimen y del experto,
   evitando el colapso a "cero celdas factibles" observado en V2.
3. Clasificación estricta de estado de celda: factible, no_factible, desconocido.
4. Ponderación adaptativa de Nivel 1 para el arbitraje de señales.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata


@dataclass
class CompetenceCell:
    """Estado y estimación de una celda de la matriz de competencia."""

    expert: str
    scenario_id: int
    regime_state: int              # 0: Bajista, 1: Neutro, 2: Alcista
    status: str                    # "factible", "no_factible", "desconocido"
    raw_mean_R: float
    shrunk_mean_R: float
    shrinkage_factor_B: float      # Factor B en [0, 1] (1 = máxima contracción al prior)
    sample_size_n: int
    confidence_lower_bound: float
    confidence_upper_bound: float
    adjusted_p: float = 1.0


class HierarchicalCompetenceMatrix:
    """Matriz de competencia con contracción jerárquica y condicionamiento a régimen HMM."""

    def __init__(
        self,
        min_cell_samples: int = 15,
        target_edge_threshold_R: float = 0.04, # Umbral mínimo de ventaja en R
        confidence_level: float = 0.90,
    ):
        self.min_cell_samples = min_cell_samples
        self.target_edge_threshold_R = target_edge_threshold_R
        self.confidence_level = confidence_level
        self.cells: Dict[Tuple[str, int, int], CompetenceCell] = {}
        self.expert_priors: Dict[Tuple[str, int], float] = {} # Prior (expert, regime)
        self.global_mean: float = 0.0
        self.is_fitted: bool = False

    def fit(
        self,
        episodes_df: pd.DataFrame,
    ) -> HierarchicalCompetenceMatrix:
        """Ajusta la contracción jerárquica sobre episodios resueltos históricos."""
        resolved = episodes_df[episodes_df["outcome_status"] == "resolved"].copy()
        if resolved.empty:
            raise ValueError("No hay episodios resueltos para ajustar la matriz de competencia.")

        r_col = "episode_return_R_net" if "episode_return_R_net" in resolved.columns else "episode_return_R"
        exp_col = "expert_name" if "expert_name" in resolved.columns else ("expert" if "expert" in resolved.columns else "expert_name")
        scen_col = "scenario_id" if "scenario_id" in resolved.columns else "scenario"
        reg_col = "regime_state" if "regime_state" in resolved.columns else "regime"

        # Asignar valores por defecto si no existen
        if exp_col not in resolved.columns:
            resolved[exp_col] = "BreakoutExpert"
        if scen_col not in resolved.columns:
            resolved[scen_col] = 0
        if reg_col not in resolved.columns:
            resolved[reg_col] = 1 # Neutro por defecto

        self.global_mean = float(resolved[r_col].mean())
        global_variance = max(1e-4, float(resolved[r_col].var()))

        # 1. Calcular priors de primer nivel: Media por (experto, régimen)
        prior_group = resolved.groupby([exp_col, reg_col])[r_col].agg(["mean", "count"]).reset_index()
        for _, row in prior_group.iterrows():
            key = (str(row[exp_col]), int(row[reg_col]))
            # Contracción hacia la media global si hay pocas muestras
            n_p = row["count"]
            weight = n_p / (n_p + 10.0)
            self.expert_priors[key] = (weight * row["mean"]) + ((1.0 - weight) * self.global_mean)

        # 2. Varianza entre celdas (tau^2) para el shrinkage de James-Stein
        cell_means = resolved.groupby([exp_col, scen_col, reg_col])[r_col].mean()
        tau_sq = max(1e-4, float(np.var(cell_means)))

        # 3. Calcular celdas individuales con contracción
        cell_groups = resolved.groupby([exp_col, scen_col, reg_col])
        for (expert, scen, reg), group in cell_groups:
            n = len(group)
            y_bar = float(group[r_col].mean())
            s_var = max(1e-4, float(group[r_col].var(ddof=1) if n > 1 else global_variance))

            prior = self.expert_priors.get((str(expert), int(reg)), self.global_mean)

            # Factor de contracción B: B -> 1 si n es pequeño, B -> 0 si n es grande
            B = float(s_var / (s_var + (n * tau_sq)))
            B = np.clip(B, 0.0, 1.0)

            # Estimador contraído de Bayes Empírico
            shrunk_mean = ((1.0 - B) * y_bar) + (B * prior)

            # Intervalo de confianza aproximado sobre la media contraída
            se = np.sqrt(s_var / max(1, n))
            z_crit = 1.645 # 90% confianza
            ci_lower = shrunk_mean - (z_crit * se)
            ci_upper = shrunk_mean + (z_crit * se)

            # Determinación de estado
            if n < self.min_cell_samples:
                status = "desconocido"
            elif ci_lower > self.target_edge_threshold_R:
                status = "factible"
            elif shrunk_mean <= 0.0:
                status = "no_factible"
            else:
                status = "desconocido"

            cell_obj = CompetenceCell(
                expert=str(expert),
                scenario_id=int(scen),
                regime_state=int(reg),
                status=status,
                raw_mean_R=round(y_bar, 4),
                shrunk_mean_R=round(shrunk_mean, 4),
                shrinkage_factor_B=round(B, 4),
                sample_size_n=n,
                confidence_lower_bound=round(ci_lower, 4),
                confidence_upper_bound=round(ci_upper, 4),
            )
            self.cells[(str(expert), int(scen), int(reg))] = cell_obj

        # Benjamini-Hochberg across the observed expert/scenario/regime cells.
        # Use the same one-sided edge threshold as the admission decision.
        ordered = sorted(self.cells.values(),key=lambda cell: cell.expert)
        p_values = []
        for cell in ordered:
            se = max((cell.confidence_upper_bound-cell.confidence_lower_bound)/(2*1.645),1e-8)
            p_values.append(norm.sf((cell.shrunk_mean_R-self.target_edge_threshold_R)/se)
                            if cell.sample_size_n >= self.min_cell_samples else 1.)
        ranks = rankdata(p_values,method="max")
        order = np.argsort(p_values)
        adjusted = np.minimum.accumulate((np.asarray(p_values)*len(p_values)/ranks)[order][::-1])[::-1]
        for index, adj in zip(order,adjusted):
            cell = ordered[index]
            cell.adjusted_p = min(float(adj),1.)
            if cell.status == "factible" and cell.adjusted_p > .05:
                cell.status = "desconocido"
        self.is_fitted = True
        return self

    def get_cell(self, expert: str, scenario_id: int, regime_state: int) -> CompetenceCell:
        """Recupera la celda contraída o genera una celda a priori si es inédita."""
        key = (str(expert), int(scenario_id), int(regime_state))
        if key in self.cells:
            return self.cells[key]

        prior = self.expert_priors.get((str(expert), int(regime_state)), self.global_mean)
        return CompetenceCell(
            expert=str(expert),
            scenario_id=int(scenario_id),
            regime_state=int(regime_state),
            status="desconocido",
            raw_mean_R=0.0,
            shrunk_mean_R=prior,
            shrinkage_factor_B=1.0,
            sample_size_n=0,
            confidence_lower_bound=-0.5,
            confidence_upper_bound=+0.5,
        )

    def compute_weights(
        self,
        active_experts: List[str],
        scenario_id: int,
        regime_state: int,
    ) -> Dict[str, float]:
        """Calcula pesos adaptativos de Nivel 1 basados en la ventaja contraída de cada celda."""
        if not active_experts:
            return {}

        raw_scores = {}
        for exp in active_experts:
            cell = self.get_cell(exp, scenario_id, regime_state)
            if cell.status == "factible":
                raw_scores[exp] = max(0.01, cell.shrunk_mean_R)
            elif cell.status == "desconocido":
                raw_scores[exp] = 0.05 # Peso base pequeño para exploración
            else:
                raw_scores[exp] = 0.00 # Exclusión activa de expertos no factibles

        total = sum(raw_scores.values())
        if total <= 0:
            # Si ninguno es factible, peso uniforme mínimo
            return {exp: 1.0 / len(active_experts) for exp in active_experts}

        return {exp: score / total for exp, score in raw_scores.items()}
