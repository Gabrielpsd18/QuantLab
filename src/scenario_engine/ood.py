"""
QuantLab ML — Motor de descubrimiento de escenarios (Fase 4).
Módulo de Detección Fuera de Distribución (Out-of-Distribution - OOD).

Garantía metodológica:
Si una estructura de mercado en el espacio latente no encaja de forma representativa
en ningún escenario histórico conocido (baja densidad, distancia extrema al centroide,
o ruido), el sistema emite el veredicto 'estructura desconocida' (OOD) en lugar
de forzar una clasificación o pronóstico erróneo.
"""

from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from .clustering import ScenarioClusterer


class OODDetector:
    """
    Detector de regímenes fuera de distribución (OOD) en el espacio latente z_t.
    """

    def __init__(
        self,
        clusterer: ScenarioClusterer,
        density_quantile: float = 0.05,
        dist_percentile: float = 95.0,
        dist_multiplier: float = 1.30,
    ):
        self.clusterer = clusterer
        self.density_quantile = density_quantile
        self.dist_percentile = dist_percentile
        self.dist_multiplier = dist_multiplier

        self.density_threshold_: float = -np.inf
        self.distance_threshold_: float = np.inf
        self.recon_threshold_: Optional[float] = None
        self.is_fitted = False

    def fit(
        self,
        z_train: np.ndarray,
        train_recon_errors: Optional[np.ndarray] = None,
    ) -> "OODDetector":
        """
        Calibra los límites estrictamente sobre la partición de entrenamiento.
        """
        if not self.clusterer.is_fitted:
            raise ValueError("El clusterer debe estar ajustado antes de calibrar el OODDetector.")

        # 1. Umbral de densidad (GMM log-likelihood)
        log_probs = self.clusterer.score_samples(z_train)
        self.density_threshold_ = float(np.percentile(log_probs, self.density_quantile * 100.0))

        # 2. Umbral de distancia euclídea al centroide más cercano en espacio original
        all_centroids = np.array([self.clusterer.centroids_[c] for c in self.clusterer.cluster_ids_])
        dists = cdist(z_train, all_centroids, metric="euclidean")
        min_dists = np.min(dists, axis=1)
        self.distance_threshold_ = float(np.percentile(min_dists, self.dist_percentile)) * self.dist_multiplier

        # 3. Umbral opcional de error de reconstrucción
        if train_recon_errors is not None and len(train_recon_errors) > 0:
            self.recon_threshold_ = float(np.percentile(train_recon_errors, 97.5))

        self.is_fitted = True
        return self

    def score_ood(
        self,
        z: np.ndarray,
        recon_errors: Optional[np.ndarray] = None,
    ) -> pd.DataFrame:
        """
        Evalúa un conjunto de ventanas z_t y determina si son fuera de distribución (OOD).

        Returns:
            DataFrame con columnas:
            - is_ood (bool): True si es anomalía / estructura desconocida.
            - ood_score (float [0, 1]): Nivel continuo de anomalía.
            - verdict (str): 'estructura_desconocida' o 'conocida'.
            - reason (str): Causa diagnóstica de la anomalía.
            - primary_scenario (int): Escenario asignado (-1 si es OOD).
            - max_prob (float): Confianza de la asignación blanda.
        """
        if not self.is_fitted:
            raise RuntimeError("El detector OOD debe calibrarse con datos de entrenamiento primero.")

        n_samples = len(z)
        if n_samples == 0:
            return pd.DataFrame()

        # Densidad GMM
        log_probs = self.clusterer.score_samples(z)
        low_density_mask = log_probs < self.density_threshold_

        # Distancia al centroide más cercano
        all_centroids = np.array([self.clusterer.centroids_[c] for c in self.clusterer.cluster_ids_])
        dists = cdist(z, all_centroids, metric="euclidean")
        min_dists = np.min(dists, axis=1)
        nearest_cluster_indices = np.argmin(dists, axis=1)
        nearest_clusters = [self.clusterer.cluster_ids_[idx] for idx in nearest_cluster_indices]
        high_distance_mask = min_dists > self.distance_threshold_

        # Probabilidades blandas
        probs = self.clusterer.predict_proba(z)
        max_probs = np.max(probs, axis=1)

        # Reconstrucción
        high_recon_mask = np.zeros(n_samples, dtype=bool)
        if recon_errors is not None and self.recon_threshold_ is not None:
            high_recon_mask = recon_errors > self.recon_threshold_

        # Puntuación OOD continua [0, 1]
        norm_dist = np.clip(min_dists / (self.distance_threshold_ + 1e-6), 0.0, 2.0) / 2.0
        norm_density = 1.0 - (1.0 / (1.0 + np.exp(-0.05 * (log_probs - self.density_threshold_))))
        ood_score = np.clip(0.6 * norm_dist + 0.4 * norm_density, 0.0, 1.0)

        # Criterio booleano conjunto
        is_ood = low_density_mask | high_distance_mask | high_recon_mask

        # Razones diagnósticas
        reasons = []
        for i in range(n_samples):
            if not is_ood[i]:
                reasons.append("normal")
            elif high_distance_mask[i] and low_density_mask[i]:
                reasons.append("distancia_extrema_y_baja_densidad")
            elif high_distance_mask[i]:
                reasons.append("distancia_extrema_al_centroide")
            elif low_density_mask[i]:
                reasons.append("baja_densidad_probabilistica")
            elif high_recon_mask[i]:
                reasons.append("alto_error_de_reconstruccion")
            else:
                reasons.append("atípico_general")

        primary_scenario = [
            -1 if is_ood[i] else nearest_clusters[i]
            for i in range(n_samples)
        ]

        verdict = ["estructura_desconocida" if is_ood[i] else "conocida" for i in range(n_samples)]

        return pd.DataFrame({
            "is_ood": is_ood,
            "ood_score": np.round(ood_score, 4),
            "verdict": verdict,
            "reason": reasons,
            "primary_scenario": primary_scenario,
            "confidence": np.round(max_probs, 4),
            "min_centroid_dist": np.round(min_dists, 4),
            "log_prob": np.round(log_probs, 2),
        })
