"""
QuantLab ML — Motor de descubrimiento de escenarios (Fase 4).
Módulo de agrupamiento (Clustering) y representación en el espacio latente.

Implementa:
1. Reducción de dimensionalidad opcional (PCA).
2. Descubrimiento de densidad no supervisado con HDBSCAN (identificación de ruido).
3. Modelado probabilístico y asignación blanda con Gaussian Mixture Models (GMM).
4. Evaluación rigurosa de estabilidad temporal y entre semillas (Adjusted Rand Index).
"""

from typing import Dict, Any, Optional, Tuple, List
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.cluster import HDBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score
from scipy.spatial.distance import cdist


class ScenarioClusterer:
    MIN_STABILITY_ARI = 0.70

    """
    Agrupador de escenarios en el espacio latente z_t.
    Combina HDBSCAN para el descubrimiento sin sesgo de grupos densos y detección de ruido,
    junto con Gaussian Mixture Models para la asignación probabilística (blanda) P(S_k | z_t).
    """

    def __init__(
        self,
        min_cluster_size: int = 250,
        min_samples: int = 30,
        pca_components: Optional[int] = 16,
        n_clusters_gmm: Optional[int] = None,
        random_state: int = 42,
    ):
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.pca_components = pca_components
        self.n_clusters_gmm = n_clusters_gmm
        self.random_state = random_state

        self.pca: Optional[PCA] = None
        self.hdbscan: Optional[HDBSCAN] = None
        self.gmm: Optional[GaussianMixture] = None

        self.is_fitted = False
        self.cluster_ids_: List[int] = []
        self.centroids_: Dict[int, np.ndarray] = {}  # En espacio z_t original (32-d)
        self.train_log_likelihood_thresh_: float = -np.inf
        self.centroid_dist_p95_: float = np.inf

    def fit(self, z_train: np.ndarray) -> "ScenarioClusterer":
        """
        Ajusta los algoritmos de clustering estrictamente sobre la partición de entrenamiento.

        Args:
            z_train: Matriz de embeddings de entrenamiento de forma (N, latent_dim).
        """
        if len(z_train) == 0:
            raise ValueError("z_train no puede estar vacío.")

        # 1. Reducción de dimensionalidad opcional (PCA)
        if self.pca_components is not None and self.pca_components < z_train.shape[1]:
            self.pca = PCA(n_components=self.pca_components, random_state=self.random_state)
            z_proj = self.pca.fit_transform(z_train)
        else:
            self.pca = None
            z_proj = z_train

        # 2. HDBSCAN para descubrimiento automático de clusters y ruido
        self.hdbscan = HDBSCAN(
            min_cluster_size=self.min_cluster_size,
            min_samples=self.min_samples,
            metric="euclidean",
            copy=True,
        )
        hdb_labels = self.hdbscan.fit_predict(z_proj)

        # Filtrar etiquetas válidas (excluyendo el ruido -1)
        valid_labels = sorted([lbl for lbl in np.unique(hdb_labels) if lbl != -1])
        n_hdb_clusters = len(valid_labels)

        # Determinar número de clusters para GMM
        if self.n_clusters_gmm is not None:
            k = max(2, self.n_clusters_gmm)
        elif n_hdb_clusters >= 3:
            k = min(n_hdb_clusters, 12)  # Entre 3 y 12 clusters para interpretabilidad
        else:
            k = 5  # Valor por defecto si HDBSCAN encuentra pocos grupos consolidados

        # 3. Gaussian Mixture Models para asignación blanda y densidad
        # Inicialización de medias si HDBSCAN encontró grupos válidos
        init_means = None
        if n_hdb_clusters >= k:
            init_means = np.array([
                z_proj[hdb_labels == lbl].mean(axis=0) for lbl in valid_labels[:k]
            ])

        self.gmm = GaussianMixture(
            n_components=k,
            covariance_type="diag",
            means_init=init_means,
            max_iter=150,
            random_state=self.random_state,
        )
        self.gmm.fit(z_proj)

        self.cluster_ids_ = list(range(k))

        # 4. Calcular centroides en el espacio latente original z_t (32-d)
        gmm_train_labels = self.gmm.predict(z_proj)
        for c_id in self.cluster_ids_:
            mask = gmm_train_labels == c_id
            if np.sum(mask) > 0:
                self.centroids_[c_id] = np.mean(z_train[mask], axis=0)
            else:
                self.centroids_[c_id] = np.zeros(z_train.shape[1])

        # 5. Calibrar umbrales de densidad y distancia para detección OOD
        train_log_probs = self.gmm.score_samples(z_proj)
        self.train_log_likelihood_thresh_ = float(np.percentile(train_log_probs, 5.0))

        # Distancia euclídea mínima al centroide más cercano en el espacio original
        all_centroids_matrix = np.array([self.centroids_[c] for c in self.cluster_ids_])
        dists = cdist(z_train, all_centroids_matrix, metric="euclidean")
        min_dists = np.min(dists, axis=1)
        self.centroid_dist_p95_ = float(np.percentile(min_dists, 95.0))

        self.is_fitted = True
        return self

    def _transform_proj(self, z: np.ndarray) -> np.ndarray:
        """Proyecta con PCA si está ajustado."""
        if self.pca is not None:
            return self.pca.transform(z)
        return z

    def predict(self, z: np.ndarray) -> np.ndarray:
        """
        Asigna el ID de cluster principal (hard assignment) mediante GMM.
        """
        if not self.is_fitted or self.gmm is None:
            raise RuntimeError("El agrupador debe ser ajustado antes de llamar a predict.")
        z_proj = self._transform_proj(z)
        return self.gmm.predict(z_proj)

    def predict_proba(self, z: np.ndarray) -> np.ndarray:
        """
        Calcula las probabilidades posteriores blandas P(S_k | z) para cada escenario.
        Forma: (N, K).
        """
        if not self.is_fitted or self.gmm is None:
            raise RuntimeError("El agrupador debe ser ajustado antes de llamar a predict_proba.")
        z_proj = self._transform_proj(z)
        return self.gmm.predict_proba(z_proj)

    def score_samples(self, z: np.ndarray) -> np.ndarray:
        """
        Calcula el log-likelihood por muestra bajo el modelo GMM.
        """
        if not self.is_fitted or self.gmm is None:
            raise RuntimeError("El agrupador debe ser ajustado antes de llamar a score_samples.")
        z_proj = self._transform_proj(z)
        return self.gmm.score_samples(z_proj)

    def evaluate_stability(
        self,
        z: np.ndarray,
        n_bootstraps: int = 5,
        subsample_ratio: float = 0.8,
        evaluation_z: Optional[np.ndarray] = None,
        groups: Optional[np.ndarray] = None,
        block_size: int = 1,
    ) -> Dict[str, Any]:
        """
        Refit on training subsamples and compare predictions on one fixed evaluation set.
        If groups are supplied, sample contiguous blocks of groups to preserve time structure.
        """
        train_z = np.asarray(z, dtype=np.float64)
        eval_z = train_z if evaluation_z is None else np.asarray(evaluation_z, dtype=np.float64)
        if not self.is_fitted or self.gmm is None:
            raise RuntimeError("El agrupador debe ajustarse antes de evaluar estabilidad.")
        if train_z.ndim != 2 or eval_z.ndim != 2 or train_z.shape[1] != eval_z.shape[1]:
            raise ValueError("Train y evaluación deben ser matrices compatibles de embeddings.")
        if n_bootstraps < 2 or not 0.0 < subsample_ratio < 1.0 or block_size < 1:
            raise ValueError("Bootstrap, proporción y tamaño de bloque no son válidos.")
        if groups is not None and len(groups) != len(train_z):
            raise ValueError("groups debe tener una etiqueta por embedding de entrenamiento.")
        if len(train_z) < 100 or len(eval_z) < 100:
            return {
                "mean_ari": None,
                "std_ari": None,
                "n_bootstraps": 0,
                "evaluation_samples": int(len(eval_z)),
                "stability_status": "INSUFFICIENT_DATA",
            }

        base_preds = self.predict(eval_z)
        ari_scores = []
        for i in range(n_bootstraps):
            rng = np.random.RandomState(self.random_state + i * 17)
            if groups is None:
                indices = rng.choice(
                    len(train_z),
                    size=max(2, int(len(train_z) * subsample_ratio)),
                    replace=False,
                )
            else:
                group_values = np.asarray(groups)
                unique_groups, inverse = np.unique(group_values, return_inverse=True)
                if len(unique_groups) < 2:
                    return {
                        "mean_ari": None,
                        "std_ari": None,
                        "n_bootstraps": 0,
                        "evaluation_samples": int(len(eval_z)),
                        "stability_status": "INSUFFICIENT_GROUPS",
                    }
                target_group_count = min(
                    len(unique_groups),
                    max(2, int(len(unique_groups) * subsample_ratio)),
                )
                selected_groups = set()
                while len(selected_groups) < target_group_count:
                    start = rng.randint(max(1, len(unique_groups) - block_size + 1))
                    end = min(len(unique_groups), start + block_size)
                    selected_groups.update(range(start, end))
                selected_groups = np.fromiter(selected_groups, dtype=int)
                indices = np.flatnonzero(np.isin(inverse, selected_groups))

            bootstrap = ScenarioClusterer(
                min_cluster_size=self.min_cluster_size,
                min_samples=self.min_samples,
                pca_components=self.pca_components,
                n_clusters_gmm=len(self.cluster_ids_),
                random_state=self.random_state + i + 1,
            )
            bootstrap.fit(train_z[indices])
            ari = adjusted_rand_score(base_preds, bootstrap.predict(eval_z))
            ari_scores.append(float(ari))

        mean_ari = float(np.mean(ari_scores))
        std_ari = float(np.std(ari_scores))

        stability_status = (
            "ALTA"
            if mean_ari >= self.MIN_STABILITY_ARI
            else ("MODERADA" if mean_ari >= 0.50 else "BAJA")
        )

        return {
            "mean_ari": mean_ari,
            "std_ari": std_ari,
            "n_bootstraps": n_bootstraps,
            "evaluation_samples": int(len(eval_z)),
            "evaluation_partition": "fixed_validation" if evaluation_z is not None else "training",
            "bootstrap_sampling": "contiguous_group_blocks" if groups is not None else "random_rows",
            "block_size": block_size if groups is not None else None,
            "stability_status": stability_status,
        }
