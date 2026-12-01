"""Detector de régimen de mercado HMM de 3 estados para QuantLab ML V3 (Módulo 04 §3).

Implementación de un Modelo de Markov Oculto Gaussiano (Gaussian HMM)
desarrollado en NumPy/SciPy para garantizar máxima portabilidad sin dependencias
de compilación en C.

Incluye:
- Algoritmo EM (Baum-Welch) para estimación de parámetros (medias, covarianzas, transiciones).
- Algoritmo Forward-Backward para probabilidades posteriores suaves P(estado_t = k | datos).
- Algoritmo de Viterbi para la trayectoria de estados más probable.
- **Alineación Canónica de Estados:** ordena los estados según el retorno medio:
    Estado 0: Bajista (menor retorno medio)
    Estado 1: Neutro / Consolidación
    Estado 2: Alcista (mayor retorno medio)
- Cálculo del segundo eje de contexto: Percentil de volatilidad empírico (módulo 04 §4).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from scipy.stats import norm


@dataclass
class RegimeStateOutput:
    """Salida estructurada del régimen de mercado para un instante t."""

    regime_state: int              # 0: Bajista, 1: Neutro, 2: Alcista
    regime_label: str              # "bearish", "neutral", "bullish"
    regime_probabilities: np.ndarray # [P(0), P(1), P(2)]
    volatility_percentile: float   # Percentil de volatilidad en [0, 1]


class CanonicalGaussianHMM:
    """Gaussian HMM de 3 estados con alineación canónica de régimen."""

    def __init__(
        self,
        n_states: int = 3,
        n_iter: int = 50,
        tol: float = 1e-4,
        random_state: int = 42,
    ):
        self.n_states = n_states
        self.n_iter = n_iter
        self.tol = tol
        self.random_state = random_state

        self.startprob_: Optional[np.ndarray] = None
        self.transmat_: Optional[np.ndarray] = None
        self.means_: Optional[np.ndarray] = None
        self.covars_: Optional[np.ndarray] = None
        self.is_fitted: bool = False

    def _init_params(self, X: np.ndarray) -> None:
        rng = np.random.RandomState(self.random_state)
        n_samples = len(X)

        # Probabilidades iniciales uniformes
        self.startprob_ = np.full(self.n_states, 1.0 / self.n_states)

        # Matriz de transición con persistencia alta (estados financieros duran en el tiempo)
        self.transmat_ = np.full((self.n_states, self.n_states), 0.10 / (self.n_states - 1))
        np.fill_diagonal(self.transmat_, 0.90)

        # Inicialización de medias por cuantiles (Bajista, Neutro, Alcista)
        quantiles = np.linspace(0.15, 0.85, self.n_states)
        self.means_ = np.quantile(X, quantiles)

        # Varianzas iniciales basadas en la dispersión global
        global_var = max(1e-6, float(np.var(X)))
        self.covars_ = np.full(self.n_states, global_var)

    def _emission_prob(self, X: np.ndarray) -> np.ndarray:
        """Calcula P(x_t | S_t = k) para cada estado y cada muestra."""
        n_samples = len(X)
        B = np.zeros((n_samples, self.n_states))
        for k in range(self.n_states):
            mean = self.means_[k]
            std = np.sqrt(max(1e-8, self.covars_[k]))
            B[:, k] = norm.pdf(X, loc=mean, scale=std)
        # Evitar ceros exactos para estabilidad numérica
        return np.clip(B, 1e-12, None)

    def _forward_backward(
        self, B: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        """Calcula variables alfa (forward), beta (backward) y log-likelihood."""
        T, K = B.shape
        alpha = np.zeros((T, K))
        c = np.zeros(T) # Factores de escala

        # Forward pass
        alpha[0] = self.startprob_ * B[0]
        c[0] = np.sum(alpha[0])
        alpha[0] /= c[0]

        for t in range(1, T):
            alpha[t] = (alpha[t - 1] @ self.transmat_) * B[t]
            c[t] = np.sum(alpha[t])
            if c[t] == 0:
                c[t] = 1e-12
            alpha[t] /= c[t]

        log_likelihood = float(np.sum(np.log(c)))

        # Backward pass
        beta = np.zeros((T, K))
        beta[-1] = 1.0
        for t in range(T - 2, -1, -1):
            beta[t] = (self.transmat_ @ (B[t + 1] * beta[t + 1])) / c[t + 1]

        # Probabilidades posteriores suaves: gamma_t(k) = P(S_t = k | X)
        gamma = alpha * beta
        gamma /= np.sum(gamma, axis=1, keepdims=True)

        expected_transitions = np.zeros_like(self.transmat_)
        for t in range(T - 1):
            xi = (
                alpha[t, :, None]
                * self.transmat_
                * (B[t + 1] * beta[t + 1])[None, :]
                / c[t + 1]
            )
            xi_sum = np.sum(xi)
            if xi_sum > 0.0:
                expected_transitions += xi / xi_sum

        return alpha, gamma, log_likelihood, expected_transitions

    def fit(self, X: Union[pd.Series, np.ndarray]) -> CanonicalGaussianHMM:
        """Ajusta el HMM mediante el algoritmo Expectation-Maximization (Baum-Welch)."""
        x_arr = np.asarray(X, dtype=float).flatten()
        self._init_params(x_arr)
        prev_ll = -np.inf

        for iteration in range(self.n_iter):
            B = self._emission_prob(x_arr)
            alpha, gamma, ll, expected_transitions = self._forward_backward(B)

            # Comprobar convergencia
            if abs(ll - prev_ll) < self.tol:
                break
            prev_ll = ll

            # M-step: Actualizar parámetros
            self.startprob_ = np.clip(gamma[0] / np.sum(gamma[0]), 1e-6, 1.0)
            self.startprob_ /= np.sum(self.startprob_)
            transition_counts = np.clip(expected_transitions, 1e-8, None)
            self.transmat_ = transition_counts / transition_counts.sum(axis=1, keepdims=True)

            # Actualizar medias y covarianzas
            gamma_sum = np.sum(gamma, axis=0)
            gamma_sum = np.clip(gamma_sum, 1e-6, None)

            self.means_ = np.sum(gamma * x_arr[:, None], axis=0) / gamma_sum
            diff = x_arr[:, None] - self.means_
            self.covars_ = np.sum(gamma * (diff ** 2), axis=0) / gamma_sum
            self.covars_ = np.clip(self.covars_, 1e-7, None)

        # Alineación canónica: ordenar de menor a mayor retorno medio
        self._canonical_reorder()
        self.is_fitted = True
        return self

    def _canonical_reorder(self) -> None:
        """Ordena los estados: 0=Bajista, 1=Neutro, 2=Alcista."""
        order = np.argsort(self.means_)
        self.means_ = self.means_[order]
        self.covars_ = self.covars_[order]
        self.startprob_ = self.startprob_[order]
        self.transmat_ = self.transmat_[order, :][:, order]

    def predict_proba(self, X: Union[pd.Series, np.ndarray]) -> np.ndarray:
        """Devuelve las probabilidades suaves posteriores P(S_t = k | X)."""
        if not self.is_fitted:
            raise RuntimeError("El modelo HMM debe ser ajustado primero con .fit()")
        x_arr = np.asarray(X, dtype=float).flatten()
        B = self._emission_prob(x_arr)
        _, gamma, _, _ = self._forward_backward(B)
        return gamma

    def filter_proba(self, X: Union[pd.Series, np.ndarray]) -> np.ndarray:
        """P(state[t] | observations through t), independent of later observations."""
        if not self.is_fitted:
            raise RuntimeError("El HMM aún no está ajustado.")
        emissions = self._emission_prob(np.asarray(X, dtype=float).reshape(-1))
        filtered = np.empty_like(emissions)
        prior = self.startprob_
        for i, likelihood in enumerate(emissions):
            posterior = prior * likelihood
            filtered[i] = posterior / posterior.sum()
            prior = filtered[i] @ self.transmat_
        return filtered

    def predict(self, X: Union[pd.Series, np.ndarray]) -> np.ndarray:
        """Aplica el algoritmo de Viterbi para decodificar la secuencia más probable."""
        if not self.is_fitted:
            raise RuntimeError("El modelo HMM debe ser ajustado primero con .fit()")
        x_arr = np.asarray(X, dtype=float).flatten()
        T = len(x_arr)
        K = self.n_states
        B = self._emission_prob(x_arr)

        log_trans = np.log(np.clip(self.transmat_, 1e-12, 1.0))
        log_start = np.log(np.clip(self.startprob_, 1e-12, 1.0))
        log_B = np.log(B)

        omega = np.zeros((T, K))
        pointers = np.zeros((T, K), dtype=int)

        omega[0] = log_start + log_B[0]
        for t in range(1, T):
            for k in range(K):
                prob_transitions = omega[t - 1] + log_trans[:, k]
                best_prev = int(np.argmax(prob_transitions))
                pointers[t, k] = best_prev
                omega[t, k] = prob_transitions[best_prev] + log_B[t, k]

        # Backtracking
        states = np.zeros(T, dtype=int)
        states[-1] = int(np.argmax(omega[-1]))
        for t in range(T - 2, -1, -1):
            states[t] = pointers[t + 1, states[t + 1]]

        return states


class MarketRegimeDetector:
    """Detector de régimen y volatilidad V3 para QuantLab ML."""

    STATE_LABELS = {0: "bearish", 1: "neutral", 2: "bullish"}

    def __init__(self, random_state: int = 42):
        self.hmm = CanonicalGaussianHMM(n_states=3, random_state=random_state)
        self.volatility_empirical_cdf: Optional[np.ndarray] = None
        self.is_fitted: bool = False

    def fit(self, btc_returns: Union[pd.Series, np.ndarray], btc_volatility: Union[pd.Series, np.ndarray]) -> MarketRegimeDetector:
        """Ajusta el HMM sobre BTC y almacena la distribución empírica de volatilidad."""
        returns_arr = np.asarray(btc_returns, dtype=float)
        vol_arr = np.asarray(btc_volatility, dtype=float)

        valid_mask = np.isfinite(returns_arr) & np.isfinite(vol_arr)
        clean_returns = returns_arr[valid_mask]
        clean_vol = vol_arr[valid_mask]

        if len(clean_returns) < 50:
            raise ValueError("Se requieren al menos 50 barras válidas de BTC para ajustar el régimen.")

        self.hmm.fit(clean_returns)
        self.volatility_empirical_cdf = np.sort(clean_vol)
        self.is_fitted = True
        return self

    def predict_context(
        self,
        btc_returns: Union[pd.Series, np.ndarray],
        current_volatility: float,
    ) -> RegimeStateOutput:
        """Produce el contexto completo de régimen y percentil de volatilidad."""
        if not self.is_fitted or self.volatility_empirical_cdf is None:
            raise RuntimeError("El detector de régimen debe ser ajustado primero.")

        proba = self.hmm.predict_proba(btc_returns)
        last_proba = proba[-1]
        state = int(np.argmax(last_proba))

        # Percentil empírico de volatilidad en [0, 1]
        vol_percentile = float(np.searchsorted(self.volatility_empirical_cdf, current_volatility) / len(self.volatility_empirical_cdf))
        vol_percentile = np.clip(vol_percentile, 0.0, 1.0)

        return RegimeStateOutput(
            regime_state=state,
            regime_label=self.STATE_LABELS.get(state, "neutral"),
            regime_probabilities=last_proba,
            volatility_percentile=vol_percentile,
        )
