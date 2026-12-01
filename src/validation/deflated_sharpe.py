"""Cálculo del Sharpe Probabilístico (PSR) y Sharpe Deflactado (DSR) (V3 Módulo 08).

Implementa la metodología rigurosa de Bailey & López de Prado (2014):
1. Corrección por no normalidad (asimetría / skewness y curtosis / fat tails) según Mertens (2002).
2. Estimación del Sharpe máximo esperado por azar ante K comparaciones múltiples.
3. Cálculo del PSR respecto a un benchmark y del DSR respecto al umbral de sobreajuste.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence
import numpy as np
from scipy import stats


EULER_MASCHERONI = 0.5772156649015328606065120900824


@dataclass(frozen=True)
class DeflatedSharpeResult:
    """Resultado del análisis de Sharpe deflactado."""

    observed_sr: float
    annualized_sr: float
    t_samples: int
    skewness: float
    kurtosis: float
    sr_std_error: float
    psr_zero: float                 # Probabilidad de que SR > 0
    expected_max_sr_null: float     # Umbral de suerte ante K ensayos
    dsr: float                      # Sharpe Deflactado: P(SR > SR_0)
    deflated_p_value: float         # 1 - DSR
    is_statistically_significant: bool


def calculate_expected_max_sr(
    n_trials: int,
    sr_variance: float = 1.0,
) -> float:
    """Calcula el Sharpe máximo esperado por puro azar ante K ensayos independientes."""
    if n_trials <= 1:
        return 0.0

    z1 = stats.norm.ppf(1.0 - (1.0 / n_trials))
    z2 = stats.norm.ppf(1.0 - (1.0 / (n_trials * np.e)))
    expected_z = (1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2
    return float(np.sqrt(sr_variance) * expected_z)


def compute_deflated_sharpe_ratio(
    returns: Sequence[float],
    n_trials: int = 1,
    annualization_factor: float = np.sqrt(365),  # Diario por defecto
    benchmark_sr: float = 0.0,
    sr_variance: Optional[float] = None,
    effective_sample_size: Optional[float] = None,
) -> DeflatedSharpeResult:
    """Calcula el PSR y DSR corrigiendo por asimetría, curtosis y comparaciones múltiples."""
    arr = np.asarray(returns, dtype=float)
    arr = arr[np.isfinite(arr)]
    t_samples = len(arr)
    if effective_sample_size is not None and (
        not np.isfinite(effective_sample_size) or effective_sample_size <= 0
    ):
        raise ValueError("effective_sample_size debe ser finito y positivo")
    n_effective = min(float(t_samples), effective_sample_size) if effective_sample_size is not None else float(t_samples)

    if t_samples < 5:
        return DeflatedSharpeResult(
            observed_sr=0.0, annualized_sr=0.0, t_samples=t_samples,
            skewness=0.0, kurtosis=3.0, sr_std_error=1.0,
            psr_zero=0.5, expected_max_sr_null=0.0, dsr=0.5,
            deflated_p_value=0.5, is_statistically_significant=False,
        )

    mean_r = float(np.mean(arr))
    std_r = float(np.std(arr, ddof=1))
    if std_r <= 1e-12:
        return DeflatedSharpeResult(
            observed_sr=0.0, annualized_sr=0.0, t_samples=t_samples,
            skewness=0.0, kurtosis=3.0, sr_std_error=1.0,
            psr_zero=0.5, expected_max_sr_null=0.0, dsr=0.5,
            deflated_p_value=0.5, is_statistically_significant=False,
        )

    observed_sr = mean_r / std_r
    annualized_sr = observed_sr * annualization_factor

    # Asimetría y curtosis muestral
    skew = float(stats.skew(arr))
    kurt = float(stats.kurtosis(arr, fisher=False)) # Curtosis de Pearson (normal = 3)

    # Error estándar del Sharpe Ratio con corrección de Mertens (2002)
    # sigma_sr = sqrt((1 - skew*SR + ((kurt - 1)/4)*SR^2) / T)
    sr_var = (1.0 - skew * observed_sr + ((kurt - 1.0) / 4.0) * (observed_sr ** 2)) / n_effective
    sr_std_error = float(np.sqrt(max(1e-9, sr_var)))

    # PSR respecto al benchmark (ej. 0.0)
    z_benchmark = (observed_sr - benchmark_sr) / sr_std_error
    psr_zero = float(stats.norm.cdf(z_benchmark))

    # Sharpe máximo esperado por azar ante K pruebas
    # Under the null, Var(estimated SR) is approximately 1/N_eff. If the
    # empirical spread of trial Sharpes is known, callers may supply it instead.
    null_sr_variance = 1.0 / n_effective if sr_variance is None else sr_variance
    if not np.isfinite(null_sr_variance) or null_sr_variance < 0:
        raise ValueError("sr_variance debe ser finita y no negativa")
    expected_max_sr_null = calculate_expected_max_sr(n_trials=n_trials, sr_variance=null_sr_variance)

    # Deflated Sharpe Ratio (DSR) respecto a SR_0
    z_dsr = (observed_sr - expected_max_sr_null) / sr_std_error
    dsr = float(stats.norm.cdf(z_dsr))
    p_val = float(1.0 - dsr)

    is_significant = (dsr >= 0.95) # 95% de confianza estadística neta

    return DeflatedSharpeResult(
        observed_sr=round(observed_sr, 4),
        annualized_sr=round(annualized_sr, 4),
        t_samples=t_samples,
        skewness=round(skew, 4),
        kurtosis=round(kurt, 4),
        sr_std_error=round(sr_std_error, 4),
        psr_zero=round(psr_zero, 4),
        expected_max_sr_null=round(expected_max_sr_null, 4),
        dsr=round(dsr, 4),
        deflated_p_value=round(p_val, 4),
        is_statistically_significant=is_significant,
    )
