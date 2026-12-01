"""
QuantLab ML — Motor de descubrimiento de escenarios (Fase 4).
=============================================================
Descubre grupos recurrentes de estructuras en el espacio latente z_t,
construye la biblioteca de escenarios de mercado, detecta regímenes fuera
de distribución (OOD) y valida de forma estricta los resultados empíricos
posteriores con purga temporal.
"""

from .clustering import ScenarioClusterer
from .ood import OODDetector
from .scenario_analysis import ScenarioAnalyzer, purge_overlapping_episodes
from .scenario_registry import ScenarioRegistry
from .hmm_regime import CanonicalGaussianHMM, MarketRegimeDetector, RegimeStateOutput

__all__ = [
    "ScenarioClusterer",
    "OODDetector",
    "ScenarioAnalyzer",
    "purge_overlapping_episodes",
    "ScenarioRegistry",
    "CanonicalGaussianHMM",
    "MarketRegimeDetector",
    "RegimeStateOutput",
]
