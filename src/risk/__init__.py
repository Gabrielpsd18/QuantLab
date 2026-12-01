"""Módulo de gestión de riesgo y dimensionamiento de posiciones V3."""

from .portfolio_risk_manager import (
    PortfolioRiskManager,
    PositionRiskSpec,
    ActivePosition,
)

__all__ = [
    "PortfolioRiskManager",
    "PositionRiskSpec",
    "ActivePosition",
]
