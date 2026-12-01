"""Modelo de costos y riesgo para Binance USDT-M Futures con apalancamiento (V3).

Implementa:
- Comisiones diferenciadas maker/taker
- Slippage por lado
- Descuento BNB opcional
- Apalancamiento y cálculo de precio de liquidación
- Stop mínimo como parámetro del sistema
- Punto de equilibrio neto (p*)
- Filtro de ejecución completo (módulo 15 §5)
- Descuento de funding devengado según horas reales de liquidación
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


@dataclass(frozen=True)
class FuturesExecutionCosts:
    """Parámetros de costos y ejecución para Binance USDT-M Futures."""

    maker_fee: float = 0.00020        # 0.020% estándar Binance Futures
    taker_fee: float = 0.00040        # 0.040% estándar Binance Futures
    slippage_per_side: float = 0.0015 # 0.150% supuesto conservador por lado (0.30% round-trip)
    use_bnb_discount: bool = False    # Descuento del 10% en Binance Futures con BNB
    maintenance_margin_rate: float = 0.0040 # 0.40% tasa de margen de mantenimiento estándar
    stop_min_pct: float = 0.010       # Stop mínimo obligatorio: 1.0% de distancia
    delta_min_R: float = 0.05         # Margen de seguridad en R (mínimo E[R neto])
    max_funding_cost_ratio: float = 0.30 # Tope de funding proyectado respecto al target

    def __post_init__(self) -> None:
        rates = (self.maker_fee, self.taker_fee, self.slippage_per_side, self.maintenance_margin_rate, self.stop_min_pct)
        if any(not np.isfinite(r) or r < 0 for r in rates):
            raise ValueError("Las tasas de costos y márgenes deben ser finitas y no negativas")

    @property
    def effective_maker_fee(self) -> float:
        return self.maker_fee * 0.90 if self.use_bnb_discount else self.maker_fee

    @property
    def effective_taker_fee(self) -> float:
        return self.taker_fee * 0.90 if self.use_bnb_discount else self.taker_fee

    def round_trip_fixed_cost(self, entry_is_maker: bool = True, exit_is_maker: bool = False) -> float:
        """Costo fijo porcentual de ida y vuelta (comisión + slippage)."""
        fee_entry = self.effective_maker_fee if entry_is_maker else self.effective_taker_fee
        fee_exit = self.effective_maker_fee if exit_is_maker else self.effective_taker_fee
        return fee_entry + fee_exit + (2.0 * self.slippage_per_side)

    def liquidation_price(self, entry_price: float, leverage: float, direction: str) -> float:
        """Calcula el precio de liquidación aproximado bajo margen aislado."""
        if entry_price <= 0:
            raise ValueError("El precio de entrada debe ser positivo")
        if leverage < 1.0:
            raise ValueError("El apalancamiento debe ser al menos 1.0x")
        is_long = direction.lower() in ("largo", "long")
        if is_long:
            liq = entry_price * (1.0 - (1.0 / leverage) + self.maintenance_margin_rate)
            return max(0.0, liq)
        else:
            liq = entry_price * (1.0 + (1.0 / leverage) - self.maintenance_margin_rate)
            return liq

    def cost_in_R(
        self,
        stop_fraction: float,
        funding_rate_sum: float = 0.0,
        entry_is_maker: bool = True,
        exit_is_maker: bool = False,
    ) -> float:
        """Convierte el costo total porcentual a múltiplos de R (distancia al stop)."""
        if stop_fraction <= 0:
            raise ValueError("La distancia al stop debe ser positiva")
        total_cost_pct = self.round_trip_fixed_cost(entry_is_maker, exit_is_maker) + funding_rate_sum
        return total_cost_pct / stop_fraction

    def break_even_probability(self, R_ratio: float, c_R: float) -> float:
        """Calcula el punto de equilibrio p* neto de costos: p* = (1 + c_R) / (R + 1)."""
        if R_ratio <= 0:
            raise ValueError("El ratio beneficio/riesgo R debe ser positivo")
        return (1.0 + c_R) / (R_ratio + 1.0)

    def expected_net_R(self, p_win: float, R_ratio: float, c_R: float) -> float:
        """Calcula la esperanza matemática neta en R: E[R neto] = p*R - (1-p) - c_R."""
        return (p_win * R_ratio) - (1.0 - p_win) - c_R

    def evaluate_filter(
        self,
        entry_price: float,
        stop_price: float,
        target_price: float,
        direction: str,
        p_win: float,
        leverage: float = 3.0,
        estimated_duration_hours: float = 24.0,
        base_funding_rate_per_8h: float = 0.0001,
        entry_is_maker: bool = True,
        exit_is_maker: bool = False,
    ) -> Dict[str, Any]:
        """Aplica el filtro de ejecución completo (módulo 15 §5).
        
        Devuelve si el trade es admitido o el motivo específico de abstención/rechazo.
        """
        is_long = direction.lower() in ("largo", "long")
        if is_long:
            stop_fraction = (entry_price - stop_price) / entry_price
            target_fraction = (target_price - entry_price) / entry_price
        else:
            stop_fraction = (stop_price - entry_price) / entry_price
            target_fraction = (entry_price - target_price) / entry_price

        if stop_fraction <= 0 or target_fraction <= 0:
            return {
                "passed": False,
                "rejection_reason": "niveles_incoherentes",
                "details": {"stop_fraction": stop_fraction, "target_fraction": target_fraction},
            }

        R_ratio = target_fraction / stop_fraction
        liq_price = self.liquidation_price(entry_price, leverage, direction)

        # 1. Comprobar que el stop está seguro antes de la liquidación
        if is_long and stop_price <= liq_price:
            return {
                "passed": False,
                "rejection_reason": "stop_bajo_precio_liquidacion",
                "details": {"stop_price": stop_price, "liq_price": liq_price, "leverage": leverage},
            }
        elif (not is_long) and stop_price >= liq_price:
            return {
                "passed": False,
                "rejection_reason": "stop_sobre_precio_liquidacion",
                "details": {"stop_price": stop_price, "liq_price": liq_price, "leverage": leverage},
            }

        # 2. Comprobar stop mínimo como parámetro del sistema
        if stop_fraction < self.stop_min_pct:
            return {
                "passed": False,
                "rejection_reason": "stop_menor_al_minimo",
                "details": {"stop_fraction": stop_fraction, "stop_min_pct": self.stop_min_pct},
            }

        # 3. Estimación de funding esperado
        num_funding_periods = int(estimated_duration_hours // 8)
        # En largos el funding positivo es costo; en cortos es ingreso si la tasa es positiva
        funding_direction_sign = 1.0 if is_long else -1.0
        projected_funding_pct = max(0.0, num_funding_periods * base_funding_rate_per_8h * funding_direction_sign)

        if projected_funding_pct > (self.max_funding_cost_ratio * target_fraction):
            return {
                "passed": False,
                "rejection_reason": "funding_excede_limite_target",
                "details": {"projected_funding_pct": projected_funding_pct, "target_fraction": target_fraction},
            }

        # 4. Cálculo de costos en R y punto de equilibrio p*
        c_R = self.cost_in_R(stop_fraction, projected_funding_pct, entry_is_maker, exit_is_maker)
        p_star = self.break_even_probability(R_ratio, c_R)

        if p_win <= p_star:
            return {
                "passed": False,
                "rejection_reason": "probabilidad_menor_a_equilibrio",
                "details": {"p_win": p_win, "p_star": p_star, "c_R": c_R, "R_ratio": R_ratio},
            }

        # 5. Margen de seguridad en R
        e_net_R = self.expected_net_R(p_win, R_ratio, c_R)
        if e_net_R < self.delta_min_R:
            return {
                "passed": False,
                "rejection_reason": "esperanza_neta_menor_a_delta",
                "details": {"expected_net_R": e_net_R, "delta_min_R": self.delta_min_R},
            }

        return {
            "passed": True,
            "rejection_reason": None,
            "details": {
                "stop_fraction": stop_fraction,
                "target_fraction": target_fraction,
                "R_ratio": R_ratio,
                "c_R": c_R,
                "p_star": p_star,
                "expected_net_R": e_net_R,
                "liquidation_price": liq_price,
                "projected_funding_pct": projected_funding_pct,
            },
        }
