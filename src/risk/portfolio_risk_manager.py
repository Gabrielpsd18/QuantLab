"""Gestor de Riesgo de Cartera y Tamaño de Posición para Futuros Perpetuos (V3 Módulo 09).

Implementa:
1. Margen aislado por posición y apalancamiento calibrado por estilo.
2. Cálculo riguroso de precio de liquidación y verificación de stop de seguridad.
3. Dimensionamiento en R (1% de riesgo de capital por operación).
4. Límites de concentración: 10% nocional máx por activo, 40% máx correlacionado con BTC, 100% exposición bruta máx.
5. Monitoreo del riesgo de tasa de financiamiento (funding rate acumulado).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


@dataclass
class PositionRiskSpec:
    """Especificación de riesgo calculada para una orden de futuros perpetuos."""

    symbol: str
    direction: str             # "largo" o "corto"
    style: str                 # "tactico", "swing_corto", "posicional"
    entry_price: float
    stop_price: float
    target_price: float
    leverage: float
    distance_stop_pct: float
    position_units: float
    notional_usd: float
    isolated_margin_usd: float
    liquidation_price: float
    risk_usd: float
    is_admissible: bool
    rejection_reason: Optional[str] = None


@dataclass
class ActivePosition:
    """Posición activa en seguimiento por el gestor de cartera."""

    position_id: str
    symbol: str
    direction: str
    style: str
    entry_price: float
    current_price: float
    stop_price: float
    target_price: float
    leverage: float
    units: float
    notional_usd: float
    isolated_margin_usd: float
    liquidation_price: float
    entry_date: pd.Timestamp
    accrued_funding_usd: float = 0.0
    pnl_unrealized_usd: float = 0.0
    pnl_unrealized_R: float = 0.0


class PortfolioRiskManager:
    """Gestor de riesgo cuantitativo y sizing dinámico para QuantLab ML V3."""

    def __init__(
        self,
        initial_capital: float = 10_000.0,
        risk_per_trade_pct: float = 0.01,          # 1% en R
        max_notional_per_asset_pct: float = 0.10,  # 10% del capital por activo
        max_btc_correlated_pct: float = 0.40,      # 40% en activos con corr > 0.70 con BTC
        max_gross_exposure_pct: float = 1.00,      # 100% de exposición nocional total
        maintenance_margin_rate: float = 0.005,    # 0.5% Binance MMR tier 1
        funding_target_threshold: float = 0.30,    # Máx 30% del objetivo en funding
        leverage_map: Optional[Dict[str, float]] = None,
    ):
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self._base_risk_capital = initial_capital  # Capital fijo para sizing (evita overflow por compounding)
        self.risk_per_trade = risk_per_trade_pct
        self.max_notional_asset = max_notional_per_asset_pct
        self.max_btc_correlated = max_btc_correlated_pct
        self.max_gross_exposure = max_gross_exposure_pct
        self.mmr = maintenance_margin_rate
        self.funding_threshold = funding_target_threshold
        self.leverage_map = leverage_map or {
            "tactico": 3.0,
            "swing_corto": 2.0,
            "swing/posicional": 1.0,
            "posicional": 1.0,
        }

        self.open_positions: Dict[str, ActivePosition] = {}
        self.closed_positions: List[Dict[str, Any]] = []

    @property
    def current_equity(self) -> float:
        """Realized capital plus mark-to-market PnL and accrued funding."""
        unrealized = sum(
            pos.pnl_unrealized_usd - pos.accrued_funding_usd
            for pos in self.open_positions.values()
        )
        return self.capital + unrealized

    def mark_to_market(self, prices_by_symbol: Dict[str, float]) -> float:
        """Update open-position unrealized PnL using the latest available closes."""
        for pos in self.open_positions.values():
            price = prices_by_symbol.get(pos.symbol)
            if price is None:
                continue
            pos.current_price = float(price)
            price_delta = pos.current_price - pos.entry_price
            if pos.direction == "corto":
                price_delta = -price_delta
            pos.pnl_unrealized_usd = price_delta * pos.units
            risk_base = max(1.0, self._base_risk_capital * self.risk_per_trade)
            pos.pnl_unrealized_R = pos.pnl_unrealized_usd / risk_base
        return self.current_equity

    def calculate_liquidation_price(
        self,
        entry_price: float,
        direction: str,
        leverage: float,
    ) -> float:
        """Calcula el precio de liquidación para margen aislado en USDT-M Futures."""
        if leverage <= 1.0:
            return 0.0 if direction == "largo" else entry_price * 2.0

        if direction == "largo":
            # Liq = Entry * (1 - 1/L + MMR)
            liq = entry_price * (1.0 - (1.0 / leverage) + self.mmr)
            return max(0.0, float(liq))
        else:
            # Liq = Entry * (1 + 1/L - MMR)
            liq = entry_price * (1.0 + (1.0 / leverage) - self.mmr)
            return float(liq)

    def validate_stop_safety(
        self,
        entry_price: float,
        stop_price: float,
        direction: str,
        liquidation_price: float,
    ) -> Tuple[bool, Optional[str]]:
        """Verifica que el stop esté estrictamente antes de la liquidación con margen de seguridad."""
        safety_buffer = entry_price * self.mmr * 0.10

        if direction == "largo":
            if stop_price <= (liquidation_price + safety_buffer):
                return False, f"Stop largo ({stop_price:.4f}) demasiado cerca de la liquidación ({liquidation_price:.4f})"
        else:
            if stop_price >= (liquidation_price - safety_buffer):
                return False, f"Stop corto ({stop_price:.4f}) demasiado cerca de la liquidación ({liquidation_price:.4f})"

        return True, None

    def evaluate_and_size_position(
        self,
        symbol: str,
        direction: str,
        style: str,
        entry_price: float,
        stop_price: float,
        target_price: float,
        btc_correlation: float = 0.50,
        estimated_horizon_hours: float = 24.0,
        funding_rate_last: float = 0.00010,
    ) -> PositionRiskSpec:
        """Calcula el tamaño exacto en R y valida todas las restricciones de riesgo V3."""
        style_clean = style.lower().strip()
        leverage = self.leverage_map.get(style_clean, 2.0)

        current_equity = self.current_equity
        if current_equity <= 0:
            return PositionRiskSpec(
                symbol=symbol, direction=direction, style=style,
                entry_price=entry_price, stop_price=stop_price, target_price=target_price,
                leverage=leverage, distance_stop_pct=0.0, position_units=0.0, notional_usd=0.0,
                isolated_margin_usd=0.0, liquidation_price=0.0, risk_usd=0.0,
                is_admissible=False, rejection_reason="Capital agotado; no se admiten nuevas posiciones",
            )

        # 1. Distancia al stop en porcentaje
        dist_stop = abs(entry_price - stop_price) / entry_price
        if dist_stop <= 0:
            return PositionRiskSpec(
                symbol=symbol, direction=direction, style=style,
                entry_price=entry_price, stop_price=stop_price, target_price=target_price,
                leverage=leverage, distance_stop_pct=0.0, position_units=0.0, notional_usd=0.0,
                isolated_margin_usd=0.0, liquidation_price=0.0, risk_usd=0.0,
                is_admissible=False, rejection_reason="Distancia de stop inválida (cero o negativa)",
            )

        # 2. Precio de liquidación y verificación de stop
        liq_price = self.calculate_liquidation_price(entry_price, direction, leverage)
        is_safe, safety_err = self.validate_stop_safety(entry_price, stop_price, direction, liq_price)
        if not is_safe:
            return PositionRiskSpec(
                symbol=symbol, direction=direction, style=style,
                entry_price=entry_price, stop_price=stop_price, target_price=target_price,
                leverage=leverage, distance_stop_pct=dist_stop, position_units=0.0, notional_usd=0.0,
                isolated_margin_usd=0.0, liquidation_price=liq_price, risk_usd=0.0,
                is_admissible=False, rejection_reason=safety_err,
            )

        # 3. Control de riesgo de funding acumulado
        n_funding_settlements = max(1, int(estimated_horizon_hours / 8.0))
        cumulative_funding_pct = abs(funding_rate_last) * n_funding_settlements
        dist_target = abs(target_price - entry_price) / entry_price
        if dist_target > 0 and (cumulative_funding_pct > self.funding_threshold * dist_target):
            return PositionRiskSpec(
                symbol=symbol, direction=direction, style=style,
                entry_price=entry_price, stop_price=stop_price, target_price=target_price,
                leverage=leverage, distance_stop_pct=dist_stop, position_units=0.0, notional_usd=0.0,
                isolated_margin_usd=0.0, liquidation_price=liq_price, risk_usd=0.0,
                is_admissible=False, rejection_reason="Riesgo de funding acumulado superior al 30% del objetivo",
            )

        # 4. Cálculo del tamaño nocional por riesgo fijo en R (1% del capital inicial fijo)
        # Usamos self._base_risk_capital para evitar overflow por compounding
        sizing_base = getattr(self, "_base_risk_capital", self.capital)
        target_risk_usd = sizing_base * self.risk_per_trade
        raw_notional_usd = target_risk_usd / dist_stop

        # 5. Aplicar límites de concentración de cartera (también contra capital inicial para estabilidad)
        # Cap 1: Máximo 10% de capital inicial por activo, agregado entre posiciones abiertas
        current_asset_exposure = sum(
            pos.notional_usd for pos in self.open_positions.values() if pos.symbol == symbol
        )
        remaining_asset_slot = (sizing_base * self.max_notional_asset) - current_asset_exposure
        if remaining_asset_slot <= 0:
            return PositionRiskSpec(
                symbol=symbol, direction=direction, style=style,
                entry_price=entry_price, stop_price=stop_price, target_price=target_price,
                leverage=leverage, distance_stop_pct=dist_stop, position_units=0.0, notional_usd=0.0,
                isolated_margin_usd=0.0, liquidation_price=liq_price, risk_usd=0.0,
                is_admissible=False, rejection_reason="Límite de concentración por activo excedido",
            )
        notional_usd = min(raw_notional_usd, remaining_asset_slot)

        # Cap 2: Máximo 40% de capital correlacionado con BTC (>0.70)
        current_btc_corr_exposure = sum(
            pos.notional_usd for pos in self.open_positions.values()
            if getattr(pos, "btc_correlation", 0.50) > 0.70
        )
        if btc_correlation > 0.70:
            btc_exposure_limit = min(sizing_base, current_equity) * self.max_btc_correlated
            remaining_btc_slot = btc_exposure_limit - current_btc_corr_exposure
            if remaining_btc_slot <= 0:
                return PositionRiskSpec(
                    symbol=symbol, direction=direction, style=style,
                    entry_price=entry_price, stop_price=stop_price, target_price=target_price,
                    leverage=leverage, distance_stop_pct=dist_stop, position_units=0.0, notional_usd=0.0,
                    isolated_margin_usd=0.0, liquidation_price=liq_price, risk_usd=0.0,
                    is_admissible=False, rejection_reason="Límite de concentración correlacionada con BTC excedido (40%)",
                )
            notional_usd = min(notional_usd, remaining_btc_slot)

        # Cap 3: Exposición bruta total <= 100%
        current_total_notional = sum(pos.notional_usd for pos in self.open_positions.values())
        gross_exposure_limit = min(sizing_base, current_equity) * self.max_gross_exposure
        remaining_gross_slot = gross_exposure_limit - current_total_notional
        if remaining_gross_slot <= 0:
            return PositionRiskSpec(
                symbol=symbol, direction=direction, style=style,
                entry_price=entry_price, stop_price=stop_price, target_price=target_price,
                leverage=leverage, distance_stop_pct=dist_stop, position_units=0.0, notional_usd=0.0,
                isolated_margin_usd=0.0, liquidation_price=liq_price, risk_usd=0.0,
                is_admissible=False, rejection_reason="Exposición bruta máxima de cartera alcanzada (100%)",
            )
        notional_usd = min(notional_usd, remaining_gross_slot, current_equity)

        # 6. Unidades y margen aislado
        units = notional_usd / entry_price
        isolated_margin_usd = notional_usd / leverage
        effective_risk_usd = notional_usd * dist_stop

        return PositionRiskSpec(
            symbol=symbol,
            direction=direction,
            style=style,
            entry_price=entry_price,
            stop_price=stop_price,
            target_price=target_price,
            leverage=leverage,
            distance_stop_pct=round(dist_stop, 4),
            position_units=round(units, 6),
            notional_usd=round(notional_usd, 2),
            isolated_margin_usd=round(isolated_margin_usd, 2),
            liquidation_price=round(liq_price, 4),
            risk_usd=round(effective_risk_usd, 2),
            is_admissible=True,
        )

    def open_position(
        self,
        position_id: str,
        spec: PositionRiskSpec,
        entry_date: pd.Timestamp,
        btc_correlation: float = 0.50,
    ) -> bool:
        """Registra la apertura de una posición admitida."""
        if not spec.is_admissible or position_id in self.open_positions:
            return False

        pos = ActivePosition(
            position_id=position_id,
            symbol=spec.symbol,
            direction=spec.direction,
            style=spec.style,
            entry_price=spec.entry_price,
            current_price=spec.entry_price,
            stop_price=spec.stop_price,
            target_price=spec.target_price,
            leverage=spec.leverage,
            units=spec.position_units,
            notional_usd=spec.notional_usd,
            isolated_margin_usd=spec.isolated_margin_usd,
            liquidation_price=spec.liquidation_price,
            entry_date=entry_date,
        )
        setattr(pos, "btc_correlation", btc_correlation)
        self.open_positions[position_id] = pos
        return True

    def update_position_funding(self, position_id: str, funding_rate: float) -> None:
        """Aplica deducción o abono de tasa de financiamiento cada 8 horas."""
        pos = self.open_positions.get(position_id)
        if not pos:
            return

        # En largos: paga funding si rate > 0. En cortos: recibe funding si rate > 0.
        sign = 1.0 if pos.direction == "largo" else -1.0
        funding_fee_usd = pos.notional_usd * funding_rate * sign
        pos.accrued_funding_usd += funding_fee_usd

    def close_position(
        self,
        position_id: str,
        exit_price: float,
        exit_date: pd.Timestamp,
        exit_reason: str,
        fee_cost_usd: float = 0.0,
    ) -> Optional[Dict[str, Any]]:
        """Cierra una posición abierta y actualiza el capital neto de la cartera."""
        pos = self.open_positions.pop(position_id, None)
        if not pos:
            return None

        # PnL bruto
        if pos.direction == "largo":
            gross_pnl_usd = (exit_price - pos.entry_price) * pos.units
        else:
            gross_pnl_usd = (pos.entry_price - exit_price) * pos.units

        # PnL neto tras comisiones y funding acumulado
        net_pnl_usd = gross_pnl_usd - pos.accrued_funding_usd - fee_cost_usd

        # R realizado: base fija = 1% del capital inicial (evita inflación de denominador)
        risk_base = max(1.0, getattr(self, "_base_risk_capital", self.capital) * self.risk_per_trade)
        realized_R = net_pnl_usd / risk_base

        # Actualizar capital de cartera (tracking de equity, no afecta sizing)
        self.capital += net_pnl_usd

        record = {
            "position_id": position_id,
            "symbol": pos.symbol,
            "direction": pos.direction,
            "style": pos.style,
            "entry_date": pos.entry_date,
            "exit_date": exit_date,
            "entry_price": pos.entry_price,
            "exit_price": exit_price,
            "exit_reason": exit_reason,
            "notional_usd": pos.notional_usd,
            "gross_pnl_usd": gross_pnl_usd,
            "accrued_funding_usd": pos.accrued_funding_usd,
            "fee_cost_usd": fee_cost_usd,
            "net_pnl_usd": net_pnl_usd,
            "realized_R": realized_R,
            "final_capital": self.capital,
        }
        self.closed_positions.append(record)
        return record
