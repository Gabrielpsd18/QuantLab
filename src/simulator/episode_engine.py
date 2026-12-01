"""Causal, daily replay for specialist plans and counterfactual episodes."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .returns import gross_return


DailyPolicy = Callable[[pd.DataFrame, Dict[str, Any]], Dict[str, Any]]


@dataclass(frozen=True)
class ExecutionCosts:
    """Explicit per-side costs; zero values must be chosen deliberately."""

    fee_bps_per_side: float
    spread_bps_per_side: float
    slippage_bps_per_side: float

    def __post_init__(self) -> None:
        values = (
            self.fee_bps_per_side,
            self.spread_bps_per_side,
            self.slippage_bps_per_side,
        )
        if any(not np.isfinite(value) or value < 0 for value in values):
            raise ValueError("Los costos por lado deben ser números finitos no negativos")

    @property
    def round_trip_fraction(self) -> float:
        return 2.0 * sum(
            (self.fee_bps_per_side, self.spread_bps_per_side, self.slippage_bps_per_side)
        ) / 10_000.0


class EpisodeSimulator:
    """Replays a fixed plan one daily candle at a time using only observed bars."""

    def __init__(self, costs: ExecutionCosts):
        if not isinstance(costs, ExecutionCosts):
            raise TypeError("costs debe ser una instancia explícita de ExecutionCosts")
        self.costs = costs

    @staticmethod
    def _episode_id(symbol: str, expert: str, horizon_days: int, decision_date: Any) -> str:
        identity = f"{symbol}|{expert}|{horizon_days}|{pd.Timestamp(decision_date).date()}"
        return sha256(identity.encode("utf-8")).hexdigest()[:20]

    @staticmethod
    def _number(value: Any, name: str) -> float:
        try:
            result = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} debe ser numérico") from exc
        if not np.isfinite(result):
            raise ValueError(f"{name} debe ser finito")
        return result

    def _unresolved(self, status: str, date: Any, reason: str, revisions: list) -> Dict[str, Any]:
        return {
            "outcome_status": status,
            "episode_end_date": date,
            "entry_price": None,
            "exit_price": None,
            "gross_return": None,
            "episode_return_R": None,
            "MAE_R": None,
            "MFE_R": None,
            "days_to_resolution": None,
            "close_reason": reason,
            "cost_fraction": self.costs.round_trip_fraction,
            "revisions": revisions,
        }

    def _simulate_trade(
        self,
        bars: pd.DataFrame,
        decision_index: int,
        direction: str,
        stop_fraction: float,
        target_fraction: float,
        horizon_days: int,
        daily_policy: Optional[DailyPolicy],
        *,
        bar_rows: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> Dict[str, Any]:
        if direction not in ("largo", "corto"):
            raise ValueError("Solo se pueden simular planes direccionales")
        if stop_fraction <= 0 or target_fraction <= 0:
            raise ValueError("Invalidación y objetivo deben definir riesgo y beneficio positivos")

        entry_index = decision_index + 1
        deadline = decision_index + horizon_days
        last_index = min(len(bars) - 1, deadline)
        rows = bars.iloc if bar_rows is None else bar_rows
        revisions = []
        if entry_index > last_index:
            return self._unresolved("censored", rows[last_index]["date"], "datos_insuficientes", revisions)

        entry_candle = rows[entry_index]
        if self._is_imputed(entry_candle):
            return self._unresolved("data_gap", entry_candle["date"], "vela_imputada", revisions)

        entry = self._number(entry_candle["open"], "open de entrada")
        if entry <= 0:
            raise ValueError("El precio de entrada debe ser positivo")
        risk_fraction = stop_fraction
        is_long = direction == "largo"
        stop_price = entry * (1.0 - stop_fraction if is_long else 1.0 + stop_fraction)
        target_price = entry * (1.0 + target_fraction if is_long else 1.0 - target_fraction)
        if stop_price <= 0 or target_price <= 0:
            return self._unresolved(
                "not_executable", rows[decision_index]["date"], "nivel_plan_no_positivo", revisions
            )

        max_favorable = 0.0
        max_adverse = 0.0
        exit_price: Optional[float] = None
        close_reason = "tiempo"
        exit_index = last_index

        for current_index in range(entry_index, last_index + 1):
            candle = rows[current_index]
            if current_index != entry_index and self._is_imputed(candle):
                return self._unresolved("data_gap", candle["date"], "vela_imputada", revisions)
            open_price = self._number(candle["open"], "open")
            high = self._number(candle["high"], "high")
            low = self._number(candle["low"], "low")
            close = self._number(candle["close"], "close")
            if low <= 0 or not (low <= open_price <= high and low <= close <= high):
                raise ValueError("La vela del replay contiene OHLC inválido")

            if is_long:
                favorable_price, adverse_price = high, low
                stop_gap = open_price <= stop_price
                target_gap = open_price >= target_price
                stop_hit = low <= stop_price
                target_hit = high >= target_price
            else:
                favorable_price, adverse_price = low, high
                stop_gap = open_price >= stop_price
                target_gap = open_price <= target_price
                stop_hit = high >= stop_price
                target_hit = low <= target_price

            # At an ambiguous daily open or candle, resolve against the position.
            if stop_gap:
                exit_price, close_reason = open_price, "stop_gap"
            elif target_gap:
                exit_price, close_reason = open_price, "objetivo_gap"
            elif stop_hit and target_hit:
                exit_price, close_reason = stop_price, "stop_caso_peor"
            elif stop_hit:
                exit_price, close_reason = stop_price, "stop"
            elif target_hit:
                exit_price, close_reason = target_price, "objetivo"

            if exit_price is not None:
                # Only the open and the fill are known before an OHLC exit.
                open_return = gross_return(entry, open_price, direction)
                fill_return = gross_return(entry, exit_price, direction)
                max_favorable = max(max_favorable, open_return, fill_return)
                max_adverse = min(max_adverse, open_return, fill_return)
                exit_index = current_index
                break

            max_favorable = max(max_favorable, gross_return(entry, favorable_price, direction))
            max_adverse = min(max_adverse, gross_return(entry, adverse_price, direction))

            if daily_policy is not None:
                visible_history = bars.iloc[: current_index + 1].copy()
                state = {
                    "direction": direction,
                    "entry_price": entry,
                    "stop_price": stop_price,
                    "target_price": target_price,
                    "days_elapsed": current_index - decision_index,
                    "remaining_days": deadline - current_index,
                }
                action = daily_policy(visible_history, state)
                if not isinstance(action, dict):
                    raise TypeError("daily_policy debe devolver un diccionario")
                action_name = action.get("action", "hold")
                if action_name == "close":
                    exit_price = close
                    close_reason = "cierre_por_revision"
                    exit_index = current_index
                    break
                if action_name == "revise":
                    new_stop = self._number(action.get("stop_price"), "stop revisado")
                    new_target = self._number(action.get("target_price"), "objetivo revisado")
                    if new_stop <= 0 or new_target <= 0:
                        raise ValueError("Los niveles revisados deben ser positivos")
                    if is_long and not (new_stop < close < new_target):
                        raise ValueError("En un plan largo el stop revisado debe quedar bajo el cierre y el objetivo arriba")
                    if not is_long and not (new_target < close < new_stop):
                        raise ValueError("En un plan corto el objetivo revisado debe quedar bajo el cierre y el stop arriba")
                    revisions.append({
                        "date": candle["date"],
                        "stop_price": new_stop,
                        "target_price": new_target,
                        "reason": str(action.get("reason", "revisión causal")),
                    })
                    stop_price, target_price = new_stop, new_target
                elif action_name != "hold":
                    raise ValueError(f"Acción diaria no soportada: {action_name}")

        if exit_price is None:
            if last_index < deadline:
                return self._unresolved("censored", rows[last_index]["date"], "datos_insuficientes", revisions)
            exit_price = self._number(rows[last_index]["close"], "cierre por tiempo")
            exit_index = last_index

        trade_return = gross_return(entry, exit_price, direction)
        realized_r = (trade_return - self.costs.round_trip_fraction) / risk_fraction
        return {
            "outcome_status": "resolved",
            "episode_end_date": rows[exit_index]["date"],
            "entry_price": entry,
            "exit_price": exit_price,
            "gross_return": trade_return,
            "episode_return_R": realized_r,
            "MAE_R": max_adverse / risk_fraction,
            "MFE_R": max_favorable / risk_fraction,
            "days_to_resolution": exit_index - decision_index,
            "close_reason": close_reason,
            "cost_fraction": self.costs.round_trip_fraction,
            "revisions": revisions,
        }

    @staticmethod
    def _is_imputed(candle: Mapping[str, Any] | pd.Series) -> bool:
        flag = candle.get("is_imputed_gap", False)
        return bool(flag) if pd.notna(flag) else False

    def simulate_candidates(
        self,
        frame: pd.DataFrame,
        expert: Any,
        daily_policy: Optional[DailyPolicy] = None,
        feature_columns: Optional[Iterable[str]] = None,
    ) -> pd.DataFrame:
        """Create one record per playbook candidate, including non-actionable abstentions."""
        required = {"date", "symbol", "open", "high", "low", "close"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"Faltan columnas requeridas para replay: {sorted(missing)}")
        if frame.empty:
            return pd.DataFrame()
        if expert.horizon_days <= 0:
            raise ValueError("El horizonte del experto debe ser positivo")

        records = []
        feature_columns = tuple(feature_columns) if feature_columns is not None else None
        for symbol, source in frame.groupby("symbol", sort=False):
            future_columns = [column for column in source if column.startswith("fwd_")]
            bars = source.drop(columns=future_columns).copy()
            if feature_columns is not None:
                selected_columns = set(feature_columns) | required
                if "is_imputed_gap" in bars.columns:
                    selected_columns.add("is_imputed_gap")
                missing_features = selected_columns.difference(bars.columns)
                if missing_features:
                    raise ValueError(f"Faltan columnas de entrada: {sorted(missing_features)}")
                bars = bars[list(selected_columns)].copy()
            bars["date"] = pd.to_datetime(bars["date"], utc=True, errors="raise")
            bars = bars.sort_values("date").reset_index(drop=True)
            if bars["date"].duplicated().any():
                raise ValueError(f"Hay fechas duplicadas en {symbol}")
            if len(bars) > 1 and not bars["date"].diff().iloc[1:].eq(pd.Timedelta(days=1)).all():
                raise ValueError(f"La serie de {symbol} no tiene una vela diaria por fecha")

            rows = bars.to_dict("records")
            usable = (
                np.isfinite(
                    bars[list(feature_columns)].apply(pd.to_numeric, errors="coerce")
                    .to_numpy(dtype=float, na_value=np.nan)
                ).all(axis=1)
                if feature_columns is not None else np.ones(len(rows), dtype=bool)
            )
            for index in np.flatnonzero(usable):
                row = rows[index]
                if self._is_imputed(row):
                    continue
                playbook = expert.evaluate_playbook(row)
                if playbook["estado"] == "inactivo":
                    continue
                direction = playbook["direccion"]
                actionable = playbook["estado"] == "disparado" and direction in ("largo", "corto")
                record = row.copy()
                record.update({
                    "episode_id": self._episode_id(
                        str(symbol), expert.name, expert.horizon_days, row["date"]
                    ),
                    "expert": expert.name,
                    "horizon_days": int(expert.horizon_days),
                    "decision_date": row["date"],
                    "playbook_state": playbook["estado"],
                    "direction": direction,
                    "applicability": float(playbook["aplicabilidad"]),
                    "plan": {
                        "entry": "next_open",
                        "direction": direction,
                        "invalidation": playbook["invalidacion"],
                        "target": playbook["objetivo"],
                        "max_days": int(expert.horizon_days),
                    },
                    "operated": bool(actionable),
                    "counterfactual": True,
                    "abstention_reason": None if actionable else (
                        "sin_disparador" if playbook["estado"] != "inactivo" else "sin_setup"
                    ),
                    "revisions": [],
                })

                if not actionable:
                    record.update({
                        "outcome_status": "not_actionable",
                        "episode_end_date": row["date"],
                        "entry_price": None,
                        "exit_price": None,
                        "gross_return": None,
                        "episode_return_R": None,
                        "MAE_R": None,
                        "MFE_R": None,
                        "days_to_resolution": None,
                        "close_reason": "sin_plan_ejecutable",
                        "cost_fraction": self.costs.round_trip_fraction,
                    })
                else:
                    stop_fraction = abs(self._number(
                        playbook["invalidacion"], "invalidación"
                    ))
                    target_fraction = abs(self._number(playbook["objetivo"], "objetivo"))
                    record.update(self._simulate_trade(
                        bars,
                        index,
                        direction,
                        stop_fraction,
                        target_fraction,
                        expert.horizon_days,
                        daily_policy,
                        bar_rows=rows,
                    ))
                    if record["outcome_status"] != "resolved":
                        record["operated"] = False
                        record["abstention_reason"] = {
                            "censored": "horizonte_no_completado",
                            "data_gap": "vela_imputada",
                            "not_executable": "nivel_plan_no_positivo",
                        }.get(record["outcome_status"], record["close_reason"])
                records.append(record)

        return pd.DataFrame.from_records(records)

    @staticmethod
    def should_operate(
        probability: float,
        break_even_probability: Optional[float],
        playbook_state: str,
    ) -> bool:
        """Make the ex-ante decision without consulting an episode outcome."""
        probability = float(probability)
        if not np.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("p_exito debe ser finito y estar entre 0 y 1")
        if break_even_probability is None or pd.isna(break_even_probability):
            return False
        threshold = float(break_even_probability)
        if not np.isfinite(threshold):
            raise ValueError("p_equilibrio debe ser finito")
        return playbook_state == "disparado" and probability > threshold

    @staticmethod
    def apply_probability_policy(
        episodes: pd.DataFrame,
        probability_column: str = "p_exito",
    ) -> pd.DataFrame:
        """Apply the break-even rule to completed, executable counterfactual plans."""
        required = {
            probability_column, "cost_fraction", "plan", "playbook_state",
        }
        missing = required.difference(episodes.columns)
        if missing:
            raise ValueError(f"Faltan columnas para aplicar la política: {sorted(missing)}")

        result = episodes.copy()
        decisions = []
        reasons = []
        break_even = []
        for _, row in result.iterrows():
            plan = row["plan"]
            if isinstance(plan, str):
                import json
                plan = json.loads(plan)
            risk = abs(float(plan["invalidation"]))
            reward = abs(float(plan["target"]))
            if risk <= 0 or reward <= 0:
                decisions.append(False)
                break_even.append(None)
                reasons.append("sin_disparador" if row["playbook_state"] != "disparado" else "plan_no_ejecutable")
                continue
            cost_in_r = float(row["cost_fraction"]) / risk
            p_star = (1.0 + cost_in_r) / (1.0 + reward / risk)
            probability = float(row[probability_column])
            if not 0 <= probability <= 1:
                raise ValueError("p_exito debe estar entre 0 y 1")
            calibrated = row.get("p_exito_calibrado", True)
            has_calibration = isinstance(calibrated, (bool, np.bool_)) and bool(calibrated)
            operated = has_calibration and EpisodeSimulator.should_operate(
                probability, p_star, row["playbook_state"]
            )
            decisions.append(operated)
            if operated:
                reasons.append(None)
            elif row["playbook_state"] != "disparado":
                reasons.append("sin_disparador")
            else:
                reasons.append("sin_ventaja_sobre_equilibrio" if has_calibration else "sin_calibracion")
            break_even.append(p_star)
        result["p_equilibrio"] = break_even
        result["operated"] = decisions
        result["abstention_reason"] = reasons
        if {"symbol", "expert", "horizon_days", "decision_date", "episode_end_date"}.issubset(result.columns):
            decision_dates = pd.to_datetime(result["decision_date"], utc=True, errors="raise")
            end_dates = pd.to_datetime(result["episode_end_date"], utc=True, errors="raise")
            grouping = ["symbol", "expert", "horizon_days"]
            for _, group in result.groupby(grouping, sort=False):
                group = group.assign(
                    _decision_date=decision_dates.loc[group.index],
                    _end_date=end_dates.loc[group.index],
                ).sort_values("_decision_date", kind="mergesort")
                active_until = None
                for index, row in group.iterrows():
                    if active_until is not None and row["_decision_date"] < active_until:
                        if bool(result.loc[index, "operated"]):
                            result.loc[index, "operated"] = False
                            result.loc[index, "abstention_reason"] = "episodio_anterior_abierto"
                        continue
                    if bool(result.loc[index, "operated"]):
                        active_until = row["_end_date"]
        return result
