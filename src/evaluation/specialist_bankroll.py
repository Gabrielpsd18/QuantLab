"""Capital-constrained evaluation of one specialist's historical trades."""
from numbers import Integral
from math import isfinite

import pandas as pd

# Fracción del capital disponible que se asigna a cada nueva posición.
# Con max_positions=3 y risk_pct=0.33 el sistema puede comprometer hasta el
# 100 % del capital libre, respetando la granularidad del balance real.
DEFAULT_RISK_PCT = 1 / 3


def evaluate_specialist_bankroll(
    trades: pd.DataFrame,
    initial_capital: float,
    max_positions: int = 3,
    risk_pct: float = DEFAULT_RISK_PCT,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    if not isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("El capital inicial debe ser un número positivo y finito.")
    if (
        isinstance(max_positions, bool)
        or not isinstance(max_positions, Integral)
        or max_positions < 1
    ):
        raise ValueError("El máximo de posiciones debe ser un entero positivo.")
    if not isfinite(risk_pct) or not (0 < risk_pct <= 1):
        raise ValueError("risk_pct debe ser un número entre 0 (exclusivo) y 1 (inclusivo).")

    required = {"symbol", "entry_date", "exit_date", "net"}
    missing = required.difference(trades.columns)
    if missing:
        raise ValueError(f"Faltan columnas para evaluar el capital: {sorted(missing)}")

    frame = trades.copy()
    frame["entry_date"] = pd.to_datetime(frame.entry_date, utc=True, errors="coerce")
    frame["exit_date"] = pd.to_datetime(frame.exit_date, utc=True, errors="coerce")
    frame["net"] = pd.to_numeric(frame.net, errors="coerce")
    if frame[["entry_date", "exit_date", "net", "symbol"]].isna().any().any():
        raise ValueError("Hay operaciones con fechas, rendimiento o moneda no válidos.")
    if not frame.net.map(isfinite).all():
        raise ValueError("Los rendimientos deben ser finitos.")
    if (frame.exit_date < frame.entry_date).any():
        raise ValueError("La salida de cada operación no puede preceder a su entrada.")

    sort_columns = ["entry_date"]
    ascending = [True]
    if "edge" in frame:
        sort_columns.append("edge")
        ascending.append(False)
    sort_columns.append("symbol")
    ascending.append(True)
    if "decision_date" in frame:
        sort_columns.append("decision_date")
        ascending.append(True)
    frame = frame.sort_values(sort_columns, ascending=ascending, kind="stable")

    balance = float(initial_capital)
    positions = []
    closed = []
    events = []
    skipped = 0
    stopped_out = False

    def snapshot(at, event):
        committed = sum(position["capital_allocated"] for position in positions)
        events.append({
            "date": at,
            "balance": balance,
            "available_balance": max(0.0, balance - committed),
            "open_positions": len(positions),
            "event": event,
        })

    def settle_until(cutoff):
        nonlocal balance, stopped_out
        while positions:
            if stopped_out:
                break
            # Find earliest exit_date
            due_candidates = [p for p in positions if p["exit_date"] <= cutoff]
            if not due_candidates:
                break
            due_candidates.sort(key=lambda p: (p["exit_date"], p["symbol"]))
            for position in due_candidates:
                if stopped_out:
                    break
                positions.remove(position)
                raw_pnl = position["capital_allocated"] * position["net"]
                pnl = max(raw_pnl, -balance)
                balance = max(0.0, balance + pnl)
                closed.append({
                    **position["trade"],
                    "capital_allocated": position["capital_allocated"],
                    "pnl": pnl,
                    "balance_after": balance,
                    "available_after": max(
                        0.0,
                        balance - sum(p["capital_allocated"] for p in positions),
                    ),
                })
                snapshot(position["exit_date"], "Cierre")
                if balance <= 0:
                    stopped_out = True
            break

    if not frame.empty:
        snapshot(frame.entry_date.iloc[0], "Inicio")
    for row in frame.itertuples(index=False):
        if stopped_out:
            break
        entry_date = row.entry_date
        settle_until(entry_date)
        if stopped_out:
            break
        symbol = row.symbol
        if (
            len(positions) >= max_positions
            or any(position["symbol"] == symbol for position in positions)
        ):
            skipped += 1
            continue

        committed = sum(position["capital_allocated"] for position in positions)
        available = max(0.0, balance - committed)
        allocation = min(available * risk_pct, available)
        if allocation <= 0:
            skipped += 1
            continue

        trade = row._asdict()
        positions.append({
            "symbol": symbol,
            "entry_date": entry_date,
            "exit_date": row.exit_date,
            "net": float(row.net),
            "capital_allocated": allocation,
            "trade": trade,
        })
        snapshot(entry_date, "Entrada")
        settle_until(entry_date)

    while positions and not stopped_out:
        settle_until(min(position["exit_date"] for position in positions))

    ledger = pd.DataFrame(closed)
    curve = pd.DataFrame(events)
    gains = float(ledger.loc[ledger.pnl > 0, "pnl"].sum()) if not ledger.empty else 0.0
    losses = float(-ledger.loc[ledger.pnl < 0, "pnl"].sum()) if not ledger.empty else 0.0
    net_profit = gains - losses
    summary = {
        "initial_capital": float(initial_capital),
        "risk_pct": risk_pct,
        "gains": gains,
        "losses": losses,
        "net_profit": net_profit,
        "final_balance": balance,
        "stopped_out": stopped_out,
        "closed_trades": len(ledger),
        "skipped_signals": skipped,
    }
    return ledger, curve, summary
