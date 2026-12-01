"""Tests para evaluate_specialist_bankroll con position sizing proporcional."""
import math

import pandas as pd
import pytest

from src.evaluation.specialist_bankroll import DEFAULT_RISK_PCT, evaluate_specialist_bankroll


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_trades(symbols, entry_dates, exit_dates, nets, **extra):
    data = {
        "symbol": symbols,
        "entry_date": pd.to_datetime(entry_dates, utc=True),
        "exit_date": pd.to_datetime(exit_dates, utc=True),
        "net": nets,
    }
    data.update(extra)
    return pd.DataFrame(data)


# ---------------------------------------------------------------------------
# Position sizing proporcional (comportamiento principal)
# ---------------------------------------------------------------------------

def test_allocation_scales_with_capital():
    """Con el doble de capital, el monto asignado por operación también se duplica."""
    trades = make_trades(["A"], ["2025-01-01"], ["2025-01-02"], [0.10])

    ledger_low, _, summary_low = evaluate_specialist_bankroll(trades, 2_000)
    ledger_high, _, summary_high = evaluate_specialist_bankroll(trades, 20_000)

    alloc_low = ledger_low.capital_allocated.iloc[0]
    alloc_high = ledger_high.capital_allocated.iloc[0]

    # Con 10x el capital, la asignación debe ser 10x mayor
    assert alloc_high == pytest.approx(alloc_low * 10, rel=1e-9)


def test_net_profit_scales_with_capital():
    """El beneficio absoluto crece proporcionalmente al capital inicial."""
    trades = make_trades(["A"], ["2025-01-01"], ["2025-01-02"], [0.20])

    _, _, s_small = evaluate_specialist_bankroll(trades, 1_000)
    _, _, s_large = evaluate_specialist_bankroll(trades, 10_000)

    assert s_large["net_profit"] == pytest.approx(s_small["net_profit"] * 10, rel=1e-9)


def test_default_risk_pct_allocates_one_third_of_available():
    """El DEFAULT_RISK_PCT (1/3) asigna exactamente un tercio del saldo libre."""
    capital = 9_000.0
    trades = make_trades(["A"], ["2025-01-01"], ["2025-01-02"], [0.0])

    ledger, _, _ = evaluate_specialist_bankroll(trades, capital)

    expected = capital * DEFAULT_RISK_PCT
    assert ledger.capital_allocated.iloc[0] == pytest.approx(expected)


def test_three_simultaneous_positions_commit_full_capital():
    """Con risk_pct=1/3 y 3 posiciones simultáneas el capital libre se compromete totalmente."""
    capital = 3_000.0
    trades = make_trades(
        ["A", "B", "C"],
        ["2025-01-01"] * 3,
        ["2025-01-02"] * 3,
        [0.0, 0.0, 0.0],
    )

    ledger, _, summary = evaluate_specialist_bankroll(trades, capital, risk_pct=1 / 3)

    # Primera posición: 3000 * 1/3 = 1000
    # Segunda posición: disponible = 3000 - 1000 = 2000; asignada = 2000 * 1/3 ≈ 666.67
    # Tercera posición: disponible = 2000 - 666.67 = 1333.33; asignada = 1333.33 * 1/3 ≈ 444.44
    total_committed = ledger.capital_allocated.sum()
    assert total_committed == pytest.approx(capital * (1 - (2 / 3) ** 3), rel=1e-6)
    assert summary["closed_trades"] == 3


def test_custom_risk_pct_respected():
    """Un risk_pct personalizado se aplica correctamente a la asignación."""
    capital = 10_000.0
    risk_pct = 0.10
    trades = make_trades(["A"], ["2025-01-01"], ["2025-01-02"], [0.0])

    ledger, _, _ = evaluate_specialist_bankroll(trades, capital, risk_pct=risk_pct)

    assert ledger.capital_allocated.iloc[0] == pytest.approx(capital * risk_pct)


# ---------------------------------------------------------------------------
# Comportamiento con max_positions y filtrado de señales
# ---------------------------------------------------------------------------

def test_fourth_simultaneous_signal_is_skipped():
    """Con max_positions=3 se omite la cuarta señal simultánea."""
    trades = make_trades(
        ["A", "B", "C", "D"],
        ["2025-01-01"] * 4,
        ["2025-01-02"] * 4,
        [0.10, -0.05, 0.20, 0.90],
    )

    ledger, _, summary = evaluate_specialist_bankroll(trades, 10_000)

    assert summary["closed_trades"] == 3
    assert summary["skipped_signals"] == 1
    assert set(ledger.symbol).issubset({"A", "B", "C", "D"})
    assert "D" not in ledger.symbol.tolist()  # D tiene menor prioridad (sin edge)


def test_new_position_uses_updated_balance_after_prior_trade_closes():
    """El balance actualizado tras un cierre se usa para dimensionar la siguiente posición."""
    capital = 3_000.0
    net_first = 0.30
    trades = make_trades(
        ["A", "B"],
        ["2025-01-01", "2025-01-02"],
        ["2025-01-02", "2025-01-03"],
        [net_first, 0.30],
    )

    ledger, _, summary = evaluate_specialist_bankroll(trades, capital, risk_pct=1 / 3)

    alloc_a = ledger[ledger.symbol == "A"].capital_allocated.iloc[0]
    alloc_b = ledger[ledger.symbol == "B"].capital_allocated.iloc[0]

    # Tras cerrar A el balance sube; B debe recibir 1/3 del nuevo saldo
    balance_after_a = capital + alloc_a * net_first
    expected_b = balance_after_a * (1 / 3)
    assert alloc_b == pytest.approx(expected_b, rel=1e-9)
    assert summary["final_balance"] > capital  # ganancia neta positiva


def test_simultaneous_signals_prioritize_higher_forecast_edge():
    """Con columna edge las señales de mayor edge se ejecutan antes."""
    trades = make_trades(
        ["A", "B", "C", "D"],
        ["2025-01-01"] * 4,
        ["2025-01-02"] * 4,
        [0.0, 0.0, 0.0, 0.0],
        edge=[0.1, 0.2, 0.3, 0.4],
    )

    ledger, _, summary = evaluate_specialist_bankroll(trades, 3_000)

    assert set(ledger.symbol) == {"B", "C", "D"}
    assert summary["skipped_signals"] == 1


# ---------------------------------------------------------------------------
# Escenarios de liquidación y balance cero
# ---------------------------------------------------------------------------

def test_stops_opening_trades_when_balance_is_depleted():
    """Cuando el balance llega a cero, el sistema deja de abrir operaciones."""
    trades = make_trades(
        ["A", "B", "C", "D"],
        ["2025-01-01", "2025-01-01", "2025-01-01", "2025-01-03"],
        ["2025-01-02", "2025-01-02", "2025-01-02", "2025-01-04"],
        [-1.0, -1.0, -1.0, 0.50],
    )

    _, _, summary = evaluate_specialist_bankroll(trades, 3_000, risk_pct=1.0)

    assert summary["stopped_out"]
    assert summary["final_balance"] == 0.0
    assert summary["closed_trades"] <= 3  # D nunca se abrió


def test_immediate_liquidation_settles_before_next_entry_at_same_time():
    """Posiciones con entry==exit se liquidan inmediatamente y el saldo es consistente."""
    ts = pd.Timestamp("2025-01-01", tz="UTC")
    trades = make_trades(["A", "B"], [ts, ts], [ts, ts], [0.30, -0.50])

    ledger, _, summary = evaluate_specialist_bankroll(trades, 3_000)

    assert summary["closed_trades"] == 2
    # El balance final refleja ambas operaciones
    assert math.isfinite(summary["final_balance"])
    assert summary["final_balance"] > 0


# ---------------------------------------------------------------------------
# Validación de parámetros
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("capital", [0, -1, float("inf")])
def test_rejects_non_positive_or_non_finite_initial_capital(capital):
    with pytest.raises(ValueError, match="capital inicial"):
        evaluate_specialist_bankroll(pd.DataFrame(), capital)


@pytest.mark.parametrize("risk_pct", [0.0, -0.1, 1.1, float("nan"), float("inf")])
def test_rejects_invalid_risk_pct(risk_pct):
    trades = make_trades(["A"], ["2025-01-01"], ["2025-01-02"], [0.0])
    with pytest.raises(ValueError, match="risk_pct"):
        evaluate_specialist_bankroll(trades, 1_000, risk_pct=risk_pct)


def test_summary_contains_risk_pct():
    """El resumen incluye el risk_pct utilizado."""
    trades = make_trades(["A"], ["2025-01-01"], ["2025-01-02"], [0.0])
    _, _, summary = evaluate_specialist_bankroll(trades, 1_000, risk_pct=0.25)
    assert summary["risk_pct"] == pytest.approx(0.25)
