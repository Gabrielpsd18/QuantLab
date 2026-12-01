"""Regression checks for masking, cash accounting and the untouched 2025 split."""
import numpy as np
import pandas as pd
import torch
import pytest

from scripts.evaluate_integrated_v3 import portfolio
from src.meta_model.gate_v3 import NeuralGate
from src.meta_model.research_v3 import COST, level_improves, research_partitions
from src.experts import EXPERT_CLASSES
from src.validation.confirmation_v3 import confirm


def test_partitions_exclude_reserved_assets_and_crossing_labels():
    starts = ["2022-06-01", "2023-06-01", "2024-06-01", "2024-12-01",
              "2024-12-31 23:00", "2025-01-01", "2025-12-31 23:00"]
    dates = pd.to_datetime(starts, format="mixed", utc=True)
    frame = pd.DataFrame([(symbol, t, t + pd.Timedelta(hours=2))
                          for symbol in ["FIT", "RESERVED"] for t in dates],
                         columns=["symbol", "date", "exit_date"])
    masks = research_partitions(frame, ["RESERVED"])
    for mask, expected in zip(masks, [0, 1, 2, 3, 12], strict=True):
        assert frame.index[mask].tolist() == [expected]


@pytest.mark.parametrize("defect", ["complete", "empty_styles", "duplicate_style", "missing_pair", "duplicate_pair"])
def test_confirmation_requires_complete_evidence(tmp_path, monkeypatch, defect):
    from src.validation import confirmation_v3

    monkeypatch.setattr(confirmation_v3, "sequence_status",
                        lambda root: {"sequence_recheck": {"count": 25, "blocked": []}})
    out = tmp_path / "reports/validation"
    out.mkdir(parents=True)
    pd.DataFrame({
        "symbol": range(150),
        "timeframe": "1h",
        "mismatched_bars": 0,
        "quarantined_bars": 0,
        "misaligned_bars": 0,
        "duplicates": 0,
        "out_of_order_bars": 0,
        "missing_bars_in_grid": 0,
        "nan_values": 0,
        "non_positive_prices": 0,
        "invalid_high_low": 0,
        "negative_volume": 0,
        "status": "PASS",
    }).to_csv(out/"audit_v3.csv", index=False)
    pd.DataFrame(columns=["symbol", "timeframe"]).to_csv(out/"quarantine_v3.csv", index=False)
    styles = ["tactical", "swing_short", "swing_positional", "swing_3d", "swing_7d"]
    reports = [dict(style=s, holdout_assets=["A"], scenario_check={"stable": True},
                    baseline_pass=True, coverage=.85) for s in styles]
    experts = [dict(style=s, expert=cls.__name__, sufficient=True) for s in styles for cls in EXPERT_CLASSES]
    if defect == "empty_styles":
        reports.clear()
    elif defect == "duplicate_style":
        reports[-1] = reports[0]
    elif defect == "missing_pair":
        experts.pop()
    elif defect == "duplicate_pair":
        experts[-1] = experts[0]
    clock = pd.date_range("2025", "2026", freq="h", tz="UTC")
    forecasts = pd.DataFrame(dict(style=styles, symbol="A", date=clock[:5],
                                  entry_date=clock[1:6], exit_date=clock[2:7]))
    trades = pd.DataFrame(dict(entry_date=clock[::200], missing=0))
    result = confirm(tmp_path, forecasts, reports, experts, ["A"],
                     pd.DataFrame(dict(date=clock, equity=10001.)), trades, trades, .01)
    if defect == "complete":
        assert result["reasons"] == []
    else:
        assert result["verdict"] == "bloqueado"
        assert len(result["reasons"]) == 1
        assert ("resumen" if "style" in defect else "combinación") in result["reasons"][0]


@pytest.fixture
def flat_market(tmp_path, monkeypatch):
    from scripts import evaluate_integrated_v3 as research

    raw = tmp_path/"data/raw/futures/1h"
    raw.mkdir(parents=True)
    clock = pd.date_range("2025-01-01", "2025-01-07", freq="h", tz="UTC")
    pd.DataFrame({"date": clock, "open": 100.}).to_parquet(raw/"TEST.parquet")
    monkeypatch.setattr(research, "ROOT", tmp_path)
    monkeypatch.setattr(research, "load_reserved_assets", lambda: ["TEST"])
    return clock


def flat_plan(start, sign=1):
    return dict(symbol="TEST", style="tactical", eligible=True, edge=.01, sign=sign,
                entry=100., exit=100., entry_date=start, exit_date=start + pd.Timedelta(hours=1))


@pytest.mark.parametrize("sign,observed", [(1, True), (-1, True), (1, False)])
def test_portfolio_settlement(flat_market, tmp_path, sign, observed):
    if observed:
        funding = tmp_path/"data/raw/funding"
        funding.mkdir()
        pd.DataFrame({"date": [flat_market[8]], "funding_rate": [.001]}).to_csv(
            funding/"TEST_funding.csv", index=False)
    curve, trades = portfolio(pd.DataFrame([flat_plan(flat_market[7], sign)]))
    notional = 10000 / 3
    payment = sign * notional * .001 if observed else 0.
    expected = -payment - COST * notional
    assert len(trades) == 1
    assert trades.iloc[0].funding == pytest.approx(payment)
    assert trades.iloc[0].missing == int(not observed)
    assert trades.iloc[0].pnl == pytest.approx(expected)
    assert curve.equity.iloc[-1] == pytest.approx(10000 + expected)


def test_weekly_entry_budget_resets_on_monday(flat_market):
    starts = flat_market[[1, 2, 3, 4, 121]]
    curve, trades = portfolio(pd.DataFrame([flat_plan(t) for t in starts]))
    assert trades.entry_date.tolist() == starts[[0, 1, 2, 4]].tolist()
    assert curve.equity.iloc[-1] == pytest.approx(10000 * (1 - COST / 3)**4)


def test_gate_masks_inactive_experts_and_can_abstain():
    gate = NeuralGate(2, 2)
    p, weights = gate(torch.zeros(2,2), torch.tensor([[.8,.2],[.8,.2]]),
                      torch.tensor([[False,False],[True,False]]))
    assert p[0].item() == .5
    assert weights[0,-1].item() == 1
    assert weights[1,1].item() == 0
    assert torch.allclose(weights.sum(1),torch.ones(2))


def test_equal_losses_cannot_promote_gate():
    frame = pd.DataFrame({"date":pd.date_range("2024-01-01",periods=270,tz="UTC"),"net":0.})
    losses = np.full(len(frame), .25)
    assert not level_improves(frame, losses, losses, np.full(len(frame),.5))


def test_portfolio_books_single_position_and_reconciles_costs(tmp_path, monkeypatch):
    from scripts import evaluate_integrated_v3 as research
    raw = tmp_path/"data/raw/futures/1h"
    raw.mkdir(parents=True)
    clock = pd.date_range("2025-01-01",periods=4,freq="h",tz="UTC")
    pd.DataFrame({"date":clock,"open":[100.,100.,110.,110.]}).to_parquet(raw/"TEST.parquet")
    monkeypatch.setattr(research, "ROOT", tmp_path)
    monkeypatch.setattr(research, "load_reserved_assets", lambda:["TEST"])
    plan = dict(eligible=True, symbol="TEST",style="tactical",edge=.01,
                entry_date=clock[1],exit_date=clock[2],entry=100.,exit=110.,sign=1)
    curve, trades = portfolio(pd.DataFrame([plan,plan]))
    assert len(trades)==1
    expected = 10000/3*(.1-COST)
    assert np.isclose(trades.pnl.sum(),expected)
    assert np.isclose(curve.equity.iloc[-1],10000+expected)
    assert curve.positions.max()==1 and curve.positions.iloc[-1]==0

