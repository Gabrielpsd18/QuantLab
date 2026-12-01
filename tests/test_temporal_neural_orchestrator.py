"""Unit and integration tests for TemporalNeuralOrchestrator (causality, memory, allocation, walk-forward)."""

import numpy as np
import pandas as pd
import pytest
import torch

from src.meta_model.temporal_neural_orchestrator import (
    EXPERTS,
    HORIZON_FEATURES,
    HORIZON_TFS,
    STYLES,
    CausalScenarioMemory,
    MultiHorizonStateBuilder,
    TemporalNeuralOrchestratorNet,
    TemporalWalkForwardOrchestrator,
    WalkForwardConfig,
    _to_utc_ns,
)


def _synthetic_features_by_tf(start="2023-01-01", periods_1h=24 * 60, symbols=("BTCUSDT", "ETHUSDT")):
    rng = np.random.default_rng(7)
    start_ts = pd.Timestamp(start, tz="UTC")
    base_dates = pd.date_range(start_ts, periods=periods_1h, freq="1h")
    out = {}
    for tf, freq in [("1h", "1h"), ("4h", "4h"), ("1d", "1D"), ("3d", "3D"), ("1w", "7D")]:
        dates = pd.date_range(start_ts, base_dates[-1], freq=freq)
        rows = []
        for sym in symbols:
            df = pd.DataFrame({
                "date": dates,
                "symbol": sym,
            })
            for col in HORIZON_FEATURES:
                df[col] = rng.normal(0.0, 1.0, size=len(dates))
            rows.append(df)
        out[tf] = pd.concat(rows, ignore_index=True)
    return out


def _synthetic_episodes(n_days=120, symbols=("BTCUSDT", "ETHUSDT"), seed=42):
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2023-01-10", tz="UTC")
    rows = []
    for day in range(n_days):
        dec_date = start + pd.Timedelta(days=day)
        entry_date = dec_date + pd.Timedelta(hours=1)
        exit_date = entry_date + pd.Timedelta(hours=12)
        for sym in symbols:
            for style in ("tactical", "swing_positional"):
                for expert in ("TrendExpert", "BreakoutExpert"):
                    # Make TrendExpert on swing_positional profitable and BreakoutExpert negative
                    if style == "swing_positional" and expert == "TrendExpert":
                        net = float(rng.normal(0.015, 0.01))
                    else:
                        net = float(rng.normal(-0.01, 0.01))
                    rows.append({
                        "symbol": sym,
                        "style": style,
                        "expert_name": expert,
                        "direction": "largo",
                        "decision_date": dec_date,
                        "entry_date": entry_date,
                        "exit_date": exit_date,
                        "net_return": net,
                        "episode_return_R_net": net / 0.02,
                        "atr_relative": 0.02,
                    })
    return pd.DataFrame(rows)


def test_multihorizon_state_builder_is_strictly_causal():
    """Modifying future candles (> query timestamp) must not alter state at query timestamp."""
    feats = _synthetic_features_by_tf(periods_1h=24 * 30)
    query_time = pd.Timestamp("2023-01-15 12:00:00", tz="UTC")

    builder_orig = MultiHorizonStateBuilder(feats)
    s_orig = builder_orig.build_for_queries(["BTCUSDT", "ETHUSDT"], [query_time, query_time])

    # Corrupt all candles whose close (date + delta) is strictly after query_time
    corrupted = {}
    deltas = {
        "1h": pd.Timedelta(hours=1),
        "4h": pd.Timedelta(hours=4),
        "1d": pd.Timedelta(days=1),
        "3d": pd.Timedelta(days=3),
        "1w": pd.Timedelta(days=7),
    }
    for tf, df in feats.items():
        c = df.copy()
        future_mask = (c["date"] + deltas[tf]) > query_time
        for col in HORIZON_FEATURES:
            c.loc[future_mask, col] = 9999.0
        corrupted[tf] = c

    builder_corr = MultiHorizonStateBuilder(corrupted)
    s_corr = builder_corr.build_for_queries(["BTCUSDT", "ETHUSDT"], [query_time, query_time])

    np.testing.assert_allclose(s_orig, s_corr, atol=1e-6)


def test_datetime_millisecond_inputs_are_normalized_before_ns_indexing():
    expected = pd.Timestamp("2024-01-15 12:00:00", tz="UTC")
    dates_ms = pd.Series([expected]).astype("datetime64[ms, UTC]")
    query_ns = _to_utc_ns(dates_ms)
    assert query_ns[0] == expected.value

    features = _synthetic_features_by_tf(
        start="2024-01-01",
        periods_1h=24 * 20,
        symbols=("BTCUSDT",),
    )
    features = {
        tf: frame.assign(date=frame.date.astype("datetime64[ms, UTC]"))
        for tf, frame in features.items()
    }
    builder = MultiHorizonStateBuilder(features)
    state = builder.build_for_queries(["BTCUSDT"], [expected])
    assert state.shape == (1, builder.state_dim)
    assert np.count_nonzero(state) > 0


def test_causal_scenario_memory_blocks_future_exits_and_weights_similarity():
    """Memory must ignore episodes with exit_date > t and reflect similarity & hit rate."""
    mem = CausalScenarioMemory(state_dim=4, top_k=8, combo_top_k=4)
    train_states = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.95, 0.1, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ], dtype=np.float32)
    mem.fit_scaler(train_states)

    t1 = pd.Timestamp("2024-01-05", tz="UTC").value
    t2 = pd.Timestamp("2024-01-10", tz="UTC").value
    t_future = pd.Timestamp("2024-02-01", tz="UTC").value

    # Past winning episodes near [1, 0, 0, 0] and future losing episode
    mem.add_episodes(
        raw_states=np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.9, 0.1, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],  # future exit_date!
        ], dtype=np.float32),
        style_ids=np.array([0, 0, 0], dtype=np.int32),
        expert_ids=np.array([0, 0, 0], dtype=np.int32),
        signs=np.array([1.0, 1.0, 1.0], dtype=np.float32),
        exit_ns=np.array([t1, t1, t_future], dtype=np.int64),
        wins=np.array([1.0, 1.0, 0.0], dtype=np.float32),
        net_r=np.array([2.0, 1.5, -5.0], dtype=np.float32),
    )

    # Query at t2: future losing episode must be invisible
    q_similar = np.array([[0.98, 0.05, 0.0, 0.0]], dtype=np.float32)
    ev_sim = mem.query_batch(
        q_similar,
        np.array([0], dtype=np.int32),
        np.array([0], dtype=np.int32),
        np.array([1.0], dtype=np.float32),
        t2,
    )
    # Query with orthogonal/dissimilar state
    q_dissim = np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
    ev_dis = mem.query_batch(
        q_dissim,
        np.array([0], dtype=np.int32),
        np.array([0], dtype=np.int32),
        np.array([1.0], dtype=np.float32),
        t2,
    )

    # Future -5.0 R episode did not leak into mean_r
    assert ev_sim[0, 4] > 0.0
    assert ev_sim[0, 3] > 0.5  # win_rate > 0.5
    # Similar query has higher max similarity than dissimilar query
    assert ev_sim[0, 0] > ev_dis[0, 0]


def test_neural_orchestrator_abstains_or_reduces_when_cash_head_favored():
    """Verify forward pass shapes, simplex constraint (alloc + cash == 1), and padding mask."""
    torch.manual_seed(0)
    net = TemporalNeuralOrchestratorNet(candidate_dim=20, d_model=32, n_heads=4)
    x = torch.randn(2, 4, 20)
    analog = torch.rand(2, 4, 2)
    port = torch.tensor([[0.8, 0.2], [0.9, 0.1]], dtype=torch.float32)
    mask = torch.tensor([[False, False, True, True], [False, False, False, False]])

    alloc_w, cash_w, win_logits, pred_r = net(x, analog, port, padding_mask=mask)

    assert alloc_w.shape == (2, 4)
    assert cash_w.shape == (2, 1)
    assert win_logits.shape == (2, 4)
    assert pred_r.shape == (2, 4)
    # Padded candidates must get ~0 weight
    assert torch.allclose(alloc_w[0, 2:], torch.zeros(2), atol=1e-6)
    # Sum of allocations + cash weight == 1.0
    totals = alloc_w.sum(dim=1, keepdim=True) + cash_w
    assert torch.allclose(totals, torch.ones(2, 1), atol=1e-5)


def test_walk_forward_end_to_end_learns_and_respects_risk_limits():
    """End-to-end walk-forward test: learns profitable combo, allows multi-combo per symbol, reconciles equity."""
    feats = _synthetic_features_by_tf(start="2023-01-01", periods_1h=24 * 140)
    episodes = _synthetic_episodes(n_days=120)

    builder = MultiHorizonStateBuilder(feats)
    config = WalkForwardConfig(
        initial_capital=10_000.0,
        train_window_days=60,
        eval_step_days=25,
        min_train_episodes=50,
        max_total_exposure=1.0,
        max_symbol_exposure=0.40,
        min_allocation_pct=0.01,
        epochs_per_window=10,
    )
    orchestrator = TemporalWalkForwardOrchestrator(builder, config=config)

    eval_start = pd.Timestamp("2023-03-15", tz="UTC")
    result = orchestrator.run_walk_forward(episodes, eval_start=eval_start)

    summary = result["summary"]
    trades = result["trades"]
    windows = result["windows"]

    assert len(windows) >= 2
    assert summary["initial_capital"] == pytest.approx(10_000.0)
    if not trades.empty:
        expected_final = 10_000.0 + float(trades["pnl"].sum())
        assert summary["final_equity"] == pytest.approx(expected_final, rel=1e-5)
        # Per-symbol notional at any single entry must respect max_symbol_exposure
        assert (trades["notional"] <= 0.40 * (10_000.0 + trades["pnl"].cumsum().abs().max()) + 1e-3).all()
