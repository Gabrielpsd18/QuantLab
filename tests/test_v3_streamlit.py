"""Exercise the research views on small local snapshots."""
import json
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from apps import research_pages_v3 as views


def open_view(name):
    return AppTest.from_string(f"from apps.research_pages_v3 import {name}\n{name}()").run(timeout=30)


def test_about_presents_four_sections_and_labels_neural_results_as_simulation(tmp_path, monkeypatch):
    output = tmp_path/"reports"
    output.mkdir()
    (output/"temporal_neural_orchestrator_walkforward.json").write_text(
        json.dumps({"summary": {
            "initial_capital": 10_000.,
            "final_equity": 29_514.14,
            "total_trades": 5_888,
            "win_rate": .4287,
            "max_drawdown_pct": -26.41,
            "avg_cash_abstention_weight": .9265,
            "eval_start": "2024-01-01T00:00:00+00:00",
            "eval_end": "2026-11-20T19:15:00+00:00",
            "walk_forward_windows": 12,
        }}),
        encoding="utf-8",
    )
    monkeypatch.setattr(views, "OUT", output)
    charts = []
    monkeypatch.setattr(views.st, "plotly_chart", lambda figure, **kwargs: charts.append(figure))

    app = open_view("about")

    assert not app.exception
    assert [item.value for item in app.header] == [
        "01 · Proyecto y arquitectura",
        "02 · Datos y escenarios",
        "03 · Especialistas, técnicas y orquestador dinámico",
        "04 · Conclusiones, ética y recorrido de la app",
    ]
    assert len(charts) == 2
    assert len(charts[0].data) == 4
    assert len(charts[1].data) == 1
    assert app.metric[0].value == "10,000.00 USDT"
    assert app.metric[1].value == "29,514.14 USDT"
    assert any("Simulación histórica experimental" in item.value for item in app.warning)


def test_about_explains_when_neural_replay_report_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(views, "OUT", tmp_path)

    app = open_view("about")

    assert not app.exception
    assert any("No se encontró el informe del replay neuronal temporal" in item.value for item in app.warning)
    assert any("La estrategia no está aprobada para operar" in item.value for item in app.warning)


def test_returns_panel_uses_entered_initial_capital(tmp_path, monkeypatch):
    replay = tmp_path/"episodes.parquet"
    replay.touch()
    trades = pd.DataFrame({
        "symbol": ["BTCUSDT", "BTCUSDT"],
        "decision_date": pd.to_datetime(["2025-01-01", "2025-01-02"], utc=True),
        "entry_date": pd.to_datetime(["2025-01-01", "2025-01-02"], utc=True),
        "direction": ["largo", "corto"],
        "expert_name": ["TrendExpert", "TrendExpert"],
        "exit_date": pd.to_datetime(["2025-01-02", "2025-01-03"], utc=True),
        "net": [.10, -.02],
    })
    shown_stats = []
    monkeypatch.setattr(views.desk, "replay_path", lambda style: replay)
    monkeypatch.setattr(views.desk, "performance_data", lambda *args: trades)
    monkeypatch.setattr(views.desk.visual, "stat_strip", shown_stats.append)

    app = AppTest.from_string(
        "from apps.trading_desk_v3 import returns_panel\nreturns_panel('swing_3d', None)"
    ).run(timeout=30)
    app.radio[0].set_value("Replay causal · 25 contratos").run(timeout=30)
    app.number_input[0].set_value(3_000).run(timeout=30)

    assert not app.exception
    assert shown_stats[-1] == [
        ("Capital inicial", "3,000.00 USDT", ""),
        ("Ganancias", "99.00 USDT", "positive"),
        ("Pérdidas", "-20.45 USDT", "negative"),
        ("Balance final", "3,078.55 USDT", "positive"),
    ]
    subheaders = [item.value for item in app.subheader]
    assert subheaders.index("Evolución del balance total") < subheaders.index(
        "Proporción de operaciones ganadoras y perdedoras"
    )
    assert subheaders.index("Proporción de operaciones ganadoras y perdedoras") < subheaders.index(
        "Ingresos y pérdidas por especialista (USDT)"
    )
    assert "Balance por especialista" not in subheaders


def test_income_loss_chart_uses_simulated_amounts_for_all_specialists():
    simulations = {
        "TrendExpert": (None, None, {"gains": 120., "losses": 35.}),
        "MomentumExpert": (None, None, {"gains": 40., "losses": 100.}),
    }

    amounts = views.desk.income_loss_totals(simulations)
    chart = views.desk.income_loss_figure(amounts.rename(index=views.desk.NAMES))

    assert list(amounts.index) == list(views.desk.NAMES)
    assert amounts.loc["TrendExpert"].to_dict() == {
        "Ingresos (USDT)": 120.,
        "Pérdidas (USDT)": -35.,
    }
    assert amounts.loc["MomentumExpert"].to_dict() == {
        "Ingresos (USDT)": 40.,
        "Pérdidas (USDT)": -100.,
    }
    assert amounts.loc["BreakoutExpert"].to_dict() == {
        "Ingresos (USDT)": 0.,
        "Pérdidas (USDT)": 0.,
    }
    assert chart.layout.barmode == "relative"
    assert all(trace.orientation == "h" for trace in chart.data)
    assert all(len(trace.y) == 5 for trace in chart.data)


def test_specialist_selector_orders_final_balances_highest_first():
    simulations = {
        "MomentumExpert": (None, None, {"final_balance": 1_000.}),
        "TrendExpert": (None, None, {"final_balance": 1_500.}),
        "BreakoutExpert": (None, None, {"final_balance": 1_000.}),
    }

    assert views.desk.specialists_by_balance(simulations) == [
        "TrendExpert", "BreakoutExpert", "MomentumExpert",
    ]


def test_specialist_test_feedback_compares_style_and_technique(tmp_path):
    models = tmp_path/"experiments/v3/specialists"
    models.mkdir(parents=True)
    reports = {
        "tactical": {
            "TrendExpert": {
                "status": "trained",
                "deployment_eligible": False,
                "test_metrics": {
                    "n_samples": 119,
                    "win_rate": .35,
                    "mean_R_net": -.28,
                    "auc": .56,
                    "brier": .24,
                },
            },
        },
        "swing_7d": {
            "MomentumExpert": {
                "status": "trained",
                "deployment_eligible": False,
                "test_metrics": {
                    "n_samples": 123,
                    "win_rate": .58,
                    "mean_R_net": .04,
                    "auc": .49,
                    "brier": .28,
                },
            },
        },
    }
    for style, experts in reports.items():
        (models/f"training_report_{style}.json").write_text(
            json.dumps({"styles": {style: {"models": experts}}}),
            encoding="utf-8",
        )

    feedback = views.specialist_test_feedback(tmp_path).set_index("_style")

    assert feedback.loc["tactical", "Muestra de prueba"] == 119
    assert feedback.loc["tactical", "Acierto de prueba (%)"] == pytest.approx(35.)
    assert feedback.loc["tactical", "Retorno neto medio (R)"] == pytest.approx(-.28)
    assert feedback.loc["tactical", "Prueba suficiente"]
    assert feedback.loc["swing_7d", "Técnica"] == views.desk.NAMES["MomentumExpert"]


def test_outcome_proportions_count_wins_losses_and_break_even():
    frame = pd.DataFrame({
        "expert_name": ["TrendExpert"] * 3 + ["MomentumExpert"] * 2,
        "net": [.1, -.2, 0., .3, -.4],
    })

    proportions = views.desk.outcome_proportions(frame)

    assert list(proportions.index) == list(views.desk.NAMES)
    assert proportions.loc["TrendExpert"].to_dict() == {
        "Ganó": pytest.approx(1/3),
        "Perdió": pytest.approx(1/3),
        "Empató": pytest.approx(1/3),
    }
    assert proportions.loc["MomentumExpert"].to_dict() == {
        "Ganó": pytest.approx(.5),
        "Perdió": pytest.approx(.5),
        "Empató": pytest.approx(0.),
    }
    assert proportions.loc["BreakoutExpert"].to_dict() == {
        "Ganó": 0.,
        "Perdió": 0.,
        "Empató": 0.,
    }

    chart = views.desk.outcome_figure(proportions.rename(index=views.desk.NAMES))
    assert chart.layout.barmode == "stack"
    assert list(chart.layout.xaxis.range) == [0, 1]
    assert all(trace.orientation == "h" for trace in chart.data)
    assert all(len(trace.y) == 5 for trace in chart.data)


def test_probability_statistics_use_oof_hgb_and_binary_win_outcome():
    predictions = pd.DataFrame({
        "model": ["HistGradientBoosting"] * 4 + ["TCN"],
        "probability_win": [.2, .6, .8, .4, .99],
        "episode_return_R_net": [1., -1., 1., -1., -1.],
    })

    metrics = views.desk.probability_statistics(predictions)

    assert metrics == {
        "Prob. mínima (%)": pytest.approx(20.),
        "Prob. promedio (%)": pytest.approx(50.),
        "Prob. máxima (%)": pytest.approx(80.),
        "Acierto observado (%)": pytest.approx(50.),
        "MAE probabilístico (pp)": pytest.approx(50.),
        "Precisión ≥50% (%)": pytest.approx(50.),
        "Exactitud ≥50% (%)": pytest.approx(50.),
        "Muestras": 4,
    }


def test_style_selector_includes_new_intervals():
    app = open_view("style_choice")

    assert not app.exception
    assert app.segmented_control[0].options[-2:] == [
        views.STYLES["swing_3d"],
        views.STYLES["swing_7d"],
    ]


def test_audit_summary_separates_native_and_cross_scale_quarantine():
    audit = pd.DataFrame({
        "symbol": ["A", "B"],
        "timeframe": ["3d", "1w"],
        "status": ["WARNING", "WARNING"],
        "total_bars": [10, 20],
        "missing_bars_in_grid": [0, 0],
        "misaligned_bars": [1, 0],
        "invalid_high_low": [0, 1],
        "mismatched_bars": [2, 1],
    })
    quarantine = pd.DataFrame({
        "timeframe": ["3d", "3d", "1w"],
    })

    summary = views.audit_by_timeframe(audit, quarantine)

    assert summary.loc["3d", "Desalineadas"] == 1
    assert summary.loc["3d", "Discrepancias_OHLCV"] == 2
    assert summary.loc["3d", "En_cuarentena"] == 2
    assert summary.loc["1w", "OHLC_invalidas"] == 1
    assert summary.loc["1w", "En_cuarentena"] == 1


def test_specialist_view_reads_temporal_training_report_for_7d(tmp_path, monkeypatch):
    models = tmp_path/"experiments/v3/specialists"
    models.mkdir(parents=True)
    training = {
        "styles": {
            "swing_7d": {
                "resolved_rows_by_split": {"train": 1813, "calibration": 482, "test": 323},
                "models": {
                    "TrendExpert": {
                        "status": "trained",
                        "test_metrics": {
                            "n_samples": 82,
                            "win_rate": .61,
                            "mean_R_net": .046,
                            "auc": .51,
                            "brier": .31,
                        },
                        "probability_calibrated": True,
                        "deployment_eligible": False,
                    },
                },
            },
        },
    }
    (models/"training_report_swing_7d.json").write_text(
        json.dumps(training), encoding="utf-8"
    )
    sequence = {
        "experts": {
            "TrendExpert": {
                "status": "evaluated_diagnostic_only",
                "ready_folds": 4,
                "total_folds": 4,
            },
        },
    }
    (models/"sequence_recheck").mkdir()
    (models/"sequence_recheck/architecture_comparison_swing_7d.json").write_text(
        json.dumps(sequence), encoding="utf-8"
    )
    (tmp_path/"run").mkdir()
    monkeypatch.setattr(views, "ROOT", tmp_path)
    monkeypatch.setattr(views, "report", lambda: {
        "experts": [{
            "style": "swing_7d",
            "expert": "TrendExpert",
            "train": 100,
            "unseen_rows": 40,
            "assets": 4,
            "unseen_brier": .3,
            "sufficient": True,
        }],
        "confirmation": {"benchmark": {"sequence_recheck": {"comparisons": [{
            "style": "swing_7d",
            "expert": "TrendExpert",
            "status": "evaluated_diagnostic_only",
            "folds": 4,
            "total_folds": 4,
            "samples": 40,
            "assets": 4,
            "brier": {"HistGradientBoosting": .3, "TCN": .3, "GRU": .3, "Null": .3},
            "blockers": [],
        }]}}},
    })

    app = open_view("specialists")
    app.segmented_control[0].set_value("swing_7d").run(timeout=30)

    assert not app.exception
    assert "Entrenamiento temporal de especialistas V3" in [item.value for item in app.subheader]
    assert "Retroalimentación de efectividad · Swing · 7 días" in [
        item.value for item in app.subheader
    ]
    assert "Evaluado en diagnóstico" in str([item.value for item in app.dataframe])
    assert any("Acierto de prueba (%)" in table.value.columns for table in app.dataframe)
    assert any("Retorno neto medio (R)" in table.value.columns for table in app.dataframe)


def test_orchestrator_view_handles_styles_missing_from_older_e7_report(tmp_path, monkeypatch):
    output = tmp_path/"reports/validation"
    e7 = output/"e7_orchestration"
    e7.mkdir(parents=True)
    (e7/"summary.json").write_text(
        json.dumps([{"style":"tactical","selected_policy":"Uniforme"}]), encoding="utf-8"
    )
    run = tmp_path/"integrated"
    run.mkdir()
    book = {
        "initial_capital_usdt": 10_000.,
        "final_capital_usdt": 9_000.,
        "net_pnl_usdt": -1_000.,
        "return_pct": -10.,
        "max_drawdown_pct": 12.,
        "trades": 10,
        "win_rate_pct": 40.,
        "profit_factor": .6,
    }
    technique_styles = {
        style: {
            "resolved_episodes": 1,
            "absolute_net_R_sum": 1.,
            "weighted_index_R": .5,
            "techniques": [{
                "expert_name": "TrendExpert",
                "episodes": 1,
                "net_R": .5,
                "mean_R": .5,
                "hit_rate_pct": 100.,
                "weight_pct": 100.,
                "weighted_contribution_R": .5,
            }],
        }
        for style in views.STYLES
    }
    (output/"single_style_baseline_2025.json").write_text(json.dumps({
        "source_generation": run.name,
        "style_portfolios": {
            "orquestador_todos_los_estilos": book,
            "estilos_individuales": {style: book for style in views.STYLES},
            "best_active_single_style": "swing_short",
            "orchestrator_minus_best_single_style": {
                "net_pnl_usdt": -500.,
                "return_pct_points": -5.,
                "max_drawdown_pct_points": 2.,
                "orchestrator_outperformed": False,
            },
        },
        "technique_weighted_index": {"styles": technique_styles},
        "technique_index_warning": "Índice retrospectivo de prueba.",
    }), encoding="utf-8")
    neural_book = {
        "initial_capital_usdt": 10_000.,
        "final_capital_usdt": 9_900.,
        "net_pnl_usdt": -100.,
        "return_pct": -1.,
        "max_drawdown_pct": 2.,
        "trades": 3,
        "win_rate_pct": 33.3,
        "profit_factor": .5,
    }
    (output/"neural_gate_comparison_2025.json").write_text(json.dumps({
        "source_generation": run.name,
        "neural_diagnostics": {
            style: {
                "holdout_rows": 20,
                "eligible_rows": 1 if style == "swing_7d" else 3,
                "participation_pct": 5. if style == "swing_7d" else 15.,
                "brier": .25,
                "log_loss": .69,
                "gate_training_status": "trained",
                "gate_training_rows": 100,
                "baseline_pass": False,
                "scenario_stability_pass": False,
            }
            for style in views.STYLES
        },
        "portfolio_comparison": {
            name: neural_book
            for name in (
                "orquestador_actual_todos_los_estilos",
                "orquestador_actual_solo_3d_7d",
                "neuronal_solo_3d",
                "neuronal_solo_7d",
                "neuronal_3d_7d",
                "neuronal_todos_los_estilos",
                "hibrido_todos_los_estilos_1h_4h_1d_3d_7d",
            )
        },
    }), encoding="utf-8")
    (output/"joint_style_technique_2025.json").write_text(json.dumps({
        "source_generation": run.name,
        "training": {
            "status": "reused",
            "best_epoch": 4,
            "sample_counts": {
                "train": {"candidate_rows": 1000, "unique_events": 500},
                "validation": {"candidate_rows": 300, "unique_events": 150},
                "calibration": {"candidate_rows": 300, "unique_events": 150},
            },
        },
        "portfolio_comparison": {
            "orquestador_actual_1h_4h_1d_3d_7d": neural_book,
            "selector_conjunto_neuronal_1h_4h_1d_3d_7d": {
                **neural_book, "trades": 2, "net_pnl_usdt": 100.,
            },
        },
        "validation_metrics": {
            "mae_net_R": .5, "rae_net_R": .95,
        },
        "holdout_metrics": {
            "mae_net_R": .6, "rae_net_R": 1.01, "brier": .21, "log_loss": .61,
        },
        "holdout_decision_diagnostics": {
            style: {
                "candidate_rows": 20,
                "eligible_rows": 2 if style == "swing_3d" else 0,
                "max_probability": .55,
            }
            for style in views.STYLES
        },
        "executed_trades_by_style": [{"style":"swing_3d", "trades":2}],
        "executed_trades_by_technique": [{
            "style":"swing_3d",
            "expert_name":"TrendExpert",
            "trades":2,
        }],
    }), encoding="utf-8")
    pd.DataFrame({
        "style": ["swing_7d"],
        "entry_date": pd.to_datetime(["2025-01-02"], utc=True),
        "scenario_id": [0],
        "net": [.01],
        "sign": [1],
        "p10": [-.01],
        "p90": [.02],
        "eligible": [False],
        "probability": [.5],
        "symbol": ["BTCUSDT"],
    }).to_parquet(run/"forecasts.parquet")
    monkeypatch.setattr(views, "OUT", output)
    monkeypatch.setattr(views, "generation", lambda: run)
    monkeypatch.setattr(views, "report", lambda: {
        "styles": [{
            "style": style,
            "level": 0,
            "holdout": 1,
            "coverage": 1.,
            "ari": .8,
            "baseline_pass": False,
            "scenario_check": {"stable": False},
            "baseline_folds": [],
            "selection_rows": 0,
            "calibration_rows": 1,
        } for style in views.STYLES],
    })
    inference_calls = []
    monkeypatch.setattr(views, "trained_inference", lambda style: (
        inference_calls.append(style) or {
            "as_of": "2026-11-25T00:00:00+00:00",
            "diagnostics": {
                "active_specialists": 3,
                "scenario_abstentions": 22,
                "scenario_preanalysis_cache_hit": True,
                "scenario_preanalysis": [{
                    "symbol": "BTCUSDT",
                    "status": "supported",
                    "detected_scenario": 1,
                    "regime_state": 1,
                    "nearest_distance": .2,
                    "training_radius": 1.,
                    "similar_scenarios": [{
                        "scenario_id": 1,
                        "regime_state": 1,
                        "influence": 1.,
                        "distance": .2,
                        "context_rows": 3,
                    }],
                    "specialists": [{
                        "expert_name": "TrendExpert",
                        "hit_rate": .6,
                        "mean_R": .2,
                        "median_R": .1,
                        "weighted_samples": 3.,
                    }],
                    "orchestrator_weights": [{
                        "expert_name": "TrendExpert",
                        "weight": 1.,
                    }],
                    "recommended_specialist": "TrendExpert",
                }],
            },
            "forecasts": [{
                "symbol": "BTCUSDT",
                "decision_type": "abstencion",
                "direction": None,
                "p_positive": .333,
                "p_negative": .333,
                "p_lateral": .334,
                "expected_net_R": 0.,
                "is_actionable": False,
                "filter_status": "abstained",
                "dominant_expert": None,
            }],
        }
    ))

    app = open_view("orchestrator")
    app.segmented_control[0].set_value("swing_7d").run(timeout=30)

    assert not app.exception
    assert any("No hay comparación E7 para Swing · 7 días" in item.value for item in app.info)
    assert "Orquestador multiestilo vs. un solo estilo · 2025" in [
        item.value for item in app.subheader
    ]
    assert "Comparación neuronal independiente · 2025" in [
        item.value for item in app.subheader
    ]
    assert "Selección neuronal conjunta de estilo y técnica · 2025" in [
        item.value for item in app.subheader
    ]
    assert any("una sola operación" in item.value for item in app.warning)
    portfolio_tables = [
        table.value for table in app.dataframe if "Estrategia" in table.value.columns
    ]
    assert any(
        "Red neuronal · 1h + 4h + 1d + 3d + 7d" in table["Estrategia"].values
        and "Híbrido · 1h + 4h + 1d actuales; 3d + 7d neuronales"
        in table["Estrategia"].values
        for table in portfolio_tables
    )
    assert any(
        "Técnica" in table.value.columns
        and "Operaciones ejecutadas" in table.value.columns
        for table in app.dataframe
    )
    app.button[0].click().run(timeout=30)
    assert not app.exception
    assert any("quedó por debajo" in item.value for item in app.warning)
    assert inference_calls == ["swing_7d"]
    assert "Preanálisis de escenarios similares" in [
        item.value for item in app.subheader
    ]
    assert any(item.value == "Perfil persistente reutilizado." for item in app.caption)
    tables = [item.value for item in app.dataframe]
    assert any("Influencia (%)" in table.columns for table in tables)
    assert any("Acierto histórico ponderado (%)" in table.columns for table in tables)


@pytest.mark.parametrize("style", ["swing_3d", "swing_7d"])
def test_orchestrator_shows_e7_and_reserved_results_for_extended_styles(
    tmp_path, monkeypatch, style
):
    output = tmp_path/"reports/validation"
    e7 = output/"e7_orchestration"
    e7.mkdir(parents=True)
    research = {
        "style": style,
        "selected_policy": "Uniforme",
        "observations": 12,
        "splits": [{}] * 4,
        "paths": 7,
        "policies": {
            "Uniforme": {
                "log_loss": .25,
                "net_per_opportunity": .01,
                "participation": .5,
                "dsr": .4,
            },
        },
        "h5": {
            "2023": {"rows": 8, "log_loss_gain": .04, "ci": [.001, .02]},
            "2024": {"rows": 9, "log_loss_gain": .05, "ci": [.002, .03]},
        },
        "gate_supported": False,
        "h6": {"Uniforme": {"loss_p_fdr": .02, "return_p_fdr": .03}},
    }
    (e7/"summary.json").write_text(json.dumps([research]), encoding="utf-8")
    run = tmp_path/"integrated"
    run.mkdir()
    pd.DataFrame({
        "style": [style],
        "entry_date": pd.to_datetime(["2025-01-02"], utc=True),
        "scenario_id": [0],
        "net": [.02],
        "sign": [1],
        "p10": [-.01],
        "p90": [.03],
        "eligible": [False],
        "probability": [.5],
        "symbol": ["BTCUSDT"],
    }).to_parquet(run/"forecasts.parquet")
    monkeypatch.setattr(views, "OUT", output)
    monkeypatch.setattr(views, "generation", lambda: run)
    monkeypatch.setattr(views, "report", lambda: {
        "styles": [{
            "style": style,
            "level": 0,
            "holdout": 1,
            "coverage": 1.,
        }],
    })

    app = open_view("orchestrator")
    app.segmented_control[0].set_value(style).run(timeout=30)

    assert not app.exception
    headers = [item.value for item in app.subheader]
    assert "Comparación E7 en contratos no reservados" in headers
    assert "Ensayo reservado de 2025" in headers
    assert "Últimas decisiones de 2025" in headers
    assert not any("No hay comparación E7" in item.value for item in app.info)


def test_market_window_ends_at_selected_bar(tmp_path, monkeypatch):
    raw = tmp_path/"data/raw/futures/1h"
    raw.mkdir(parents=True)
    dates = pd.date_range("2025", periods=200, freq="h", tz="UTC")
    pd.DataFrame(dict(date=dates, open=1., close=1., low=1., high=1., volume=1.)).to_parquet(raw/"BTCUSDT.parquet")
    monkeypatch.setattr(views, "ROOT", tmp_path)
    windows = []
    monkeypatch.setattr(views.visual, "quote_chart", lambda symbol, tf, bars: windows.append(bars.date.tolist()))
    monkeypatch.setattr(views.desk, "signal_board", lambda *args: None)
    app = open_view("market")
    assert not app.exception
    app.selectbox[-1].select_index(95).run()
    assert not app.exception
    assert windows == [dates[-96:].tolist(), dates[9:105].tolist()]


def test_market_keeps_chart_available_when_interval_features_are_missing(tmp_path, monkeypatch):
    raw = tmp_path/"data/raw/futures"
    dates_1h = pd.date_range("2025", periods=200, freq="h", tz="UTC")
    dates_4h = pd.date_range("2025", periods=200, freq="4h", tz="UTC")
    for interval, dates in (("1h", dates_1h), ("4h", dates_4h)):
        folder = raw/interval
        folder.mkdir(parents=True)
        pd.DataFrame(
            dict(date=dates, open=1., close=1., low=1., high=1., volume=1.)
        ).to_parquet(folder/"BTCUSDT.parquet")
    monkeypatch.setattr(views, "ROOT", tmp_path)
    monkeypatch.setattr(views.desk, "ROOT", tmp_path)
    charts = []
    monkeypatch.setattr(views.visual, "quote_chart", lambda symbol, tf, bars: charts.append(tf))

    app = open_view("market")
    app.segmented_control[0].set_value("4h").run()

    assert not app.exception
    assert charts[-1] == "4h"
    assert any("No hay indicadores cargados para 4h" in item.value for item in app.info)


@pytest.mark.parametrize("prefix", ["", "control_"])
def test_portfolio_pins_generation_and_names_missing_file(tmp_path, monkeypatch, prefix):
    monkeypatch.setattr(views, "OUT", tmp_path)
    pointer = tmp_path/"integrated_current.txt"
    first = tmp_path/"first"
    second = tmp_path/"second"
    first.mkdir()
    second.mkdir()
    pointer.write_text("first")
    for policy in ["", "control_"]:
        pd.DataFrame(dict(date=pd.date_range("2025", periods=2), equity=[10000., 10000.])).to_parquet(
            first/f"{policy}equity.parquet")
        pd.DataFrame(columns=["symbol"]).to_parquet(first/f"{policy}trades.parquet")
    read = pd.read_parquet
    paths = []

    def change_generation(path, **kwargs):
        paths.append(path)
        pointer.write_text("second")
        return read(path, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", change_generation)
    app = open_view("portfolio")
    if prefix:
        pointer.write_text("first")
        app.radio[0].set_value("Control exploratorio sin filtro").run()
    assert not app.exception
    assert paths[-2:] == [first/f"{prefix}equity.parquet", first/f"{prefix}trades.parquet"]
    assert app.info
    (first/f"{prefix}trades.parquet").rename(second/f"{prefix}trades.parquet")
    pointer.write_text("first")
    app.run()
    assert not app.exception
    assert f"{prefix}trades.parquet" in app.warning[0].value


def test_simulator_reads_selected_symbol_and_reuses_cache(tmp_path, monkeypatch):
    path = tmp_path/"episodes.parquet"
    pd.DataFrame(dict(symbol=["A","B"], expert_name="TrendExpert", direction="largo",
                      decision_date=pd.date_range("2025", periods=2), outcome_status="resolved",
                      episode_return_R_net=[1., 2.])).to_parquet(path)
    calls = []
    read = pd.read_parquet

    def track_read(*args, **kwargs):
        calls.append(kwargs)
        return read(*args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", track_read)
    for revision in [1, 2]:
        assert views.episode_symbols(path, revision) == ["A", "B"]
        for symbol in ["A", "B", "A"]:
            assert views.contract_episodes(path, revision, symbol).symbol.tolist() == [symbol]
        assert views.episode_symbols(path, revision) == ["A", "B"]
    assert len(calls) == 6
    assert calls[::3] == [{"columns": ["symbol"]}] * 2
    assert [call["filters"] for call in calls if "filters" in call] == [
        [("symbol", "=", symbol)] for symbol in ["A", "B", "A", "B"]]


def test_portfolio_dynamic_wallet_renders_and_scales_capital(tmp_path, monkeypatch):
    monkeypatch.setattr(views, "OUT", tmp_path)
    report = {
        "summary": {
            "initial_capital": 10000.0,
            "final_equity": 15000.0,
            "net_profit": 5000.0,
            "total_return_pct": 50.0,
            "max_drawdown_pct": -10.0,
            "avg_cash_abstention_weight": 0.85,
            "walk_forward_windows": 4,
            "eval_start": "2024-01-01T00:00:00+00:00",
            "eval_end": "2025-01-01T00:00:00+00:00",
        },
        "by_style": {
            "tactical": {"trades": 10, "win_rate": 0.6, "total_pnl": 5000.0, "avg_notional": 1000.0},
        },
        "by_expert": {
            "MomentumExpert": {"trades": 10, "win_rate": 0.6, "total_pnl": 5000.0, "avg_notional": 1000.0},
        },
        "windows": [],
    }
    (tmp_path / "temporal_neural_orchestrator_walkforward.json").write_text(
        json.dumps(report), encoding="utf-8"
    )
    dates_ms = pd.Series(
        pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
    ).astype("datetime64[ms, UTC]")
    pd.DataFrame({
        "date": dates_ms,
        "equity": [10000.0, 12500.0, 15000.0],
        "cash": [8000.0, 9000.0, 15000.0],
        "committed": [2000.0, 3500.0, 0.0],
        "cash_abstention_weight": [0.8, 0.7, 0.9],
    }).to_parquet(tmp_path / "temporal_neural_orchestrator_equity.parquet")
    pd.DataFrame({
        "symbol": ["BTCUSDT"],
        "style": ["tactical"],
        "expert_name": ["MomentumExpert"],
        "direction": ["largo"],
        "entry_date": pd.to_datetime(["2024-01-01"], utc=True),
        "exit_date": pd.to_datetime(["2024-01-02"], utc=True),
        "notional": [1000.0],
        "neural_weight": [0.10],
        "analog_sim_max": [0.92],
        "pnl": [5000.0],
    }).to_parquet(tmp_path / "temporal_neural_orchestrator_trades.parquet")

    shown_metrics = []
    line_charts = []
    area_charts = []
    monkeypatch.setattr(views, "metrics", shown_metrics.append)
    original_line_chart = views.st.line_chart
    original_area_chart = views.st.area_chart
    monkeypatch.setattr(
        views.st,
        "line_chart",
        lambda data, **kwargs: (
            line_charts.append(data.copy()),
            original_line_chart(data, **kwargs),
        )[1],
    )
    monkeypatch.setattr(
        views.st,
        "area_chart",
        lambda data, **kwargs: (
            area_charts.append(data.copy()),
            original_area_chart(data, **kwargs),
        )[1],
    )
    app = open_view("portfolio")
    assert not app.exception
    assert len(line_charts) == 1
    assert len(area_charts) == 2
    assert line_charts[0].index.min().year == 2024
    assert area_charts[0].index.min().year == 2024
    assert area_charts[1].index.min().year == 2024
    # Default 10,000 -> 15,000
    assert shown_metrics[-1][1] == ("Capital final", views.money(15000.0))

    # Change initial capital to 20,000 -> 30,000
    app.number_input[0].set_value(20000.0).run(timeout=30)
    assert not app.exception
    assert shown_metrics[-1][1] == ("Capital final", views.money(30000.0))


def test_about_page_renders_interactive_architecture_and_real_heatmap():
    app = open_view("about")
    assert not app.exception
    subheaders = [s.value for s in app.subheader]
    assert "Arquitectura interactiva de extremo a extremo" in subheaders
    assert "Explorador dinámico de técnicas de trading" in subheaders
    assert "Desempeño real por Estilo × Técnica (25 combinaciones)" in subheaders
    assert "Matriz de combinaciones que se comparan" not in subheaders


