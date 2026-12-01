"""Train and evaluate a joint style/technique selector on reserved 2025 assets."""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_integrated_v3 import portfolio
from scripts.evaluate_single_style_baseline_2025 import summarize_portfolio
from src.meta_model.joint_style_technique import (
    classification_and_return_metrics,
    encode_candidates,
    fit_or_load_joint_model,
    predict_joint_model,
)
from src.meta_model.research_v3 import SCALES, evaluate_style

OUT = ROOT / "reports/validation"
ARTIFACT = ROOT / "experiments/v3/joint_style_technique/model.pt"
STYLES = tuple(SCALES)
VALIDATION_START = pd.Timestamp("2024-07-01", tz="UTC")
CALIBRATION_START = pd.Timestamp("2024-10-01", tz="UTC")
RISK_AVERSION = .25


def _year_forecasts(forecasts):
    dates = pd.to_datetime(forecasts.entry_date, utc=True, errors="raise")
    start = pd.Timestamp("2025-01-01", tz="UTC")
    end = pd.Timestamp("2026-01-01", tz="UTC")
    return forecasts.loc[dates.ge(start) & dates.lt(end)].copy()


def _assert_same_baseline(recomputed, saved, style):
    columns = [
        "symbol", "entry_date", "sign", "net", "probability", "edge", "signal", "eligible"
    ]
    expected = saved.loc[saved["style"].eq(style), columns].sort_values(
        ["symbol", "entry_date", "sign"]
    ).reset_index(drop=True)
    observed = recomputed.loc[:, columns].sort_values(
        ["symbol", "entry_date", "sign"]
    ).reset_index(drop=True)
    if len(expected) != len(observed):
        raise ValueError(f"La base {style} difiere de la corrida integrada guardada.")
    if not expected[["symbol", "entry_date", "sign"]].equals(
        observed[["symbol", "entry_date", "sign"]]
    ):
        raise ValueError(f"Las oportunidades base de {style} cambiaron.")
    for column in ("net", "probability", "edge"):
        if not np.allclose(
            expected[column].to_numpy(dtype=float),
            observed[column].to_numpy(dtype=float),
            rtol=1e-10,
            atol=1e-12,
            equal_nan=True,
        ):
            raise ValueError(f"La columna base {column} de {style} cambió.")
    for column in ("signal", "eligible"):
        if not expected[column].equals(observed[column]):
            raise ValueError(f"La decisión base {column} de {style} cambió.")


def _portfolio_metrics(predictions):
    equity, trades = portfolio(predictions)
    return summarize_portfolio(equity, trades), equity, trades


def _metrics_by_style(frame):
    results = {}
    for style in STYLES:
        subset = frame.loc[frame["style"].eq(style)]
        if not subset.empty:
            results[style] = classification_and_return_metrics(subset)
    return results


def _split_counts(candidates, train, validation, calibration, test):
    partitions = {
        "train": train,
        "validation": validation,
        "calibration": calibration,
        "reserved_test_2025": test,
    }
    return {
        name: {
            "candidate_rows": int(mask.sum()),
            "unique_events": int(candidates.loc[
                mask, ["style", "symbol", "date", "sign"]
            ].drop_duplicates().shape[0]),
        }
        for name, mask in partitions.items()
    }


def build_report(root=ROOT, artifact_path=ARTIFACT):
    root = Path(root)
    output = root / "reports/validation"
    pointer = output / "integrated_current.txt"
    if not pointer.is_file():
        raise FileNotFoundError(f"Falta la corrida integrada vigente: {pointer}")
    generation = pointer.read_text(encoding="utf-8").strip()
    forecasts_path = output / generation / "forecasts.parquet"
    if not forecasts_path.is_file():
        raise FileNotFoundError(f"Faltan los pronósticos integrados: {forecasts_path}")
    saved_forecasts = _year_forecasts(pd.read_parquet(forecasts_path))
    missing_styles = set(STYLES).difference(saved_forecasts["style"].unique())
    if missing_styles:
        raise ValueError(f"Faltan estilos en el holdout de 2025: {sorted(missing_styles)}")

    candidate_frames = []
    with threadpool_limits(limits=2):
        torch.set_num_threads(2)
        for style in STYLES:
            baseline, _, _, candidates = evaluate_style(
                style,
                include_joint_candidates=True,
            )
            _assert_same_baseline(baseline, saved_forecasts, style)
            candidate_frames.append(candidates)
    candidates = pd.concat(candidate_frames, ignore_index=True)

    split = candidates["split"]
    exit_dates = pd.to_datetime(candidates["exit_date"], utc=True, errors="raise")
    selection_rows = split.eq("selection")
    train_mask = split.eq("competence") | (
        selection_rows & exit_dates.lt(VALIDATION_START)
    )
    validation_mask = selection_rows & exit_dates.ge(VALIDATION_START)
    calibration_mask = split.eq("calibration")
    test_mask = split.eq("test")
    if not train_mask.any() or not validation_mask.any() or not calibration_mask.any():
        raise ValueError("Faltan candidatos en el entrenamiento, validación o calibración temporal.")
    if candidates.loc[test_mask, "symbol"].nunique() == 0:
        raise ValueError("No hay candidatos reservados para la evaluación 2025.")

    experts = tuple(sorted(
        candidates.loc[~test_mask, "expert_name"].unique()
    ))
    unseen_test_experts = set(
        candidates.loc[test_mask, "expert_name"].unique()
    ).difference(experts)
    if unseen_test_experts:
        raise ValueError(
            "Hay técnicas nuevas en el holdout sin historia previa: "
            f"{sorted(unseen_test_experts)}"
        )
    features, feature_names = encode_candidates(candidates, STYLES, experts)
    wins = candidates["win"].to_numpy(dtype=np.float32)
    net_returns = candidates["net_R"].to_numpy(dtype=np.float32)
    style_values = candidates["style"].to_numpy()
    with threadpool_limits(limits=2):
        torch.set_num_threads(2)
        model, training = fit_or_load_joint_model(
            features[train_mask],
            wins[train_mask],
            net_returns[train_mask],
            style_values[train_mask],
            features[validation_mask],
            wins[validation_mask],
            net_returns[validation_mask],
            style_values[validation_mask],
            features[calibration_mask],
            wins[calibration_mask],
            net_returns[calibration_mask],
            style_values[calibration_mask],
            feature_names,
            STYLES,
            experts,
            artifact_path=artifact_path,
        )
        probabilities, expected_returns, uncertainties = predict_joint_model(
            model,
            features,
            training["return_scale"],
            training["uncertainty_multiplier"],
        )

    predictions = candidates.copy()
    predictions["p_win"] = probabilities
    predictions["expected_net_R"] = expected_returns
    predictions["uncertainty_R"] = uncertainties
    predictions["risk_adjusted_net_R"] = (
        predictions["expected_net_R"] - RISK_AVERSION * predictions["uncertainty_R"]
    )
    predictions["edge"] = (
        predictions["risk_adjusted_net_R"] * predictions["atr_relative"]
    )
    predictions["p10"] = (
        predictions["expected_net_R"] - predictions["uncertainty_R"]
    ) * predictions["atr_relative"]
    predictions["p90"] = (
        predictions["expected_net_R"] + predictions["uncertainty_R"]
    ) * predictions["atr_relative"]
    predictions["eligible"] = (
        predictions["p_win"].gt(.5)
        & predictions["expected_net_R"].gt(0)
    )
    predictions["within_interval"] = predictions["net_R"].between(
        predictions["expected_net_R"] - predictions["uncertainty_R"],
        predictions["expected_net_R"] + predictions["uncertainty_R"],
    )
    train_baseline = candidates.loc[train_mask].groupby("style")["net_R"].mean()
    predictions["baseline_net_R"] = predictions["style"].map(train_baseline)

    eligible_test = predictions.loc[test_mask & predictions["eligible"]].sort_values(
        ["entry_date", "edge", "symbol", "style", "expert_name"],
        ascending=[True, False, True, True, True],
    )
    selected = eligible_test.drop_duplicates(
        ["symbol", "entry_date"], keep="first"
    ).copy()
    selected["signal"] = selected["eligible"]
    selected["probability"] = selected["p_win"]
    selected["expected_net_return"] = selected["edge"]

    portfolio_result, equity, trades = _portfolio_metrics(selected)
    baseline_result, _, _ = _portfolio_metrics(saved_forecasts)
    joint_metrics = predictions.loc[test_mask].copy()
    joint_metrics_by_style = _metrics_by_style(joint_metrics)
    selected_trade_keys = ["symbol", "style", "entry_date"]
    expert_by_trade = selected[selected_trade_keys + ["expert_name"]]
    if trades.empty:
        executed_trades = trades.copy()
        executed_trades["expert_name"] = pd.Series(dtype="object")
    else:
        executed_trades = trades.merge(
            expert_by_trade,
            on=selected_trade_keys,
            how="left",
            validate="many_to_one",
        )
    if executed_trades["expert_name"].isna().any():
        raise ValueError("No se pudo asociar la técnica neuronal a una operación ejecutada.")
    technique_counts = (
        executed_trades.groupby(["style", "expert_name"])
        .size()
        .rename("trades")
        .reset_index()
        .to_dict(orient="records")
    )
    style_counts = (
        executed_trades.groupby("style")
        .size()
        .rename("trades")
        .reset_index()
        .to_dict(orient="records")
    )
    score_diagnostics = {}
    for style in STYLES:
        subset = predictions.loc[test_mask & predictions["style"].eq(style)]
        if subset.empty:
            continue
        score_diagnostics[style] = {
            "candidate_rows": int(len(subset)),
            "eligible_rows": int(subset["eligible"].sum()),
            "max_probability": float(subset["p_win"].max()),
            "max_expected_net_R": float(subset["expected_net_R"].max()),
            "max_risk_adjusted_net_R": float(subset["risk_adjusted_net_R"].max()),
        }

    selection_metrics = classification_and_return_metrics(
        predictions.loc[validation_mask]
    )
    calibration_metrics = classification_and_return_metrics(
        predictions.loc[calibration_mask]
    )
    test_metrics = classification_and_return_metrics(joint_metrics)
    report = {
        "source_generation": generation,
        "status": "exploratory_holdout_policy_iteration",
        "styles": list(STYLES),
        "techniques": list(experts),
        "target": (
            "Ganancia neta después del costo fijo por operación, normalizada por ATR. "
            "El simulador de cartera aplica además el funding observado."
        ),
        "time_protocol": {
            "specialist_forecasts": "modelos ajustados con datos anteriores a 2023",
            "joint_model_training": "2023 a junio de 2024, activos no reservados",
            "temporal_validation": "julio a septiembre de 2024, activos no reservados",
            "uncertainty_calibration": "octubre a diciembre de 2024, activos no reservados",
            "final_holdout": (
                "2025, activos reservados; sus etiquetas no entrenan los pesos, pero la regla "
                "de decisión se revisó tras una primera salida diagnóstica de 2025. Resultado "
                "exploratorio, no una confirmación con holdout completamente intacto."
            ),
        },
        "selection_rule": {
            "minimum_win_probability": .5,
            "risk_aversion": RISK_AVERSION,
            "criterion": (
                "P(win)>0.5 and E[net_R]>0; calibrated uncertainty penalizes "
                "ranking/edge but does not force abstention by itself"
            ),
            "holdout_independence": (
                "No confirmatoria: regla revisada después de inspeccionar la salida "
                "preliminar de 2025; no se usaron etiquetas 2025 para ajustar pesos."
            ),
            "one_candidate_per_symbol_and_entry_time": True,
        },
        "training": {
            **training,
            "sample_counts": _split_counts(
                candidates, train_mask, validation_mask, calibration_mask, test_mask
            ),
            "expert_categories": list(experts),
            "feature_names": feature_names,
        },
        "validation_metrics": selection_metrics,
        "uncertainty_calibration_metrics": calibration_metrics,
        "holdout_metrics": test_metrics,
        "holdout_metrics_by_style": joint_metrics_by_style,
        "holdout_decision_diagnostics": score_diagnostics,
        "portfolio_comparison": {
            "orquestador_actual_1h_4h_1d_3d_7d": baseline_result,
            "selector_conjunto_neuronal_1h_4h_1d_3d_7d": portfolio_result,
        },
        "executed_trades_by_style": style_counts,
        "executed_trades_by_technique": technique_counts,
        "selected_candidates": int(len(selected)),
        "portfolio_executed_trades": int(len(trades)),
        "uncertainty_interval": "80% calibration interval using 2024 Q4, before holdout",
    }
    selected_predictions = selected[[
        "symbol", "date", "entry_date", "exit_date", "entry", "exit", "sign",
        "style", "expert_name", "scenario_id", "regime_state", "net", "net_R",
        "p_win", "expected_net_R", "uncertainty_R", "risk_adjusted_net_R",
        "edge", "p10", "p90", "eligible",
    ]].copy()
    return report, selected_predictions, predictions.loc[test_mask].copy(), equity, executed_trades


def main():
    report, selected, all_candidates, equity, trades = build_report()
    report_path = OUT / "joint_style_technique_2025.json"
    selected_path = OUT / "joint_style_technique_selected_2025.parquet"
    candidates_path = OUT / "joint_style_technique_candidates_2025.parquet"
    equity_path = OUT / "joint_style_technique_equity_2025.parquet"
    trades_path = OUT / "joint_style_technique_trades_2025.parquet"

    report_tmp = report_path.with_suffix(".tmp")
    report_tmp.write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2),
        encoding="utf-8",
    )
    report_tmp.replace(report_path)
    for frame, path in (
        (selected, selected_path),
        (all_candidates, candidates_path),
        (equity, equity_path),
        (trades, trades_path),
    ):
        temporary_path = path.with_suffix(".tmp.parquet")
        frame.to_parquet(temporary_path, index=False)
        temporary_path.replace(path)

    print(f"Informe: {report_path}")
    for name, metrics in report["portfolio_comparison"].items():
        print(
            f"{name}: {metrics['net_pnl_usdt']:+.2f} USDT "
            f"({metrics['return_pct']:+.2f}%), {metrics['trades']} operaciones."
        )
    print(
        "Modelo:",
        report["training"]["status"],
        f"época {report['training']['best_epoch']}",
        f"{report['training']['training_rows']} candidatos de entrenamiento",
    )


if __name__ == "__main__":
    main()
