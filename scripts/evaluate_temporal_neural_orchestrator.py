"""Run chronological 2-year-window walk-forward evaluation of the Temporal Neural Orchestrator."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.meta_model.temporal_neural_orchestrator import (
    HORIZON_FEATURES,
    HORIZON_TFS,
    STYLES,
    MultiHorizonStateBuilder,
    TemporalWalkForwardOrchestrator,
    WalkForwardConfig,
)


def load_multihorizon_features(root: Path, start_date: str = "2021-10-01") -> dict[str, pd.DataFrame]:
    cols = ["date", "symbol", *HORIZON_FEATURES]
    cutoff = pd.Timestamp(start_date, tz="UTC")
    out = {}
    for tf in HORIZON_TFS:
        path = root / f"data/features/crypto/features_{tf}.parquet"
        df = pd.read_parquet(path, columns=cols)
        df["date"] = pd.to_datetime(df["date"], utc=True)
        out[tf] = df.loc[df["date"] >= cutoff].reset_index(drop=True)
    return out


def load_all_episodes(root: Path, start_date: str = "2022-01-01") -> pd.DataFrame:
    cols = [
        "symbol",
        "style",
        "expert_name",
        "direction",
        "decision_date",
        "entry_date",
        "exit_date",
        "net_return",
        "episode_return_R_net",
        "outcome_status",
    ]
    cutoff = pd.Timestamp(start_date, tz="UTC")
    frames = []
    for style in STYLES:
        path = root / f"data/episodes/causal_v3/v3_episodes_{style}.parquet"
        df = pd.read_parquet(path, columns=cols)
        df = df[df["outcome_status"].isin(["resolved", "liquidated"])].copy()
        df["decision_date"] = pd.to_datetime(df["decision_date"], utc=True)
        df = df.loc[df["decision_date"] >= cutoff]
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    out_dir = ROOT / "reports/validation"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Cargando features multi-horizonte (1h, 4h, 1d, 3d, 1w)...", flush=True)
    features_by_tf = load_multihorizon_features(ROOT, start_date="2021-10-01")
    print("Cargando episodios causales de los 5 estilos...", flush=True)
    episodes = load_all_episodes(ROOT, start_date="2022-01-01")
    print(f"Total episodios cargados (2022+): {len(episodes):,}", flush=True)

    builder = MultiHorizonStateBuilder(features_by_tf)
    config = WalkForwardConfig(
        initial_capital=10_000.0,
        train_window_days=730,   # hasta 2 años de aprendizaje cronológico
        eval_step_days=90,       # pasos trimestrales walk-forward
        max_total_exposure=1.0,
        max_symbol_exposure=0.35,
        min_allocation_pct=0.015,
        epochs_per_window=12,
        verbose=True,
    )
    orchestrator = TemporalWalkForwardOrchestrator(builder, config=config)

    eval_start = pd.Timestamp("2024-01-01", tz="UTC")
    with threadpool_limits(limits=4):
        torch.set_num_threads(4)
        result = orchestrator.run_walk_forward(episodes, eval_start=eval_start)

    summary = result["summary"]
    trades = result["trades"]
    curve = result["equity_curve"]
    decisions = result["decisions"]

    # Compute drawdown and breakdown by style/expert
    if not curve.empty:
        eq = curve["equity"].to_numpy(dtype=float)
        peaks = np.maximum.accumulate(eq)
        dd = (eq - peaks) / np.maximum(peaks, 1e-9)
        summary["max_drawdown_pct"] = float(np.min(dd) * 100.0)
    else:
        summary["max_drawdown_pct"] = 0.0

    by_style = {}
    by_expert = {}
    if not trades.empty:
        for style, grp in trades.groupby("style"):
            by_style[str(style)] = {
                "trades": int(len(grp)),
                "win_rate": float((grp["pnl"] > 0).mean()),
                "total_pnl": float(grp["pnl"].sum()),
                "avg_notional": float(grp["notional"].mean()),
            }
        for exp, grp in trades.groupby("expert_name"):
            by_expert[str(exp)] = {
                "trades": int(len(grp)),
                "win_rate": float((grp["pnl"] > 0).mean()),
                "total_pnl": float(grp["pnl"].sum()),
                "avg_notional": float(grp["notional"].mean()),
            }

    report = {
        "summary": summary,
        "by_style": by_style,
        "by_expert": by_expert,
        "windows": result["windows"],
    }

    report_path = out_dir / "temporal_neural_orchestrator_walkforward.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if not trades.empty:
        trades.to_parquet(out_dir / "temporal_neural_orchestrator_trades.parquet", index=False)
    if not curve.empty:
        curve.to_parquet(out_dir / "temporal_neural_orchestrator_equity.parquet", index=False)
    if not decisions.empty:
        decisions.to_parquet(out_dir / "temporal_neural_orchestrator_decisions.parquet", index=False)

    print("\n=== Resumen Walk-Forward Orquestador Neuronal Temporal ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nReporte guardado en: {report_path}")


if __name__ == "__main__":
    main()
