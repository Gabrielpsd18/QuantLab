"""Frozen research protocol for the 2025 reserved-asset replay.

Each expert votes on the same contract: one decision bar, from the next open
to the following open. Only the original playbook's timestamp and direction
are reused. The event simulator's old outcome labels never enter this fit.
"""
from pathlib import Path
import hashlib
import json
import os
import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

from src.data_engine.reserved_assets import load_reserved_assets
from src.meta_model.gate_v3 import NeuralGate
from src.meta_model.research_protocol_v3 import daily_regimes, level_zero, select_scenarios
from src.meta_model.level1_shrinkage import HierarchicalCompetenceMatrix
from src.simulator.cost_model import FuturesExecutionCosts
from src.validation.cpcv import CombinatorialPurgedCV
from src.validation.deflated_sharpe import compute_deflated_sharpe_ratio

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/validation"
NEURAL_GATE_ARTIFACT_DIR = ROOT / "experiments/v3/neural_gate_comparison"
NEURAL_GATE_ARTIFACT_VERSION = 1
SCALES = {
    "tactical": "1h",
    "swing_short": "4h",
    "swing_positional": "1d",
    "swing_3d": "3d",
    "swing_7d": "1w",
}
FEATURES = ["rsi_14", "adx_14", "atr_relative", "roc_5", "volume_relative_20", "dist_to_sma_50"]
COST = FuturesExecutionCosts().round_trip_fixed_cost(False, False)
TIMEFRAME_DELTAS = {
    "1h": pd.Timedelta(hours=1),
    "4h": pd.Timedelta(hours=4),
    "1d": pd.Timedelta(days=1),
    "3d": pd.Timedelta(days=3),
    "1w": pd.Timedelta(days=7),
}


def fit_or_load_neural_gate(
    style,
    experts,
    context,
    probabilities,
    active,
    outcomes,
    fit_mask,
    artifact_dir=None,
):
    fit_mask = np.asarray(fit_mask, dtype=bool)
    if not fit_mask.any():
        raise ValueError(f"No hay filas de entrenamiento para NeuralGate/{style}.")

    context = np.asarray(context)
    probabilities = np.asarray(probabilities)
    active = np.asarray(active)
    outcomes = np.asarray(outcomes)
    fingerprint_metadata = {
        "version": NEURAL_GATE_ARTIFACT_VERSION,
        "style": style,
        "experts": list(experts),
        "context_width": int(context.shape[1]),
        "training_period": "competence 2023; non-reserved assets",
    }
    digest = hashlib.sha256(json.dumps(
        fingerprint_metadata, sort_keys=True, separators=(",", ":")
    ).encode("utf-8"))
    for values in (
        context[fit_mask],
        probabilities[fit_mask],
        active[fit_mask],
        outcomes[fit_mask],
    ):
        contiguous = np.ascontiguousarray(values)
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
        digest.update(contiguous.tobytes())
    fingerprint = digest.hexdigest()

    artifact_dir = Path(artifact_dir or NEURAL_GATE_ARTIFACT_DIR)
    artifact_path = artifact_dir / f"{style}.pt"
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    stale_artifact = artifact_path.is_file()
    if stale_artifact:
        bundle = torch.load(artifact_path, map_location="cpu", weights_only=True)
        if (
            bundle.get("version") == NEURAL_GATE_ARTIFACT_VERSION
            and bundle.get("fingerprint") == fingerprint
            and bundle.get("style") == style
            and bundle.get("experts") == list(experts)
            and bundle.get("context_width") == context.shape[1]
        ):
            gate = NeuralGate(context.shape[1], len(experts))
            gate.load_state_dict(bundle["state_dict"])
            gate.eval()
            return gate, {
                "status": "reused",
                "fingerprint": fingerprint,
                "training_rows": int(fit_mask.sum()),
                "artifact_path": str(artifact_path),
            }

    torch.manual_seed(42)
    gate = NeuralGate(context.shape[1], len(experts))
    gate.fit_gate(
        context[fit_mask],
        probabilities[fit_mask],
        active[fit_mask],
        outcomes[fit_mask],
    )
    gate.eval()
    temporary_path = artifact_path.with_name(
        f"{artifact_path.name}.{os.getpid()}.tmp"
    )
    torch.save({
        "version": NEURAL_GATE_ARTIFACT_VERSION,
        "fingerprint": fingerprint,
        **fingerprint_metadata,
        "training_rows": int(fit_mask.sum()),
        "state_dict": {
            name: value.detach().cpu()
            for name, value in gate.state_dict().items()
        },
    }, temporary_path)
    temporary_path.replace(artifact_path)
    return gate, {
        "status": "retrained" if stale_artifact else "trained",
        "fingerprint": fingerprint,
        "training_rows": int(fit_mask.sum()),
        "artifact_path": str(artifact_path),
    }


def contracts(style, episodes_dir=None):
    tf = SCALES[style]
    step = TIMEFRAME_DELTAS[tf]
    bad = pd.read_csv(OUT / "quarantine_v3.csv", parse_dates=["date"])
    data = pd.read_parquet(ROOT / f"data/features/crypto/features_{tf}.parquet",
                           columns=["date", "symbol", "open", *FEATURES])
    data = data.sort_values(["symbol", "date"])
    group = data.groupby("symbol", sort=False)
    data["entry"] = group.open.shift(-1)
    data["exit"] = group.open.shift(-2)
    data["entry_date"] = group.date.shift(-1)
    data["exit_date"] = group.date.shift(-2)
    quarantined = bad[bad.timeframe.eq(tf)][["symbol", "date"]].assign(invalid=True)
    data = data.merge(quarantined, how="left", on=["symbol", "date"])
    invalid = data.invalid.eq(True)
    # Exclude suspect candles throughout the finite 50-bar feature window and
    # both forward opens. Never silently replace an exchange observation.
    flagged = invalid.groupby(data.symbol,sort=False).transform(
        lambda v: v.rolling(50,min_periods=1).max().astype(bool))
    for offset in (-2, -1):
        flagged |= data.invalid.groupby(data.symbol).shift(offset).eq(True)
    data = data.loc[~flagged & ((data.entry_date-data.date)==step) &
                    ((data.exit_date-data.entry_date)==step)].dropna(subset=FEATURES)
    episodes_dir = ROOT/"data/episodes/causal_v3" if episodes_dir is None else episodes_dir
    signals = pd.read_parquet(episodes_dir / f"v3_episodes_{style}.parquet",
                              columns=["decision_date", "symbol", "expert_name", "direction"])
    keys = ["decision_date", "symbol", "direction"]
    votes = pd.crosstab([signals[k] for k in keys], signals.expert_name).clip(upper=1)
    names = list(votes.columns)
    frame = data.merge(votes.reset_index(), left_on=["date", "symbol"], right_on=keys[:2])
    frame["sign"] = frame.direction.map({"largo": 1, "corto": -1})
    frame["net"] = frame.sign * (frame.exit / frame.entry - 1) - COST
    # Funding is applied in the ledger when observations exist.
    return frame.sort_values("date").reset_index(drop=True), names


def _joint_style_technique_candidates(
    frame,
    style,
    experts,
    probabilities,
    active,
    standardized_features,
    scenarios,
    regimes,
    competence,
    selection,
    calibration,
    test,
):
    evaluated = competence | selection | calibration | test
    split_labels = np.select(
        [competence, selection, calibration, test],
        ["competence", "selection", "calibration", "test"],
        default="excluded",
    )
    rows = []
    for expert_index, expert in enumerate(experts):
        indexes = np.flatnonzero(active[:, expert_index] & evaluated)
        if not len(indexes):
            continue
        candidates = frame.iloc[indexes][[
            "symbol", "date", "entry_date", "exit_date", "entry", "exit",
            "sign", "net", "atr_relative",
        ]].copy()
        candidates["style"] = style
        candidates["expert_name"] = expert
        candidates["expert_probability"] = probabilities[indexes, expert_index]
        candidates["scenario_id"] = scenarios[indexes]
        candidates["regime_state"] = regimes[indexes]
        candidates["net_R"] = (
            candidates["net"] / candidates["atr_relative"].clip(lower=.001)
        )
        candidates["win"] = candidates["net"].gt(0).astype(np.int8)
        candidates["split"] = split_labels[indexes]
        for feature_index, feature_name in enumerate(FEATURES):
            candidates[f"market_{feature_name}"] = standardized_features[
                indexes, feature_index
            ]
        rows.append(candidates)
    if not rows:
        raise ValueError(f"No hay oportunidades estilo-técnica para {style}.")
    return pd.concat(rows, ignore_index=True)


def brier(p, y):
    return np.square(p - y)


def unseen_evidence(frame, fit, check, features, wins):
    """Measure transfer to non-reserved assets omitted from each specialist fit."""
    from sklearn.model_selection import GroupKFold
    subset = np.flatnonzero(fit | check)
    groups = frame.symbol.iloc[subset]
    if groups.nunique() < 4:
        return 0, 0, None
    errors, tested = [], set()
    for left, right in GroupKFold(n_splits=4).split(subset, groups=groups):
        fitting = subset[left]
        testing = subset[right]
        fitting = fitting[fit.iloc[fitting]]
        testing = testing[check.iloc[testing]]
        if len(fitting) < 30 or not len(testing) or len(np.unique(wins[fitting])) < 2:
            continue
        model = HistGradientBoostingClassifier(max_iter=55, max_leaf_nodes=12, random_state=42)
        model.fit(features.iloc[fitting], wins[fitting])
        prediction = model.predict_proba(features.iloc[testing])[:, 1]
        errors.extend(brier(prediction, wins[testing]))
        tested.update(frame.symbol.iloc[testing])
    return len(errors), len(tested), float(np.mean(errors)) if errors else None


def level_improves(frame, first, second, candidate):
    # Test unique monthly blocks instead of treating overlapping CPCV folds as independent.
    delta = pd.Series(first - second, index=pd.DatetimeIndex(frame.date))
    monthly = delta.resample("MS").mean().dropna()
    if len(monthly) < 6 or not (monthly != 0).any():
        return False
    cv = CombinatorialPurgedCV(n_blocks=6, k_test_blocks=2)
    stable = all(delta.iloc[s.test_indices].mean() > 0 for s in cv.split(frame))
    signals = np.asarray(candidate) > .5
    diagnostic = pd.Series(np.where(signals, frame.net, 0.), index=delta.index).resample("D").mean().fillna(0)
    dsr = compute_deflated_sharpe_ratio(diagnostic, n_trials=6)
    return stable and dsr.deflated_p_value < .05 and wilcoxon(monthly, alternative="greater").pvalue < 0.05 / 6


def research_partitions(df, reserved_assets):
    """Exclude reserved contracts before holdout and purge outcomes crossing each cutoff."""
    reserved = df.symbol.isin(reserved_assets)
    def partition(start, end, holdout=False):
        return (reserved == holdout) & df.date.ge(start) & df.exit_date.lt(end)
    train = partition("2018", "2023")
    competence = partition("2023", "2024")
    selection = partition("2024", "2024-10")
    calibration = partition("2024-10", "2025")
    test = partition("2025", "2026", True)
    return train, competence, selection, calibration, test


def evaluate_style(
    style,
    include_neural_comparison=False,
    include_joint_candidates=False,
):
    df, experts = contracts(style)
    reserved_assets = load_reserved_assets()
    train, competence, selection, calibration, test = research_partitions(df, reserved_assets)
    features = df[FEATURES + ["sign"]]
    scaler = StandardScaler().fit(df.loc[train, FEATURES])
    x = scaler.transform(df[FEATURES]).clip(-8, 8)
    scenarios, scenario_check = select_scenarios(x,train,competence,selection,
                                                 FEATURES.index("rsi_14"),FEATURES.index("roc_5"))
    df["scenario_id"] = scenarios
    regimes = daily_regimes(ROOT,reserved_assets)
    at_close = pd.DatetimeIndex(df.entry_date)
    df["regime_state"] = regimes.reindex(at_close,method="ffill").fillna(-1).to_numpy()
    wins = df.net.gt(0).to_numpy()
    active = df[experts].to_numpy(dtype=bool, copy=True)
    probs = np.full(active.shape, 0.5)
    evidence = []
    history = []
    for j, expert in enumerate(experts):
        fit = train & active[:, j]
        check = selection & active[:, j]
        tested, assets, transfer_brier = unseen_evidence(df, fit, check, features, wins)
        sufficient = fit.sum() >= 30 and tested >= 30 and assets >= 3 and len(np.unique(wins[fit])) == 2
        evidence.append(dict(style=style, expert=expert, train=int(fit.sum()), validation=int(check.sum()),
                             assets=assets, unseen_rows=tested, unseen_brier=transfer_brier, sufficient=bool(sufficient)))
        if not sufficient:
            active[:, j] = False
            continue
        model = HistGradientBoostingClassifier(max_iter=55, max_leaf_nodes=12, random_state=42)
        model.fit(features[fit], wins[fit])
        probs[active[:, j], j] = model.predict_proba(features[active[:, j]])[:, 1]
        prior = df.loc[competence & active[:, j], ["scenario_id","regime_state","net","atr_relative"]].copy()
        prior["expert_name"] = expert
        prior["episode_return_R_net"] = prior.net / prior.atr_relative.clip(lower=.001)
        history.append(prior.assign(outcome_status="resolved"))
    if not history:
        raise ValueError(f"Sin muestra de entrenamiento para {style}")
    matrix = HierarchicalCompetenceMatrix().fit(pd.concat(history))
    weights = np.zeros_like(probs)
    for (scenario, regime), ids in df.groupby(["scenario_id", "regime_state"]).indices.items():
        w = matrix.compute_weights(experts, scenario, regime)
        weights[ids] = [w[name] for name in experts]
    weights *= active
    base, base_name, base_scores = level_zero(probs,active,wins,df,competence,selection)
    unconditional = float(wins[train].mean())
    model_errors = brier(base[selection], wins[selection])
    reference_errors = brier(unconditional, wins[selection])
    folds = []
    for split in CombinatorialPurgedCV().split(df.loc[selection]):
        ids = split.test_indices
        folds.append(dict(blocks=list(map(int, split.test_block_indices)), rows=len(ids),
                          model_brier=float(model_errors[ids].mean()),
                          reference_brier=float(reference_errors[ids].mean())))
    baseline_pass = bool(folds) and all(f["model_brier"] < f["reference_brier"] for f in folds)
    denom = weights.sum(1)
    hierarchical = np.divide((weights*probs).sum(1), denom, out=base.copy(), where=denom>0)
    score, level = base, 0
    sel = df.loc[selection]
    gain = level_improves(sel, brier(base[selection], wins[selection]), brier(hierarchical[selection], wins[selection]), hierarchical[selection])
    neural = None
    gate = None
    context = None
    neural_training = None

    def neural_context():
        vol_reference = np.sort(df.loc[train, "atr_relative"].to_numpy())
        pct_vol = np.searchsorted(vol_reference, df.atr_relative) / len(vol_reference)
        return np.column_stack([
            x, probs, active, np.eye(3)[scenarios], df.regime_state, df.sign, pct_vol,
        ])

    if baseline_pass and gain:
        score, level = hierarchical, 1
        context = neural_context()
        # Use separate chronological blocks for fitting the gate and testing promotion.
        gate, neural_training = fit_or_load_neural_gate(
            style, experts, context, probs, active, wins, competence
        )
        with torch.no_grad():
            prediction, mix = gate(*gate.inputs(context, probs, active))
        neural = prediction.numpy()
        neural[mix[:, -1].numpy() >= .5] = .5
        if level_improves(sel, brier(hierarchical[selection], wins[selection]), brier(neural[selection], wins[selection]), neural[selection]):
            score, level = neural, 2
    if include_neural_comparison and neural is None:
        context = neural_context()
        gate, neural_training = fit_or_load_neural_gate(
            style, experts, context, probs, active, wins, competence
        )
        with torch.no_grad():
            prediction, mix = gate(*gate.inputs(context, probs, active))
        neural = prediction.numpy()
        neural[mix[:, -1].numpy() >= .5] = .5
    # Split conformal residuals on a separate quarter; predict in return units.
    mean_win = df.loc[train & wins, "net"].mean()
    mean_loss = df.loc[train & ~wins, "net"].mean()
    center = score * mean_win + (1-score) * mean_loss
    residual = (df.net-center) / df.atr_relative.clip(lower=.001)
    ordered = np.sort(residual[calibration].dropna().to_numpy())
    if len(ordered) < 10:
        raise ValueError("Muestra de calibración insuficiente")
    # Finite-sample equal-tail order statistics, chosen before observing 2025.
    lo = ordered[max(0,int(np.floor(.1*(len(ordered)+1)))-1)]
    hi = ordered[min(len(ordered)-1,int(np.ceil(.9*(len(ordered)+1)))-1)]
    out = df.loc[test, ["symbol","date","entry_date","exit_date","entry","exit","sign","net","scenario_id"]].copy()
    out["probability"] = score[test]
    out["edge"] = center[test]
    out["style"] = style
    out["p10"] = center[test] + lo * df.loc[test,"atr_relative"].clip(lower=.001)
    out["p90"] = center[test] + hi * df.loc[test,"atr_relative"].clip(lower=.001)
    out["signal"] = active[test].any(1) & (score[test] > .5) & (out.edge > 0)
    out["eligible"] = baseline_pass & scenario_check["stable"] & out.signal
    result = dict(style=style, ari=float(np.mean(scenario_check["validation_ari"])), level=level, holdout=len(out),
                  coverage=float(out.net.between(out.p10,out.p90).mean()),
                  brier=float(brier(score[test], wins[test]).mean()), expert_count=len(experts))
    result.update(scenario_check=scenario_check,base_name=base_name,level0_brier=base_scores,
                  baseline_pass=bool(baseline_pass), baseline_folds=folds, selection_rows=int(selection.sum()),
                  gate_trained=bool(baseline_pass and gain),
                  regime="HMM diario de activos no reservados",holdout_assets=sorted(out.symbol.unique()),
                  calibration_rows=len(ordered),calibration_bounds=[float(lo),float(hi)])
    joint_candidates = None
    if include_joint_candidates:
        joint_candidates = _joint_style_technique_candidates(
            df,
            style,
            experts,
            probs,
            active,
            x,
            scenarios,
            df.regime_state.to_numpy(),
            competence,
            selection,
            calibration,
            test,
        )
    if include_neural_comparison:
        if neural_training is None:
            raise RuntimeError(f"No se entrenó ni cargó el NeuralGate de {style}.")
        neural_center = neural * mean_win + (1-neural) * mean_loss
        neural_residual = (df.net-neural_center) / df.atr_relative.clip(lower=.001)
        neural_ordered = np.sort(neural_residual[calibration].dropna().to_numpy())
        if len(neural_ordered) < 10:
            raise ValueError("Muestra de calibración insuficiente para la salida neuronal.")
        neural_lo = neural_ordered[
            max(0, int(np.floor(.1*(len(neural_ordered)+1)))-1)
        ]
        neural_hi = neural_ordered[
            min(len(neural_ordered)-1, int(np.ceil(.9*(len(neural_ordered)+1)))-1)
        ]
        neural_out = df.loc[
            test,
            ["symbol","date","entry_date","exit_date","entry","exit","sign","net","scenario_id"],
        ].copy()
        neural_out["probability"] = neural[test]
        neural_out["edge"] = neural_center[test]
        neural_out["style"] = style
        neural_out["p10"] = neural_center[test] + neural_lo * df.loc[
            test, "atr_relative"
        ].clip(lower=.001)
        neural_out["p90"] = neural_center[test] + neural_hi * df.loc[
            test, "atr_relative"
        ].clip(lower=.001)
        neural_out["signal"] = (
            active[test].any(1)
            & (neural[test] > .5)
            & (neural_center[test] > 0)
        )
        # This isolated experiment bypasses the failed promotion gates, but preserves
        # the same specialist availability, positive-edge, and probability thresholds.
        neural_out["eligible"] = neural_out["signal"]
        z = np.clip(neural[test], 1e-8, 1-1e-8)
        neural_summary = {
            "style": style,
            "holdout_rows": int(test.sum()),
            "eligible_rows": int(neural_out.eligible.sum()),
            "participation_pct": float(neural_out.eligible.mean() * 100),
            "brier": float(brier(neural[test], wins[test]).mean()),
            "log_loss": float(-np.where(
                wins[test], np.log(z), np.log1p(-z)
            ).mean()),
            "baseline_pass": bool(baseline_pass),
            "scenario_stability_pass": bool(scenario_check["stable"]),
            "gate_trained_on": "competence 2023; non-reserved assets",
            "gate_training_status": neural_training["status"],
            "gate_training_rows": neural_training["training_rows"],
            "gate_fingerprint": neural_training["fingerprint"],
            "gate_artifact_path": neural_training["artifact_path"],
            "test_period": "reserved assets, 2025",
            "status": "diagnostic_only",
        }
        if include_joint_candidates:
            return out, result, evidence, neural_out, neural_summary, joint_candidates
        return out, result, evidence, neural_out, neural_summary
    if include_joint_candidates:
        return out, result, evidence, joint_candidates
    return out, result, evidence

