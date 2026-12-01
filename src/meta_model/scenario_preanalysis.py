"""Persistent, non-neural scenario similarity and specialist-performance profiles."""

from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.meta_model.level1_shrinkage import HierarchicalCompetenceMatrix

SCENARIO_FEATURES = (
    "rsi_14",
    "adx_14",
    "atr_relative",
    "roc_5",
    "volume_relative_20",
    "dist_to_sma_50",
)
ARTIFACT_VERSION = 1


class ScenarioPreAnalyzer:
    def __init__(
        self,
        feature_names,
        feature_mean,
        feature_scale,
        profiles,
        specialist_stats,
        training_radius,
        top_k=5,
    ):
        self.feature_names = tuple(feature_names)
        self.feature_mean = np.asarray(feature_mean, dtype=float)
        self.feature_scale = np.asarray(feature_scale, dtype=float)
        self.profiles = profiles.reset_index(drop=True)
        self.specialist_stats = specialist_stats.reset_index(drop=True)
        self.training_radius = float(training_radius)
        self.top_k = int(top_k)

    @classmethod
    def fit(cls, contexts, history, feature_names=SCENARIO_FEATURES, top_k=5):
        context_columns = {"symbol", "date", "scenario_id", "regime_state", *feature_names}
        missing_context = context_columns.difference(contexts.columns)
        if missing_context:
            raise ValueError(f"Faltan columnas de contexto para el preanálisis: {sorted(missing_context)}")
        outcome_columns = {
            "expert_name", "scenario_id", "regime_state", "episode_return_R_net",
        }
        missing_outcomes = outcome_columns.difference(history.columns)
        if missing_outcomes:
            raise ValueError(f"Faltan columnas históricas para el preanálisis: {sorted(missing_outcomes)}")
        if contexts.empty or history.empty:
            raise ValueError("El preanálisis requiere contextos y resultados históricos.")

        context_frame = contexts.loc[
            :, ["symbol", "date", "scenario_id", "regime_state", *feature_names]
        ].copy()
        context_frame = context_frame.drop_duplicates(["symbol", "date"])
        values = context_frame.loc[:, list(feature_names)].apply(
            pd.to_numeric, errors="coerce"
        ).to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("El contexto histórico del preanálisis contiene valores no finitos.")

        feature_mean = values.mean(axis=0)
        feature_scale = values.std(axis=0)
        feature_scale[feature_scale == 0] = 1.0
        standardized = (values - feature_mean) / feature_scale
        profiles = []
        training_distances = np.empty(len(context_frame), dtype=float)
        for (scenario_id, regime_state), indices in context_frame.groupby(
            ["scenario_id", "regime_state"], sort=True
        ).indices.items():
            group_values = standardized[indices]
            center = np.median(group_values, axis=0)
            distances = np.linalg.norm(group_values - center, axis=1)
            training_distances[indices] = distances
            profiles.append({
                "scenario_id": int(scenario_id),
                "regime_state": int(regime_state),
                "context_rows": int(len(indices)),
                **dict(zip(feature_names, center)),
            })
        profile_frame = pd.DataFrame(profiles)
        training_radius = max(float(np.quantile(training_distances, 0.99)), 1e-6)

        outcomes = history.loc[:, [
            "expert_name", "scenario_id", "regime_state", "episode_return_R_net",
        ]].copy()
        outcomes["episode_return_R_net"] = pd.to_numeric(
            outcomes.episode_return_R_net, errors="coerce"
        )
        if not np.isfinite(outcomes.episode_return_R_net.to_numpy(dtype=float)).all():
            raise ValueError("Los retornos históricos del preanálisis deben ser finitos.")
        outcomes["win"] = outcomes.episode_return_R_net > 0
        specialist_stats = outcomes.groupby(
            ["expert_name", "scenario_id", "regime_state"], sort=True
        ).agg(
            samples=("win", "size"),
            hit_rate=("win", "mean"),
            mean_R=("episode_return_R_net", "mean"),
            median_R=("episode_return_R_net", "median"),
        ).reset_index()
        return cls(
            feature_names,
            feature_mean,
            feature_scale,
            profile_frame,
            specialist_stats,
            training_radius,
            top_k=top_k,
        )

    def analyze(self, feature_values, regime_state, detected_scenario=None):
        values = np.asarray(
            [feature_values[name] for name in self.feature_names],
            dtype=float,
        )
        if not np.isfinite(values).all():
            raise ValueError("El contexto actual contiene valores no finitos para el preanálisis.")
        if pd.isna(regime_state):
            raise ValueError("El régimen debe estar definido para el preanálisis.")

        centers = self.profiles.loc[:, list(self.feature_names)].to_numpy(dtype=float)
        query = (values - self.feature_mean) / self.feature_scale
        distances = np.linalg.norm(centers - query, axis=1)
        regimes = self.profiles.regime_state.to_numpy(dtype=int)
        distances += np.where(regimes == int(regime_state), 0.0, 1.0)

        count = min(self.top_k, len(self.profiles))
        selected = np.argsort(distances, kind="stable")[:count].tolist()
        if detected_scenario is not None and int(detected_scenario) >= 0:
            exact = np.flatnonzero(
                (self.profiles.scenario_id.to_numpy(dtype=int) == int(detected_scenario))
                & (regimes == int(regime_state))
            )
            if len(exact) and int(exact[0]) not in selected:
                selected[-1] = int(exact[0])
                selected.sort(key=lambda index: (distances[index], index))

        nearest_distance = float(distances[selected[0]])
        selected_distances = distances[selected]
        raw_influences = np.exp(-(selected_distances - selected_distances.min()))
        influences = raw_influences / raw_influences.sum()
        supported = nearest_distance <= max(self.training_radius * 1.5, 0.25)

        similar_scenarios = []
        for index, influence in zip(selected, influences):
            profile = self.profiles.iloc[index]
            similar_scenarios.append({
                "scenario_id": int(profile.scenario_id),
                "regime_state": int(profile.regime_state),
                "influence": float(influence),
                "distance": float(distances[index]),
                "context_rows": int(profile.context_rows),
            })

        expert_metrics = self._weighted_specialist_metrics(similar_scenarios)
        return {
            "status": "supported" if supported else "outside_training_support",
            "detected_scenario": (
                int(detected_scenario) if detected_scenario is not None
                and not pd.isna(detected_scenario) else None
            ),
            "regime_state": int(regime_state),
            "nearest_distance": nearest_distance,
            "training_radius": self.training_radius,
            "similar_scenarios": similar_scenarios,
            "specialists": expert_metrics,
        }

    def _weighted_specialist_metrics(self, similar_scenarios):
        profile_weights = {
            (row["scenario_id"], row["regime_state"]): row["influence"]
            for row in similar_scenarios
        }
        rows = []
        for expert, group in self.specialist_stats.groupby("expert_name", sort=True):
            matched = [
                (row, profile_weights[(int(row.scenario_id), int(row.regime_state))])
                for row in group.itertuples(index=False)
                if (int(row.scenario_id), int(row.regime_state)) in profile_weights
            ]
            if not matched:
                continue
            total = sum(weight for _, weight in matched)
            weights = [weight / total for _, weight in matched]
            rows.append({
                "expert_name": str(expert),
                "hit_rate": float(sum(weight * row.hit_rate for (row, _), weight in zip(matched, weights))),
                "mean_R": float(sum(weight * row.mean_R for (row, _), weight in zip(matched, weights))),
                "median_R": float(sum(weight * row.median_R for (row, _), weight in zip(matched, weights))),
                "weighted_samples": float(sum(weight * row.samples for (row, _), weight in zip(matched, weights))),
            })
        return sorted(rows, key=lambda row: (-row["mean_R"], -row["hit_rate"], row["expert_name"]))


def _fingerprint(style, contexts, history, feature_names):
    digest = sha256(f"{ARTIFACT_VERSION}:{style}:{tuple(feature_names)}".encode("utf-8"))
    context_columns = ["symbol", "date", "scenario_id", "regime_state", *feature_names]
    outcome_columns = [
        "symbol", "decision_dt", "expert_name", "scenario_id",
        "regime_state", "episode_return_R_net",
    ]
    for frame, columns, sort_by in [
        (contexts, context_columns, ["symbol", "date"]),
        (history, outcome_columns, ["symbol", "decision_dt", "expert_name"]),
    ]:
        ordered = frame.loc[:, columns].sort_values(sort_by, kind="stable").reset_index(drop=True)
        hashed = pd.util.hash_pandas_object(ordered, index=False).to_numpy(dtype=np.uint64)
        digest.update(hashed.tobytes())
    return digest.hexdigest()


def load_or_build_preanalysis(
    artifact_path,
    style,
    contexts,
    history,
    feature_names=SCENARIO_FEATURES,
    min_cell_samples=10,
):
    artifact_path = Path(artifact_path)
    fingerprint = _fingerprint(style, contexts, history, feature_names)
    if artifact_path.is_file():
        artifact = joblib.load(artifact_path)
        if (
            artifact.get("version") == ARTIFACT_VERSION
            and artifact.get("fingerprint") == fingerprint
        ):
            return artifact["analyzer"], artifact["competence_matrix"], True

    analyzer = ScenarioPreAnalyzer.fit(contexts, history, feature_names)
    competence_matrix = HierarchicalCompetenceMatrix(
        min_cell_samples=min_cell_samples,
    ).fit(history)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = artifact_path.with_name(artifact_path.name + ".tmp")
    joblib.dump({
        "version": ARTIFACT_VERSION,
        "fingerprint": fingerprint,
        "style": style,
        "analyzer": analyzer,
        "competence_matrix": competence_matrix,
        "contexts": int(len(contexts)),
        "episodes": int(len(history)),
    }, temporary_path)
    temporary_path.replace(artifact_path)
    return analyzer, competence_matrix, False


def scenario_mixture_weights(
    competence_matrix,
    active_experts,
    analysis,
):
    if not active_experts:
        return {}
    fallback = competence_matrix.compute_weights(
        active_experts,
        analysis["detected_scenario"] if analysis["detected_scenario"] is not None else -1,
        analysis["regime_state"],
    )
    if analysis["status"] != "supported" or not analysis["similar_scenarios"]:
        return fallback

    combined = dict.fromkeys(active_experts, 0.0)
    for scenario in analysis["similar_scenarios"]:
        weights = competence_matrix.compute_weights(
            active_experts,
            scenario["scenario_id"],
            scenario["regime_state"],
        )
        for expert in active_experts:
            combined[expert] += scenario["influence"] * weights.get(expert, 0.0)
    total = sum(combined.values())
    if total <= 0:
        return fallback
    return {expert: weight / total for expert, weight in combined.items()}
