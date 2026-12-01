import numpy as np
import pandas as pd
import pytest
import torch

from src.meta_model.joint_style_technique import (
    encode_candidates,
    fit_or_load_joint_model,
    predict_joint_model,
)


STYLES = ("tactical", "swing_3d")
EXPERTS = ("expert_a", "expert_b")


def _encoded_candidates(rows, seed):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "style": np.resize(STYLES, rows),
        "expert_name": np.resize(EXPERTS, rows),
        "expert_probability": rng.uniform(.1, .9, rows),
        "scenario_id": rng.integers(0, 3, rows),
        "regime_state": rng.choice([-1, 0, 1, 2], rows),
        "sign": rng.choice([-1, 1], rows),
        "market_rsi_14": rng.normal(size=rows),
        "market_adx_14": rng.normal(size=rows),
        "market_atr_relative": rng.normal(size=rows),
        "market_roc_5": rng.normal(size=rows),
        "market_volume_relative_20": rng.normal(size=rows),
        "market_dist_to_sma_50": rng.normal(size=rows),
    })
    features, names = encode_candidates(frame, STYLES, EXPERTS)
    return frame, features, names


def test_candidate_encoder_keeps_style_technique_scenario_and_regime():
    candidates, features, names = _encoded_candidates(12, 42)

    assert features.shape == (12, len(names))
    assert "style_tactical" in names
    assert "expert_expert_a" in names
    assert "scenario_2" in names
    assert "regime_-1" in names
    assert np.isfinite(features).all()

    invalid = candidates.copy()
    invalid.loc[0, "scenario_id"] = 3
    with pytest.raises(ValueError, match="escenarios 0, 1 o 2"):
        encode_candidates(invalid, STYLES, EXPERTS)


def test_joint_model_persists_weights_and_retrains_on_new_training_data(tmp_path):
    train_frame, train_x, names = _encoded_candidates(160, 1)
    validation_frame, validation_x, _ = _encoded_candidates(80, 2)
    calibration_frame, calibration_x, _ = _encoded_candidates(80, 3)
    rng = np.random.default_rng(42)
    train_wins = rng.integers(0, 2, len(train_x)).astype(np.float32)
    train_returns = rng.normal(.1, .7, len(train_x)).astype(np.float32)
    validation_wins = rng.integers(0, 2, len(validation_x)).astype(np.float32)
    validation_returns = rng.normal(.05, .6, len(validation_x)).astype(np.float32)
    calibration_wins = rng.integers(0, 2, len(calibration_x)).astype(np.float32)
    calibration_returns = rng.normal(0, .8, len(calibration_x)).astype(np.float32)

    args = (
        train_x, train_wins, train_returns, train_frame["style"].to_numpy(),
        validation_x, validation_wins, validation_returns,
        validation_frame["style"].to_numpy(),
        calibration_x, calibration_wins, calibration_returns,
        calibration_frame["style"].to_numpy(),
        names, STYLES, EXPERTS,
    )
    artifact = tmp_path / "joint.pt"
    model, trained = fit_or_load_joint_model(*args, artifact_path=artifact)
    reloaded, reused = fit_or_load_joint_model(*args, artifact_path=artifact)

    assert artifact.is_file()
    assert trained["status"] == "trained"
    assert reused["status"] == "reused"
    assert trained["fingerprint"] == reused["fingerprint"]
    assert all(
        torch.equal(model.state_dict()[name], reloaded.state_dict()[name])
        for name in model.state_dict()
    )
    probability, expected_return, uncertainty = predict_joint_model(
        reloaded, validation_x, reused["return_scale"],
        reused["uncertainty_multiplier"],
    )
    assert np.all((probability >= 0) & (probability <= 1))
    assert np.isfinite(expected_return).all()
    assert (uncertainty > 0).all()

    changed_returns = train_returns.copy()
    changed_returns[0] += 1
    changed_args = (
        train_x, train_wins, changed_returns, train_frame["style"].to_numpy(),
        validation_x, validation_wins, validation_returns,
        validation_frame["style"].to_numpy(),
        calibration_x, calibration_wins, calibration_returns,
        calibration_frame["style"].to_numpy(),
        names, STYLES, EXPERTS,
    )
    _, retrained = fit_or_load_joint_model(*changed_args, artifact_path=artifact)
    assert retrained["status"] == "retrained"
    assert retrained["fingerprint"] != reused["fingerprint"]
