import numpy as np
import torch

from src.meta_model.research_v3 import fit_or_load_neural_gate


def test_neural_gate_checkpoint_reloads_and_retrains_when_training_data_changes(tmp_path):
    rng = np.random.default_rng(42)
    context = rng.normal(size=(24, 3)).astype(np.float32)
    probabilities = rng.uniform(.1, .9, size=(24, 2)).astype(np.float32)
    active = np.ones((24, 2), dtype=bool)
    outcomes = np.arange(24) % 2 == 0
    fit_mask = np.arange(24) < 18

    trained, first = fit_or_load_neural_gate(
        "test_style", ["expert_a", "expert_b"], context, probabilities,
        active, outcomes, fit_mask, artifact_dir=tmp_path,
    )
    loaded, second = fit_or_load_neural_gate(
        "test_style", ["expert_a", "expert_b"], context, probabilities,
        active, outcomes, fit_mask, artifact_dir=tmp_path,
    )

    assert first["status"] == "trained"
    assert second["status"] == "reused"
    assert first["fingerprint"] == second["fingerprint"]
    assert first["training_rows"] == 18
    assert all(
        torch.equal(trained.state_dict()[name], loaded.state_dict()[name])
        for name in trained.state_dict()
    )

    changed_outcomes = outcomes.copy()
    changed_outcomes[0] = ~changed_outcomes[0]
    _, third = fit_or_load_neural_gate(
        "test_style", ["expert_a", "expert_b"], context, probabilities,
        active, changed_outcomes, fit_mask, artifact_dir=tmp_path,
    )
    assert third["status"] == "retrained"
    assert third["fingerprint"] != first["fingerprint"]
