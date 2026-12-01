"""Tests unitarios para el detector de régimen HMM y el Orquestador Nivel 0 (V3)."""

import numpy as np
import pytest

from src.scenario_engine.hmm_regime import CanonicalGaussianHMM, MarketRegimeDetector
from src.meta_model.level0_online import SimpleAverageCombiner, HedgeCombiner, FixedShareCombiner


def test_canonical_gaussian_hmm_ordering():
    rng = np.random.RandomState(42)
    # Generar datos sintéticos con 3 regímenes claros: Bajista (-2%), Neutro (0%), Alcista (+2%)
    s0 = rng.normal(loc=-0.02, scale=0.01, size=150)
    s1 = rng.normal(loc=0.00, scale=0.005, size=200)
    s2 = rng.normal(loc=0.02, scale=0.01, size=150)
    data = np.concatenate([s0, s1, s2])

    hmm = CanonicalGaussianHMM(n_states=3, n_iter=30, random_state=42)
    hmm.fit(data)

    assert hmm.is_fitted
    # Alineación canónica obligatoria: mu_0 < mu_1 < mu_2
    assert hmm.means_[0] < hmm.means_[1] < hmm.means_[2]
    assert hmm.means_[0] < 0.0 # Bajista
    assert hmm.means_[2] > 0.0 # Alcista
    assert np.allclose(hmm.transmat_.sum(axis=1), 1.0)
    assert not np.allclose(
        hmm.transmat_,
        np.array([[0.90, 0.05, 0.05], [0.05, 0.90, 0.05], [0.05, 0.05, 0.90]]),
    )

    # Probabilidades suaves
    probas = hmm.predict_proba(data[:10])
    assert probas.shape == (10, 3)
    assert np.allclose(np.sum(probas, axis=1), 1.0)

    # Decodificación de Viterbi
    states = hmm.predict(data[:10])
    assert len(states) == 10
    assert set(np.unique(states)).issubset({0, 1, 2})


def test_market_regime_detector_context():
    rng = np.random.RandomState(123)
    returns = rng.normal(0.0005, 0.02, size=300)
    volatility = np.abs(rng.normal(0.02, 0.005, size=300))

    detector = MarketRegimeDetector(random_state=42)
    detector.fit(returns, volatility)
    assert detector.is_fitted

    context = detector.predict_context(returns[-50:], current_volatility=0.025)
    assert context.regime_state in (0, 1, 2)
    assert context.regime_label in ("bearish", "neutral", "bullish")
    assert len(context.regime_probabilities) == 3
    assert np.isclose(np.sum(context.regime_probabilities), 1.0)
    assert 0.0 <= context.volatility_percentile <= 1.0


def test_simple_average_combiner():
    preds = [0.8, 0.6, 0.4]
    combined = SimpleAverageCombiner.combine(preds)
    assert combined == pytest.approx(0.6)

    # Con máscara de activos
    combined_masked = SimpleAverageCombiner.combine(preds, active_mask=[True, False, True])
    assert combined_masked == pytest.approx(0.6)


def test_hedge_combiner_weight_adaptation():
    # 3 expertos: el primero tiene pérdida 0.0 (perfecto), el segundo 0.5, el tercero 1.0 (pésimo)
    hedge = HedgeCombiner(n_experts=3, learning_rate=0.5)
    assert np.allclose(hedge.weights, 1.0 / 3.0)

    # Actualizar varias rondas
    for _ in range(5):
        hedge.update(losses=[0.0, 0.5, 1.0])

    # El experto 0 debe tener significativamente más peso que el 2
    assert hedge.weights[0] > hedge.weights[1] > hedge.weights[2]
    assert np.isclose(np.sum(hedge.weights), 1.0)


def test_fixed_share_combiner_adaptation():
    fixed_share = FixedShareCombiner(n_experts=3, learning_rate=0.5, share_rate=0.10)
    
    # Aunque el experto 2 tenga pérdidas máximas repetidas, Fixed Share nunca le asigna 0 exacto
    for _ in range(10):
        fixed_share.update(losses=[0.0, 0.0, 1.0])

    assert fixed_share.weights[2] > 0.0
    assert fixed_share.weights[0] > fixed_share.weights[2]
    assert np.isclose(np.sum(fixed_share.weights), 1.0)
