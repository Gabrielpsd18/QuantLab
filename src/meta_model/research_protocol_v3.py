"""Pre-holdout selection and causal market context for the integrated research run."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from src.meta_model.level0_online import FixedShareCombiner, HedgeCombiner
from src.scenario_engine.hmm_regime import CanonicalGaussianHMM


def daily_regimes(root, reserved, fit_end="2023"):
    bars = pd.read_parquet(root/"data/features/crypto/features_1d.parquet",
                           columns=["symbol","date","simple_return"])
    # BTC is a reserved asset in this project. Estimate a broad-market regime
    # without letting even its unsupervised fit observe a reserved contract.
    market = bars[~bars.symbol.isin(reserved)].groupby("date").simple_return.median().dropna()
    market.index = market.index + pd.Timedelta(days=1)
    hmm = CanonicalGaussianHMM(n_states=3,random_state=42).fit(market.loc[market.index < fit_end])
    return pd.Series(hmm.filter_proba(market).argmax(axis=1),index=market.index)


def level_zero(probs, active, wins, frame, competence, selection):
    """Learn online on 2023 settled labels; freeze weights before model selection."""
    combiners = {"hedge":HedgeCombiner(probs.shape[1]), "fixed_share":FixedShareCombiner(probs.shape[1])}
    losses = np.where(active, (probs-wins[:,None])**2, np.nan)
    settled = pd.DataFrame(losses[competence],index=frame.exit_date[competence])
    for daily in settled.groupby(settled.index.floor("D")).mean().to_numpy():
        # Sleeping experts receive the cross-expert mean loss for that day.
        if np.isfinite(daily).any():
            daily = np.where(np.isfinite(daily), daily, np.nanmean(daily))
            for combiner in combiners.values():
                combiner.update(daily)
    weights = {"uniforme":np.ones(probs.shape[1]), **{k:m.weights for k,m in combiners.items()}}
    choices, errors = {}, {}
    for name, w in weights.items():
        mass = active*w
        denom = mass.sum(1)
        pred = np.divide((mass*probs).sum(1),denom,out=np.full(len(frame),.5),where=denom>0)
        choices[name] = pred
        errors[name] = float(np.mean((pred[selection]-wins[selection])**2))
    selected = min(errors,key=errors.get)
    return choices[selected],selected,errors


def select_scenarios(x, training, development, validation, rsi_index, roc_index):
    """Select on 2023 only; report stability on fixed 2024 observations."""
    ids = np.flatnonzero(training)
    blocks = np.array_split(ids,24)
    records = {}
    fitted = {}
    # A bounded trend representation is the prespecified fallback for unstable
    # high-dimensional clusters. Both candidates must retain three populated groups.
    for name, values in {"multivariable":x,"impulso_rsi_roc":x[:,[rsi_index,roc_index]].clip(-3,3)}.items():
        rng = np.random.default_rng(42)
        def fit(source, limit):
            sample = rng.choice(source,min(len(source),limit),replace=False)
            return KMeans(3,n_init=5,random_state=42).fit(values[sample])
        center = fit(ids,15000)
        development_labels = center.predict(values[development])
        repeats = [fit(np.concatenate([blocks[i] for i in rng.choice(len(blocks),16,replace=False)]),10000)
                   for _ in range(5)]
        support = np.bincount(development_labels,minlength=3) / len(development_labels)
        stability = np.mean([adjusted_rand_score(development_labels,m.predict(values[development])) for m in repeats])
        records[name] = dict(development_ari=float(stability),min_share=float(support.min()))
        fitted[name] = values,center,repeats
    admissible = [k for k,v in records.items() if v["min_share"] >= .05]
    winner = max(admissible or list(records),key=lambda k:records[k]["development_ari"])
    values,center,repeats = fitted[winner]
    labels = center.predict(values)
    observed = labels[validation]
    scores = [float(adjusted_rand_score(observed,m.predict(values[validation]))) for m in repeats]
    share = np.bincount(observed,minlength=3)/len(observed)
    return labels, dict(candidate=winner,candidates=records,validation_ari=scores,
                        validation_min_share=float(share.min()),
                        stable=bool(admissible and share.min()>=.05 and np.mean(scores)>=.70))

