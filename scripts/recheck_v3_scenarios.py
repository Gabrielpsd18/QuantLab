"""Refit three local regimes on frozen autoencoder embeddings, with blocked stability checks."""
import json
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.data_engine.reserved_assets import load_reserved_assets


BASE = ROOT/"experiments/v3/representation"
OUT = BASE/"scenario_recheck"


def fit(x, projection_name):
    # A single latent coordinate avoids unstable rotations of nearly equal PCA axes.
    kind, number = projection_name.split("_")
    if kind == "emb":
        projection = ColumnTransformer([("latent","passthrough",[int(number)])])
    else:
        projection = PCA(n_components=int(number),svd_solver="full")
    return make_pipeline(projection, KMeans(3,n_init=10,random_state=42)).fit(x)


def recheck(style, window):
    source = BASE/f"stability_review/{style}/scenario_assignments_{style}.parquet"
    if not source.is_file():
        source = BASE/style/f"scenario_assignments_{style}.parquet"
    if not source.is_file():
        raise FileNotFoundError(f"No existe la representación de entrada de {style}: {source}")
    frame = pd.read_parquet(source)
    train = frame.partition.eq("train")
    val = frame.partition.eq("val")
    assert not frame.loc[train|val,"symbol"].isin(load_reserved_assets()).any()
    assert frame.loc[train,"date"].max() < frame.loc[val,"date"].min()
    x = frame.filter(regex="^emb_").to_numpy()
    # Select dimensionality on the last fifth of training dates only.
    dates = np.sort(frame.loc[train,"date"].unique())
    boundary = dates[int(.8*len(dates))]
    outer = train & frame.date.lt(boundary)
    dev = train & ~outer
    chunks = np.array_split(dates[dates < boundary], 10)
    quality = {}
    candidates = [f"pca_{size}" for size in (1,2,4,8)]
    candidates.extend(f"emb_{i:02d}" for i in np.argsort(-np.var(x[outer],axis=0))[:3])
    for projection_name in candidates:
        base = fit(x[outer],projection_name).predict(x[dev])
        if np.bincount(base,minlength=3).min() < .05 * len(base):
            continue
        evaluations = []
        for i in range(5):
            kept = np.concatenate([chunk for j,chunk in enumerate(chunks) if j//2 != i])
            labels = fit(x[outer & frame.date.isin(kept)],projection_name).predict(x[dev])
            evaluations.append(adjusted_rand_score(base,labels))
        quality[projection_name] = float(np.mean(evaluations))
    projection_name = max(quality,key=quality.get)
    model = fit(x[train],projection_name)
    labels = model.predict(x)
    times = np.sort(frame.loc[train,"date"].unique())
    blocks = np.array_split(times, max(2,int(np.ceil(len(times)/window))))
    scores, later_scores = [], []
    test = frame.partition.eq("test")
    assert frame.loc[val,"date"].max() < frame.loc[test,"date"].min()
    for seed in range(5):
        rng = np.random.default_rng(42+17*seed)
        chosen = rng.choice(len(blocks),max(1,int(.8*len(blocks))),replace=False)
        mask = train & frame.date.isin(np.concatenate([blocks[i] for i in chosen]))
        other = fit(x[mask],projection_name)
        scores.append(adjusted_rand_score(labels[val],other.predict(x[val])))
        later_scores.append(adjusted_rand_score(labels[test],other.predict(x[test])))

    distances = model.transform(x).min(axis=1)
    cutoff = np.quantile(distances[train],.99)
    unknown = (distances>cutoff) | frame.is_ood.to_numpy()
    support = np.bincount(labels[val & ~unknown],minlength=3)/val.sum()
    eligible = bool(frame.representation_eligible.all() and np.mean(later_scores)>=.70 and np.mean(scores)>=.70 and support.min()>=.05)
    dest = OUT/style
    dest.mkdir(parents=True,exist_ok=True)
    joblib.dump({"model":model,"distance_cutoff":cutoff},dest/"model.joblib")
    frame.assign(primary_scenario=np.where(unknown,-1,labels), scenario_models_eligible=eligible)[
        ["symbol","date","partition","primary_scenario","scenario_models_eligible"]].to_parquet(dest/f"scenario_assignments_{style}.parquet",index=False)
    return dict(style=style,test_ari=float(np.mean(later_scores)),test_rows=int(test.sum()),projection=projection_name,development_scores=quality,train=int(train.sum()),validation=int(val.sum()),ari=scores,mean_ari=float(np.mean(scores)),
                support=support.tolist(),eligible=eligible,train_end=frame.loc[train,"date"].max())


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        records=[recheck(s,w) for s,w in [
            ("tactical",24),("swing_short",30),("swing_positional",60),
            ("swing_3d",20),("swing_7d",9),
        ]]
        # Weekly trailing market return reduces single-day noise in trend states.
        from src.scenario_engine.hmm_regime import CanonicalGaussianHMM
        bars = pd.read_parquet(ROOT/"data/features/crypto/features_1d.parquet", columns=["date","symbol","simple_return"])
        daily = bars[bars.symbol.eq("BTCUSDT")].set_index("date").simple_return.sort_index()
        weekly = daily.rolling(7).mean().dropna()
        weekly.index += pd.Timedelta(days=1)
        def infer():
            hmm = CanonicalGaussianHMM().fit(weekly[weekly.index < "2023"])
            return pd.Series(hmm.filter_proba(weekly).argmax(axis=1),index=weekly.index)
        regimes = infer()
        regimes.rename("regime").to_frame().to_parquet(OUT/"daily_regime.parquet")
        repeat=infer()
        counts=regimes[regimes.index.year==2024].value_counts().sort_index()
        summary=dict(styles=records,regime_days_2024=counts.to_dict(),
                     regimes_reproducible=regimes.equals(repeat) and len(counts)==3)
        print(summary,flush=True)
        (OUT/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
