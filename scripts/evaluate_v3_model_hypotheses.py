"""Calendar-fold tests of H1, H3, H4, H7 and H9 on a shared causal input sequence."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import roc_auc_score, log_loss, mean_pinball_loss
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.evaluate_v3_execution_hypotheses import END, OUT, PROTOCOL, read_bars
from src.meta_model.research_v3 import FEATURES, COST, SCALES
from src.data_engine.reserved_assets import load_reserved_assets
from src.simulator.v3_episode_generator import V3EpisodeGenerator

CLOCK = ["hour_sin","hour_cos","cerca_funding"]
LAGS = [f"{coin}_lag{i}" for coin in ("btc","eth") for i in range(1,5)]
COLS = FEATURES+CLOCK+LAGS
STEPS = PROTOCOL["sequence_bars"]
Q = [.25,.5,.75]


def development(style):
    tf = SCALES[style]
    path = ROOT/f"data/features/crypto/features_{tf}.parquet"
    forbidden = list(load_reserved_assets())
    bars = read_bars(path,["date","symbol","open","close","low","high",*FEATURES,*CLOCK],
                     extra=[("symbol","not in",forbidden)])
    step = pd.Timedelta(tf.upper() if tf=="1d" else tf)
    context = {}
    for coin in ("btc","eth"):
        price = read_bars(path,["date","close"],extra=[("symbol","=",coin.upper()+"USDT")]).set_index("date").close
        ret = np.log(price / price.shift(freq=step))
        for i in range(1,5):
            context[f"{coin}_lag{i}"] = ret.shift(freq=i*step)
    context = pd.DataFrame(context)
    signal = pd.read_parquet(ROOT/f"data/episodes/causal_v3/v3_episodes_{style}.parquet",
        columns=["symbol","decision_date"],filters=[("symbol","not in",forbidden),("decision_date","<",END)])
    signal_dates = signal.groupby("symbol").decision_date.agg(set)
    quarantine = pd.read_csv(ROOT/"reports/validation/quarantine_v3.csv",parse_dates=["date"])
    bad = quarantine[quarantine.timeframe.eq(tf)].groupby("symbol").date.agg(set)
    matrices, metadata = [], []
    for sym, group in bars.groupby("symbol"):
        g = group.set_index("date").sort_index().join(context,how="left")
        prev = g.close.shift()
        true_range = np.maximum(g.high-g.low,np.maximum((g.high-prev).abs(),(g.low-prev).abs()))
        atr = true_range.rolling(20).mean()
        g["range_target"] = (g.high-g.low).shift(-1)/atr
        g["ret"] = (g.close/g.open-1).shift(-1)
        g["end"] = g.index+2*step
        g["episode"] = g.index.isin(signal_dates.get(sym,set()))
        g["cusum"] = False
        ids = V3EpisodeGenerator().extract_cusum_decision_points(g,style)
        g.iloc[ids,g.columns.get_loc("cusum")] = True
        invalid = pd.Series(g.index.isin(bad.get(sym,set())),index=g.index)
        invalid |= g.index.to_series().diff().ne(step)
        # The longest native feature window used here is 50 bars.
        valid = invalid.rolling(50+STEPS,min_periods=1).max().eq(0) & ~invalid.shift(-1,fill_value=True)
        mat = g[COLS].to_numpy(dtype="float32")
        seq = np.lib.stride_tricks.sliding_window_view(mat,STEPS,axis=0).transpose(0,2,1)
        good = (valid & np.isfinite(g.range_target) & np.isfinite(g.ret)).to_numpy()[STEPS-1:]
        good = good & np.isfinite(seq).all(axis=(1,2))
        matrices.append(seq[good])
        meta = g.iloc[STEPS-1:].loc[good,["end","range_target","ret","episode","cusum"]].copy()
        meta["symbol"] = sym
        metadata.append(meta.reset_index())
    return np.concatenate(matrices),pd.concat(metadata,ignore_index=True)


def trees(x,y,z,xx,depth=3,quantiles=Q):
    params = dict(n_estimators=48,max_depth=depth,learning_rate=.08,n_jobs=2,random_state=42)
    clf = XGBClassifier(**params).fit(x,y)
    probs = clf.predict_proba(xx)[:,1]
    if not quantiles:
        return probs,None,clf
    model = XGBRegressor(objective="reg:quantileerror",quantile_alpha=np.array(quantiles),**params).fit(x,z)
    return probs,model.predict(xx).reshape(len(xx),len(quantiles)),clf


def recurrent(x,y,z,xx,width=16):
    torch.manual_seed(42)
    scaler = StandardScaler().fit(x.reshape(-1,len(COLS)))
    def prepare(a):
        return torch.from_numpy(scaler.transform(a.reshape(-1,len(COLS))).clip(-8,8).reshape(a.shape))
    train, test = prepare(x),prepare(xx)
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(len(COLS),width,batch_first=True)
            self.out = nn.Linear(width,4)
        def forward(self,inputs):
            return self.out(self.gru(inputs)[0][:,-1])
    model = Model()
    opt = torch.optim.Adam(model.parameters(),lr=.004)
    target = torch.tensor(z,dtype=torch.float32)
    labels = torch.tensor(y,dtype=torch.float32)
    quantiles = torch.tensor(Q)
    for _ in range(8):
        for ids in torch.randperm(len(x)).split(256):
            out = model(train[ids])
            gap = target[ids,None]-out[:,1:]
            loss = nn.functional.binary_cross_entropy_with_logits(out[:,0],labels[ids])+torch.maximum(
                   quantiles*gap,(quantiles-1)*gap).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        out = torch.cat([model(batch) for batch in test.split(2048)])
        return out[:,0].sigmoid().numpy(),out[:,1:].numpy()


def scores(y,z,prob,quant):
    return dict(auc=float(roc_auc_score(y,prob)) if len(np.unique(y))==2 else None,
                loss=float(log_loss(y,np.clip(prob,1e-7,1-1e-7).astype(float),labels=[0,1])),
                mae=float(np.abs(z-quant[:,1]).mean()),
                pinball=[float(mean_pinball_loss(z,quant[:,i],alpha=q)) for i,q in enumerate(Q)])


def capped(ids):
    limit = PROTOCOL["training_limit_per_fit"]
    return np.sort(np.random.default_rng(42).choice(ids,min(len(ids),limit),replace=False))


def block_p(deltas):
    """One-sided paired sign randomization over calendar months."""
    d = np.asarray(deltas,dtype=float)
    d = d[np.isfinite(d)]
    if len(d)<2:
        return 1.
    rng = np.random.default_rng(42)
    simulated = (rng.choice([-1,1],size=(4095,len(d)))*d).mean(axis=1)
    return float((1+(simulated>=d.mean()-1e-12).sum())/4096)


def fold(x,meta,year,style):
    start,end = (pd.Timestamp(str(v),tz="UTC") for v in (year,year+1))
    train = meta.end.lt(start)
    test = meta.date.ge(start) & meta.end.lt(end)
    tr = capped(np.flatnonzero(train & meta.episode))
    te = np.flatnonzero(test & meta.episode)
    y = (meta.ret>0).to_numpy()
    z = meta.range_target.to_numpy()
    flat = x.reshape(len(x),-1)
    def fit(ids,test_ids,features=slice(None),depth=3,quantiles=Q):
        return trees(flat[ids][:,features],y[ids],z[ids],flat[test_ids][:,features],depth,quantiles)
    a,qa,clf = fit(tr,te)
    b,qb = recurrent(x[tr],y[tr],z[tr],x[te])
    rng = np.random.default_rng(42)
    random_labels = rng.permutation(tr)
    pn,qn,_ = trees(flat[tr],y[random_labels],z[random_labels],flat[te])
    bn,bqn = recurrent(x[tr],y[random_labels],z[random_labels],x[te])
    model = scores(y[te],z[te],a,qa)
    base = np.ones((len(te),3))
    deep,qd,_ = fit(tr,te,depth=5)
    wide,qw = recurrent(x[tr],y[tr],z[tr],x[te],32)
    result = dict(style=style,year=year,train=len(tr),test=len(te),assets=int(meta.symbol.iloc[te].nunique()),
        xgb=model,gru=scores(y[te],z[te],b,qb),atr=scores(y[te],z[te],np.full(len(te),.5),base),
        shuffled=scores(y[te],z[te],pn,qn),shuffled_gru=scores(y[te],z[te],bn,bqn),
        depth5=scores(y[te],z[te],deep,qd),gru32=scores(y[te],z[te],wide,qw))
    # Positive differences favour the GRU, including AUC where larger is better.
    monthly,range_gain = [],[]
    for _,idx in meta.iloc[te].reset_index(drop=True).groupby(meta.date.iloc[te].dt.month.to_numpy()).groups.items():
        idx = np.asarray(idx)
        sa,sb = scores(y[te[idx]],z[te[idx]],a[idx],qa[idx]),scores(y[te[idx]],z[te[idx]],b[idx],qb[idx])
        if sa["auc"] is not None:
            monthly.append([sa["loss"]-sb["loss"],sb["auc"]-sa["auc"],sa["pinball"][1]-sb["pinball"][1]])
        range_gain.append(.95*np.abs(z[te[idx]]-1).mean()-sa["mae"])
    boot = np.asarray(monthly)[rng.integers(len(monthly),size=(999,len(monthly)))].mean(axis=1)
    result["gru_advantage_ci90_loss_auc_pinball"] = np.quantile(boot,[.05,.95],axis=0).T.tolist()
    result["range_gain_p"] = block_p(range_gain)
    result["gru_superiority_p"] = [block_p(col) for col in np.asarray(monthly).T]
    names = np.tile(COLS,STEPS)
    if style=="tactical":
        clock_mask = np.isin(names,CLOCK)
        ab,_,_ = fit(tr,te,~clock_mask,quantiles=[])
        shuffled = flat[te].copy()
        shuffled[:,clock_mask] = shuffled[rng.permutation(len(te))][:,clock_mask]
        result["clock"] = dict(ablated_loss=float(log_loss(y[te],ab)),permutation_loss_increase=float(
            log_loss(y[te],clf.predict_proba(shuffled)[:,1])-model["loss"]))
        p_shuff = clf.predict_proba(shuffled)[:,1]
        shuffled_y = rng.permutation(y[te])
        result["clock"]["null_permutation_increase"] = float(log_loss(shuffled_y,p_shuff)-log_loss(shuffled_y,a))
        result["clock"]["importance_p"] = block_p([log_loss(y[te[idx]],p_shuff[idx],labels=[0,1])-
            log_loss(y[te[idx]],a[idx],labels=[0,1]) for idx in meta.iloc[te].groupby(meta.date.iloc[te].dt.month).indices.values()])
    alt_tr = capped(np.flatnonzero(train & meta.episode & meta.symbol.ne("ETHUSDT")))
    alt_te = te[meta.symbol.iloc[te].ne("ETHUSDT").to_numpy()]
    full,qfull,_ = fit(alt_tr,alt_te,quantiles=[.5])
    no,qno,_ = fit(alt_tr,alt_te,~np.isin(names,LAGS),quantiles=[.5])
    result["leaders"] = {}
    for sym,ix in [("ALL",np.arange(len(alt_te))),*meta.iloc[alt_te].reset_index(drop=True).groupby("symbol").indices.items()]:
        labels = y[alt_te[ix]]
        if len(np.unique(labels))<2:
            continue
        result["leaders"][sym] = dict(n=len(ix),auc=float(roc_auc_score(labels,full[ix])),
            ablated_auc=float(roc_auc_score(labels,no[ix])),pinball=float(mean_pinball_loss(z[alt_te[ix]],qfull[ix,0])),
            ablated_pinball=float(mean_pinball_loss(z[alt_te[ix]],qno[ix,0])))
        months = meta.date.iloc[alt_te[ix]].dt.month.to_numpy()
        gain = []
        for month in np.unique(months):
            keep = months==month
            if len(np.unique(labels[keep]))==2:
                gain.append(roc_auc_score(labels[keep],full[ix[keep]])-1.02*roc_auc_score(labels[keep],no[ix[keep]]))
        result["leaders"][sym]["gain_p"] = block_p(gain)
        shuffled_labels = rng.permutation(labels)
        result["leaders"][sym]["shuffled_auc_delta"] = float(roc_auc_score(shuffled_labels,full[ix])-
                                                            roc_auc_score(shuffled_labels,no[ix]))
    result["sampling"] = {}
    test_all = np.flatnonzero(test)
    shuffled_labels = rng.permutation(y[test_all])
    for name,keep in [("uniform",np.ones(len(meta),dtype=bool)),("cusum",meta.cusum.to_numpy())]:
        ids = capped(np.flatnonzero(train & keep))
        prob,_,_ = fit(ids,test_all,quantiles=[])
        selected = keep[test_all]
        sub = meta.iloc[test_all[selected]]
        step = pd.Timedelta(SCALES[style])
        same_prev = sub.groupby("symbol").date.diff().eq(step)
        same_next = sub.groupby("symbol").date.diff(-1).eq(-step)
        uniq = (1-.25*(same_prev.astype(float)+same_next.astype(float))).mean()
        result["sampling"][name] = dict(n=len(sub),months=int(sub.date.dt.month.nunique()),uniqueness=float(uniq),
            shuffled_auc=float(roc_auc_score(shuffled_labels,prob)),
            auc_common=float(roc_auc_score(y[test_all],prob)),auc=float(roc_auc_score(y[test_all[selected]],prob[selected])),
            net=float(np.mean(np.where(prob[selected]>=.5,1,-1)*sub.ret-COST)))
        months = meta.date.iloc[test_all].dt.month.to_numpy()
        result["sampling"][name]["monthly_common_auc"] = [
            float(roc_auc_score(y[test_all[months==m]],prob[months==m])) for m in np.unique(months)]
    result["sampling_gain_p"] = block_p(np.subtract(result["sampling"]["cusum"]["monthly_common_auc"],
                                                    result["sampling"]["uniform"]["monthly_common_auc"]))
    return result


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    for style in SCALES:
        x,meta = development(style)
        results = []
        for year in PROTOCOL["folds"]:
            results.append(fold(x,meta,year,style))
            print(style,year,flush=True)
        (OUT/f"models_{style}.json").write_text(json.dumps(results,indent=2,allow_nan=False),encoding="utf8")
        del x,meta


if __name__=="__main__":
    main()
