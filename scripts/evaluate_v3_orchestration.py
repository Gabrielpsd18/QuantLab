"""Compare E7 orchestration policies on non-reserved contracts with purged CPCV."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.data_engine.reserved_assets import load_reserved_assets
from src.meta_model.research_v3 import contracts, FEATURES, SCALES
from src.meta_model.research_protocol_v3 import daily_regimes
from src.meta_model.level1_shrinkage import HierarchicalCompetenceMatrix
from src.meta_model.level0_online import HedgeCombiner, FixedShareCombiner
from src.meta_model.gate_v3 import NeuralGate
from src.validation.cpcv import CombinatorialPurgedCV
from src.validation.deflated_sharpe import compute_deflated_sharpe_ratio

OUT=ROOT/"reports/validation/e7_orchestration"
POLICIES=("Uniforme","Hedge","Fixed Share","Solo escenario","Escenario + HMM","Red neuronal")


def path_schedule():
    """One-factorization of eight blocks: every test pair once, seven full paths."""
    ring=list(range(8))
    mapping={}
    for path in range(7):
        for i in range(4):
            mapping[tuple(sorted((ring[i],ring[-1-i])))]=path
        ring=[ring[0],ring[-1],*ring[1:-1]]
    return mapping


def weighted(p,active,weights):
    mass=active*weights
    denom=mass.sum(axis=1)
    return np.divide((mass*p).sum(axis=1),denom,out=np.full(len(p),.5),where=denom>0)


def funding_adjust(frame):
    for symbol,group in frame.groupby("symbol"):
        rates=pd.read_parquet(ROOT/f"data/processed/v3_microstructure/{symbol}_funding.parquet").set_index("date").funding_rate
        marks=pd.read_parquet(ROOT/f"data/raw/futures/1h/{symbol}.parquet",columns=["date","open"]).set_index("date").open
        values=(marks*rates).dropna().sort_index()
        sums=np.r_[0.,values.cumsum()]
        first=values.index.searchsorted(group.entry_date,side="right")
        last=values.index.searchsorted(group.exit_date,side="right")
        frame.loc[group.index,"net"]-=group.sign*(sums[last]-sums[first])/group.entry


def hierarchical(history,test,experts,with_regime):
    history=history.copy()
    test=test.copy()
    if not with_regime:
        history["regime_state"]=0
        test["regime_state"]=0
    matrix=HierarchicalCompetenceMatrix().fit(history)
    weights=np.zeros((len(test),len(experts)))
    feasible=np.zeros_like(weights,dtype=bool)
    for (scenario,regime),ids in test.groupby(["scenario_id","regime_state"]).indices.items():
        w=matrix.compute_weights(experts,scenario,regime)
        weights[ids]=[w[name] for name in experts]
        feasible[ids]=[matrix.get_cell(name,scenario,regime).status=="factible" for name in experts]
    return weights,feasible


def prepare(style,expert_cutoff=2023,hmm_cutoff=2023):
    frame,experts=contracts(style,ROOT/"data/episodes/independent_v3")
    frame=frame.loc[~frame.symbol.isin(load_reserved_assets()) & frame.exit_date.lt("2025")].copy().reset_index(drop=True)
    funding_adjust(frame)
    train=frame.exit_date.lt(str(expert_cutoff))
    scaler=StandardScaler().fit(frame.loc[train,FEATURES])
    x=scaler.transform(frame[FEATURES])
    cluster=KMeans(3,n_init=5,random_state=42).fit(x[train])
    dist=cluster.transform(x).min(axis=1)
    frame["ood"]=dist>np.quantile(dist[train],.99)
    frame["scenario_id"]=cluster.predict(x)
    regime=daily_regimes(ROOT,load_reserved_assets(),str(hmm_cutoff))
    frame["regime_state"]=regime.reindex(pd.DatetimeIndex(frame.entry_date),method="ffill").fillna(-1).to_numpy()
    active=frame[experts].to_numpy(dtype=bool)
    p=np.full(active.shape,.5)
    for j,name in enumerate(experts):
        fit=train & active[:,j]
        labels=frame.net[fit].gt(0)
        if len(labels)<30 or labels.nunique()<2:
            active[:,j]=False
            continue
        model=HistGradientBoostingClassifier(max_iter=55,max_leaf_nodes=12,random_state=42)
        model.fit(x[fit],labels)
        p[active[:,j],j]=model.predict_proba(x[active[:,j]])[:,1]
    keep=frame.date.ge(str(expert_cutoff))
    context=np.column_stack([np.clip(x,-8,8),p,active,np.eye(3)[frame.scenario_id],frame.regime_state,frame.sign])
    return frame[keep].reset_index(drop=True),experts,active[keep],p[keep],context[keep]


def evaluate(style):
    frame,names,active,p,context=prepare(style)
    validation=np.arange(len(frame))
    check=frame.iloc[validation].reset_index(drop=True)
    cv=CombinatorialPurgedCV(8,2,style={
        "tactical":"tactico", "swing_short":"swing_corto",
        "swing_positional":"posicional", "swing_3d":"swing_3d",
        "swing_7d":"swing_7d",
    }[style])
    schedule=path_schedule()
    output=[]
    splits=[]
    wins=frame.net.gt(0).to_numpy()
    for fold in cv.split(check,start_col="date",end_col="exit_date"):
        tr=validation[fold.train_indices]
        te=validation[fold.test_indices]
        # Extend the purge before each disjoint validation block.
        blocks=np.array_split(np.sort(check.date.unique()),8)
        for index in fold.test_block_indices:
            start=pd.Timestamp(blocks[index][0])
            tr=tr[~((frame.exit_date.iloc[tr]>=start-pd.Timedelta(hours=cv.purge_hours)) &
                    (frame.date.iloc[tr]<start)).to_numpy()]
        test=frame.iloc[te]
        history=[]
        for j,name in enumerate(names):
            rows=frame.iloc[tr[active[tr,j]]][["scenario_id","regime_state","net","atr_relative"]].copy()
            history.append(rows.assign(expert_name=name,outcome_status="resolved",
                                       episode_return_R_net=rows.net/rows.atr_relative.clip(lower=.001)))
        h=pd.concat(history)
        local,ok_local=hierarchical(h,test,names,False)
        hmm,ok_hmm=hierarchical(h,test,names,True)
        preds=[weighted(p[te],active[te],np.ones(len(names)))]
        losses=np.where(active[tr],(p[tr]-wins[tr,None])**2,np.nan)
        daily=pd.DataFrame(losses,index=pd.DatetimeIndex(frame.exit_date.iloc[tr]).floor("D")).groupby(level=0).mean()
        for combiner in (HedgeCombiner(len(names)),FixedShareCombiner(len(names))):
            for errors in daily.to_numpy():
                if np.isfinite(errors).any():
                    combiner.update(np.where(np.isfinite(errors),errors,np.nanmean(errors)))
            preds.append(weighted(p[te],active[te],combiner.weights))
        preds.extend([weighted(p[te],active[te],local),weighted(p[te],active[te],hmm)])
        torch.manual_seed(42+fold.split_id)
        gate=NeuralGate(context.shape[1],len(names)).fit_gate(context[tr],p[tr],active[tr],wins[tr])
        with torch.no_grad():
            prob,mix=gate(*gate.inputs(context[te],p[te],active[te]))
        preds.append(prob.numpy())
        rows=test[["date","symbol","sign","net"]].copy()
        rows["path"]=schedule[fold.test_block_indices]
        rows["fold"]=fold.split_id
        for i,(policy,score) in enumerate(zip(POLICIES,preds)):
            feasible=ok_hmm if i==4 else ok_local
            admit=(feasible & active[te]).any(axis=1) & ~test.ood.to_numpy() & (score>.5)
            if i==5:
                admit &= mix[:,-1].numpy()<.5
            admitted=pd.Series(admit,index=test.index)
            conflicts=admitted.groupby([test.date,test.symbol]).transform("sum").gt(1)
            admit &= ~conflicts.to_numpy()
            z=np.clip(score,1e-8,1-1e-8)
            rows[policy+"_prob"]=score
            rows[policy+"_loss"]=-np.where(wins[te],np.log(z),np.log1p(-z))
            rows[policy+"_return"]=np.where(admit,test.net,0.)
            rows[policy+"_admit"]=admit
        output.append(rows)
        splits.append(dict(fold=fold.split_id,blocks=list(fold.test_block_indices),train=len(tr),test=len(te),
                           path=schedule[fold.test_block_indices],purged=fold.purged_count,embargoed=fold.embargoed_count))
    oof=pd.concat(output)
    if not all(np.array_equal(np.sort(g.index),validation) for _,g in oof.groupby("path")):
        raise ValueError("Trayectoria CPCV incompleta")
    oof.to_parquet(OUT/f"{style}_oof.parquet",index=False)
    return summarize(oof,style,splits)


def paired_p(months):
    if len(months)<6 or not np.any(months):
        return 1.
    return float(wilcoxon(months,alternative="greater").pvalue)


def walk_forward_h5(style,year):
    frame,names,active,p,_=prepare(style,year-1,year)
    tr=np.flatnonzero(frame.exit_date.lt(str(year)))
    te=np.flatnonzero(frame.date.ge(str(year)) & frame.exit_date.lt(str(year+1)))
    test=frame.iloc[te]
    history=[]
    for j,name in enumerate(names):
        rows=frame.iloc[tr[active[tr,j]]].copy()
        history.append(rows.assign(expert_name=name,outcome_status="resolved",
                                   episode_return_R_net=rows.net/rows.atr_relative.clip(lower=.001)))
    history=pd.concat(history)
    loss,returns=[],[]
    for use_regime in (False,True):
        weights,feasible=hierarchical(history,test,names,use_regime)
        chosen=np.where(active[te],weights,-np.inf).argmax(axis=1)
        prob=np.clip(np.where(active[te].any(axis=1),p[te,chosen],.5),1e-8,1-1e-8)
        loss.append(float(-np.where(test.net>0,np.log(prob),np.log1p(-prob)).mean()))
        admit=(weighted(p[te],active[te],weights)>.5) & (active[te]&feasible).any(axis=1) & ~test.ood
        admit &= admit.groupby([test.date,test.symbol]).transform("sum").le(1)
        returns.append(test.net.where(admit,0.))
    delta=(returns[1]-returns[0]).groupby(test.date.dt.strftime("%Y-%m")).mean().to_numpy()
    ci=np.quantile(np.random.default_rng(42).choice(delta,(5000,len(delta))).mean(axis=1),[.025,.975])
    gain=1-loss[1]/loss[0]
    return dict(rows=len(test),log_loss_gain=gain,loss_scenario=loss[0],loss_hmm=loss[1],
                net_delta=float(delta.mean()),ci=ci.tolist(),passed=bool(gain>.03 and ci[0]>0))


def summarize(oof,style,splits):
    # Each month is one paired observation, regardless of how many CPCV paths cover it.
    months=oof.groupby(oof.date.dt.strftime("%Y-%m")).mean(numeric_only=True)
    metrics={}
    for policy in POLICIES:
        daily=oof.groupby(oof.date.dt.floor("D"))[policy+"_return"].mean().resample("D").mean().fillna(0.)
        dsr=compute_deflated_sharpe_ratio(daily,n_trials=len(POLICIES)*len(SCALES))
        metrics[policy]=dict(log_loss=float(oof[policy+"_loss"].mean()),
                             net_per_opportunity=float(oof[policy+"_return"].mean()),
                             participation=float(oof[policy+"_admit"].mean()),dsr=dsr.dsr,dsr_p=dsr.deflated_p_value)
    h5={str(year):walk_forward_h5(style,year) for year in (2023,2024)}
    h6={}
    for reference in POLICIES[:-1]:
        loss=months[reference+"_loss"]-months["Red neuronal_loss"]
        net=months["Red neuronal_return"]-months[reference+"_return"]
        h6[reference]=dict(loss_p=paired_p(loss),return_p=paired_p(net))
    level1={}
    for policy in ("Solo escenario","Escenario + HMM"):
        for reference in POLICIES[:3]:
            level1[policy+"/"+reference] = dict(
                loss_p=paired_p(months[reference+"_loss"]-months[policy+"_loss"]),
                return_p=paired_p(months[policy+"_return"]-months[reference+"_return"]))
    return dict(level1=level1,style=style,observations=len(oof)//7,months=len(months),splits=splits,paths=7,
                policies=metrics,h5=h5,h6=h6)


def main():
    from src.scenario_engine.scenario_analysis import benjamini_hochberg
    OUT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        records=[]
        for style in SCALES:
            records.append(evaluate(style))
            print(style,"completado",flush=True)
    tests=[(row,key) for result in records for family in ("level1","h6")
           for row in result[family].values() for key in ("loss_p","return_p")]
    adjusted=benjamini_hochberg([row[key] for row,key in tests])
    for (row,key),q in zip(tests,adjusted):
        row[key+"_fdr"]=float(q)
    for result in records:
        level1 = "Escenario + HMM" if all(y["passed"] for y in result["h5"].values()) else "Solo escenario"
        valid_level1 = all(result["level1"][level1+"/"+base][key] < .05 for base in POLICIES[:3]
                           for key in ("loss_p_fdr","return_p_fdr")) and result["policies"][level1]["dsr_p"] < .05
        result["level1_supported"] = bool(valid_level1)
        result["selected_policy"] = level1 if valid_level1 else min(POLICIES[:3],key=lambda b:result["policies"][b]["log_loss"])
        result["gate_supported"]=bool(valid_level1 and all(row["loss_p_fdr"]<.05 and row["return_p_fdr"]<.05
                                          for row in result["h6"].values()) and
                                      result["policies"]["Red neuronal"]["dsr_p"]<.05)
        if result["gate_supported"]:
            result["selected_policy"]="Red neuronal"
    path=OUT/"summary.json"
    path.with_suffix(".tmp").write_text(json.dumps(records,indent=2,allow_nan=False),encoding="utf8")
    path.with_suffix(".tmp").replace(path)


if __name__=="__main__":
    main()
