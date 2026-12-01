"""Matched execution experiments H2, H4 and H8 on development contracts only."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_engine.reserved_assets import load_reserved_assets
from src.experts import EXPERT_CLASSES
from src.simulator.v3_episode_generator import STYLE_CONFIG, V3EpisodeGenerator

OUT = ROOT / "reports/validation/e8"
PROTOCOL = json.loads((ROOT/"config/validation_e8_v3.json").read_text(encoding="utf8"))
END = pd.Timestamp("2025", tz="UTC")
R = "episode_return_R_net"


def comparison(frame, selected, confidence):
    """Re-sample paired calendar blocks, preserving the observed counts per policy."""
    frame = frame.copy()
    frame["selected"] = np.asarray(selected)
    frame["month"] = frame.decision_date.dt.strftime("%Y-%m")
    def stats(values):
        gains, losses = values.clip(lower=0).sum(), -values.clip(upper=0).sum()
        return dict(n=len(values), mean=float(values.mean()) if len(values) else None,
                    hit=float(values.gt(0).mean()) if len(values) else None,
                    profit_factor=float(gains/losses) if losses else None)
    base, chosen = stats(frame[R]), stats(frame.loc[frame.selected, R])
    result = dict(control=base, selected=chosen, months=frame.month.nunique(), ci=None, p=None)
    if not chosen["n"] or result["months"] < 2:
        return result
    def blocks(values):
        data = frame.assign(value=values, kept=np.where(frame.selected, values, 0.))
        return data.groupby("month").agg(total=("value","sum"), n=("value","size"),
                                         kept=("kept","sum"), used=("selected","sum")).to_numpy()
    rng = np.random.default_rng(PROTOCOL["seed"])
    totals = blocks(frame[R])
    sample = rng.integers(len(totals), size=(PROTOCOL["bootstrap_draws"],len(totals)))
    def differences(array):
        total, n, kept, used = array[sample].sum(axis=1).T
        valid = used > 0
        return kept[valid]/used[valid] - total[valid]/n[valid]
    diff = differences(totals)
    alpha = (1-confidence)/2
    result.update(delta=chosen["mean"]-base["mean"], ci=np.quantile(diff,[alpha,1-alpha]).tolist(),
                  p=float((1+(diff<=0).sum())/(1+len(diff))))
    shuffled = frame.groupby("month")[R].transform(lambda s: rng.permutation(s))
    result["shuffled_ci"] = np.quantile(differences(blocks(shuffled)), [alpha,1-alpha]).tolist()
    return result


def read_bars(path, columns=None, start=None, end=END, extra=()):
    filters = [("date","<",end), *extra]
    if start is not None:
        filters.append(("date",">=",start))
    return pd.read_parquet(path, columns=columns, filters=filters)


def counterfactual(style, episodes):
    cfg = STYLE_CONFIG[style]
    generator = V3EpisodeGenerator()
    experts = {cls().name:cls(horizon_days=max(1,int(cfg["horizon_hours"]/24)),version="V1") for cls in EXPERT_CLASSES}
    cols = {"symbol","date","open","high","low","close"}
    for expert in experts.values():
        cols.update(expert.get_confirmation_feature_names())
    lower_tf = {
        "tactical":None, "swing_short":"15m", "swing_positional":"1h",
        "swing_3d":"1h", "swing_7d":"1h",
    }[style]
    keys = ["symbol","decision_date","expert_name","direction"]
    output = []
    for sym, group in episodes.groupby("symbol"):
        dates = group.decision_date.drop_duplicates().sort_values()
        months = dates.dt.strftime("%Y-%m")
        dates = pd.DatetimeIndex(pd.concat([s.sample(min(len(s),PROTOCOL["h2_decisions_per_asset_month"]),
                                           random_state=42) for _,s in dates.groupby(months)]))
        start = dates.min()
        feat = read_bars(ROOT/f"data/features/crypto/features_{cfg['decision_tf']}.parquet",
                         sorted(cols), start=start, extra=[("symbol","=",sym)])
        raw = ROOT/"data/raw/futures"
        ohlc = ["date","open","high","low","close"]
        management = read_bars(raw/cfg["management_tf"]/f"{sym}.parquet",ohlc,start)
        lower = read_bars(raw/lower_tf/f"{sym}.parquet",ohlc,start) if lower_tf else None
        funding_path = ROOT/f"data/processed/v3_microstructure/{sym}_funding.parquet"
        funding = read_bars(funding_path,start=start) if funding_path.exists() else None
        replay = generator.generate_episodes_for_series(sym,feat,style=style,management_df=management,
                   funding_df=funding,lower_tf_df=lower,decision_dates=dates,apply_filter=False)
        if replay.empty:
            continue
        pairs = replay.merge(group[keys+["filter_passed"]], on=keys, suffixes=("_replay",""),validate="one_to_one")
        features = feat.set_index("date")
        for row in pairs.itertuples():
            plan = experts[row.expert_name].evaluate_playbook(features.loc[row.decision_date])
            stop, target = abs(plan["invalidacion"]), abs(plan["objetivo"])
            if (row.outcome_status in ("resolved","liquidated") and row.exit_date.year == row.decision_date.year
                    and plan["aplicabilidad"] > stop/(stop+target)):
                output.append((sym,row.decision_date,row.expert_name,row.filter_passed,row.episode_return_R_net))
    return pd.DataFrame(output,columns=["symbol","decision_date","expert_name","filter_passed",R])


def main():
    OUT.mkdir(exist_ok=True)
    results = {"H2":{}, "H4":{}, "H8":{}}
    excluded = load_reserved_assets()
    daily = read_bars(ROOT/"data/features/crypto/features_1d.parquet",["date","symbol","dist_to_sma_20"],
                      extra=[("symbol","not in",list(excluded))])
    daily["day"] = daily.date + pd.Timedelta(days=1)
    for style,cfg in STYLE_CONFIG.items():
        cols = ["symbol","decision_date","entry_date","exit_date","expert_name","direction",
                "outcome_status","filter_passed",R]
        ep = pd.read_parquet(ROOT/f"data/episodes/causal_v3/v3_episodes_{style}.parquet",columns=cols,
            filters=[("symbol","not in",list(excluded)),("decision_date",">=",pd.Timestamp("2021",tz="UTC")),
                     ("decision_date","<",END)])
        # Exclude decisions whose entire possible management horizon is not inside the fold.
        limit = ep.decision_date + pd.Timedelta(hours=cfg["decision_interval_hours"]+cfg["horizon_hours"])
        ep = ep[limit.dt.year.eq(ep.decision_date.dt.year)]
        paired = counterfactual(style,ep[ep.decision_date.dt.year.ge(2023)])
        results["H2"][style] = comparison(paired,paired.filter_passed,.90)
        paired.to_parquet(OUT/f"h2_{style}.parquet",index=False)
        resolved = ep[ep.outcome_status.isin(["resolved","liquidated"])].copy()
        resolved["day"] = resolved.entry_date.dt.normalize()
        resolved = resolved.merge(daily[["symbol","day","dist_to_sma_20"]],on=["symbol","day"]).dropna()
        if style=="swing_short":
            agree = (resolved.direction.eq("largo") & resolved.dist_to_sma_20.gt(0)) | (
                    resolved.direction.eq("corto") & resolved.dist_to_sma_20.lt(0))
            results["H8"] = comparison(resolved,agree,.80)
        if style=="tactical":
            resolved["regime"] = np.sign(resolved.dist_to_sma_20)
            resolved["peak"] = resolved.entry_date.dt.hour.isin([16,17])
            resolved["month"] = resolved.entry_date.dt.strftime("%Y-%m")
            groups = ["symbol","expert_name","direction","regime","month"]
            means = resolved.groupby(groups+["peak"])[R].mean().unstack().dropna()
            delta = (means[True]-means[False]).groupby(level="month").mean()
            for year,months in delta.groupby(delta.index.str[:4]):
                rng = np.random.default_rng(42)
                draws = rng.choice(months,(999,len(months))).mean(axis=1)
                results["H4"][year] = dict(months=len(months),delta=float(months.mean()),
                    ci=np.quantile(draws,[.05,.95]).tolist(),
                    p=float(min(1.,2*(1+min((draws<=0).sum(),(draws>=0).sum()))/(1+len(draws)))))
        print("Replay completo", style,flush=True)
    (OUT/"execution.json").write_text(json.dumps(results,indent=2,allow_nan=False),encoding="utf8")


if __name__=="__main__":
    main()
