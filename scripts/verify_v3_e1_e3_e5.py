"""Verify the published E1, E3 and E5 artifacts and write a machine-readable closure report."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT/"reports/validation"
MICRO = ROOT/"data/processed/v3_microstructure"


def check_data(symbols):
    manifest = json.loads((MICRO/"manifest.json").read_text(encoding="utf8"))
    quality = pd.read_csv(REPORT/"audit_v3.csv").set_index(["symbol","timeframe"])
    quarantine = pd.read_csv(REPORT/"quarantine_v3.csv")
    expected = pd.MultiIndex.from_product([symbols,["15m","1h","4h","1d","3d","1w"]])
    assert quality.index.is_unique and set(quality.index)==set(expected)
    assert not quarantine.duplicated(["symbol","timeframe","date"]).any()
    quarantined = quarantine.groupby(["symbol","timeframe"]).size()
    assert quality.quarantined_bars.fillna(0).eq(
        quarantined.reindex(quality.index,fill_value=0)
    ).all()
    warning_causes = (
        quality.misaligned_bars.gt(0)
        | quality.mismatched_bars.fillna(0).gt(0)
        | quality[
            ["duplicates","out_of_order_bars","missing_bars_in_grid","nan_values",
             "non_positive_prices","invalid_high_low","negative_volume"]
        ].fillna(0).gt(0).any(axis=1)
    )
    assert quality.status.eq(np.where(warning_causes,"WARNING","PASS")).all()
    assert quality.missing_bars_in_grid.fillna(0).eq(0).all()
    proxy = pd.read_parquet(MICRO/"spread_proxy.parquet")
    assert proxy.symbol.nunique()==len(symbols) and not proxy.duplicated(["symbol","available_at"]).any()
    assert np.isfinite(proxy.bid_ask_spread_bps).all() and proxy.bid_ask_spread_bps.ge(0).all()
    profile = proxy.groupby(["symbol",proxy.available_at.dt.hour.rename("hour_utc")]).bid_ask_spread_bps.agg(["size","median"])
    profile["half_spread_bps"] = profile["median"]/2
    profile.to_csv(MICRO/"spread_by_hour.csv")
    assert set(manifest_row["symbol"] for manifest_row in manifest["funding"]) == set(symbols)
    funding = 0
    for symbol in symbols:
        settlements=pd.read_parquet(MICRO/f"{symbol}_funding.parquet")
        assert len(settlements) and settlements.date.is_unique and settlements.date.is_monotonic_increasing
        assert np.isfinite(settlements.funding_rate).all()
        funding += len(settlements)
    return dict(series=len(quality),symbols=len(symbols),quarantined=len(quarantine),
                warnings=int(quality.status.eq("WARNING").sum()),funding_observations=funding,
                spread_rows=len(proxy),spread_k=manifest["spread_k"],check_mae_bps=manifest["check_mae_bps"])


def check_replay(style,step,symbols):
    path=ROOT/f"data/episodes/causal_v3/v3_episodes_{style}.parquet"
    data=pd.read_parquet(path)
    assert set(data.symbol)==set(symbols) and data.episode_id.is_unique
    trades=data.dropna(subset=["entry_date"])
    assert len(trades) and trades.exit_date.notna().all()
    decision_interval = {
        "1h":pd.Timedelta(hours=1),"4h":pd.Timedelta(hours=4),
        "1d":pd.Timedelta(days=1),"3d":pd.Timedelta(days=3),
        "1w":pd.Timedelta(days=7),
    }[step]
    assert trades.entry_date.ge(trades.decision_date+decision_interval).all()
    assert trades.exit_date.ge(trades.entry_date).all()
    assert np.allclose(trades.net_return,trades.gross_return-trades.total_cost_pct)
    assert np.allclose(trades.episode_return_R_net,trades.episode_return_R_gross-trades.cost_in_R)
    for sym,group in trades.groupby("symbol"):
        tf={"1h":"15m","4h":"1h","1d":"4h","3d":"4h","1w":"4h"}[step]
        bars=pd.read_parquet(ROOT/f"data/raw/futures/{tf}/{sym}.parquet",columns=["date","open"]).set_index("date")
        assert np.allclose(group.entry_price,bars.open.reindex(group.entry_date),rtol=1e-12,atol=0)
    return dict(style=style,episodes=len(data),executed=len(trades),symbols=len(symbols),
                states=data.outcome_status.value_counts().to_dict(),funding_events=int(trades.funding_payments_count.sum()),
                estimated_funding_events=int(trades.funding_estimated_count.sum()))


def main():
    symbols=sorted(p.stem for p in (ROOT/"data/raw/futures/1h").glob("*.parquet"))
    assert len(symbols)==25
    e1=check_data(symbols)
    e3=[check_replay(style,step,symbols) for style,step in [
        ("tactical","1h"),("swing_short","4h"),("swing_positional","1d"),
        ("swing_3d","3d"),("swing_7d","1w")]]
    e5=json.loads((ROOT/"experiments/v3/representation/scenario_recheck/summary.json").read_text(encoding="utf8"))
    assert len(e5["styles"])==5 and all(r["eligible"] and r["mean_ari"]>=.70 and r["test_ari"]>=.70 for r in e5["styles"])
    assert e5["regimes_reproducible"]
    run = REPORT/(REPORT/"integrated_current.txt").read_text().strip()
    ledger = pd.read_parquet(run/"trades.parquet")
    equity = pd.read_parquet(run/"equity.parquet")
    assert np.isclose(10000 + ledger.pnl.sum(),equity.equity.iloc[-1])
    assert equity.positions.between(0,3).all() and equity.positions.iloc[-1] == 0
    portfolio = dict(run=run.name,trades=len(ledger),final_equity=float(equity.equity.iloc[-1]))
    (REPORT/"closure_e1_e3_e5.json").write_text(json.dumps(dict(E1=e1,E3=e3,portfolio=portfolio,E5=e5),indent=2),encoding="utf8")
    print(e1,e3,flush=True)


if __name__=="__main__":
    main()
