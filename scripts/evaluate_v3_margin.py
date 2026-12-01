"""Historical risk overlay on the published 2025 signals. No model is refitted."""
import json
import os
from pathlib import Path
import sys
import tempfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.meta_model.research_v3 import COST, OUT, SCALES
from src.risk.portfolio_risk_manager import PortfolioRiskManager
from src.data_engine.reserved_assets import load_reserved_assets

STYLE = {
    "tactical":"tactico", "swing_short":"swing_corto",
    "swing_positional":"posicional", "swing_3d":"swing_3d",
    "swing_7d":"swing_7d",
}


def historical_inputs(forecasts):
    clock = pd.date_range("2025","2026",freq="h",tz="UTC")
    bars, funding, quarters = {}, {}, {}
    for sym in load_reserved_assets():
        bars[sym] = pd.read_parquet(ROOT/f"data/raw/futures/1h/{sym}.parquet",
            columns=["date","open","high","low","close"]).set_index("date").sort_index()
        quarters[sym] = pd.read_parquet(ROOT/f"data/raw/futures/15m/{sym}.parquet",
            columns=["date","open","high","low","close"],filters=[("date",">=",clock[0]),("date","<",clock[-1])]
            ).set_index("date").sort_index()
        rates = pd.read_csv(ROOT/f"data/raw/funding/reserved_2025/{sym}.csv")
        stamps = pd.to_datetime(rates.date,utc=True,format="mixed")
        if ((stamps-stamps.dt.round("h")).abs()>pd.Timedelta(minutes=1)).any() or stamps.dt.round("h").duplicated().any():
            raise ValueError(f"Funding ambiguo de {sym}")
        funding[sym] = pd.Series(rates.funding_rate.to_numpy(),index=stamps.dt.round("h")).sort_index()
    daily = pd.DataFrame({sym:g.close.resample("D").last() for sym,g in bars.items()}).pct_change(fill_method=None)
    corr = daily.rolling(20,min_periods=20).corr(daily.BTCUSDT).shift(1)
    rows = []
    for style,group in forecasts.groupby("style"):
        feat = pd.read_parquet(ROOT/f"data/features/crypto/features_{SCALES[style]}.parquet",
            columns=["symbol","date","atr_relative"],filters=[("symbol","in",list(bars)),("date",">=",clock[0]),("date","<",clock[-1])])
        rows.append(group.merge(feat,on=["symbol","date"],how="left",validate="many_to_one"))
    return pd.concat(rows),clock,{sym:g.reindex(clock) for sym,g in bars.items()},funding,corr,quarters


def adverse_exit(direction,bar,stop,target,liq):
    sign = 1 if direction=="largo" else -1
    opening = bar.open*sign
    worst,best = (bar.low,bar.high) if sign==1 else (-bar.high,-bar.low)
    if opening<=liq*sign:
        return "Liquidación",bar.open
    if opening<=stop*sign:
        return "Stop",bar.open
    if opening>=target*sign:
        return "Objetivo",bar.open
    if worst<=liq*sign:
        return "Liquidación",liq
    if worst<=stop*sign:
        return "Stop",stop
    if best>=target*sign:
        return "Objetivo",target
    return None,None


def simulate(predictions,clock,bars,funding,corr,quarters):
    manager = PortfolioRiskManager()
    active = manager.open_positions
    details,records,curve = {},[],[]
    candidates = predictions[predictions.eligible].sort_values(["entry_date","edge","symbol","style"],
                          ascending=[True,False,True,True])
    by_time = dict(tuple(candidates.groupby("entry_date")))
    week,opened = None,0
    def close(sym,price,date,reason):
        pos = active[sym]
        state = details.pop(sym)
        fees = (pos.entry_price+price)*pos.units*COST/2
        result = manager.close_position(sym,price,date,reason,fees)
        records.append(dict(**state, symbol=sym,entry_date=pos.entry_date,exit_date=date,exit_reason=reason,
                            exit_price=price,pnl=result["net_pnl_usd"],funding=pos.accrued_funding_usd,fees=fees))
    for t in clock:
        if t.isocalendar()[:2]!=week:
            week,opened=t.isocalendar()[:2],0
        current = {}
        def bar_for(sym):
            if sym not in current:
                bar = bars[sym].loc[t]
                if not np.isfinite(bar).all() or bar.low<=0 or not bar.low<=min(bar.open,bar.close)<=max(bar.open,bar.close)<=bar.high:
                    raise ValueError(f"Vela incompleta {sym} {t}")
                current[sym] = bar
            return current[sym]
        for sym,pos in list(active.items()):
            bar = bar_for(sym)
            sign = 1 if pos.direction=="largo" else -1
            rate = funding[sym].get(t)
            if pd.notna(rate):
                pos.accrued_funding_usd += sign*pos.units*bar.open*rate
            elif t.hour%8==0:
                details[sym]["missing"] += 1
            if sign*(bar.open-pos.liquidation_price)<=0:
                close(sym,bar.open,t,"Liquidación")
            elif t==details[sym]["planned_exit"]:
                close(sym,bar.open,t,"Horizonte")
        manager.mark_to_market({s:bar_for(s).open for s in active})
        day_corr = corr.loc[t.normalize()].fillna(1.)
        for sym,pos in active.items():
            pos.btc_correlation = day_corr[sym]
        if t in by_time:
            for r in by_time[t].itertuples():
                if opened>=3 or len(active)>=3 or r.symbol in active:
                    continue
                price = bar_for(r.symbol).open
                if not np.isclose(price,r.entry) or not np.isfinite(r.atr_relative):
                    raise ValueError(f"Entrada incoherente {r.symbol} {t}")
                stop_dist = max(.015,1.5*r.atr_relative)
                direction = "largo" if r.sign==1 else "corto"
                history = funding[r.symbol].loc[:t]
                spec = manager.evaluate_and_size_position(r.symbol,direction,STYLE[r.style],price,
                    price*(1-r.sign*stop_dist),price*(1+2*r.sign*stop_dist),day_corr[r.symbol],
                    (r.exit_date-t).total_seconds()/3600,history.iloc[-1] if len(history) else .0001)
                if not spec.is_admissible:
                    continue
                equity = manager.current_equity
                marked = {s:p.units*bar_for(s).open for s,p in active.items()}
                gross = sum(marked.values())
                linked = sum(v for s,v in marked.items() if day_corr[s]>.70)
                margin = sum(p.isolated_margin_usd for p in active.values())
                size = min(spec.notional_usd,equity*.10,equity-gross,(equity-margin)*spec.leverage,
                           equity*.40-linked if day_corr[r.symbol]>.70 else equity)
                if size<=0:
                    continue
                spec.position_units,spec.notional_usd,spec.isolated_margin_usd = size/price,size,size/spec.leverage
                manager.open_position(r.symbol,spec,t,day_corr[r.symbol])
                details[r.symbol] = dict(style=r.style,planned_exit=r.exit_date,entry=price,notional=size,
                    margin=spec.isolated_margin_usd,leverage=spec.leverage,stop=spec.stop_price,target=spec.target_price,
                    liquidation=spec.liquidation_price,correlation=day_corr[r.symbol],missing=0,
                    asset_pct=size/equity,gross_pct=(gross+size)/equity,
                    btc_pct=(linked+(size if day_corr[r.symbol]>.70 else 0))/equity)
                opened += 1
        gross = sum(p.units*bar_for(s).open for s,p in active.items())
        linked = sum(p.units*bar_for(s).open for s,p in active.items() if day_corr[s]>.70)
        margin = sum(p.isolated_margin_usd for p in active.values())
        equity = manager.current_equity - sum(p.units*p.entry_price*COST/2 for p in active.values())
        curve.append((t,equity,len(active),gross,linked,margin))
        for sym,pos in list(active.items()):
            grid = pd.date_range(t,periods=4,freq="15min")
            sub = quarters[sym].reindex(grid)
            if sub.isna().any().any():
                raise ValueError(f"Faltan velas de gestión {sym} {t}")
            for bar in sub.itertuples():
                reason,price = adverse_exit(pos.direction,bar,pos.stop_price,pos.target_price,pos.liquidation_price)
                if reason:
                    close(sym,price,bar.Index+pd.Timedelta(minutes=15),reason)
                    break
    trades = pd.DataFrame(records,columns=["symbol","style","entry_date","exit_date","planned_exit","exit_reason",
        "entry","notional","margin","leverage","stop","target","liquidation","correlation","asset_pct","btc_pct",
        "gross_pct","missing","fees","funding","pnl","exit_price"])
    eq = pd.DataFrame(curve,columns=["date","equity","positions","gross","btc","margin"])
    if active or not np.isclose(eq.equity.iloc[-1],10000+trades.pnl.sum()):
        raise ValueError("El patrimonio y el libro no concilian.")
    return eq,trades


def main():
    source = (OUT/"integrated_current.txt").read_text().strip()
    data,clock,bars,rates,corr,quarters = historical_inputs(pd.read_parquet(OUT/source/"forecasts.parquet"))
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        dest = Path(tmp)
        report = {"source":source}
        for prefix,policy in [("","eligible"),("control_","signal")]:
            eq,tr = simulate(data.assign(eligible=data[policy]),clock,bars,rates,corr,quarters)
            eq.to_parquet(dest/f"{prefix}equity.parquet",index=False)
            tr.to_parquet(dest/f"{prefix}trades.parquet",index=False)
            report[policy] = dict(trades=len(tr),final=float(eq.equity.iloc[-1]),
                liquidations=int(tr.exit_reason.eq("Liquidación").sum()),missing_funding=int(tr.missing.sum()),
                admission_breaches=int(((tr.asset_pct>.10000001)|(tr.btc_pct>.40000001)|(tr.gross_pct>1.00000001)).sum()),
                max_margin=float(eq.margin.max()),max_drawdown=float((1-eq.equity/eq.equity.cummax()).max()))
        (dest/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
        run = "margin_"+pd.Timestamp.now("UTC").strftime("%Y%m%dT%H%M%S%f")
        dest.rename(OUT/run)
    with tempfile.NamedTemporaryFile(dir=OUT,mode="w",delete=False) as f:
        f.write(run)
    os.replace(f.name,OUT/"margin_current.txt")
    print(report)


if __name__=="__main__":
    main()
