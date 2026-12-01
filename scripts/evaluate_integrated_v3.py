"""Build the local reports consumed by the Streamlit V3 research workspace."""
from pathlib import Path
import sys
import json
import os
import tempfile
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.meta_model.research_v3 import COST, OUT, SCALES, evaluate_style
from src.validation.confirmation_v3 import confirm
from src.validation.metrics_v3 import compute_trading_performance_metrics
from src.data_engine.reserved_assets import load_reserved_assets


def portfolio(predictions):
    clock = pd.date_range("2025-01-01", "2026-01-01", freq="h", tz="UTC")
    prices, funding = {}, {}
    for sym in load_reserved_assets():
        bars = pd.read_parquet(ROOT / f"data/raw/futures/1h/{sym}.parquet", columns=["date","open"])
        prices[sym] = bars.set_index("date").open.reindex(clock)
        path = ROOT / f"data/raw/funding/{sym}_funding.csv"
        archived = path.parent/"reserved_2025"/f"{sym}.csv"
        if archived.exists():
            path = archived
        rates = pd.Series(dtype=float)
        if path.exists():
            observed = pd.read_csv(path)
            dates = pd.to_datetime(observed.date,utc=True,format="mixed")
            # Binance settlement stamps may lag the nominal hour by milliseconds.
            slots = dates.dt.round("h")
            if ((dates-slots).abs() > pd.Timedelta(minutes=1)).any() or slots.duplicated().any():
                raise ValueError(f"Liquidaciones ambiguas para {sym}")
            rates = pd.Series(observed.funding_rate.to_numpy(),index=slots)
        funding[sym] = rates
    candidates = predictions[predictions.eligible].sort_values(["entry_date","edge","symbol","style"],
                                                                 ascending=[True,False,True,True])
    by_date = {t:g for t,g in candidates.groupby("entry_date")}
    cash = 10000.
    positions, trades, curve = {}, [], []
    week, opened = None, 0
    for t in clock:
        current_week = t.isocalendar()[:2]
        if week != current_week:
            week, opened = current_week, 0
        for sym, pos in list(positions.items()):
            rate = funding[sym].get(t)
            if pd.notna(rate):
                pos["funding"] += pos["units"] * prices[sym].at[t] * rate
            elif t.hour % 8 == 0:
                pos["missing"] += 1
            if t == pos["exit_date"]:
                pnl = pos["units"] * (pos["exit"]-pos["entry"]) - pos["notional"]*COST - pos["funding"]
                cash += pnl
                trades.append(dict(**pos, pnl=pnl))
                del positions[sym]
        occupied = sum(p["notional"] for p in positions.values())
        if t in by_date:
            for r in by_date[t].itertuples():
                if opened >= 3 or len(positions)>=3 or r.symbol in positions:
                    continue
                size = min(cash/3, cash-occupied)
                if size <= 0:
                    continue
                positions[r.symbol] = dict(symbol=r.symbol,style=r.style,entry_date=t,exit_date=r.exit_date,
                    entry=r.entry,exit=r.exit,units=size*r.sign/r.entry,notional=size,funding=0.,missing=0)
                opened += 1
                occupied += size
        equity = cash
        for sym, pos in positions.items():
            mark = prices[sym].at[t]
            if pd.isna(mark):
                raise ValueError(f"Falta precio de valoración {sym} {t}")
            equity += pos["units"]*(mark-pos["entry"]) - pos["notional"]*COST/2 - pos["funding"]
        curve.append((t,equity,len(positions)))
    if positions or not np.isclose(cash,10000.+sum(trade["pnl"] for trade in trades)):
        raise ValueError("El libro de operaciones no reconcilia con el equity de cierre")
    return pd.DataFrame(curve,columns=["date","equity","positions"]), pd.DataFrame(trades,
        columns=["symbol","style","entry_date","exit_date","entry","exit","units","notional","funding","missing","pnl"])


def main():
    rows, summaries, evidence = [], [], []
    with threadpool_limits(limits=2):
        for style in SCALES:
            predictions, summary, experts = evaluate_style(style)
            rows.append(predictions)
            summaries.append(summary)
            evidence.extend(experts)
            print(style, summary, flush=True)
    forecasts = pd.concat(rows, ignore_index=True)
    equity, trades = portfolio(forecasts)
    control_equity, control_trades = portfolio(forecasts.assign(eligible=forecasts.signal))
    daily = equity.set_index("date").equity.resample("D").last()
    metrics, dsr = compute_trading_performance_metrics(daily.diff().fillna(daily.iloc[0]-10000), n_trials=9)
    confirmation = confirm(ROOT,forecasts,summaries,evidence,load_reserved_assets(),
                           equity,trades,control_trades,dsr.deflated_p_value)
    reasons = confirmation["reasons"]
    report = dict(confirmation=confirmation,styles=summaries,experts=evidence,reasons=reasons,metrics=metrics,dsr=dsr.dsr,
                  missing_funding=int(trades.missing.sum()),trades=len(trades))
    # Publish a complete generation together; the viewer opens exactly one manifest.
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        dest = Path(tmp)
        equity.to_parquet(dest/"equity.parquet")
        trades.to_parquet(dest/"trades.parquet")
        control_equity.to_parquet(dest/"control_equity.parquet")
        control_trades.to_parquet(dest/"control_trades.parquet")
        forecasts.to_parquet(dest/"forecasts.parquet")
        (dest/"report.json").write_text(json.dumps(report, ensure_ascii=False,allow_nan=False,indent=2),encoding="utf-8")
        generation = "integrated_" + pd.Timestamp.now("UTC").strftime("%Y%m%dT%H%M%S%f")
        dest.rename(OUT/generation)
    with tempfile.NamedTemporaryFile(dir=OUT,delete=False,mode="w",encoding="utf-8") as f:
        f.write(generation)
    os.replace(f.name, OUT/"integrated_current.txt")


if __name__ == "__main__":
    main()
