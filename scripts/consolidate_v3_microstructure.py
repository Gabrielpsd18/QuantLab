"""Consolidate observed Binance USD-M settlements and calibrate an OHLCV spread proxy."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import json
import pandas as pd
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
OUT = ROOT / "data/processed/v3_microstructure"
SOURCE = "https://data.binance.vision/data/futures/um"


def archive(url):
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=.5,
                      status_forcelist=[429, 500, 502, 503, 504])))
        response = session.get(url, timeout=90)
        if response.status_code == 404:
            return None
        response.raise_for_status()
        with ZipFile(BytesIO(response.content)) as zipped:
            return pd.read_csv(zipped.open(zipped.namelist()[0]))


def consolidate(symbol):
    dest = OUT / f"{symbol}_funding.parquet"
    prices = pd.read_parquet(RAW/"futures/1h"/f"{symbol}.parquet", columns=["date"]).date
    pieces = []
    for month in pd.period_range(prices.min().strftime("%Y-%m"), prices.max().strftime("%Y-%m"), freq="M"):
        table = archive(f"{SOURCE}/monthly/fundingRate/{symbol}/{symbol}-fundingRate-{month}.zip")
        if table is not None:
            pieces.append(pd.DataFrame({"date":pd.to_datetime(table.calc_time, unit="ms", utc=True),
                                        "funding_rate":table.last_funding_rate}))
    for path in [RAW/"funding"/f"{symbol}_funding.csv", RAW/"funding/reserved_2025"/f"{symbol}.csv"]:
        if path.is_file():
            local = pd.read_csv(path)
            local["date"] = pd.to_datetime(local.date, format="mixed", utc=True)
            pieces.append(local[["date","funding_rate"]])
    data = pd.concat(pieces, ignore_index=True)
    slots = data.date.dt.round("min")
    if (data.date-slots).abs().max() > pd.Timedelta(seconds=30) or not np.isfinite(data.funding_rate).all():
        raise ValueError(f"Invalid settlements: {symbol}")
    data = data.assign(date=slots).drop_duplicates("date").sort_values("date")
    tmp = dest.with_suffix(".tmp")
    data.to_parquet(tmp,index=False)
    tmp.replace(dest)
    return {"symbol":symbol, "observations":len(data),"first":str(data.date.min()),"last":str(data.date.max())}


def spread_sample(symbol, day):
    table = archive(f"{SOURCE}/daily/bookTicker/{symbol}/{symbol}-bookTicker-{day}.zip")
    if table is None:
        raise FileNotFoundError(f"bookTicker {symbol} {day}")
    table.columns = [c.strip().lower().replace(" ", "_") for c in table]
    bid, ask = table.best_bid_price, table.best_ask_price
    good = (bid>0) & (ask>=bid)
    mid = (ask+bid)/2
    quotes = pd.DataFrame({"date":pd.to_datetime(table.transaction_time,unit="ms",utc=True).dt.floor("15min"),
                           "observed_bps":10000*(ask-bid)/mid}).loc[good].groupby("date").median()
    bars = pd.read_parquet(RAW/"futures/15m"/f"{symbol}.parquet",columns=["date","high","low","close"]).set_index("date")
    ranges = (10000*(bars.high-bars.low)/bars.close).rename("range_bps")
    return quotes.join(ranges).dropna().assign(symbol=symbol)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    symbols = sorted(p.stem for p in (RAW/"futures/1h").glob("*.parquet"))
    # Development and check use disjoint days and non-reserved contracts.
    sample = pd.concat([spread_sample(sym, day) for day in ["2023-06-01","2023-06-08"]
                        for sym in ["LINKUSDT","ADAUSDT","LTCUSDT"]]).reset_index()
    fit = sample.date.dt.day.eq(1) & sample.range_bps.gt(0)
    k = float((sample.loc[fit,"observed_bps"]/sample.loc[fit,"range_bps"]).median())
    sample["estimated_bps"] = k*sample.range_bps
    check = sample[sample.date.dt.day.eq(8)]
    sample.to_parquet(OUT/"spread_calibration.parquet",index=False)
    estimates = []
    for sym in symbols:
        bars = pd.read_parquet(RAW/"futures/15m"/f"{sym}.parquet",columns=["date","high","low","close"])
        # A bar's range becomes known only on close; publish after calibration.
        end = bars.date + pd.Timedelta(minutes=15)
        estimates.append(pd.DataFrame({"available_at":end,"symbol":sym,
            "bid_ask_spread_bps":k*10000*(bars.high-bars.low)/bars.close}).loc[end.ge("2023-06-02")])
    pd.concat(estimates,ignore_index=True).to_parquet(OUT/"spread_proxy.parquet",index=False)
    with ThreadPoolExecutor(max_workers=8) as pool:
        funding=list(pool.map(consolidate,symbols))
    report=dict(source=SOURCE,spread_k=k,fit_bars=int(fit.sum()),check_bars=len(check),
                check_mae_bps=float((check.estimated_bps-check.observed_bps).abs().mean()),funding=funding)
    (OUT/"manifest.json").write_text(json.dumps(report,indent=2),encoding="utf8")

if __name__ == "__main__":
    main()
