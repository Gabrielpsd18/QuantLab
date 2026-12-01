"""Populate the reserved replay from the official Binance monthly funding archives."""
import io
from pathlib import Path
import sys
import zipfile
import hashlib
import os
import tempfile

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_engine.reserved_assets import load_reserved_assets


def main():
    dest = ROOT / "data/raw/funding/reserved_2025"
    dest.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        for symbol in load_reserved_assets():
            months = []
            for month in range(1, 13):
                name = f"{symbol}-fundingRate-2025-{month:02}.zip"
                url = f"https://data.binance.vision/data/futures/um/monthly/fundingRate/{symbol}/{name}"
                archive = session.get(url, timeout=30)
                archive.raise_for_status()
                checksum = session.get(url+".CHECKSUM", timeout=30)
                checksum.raise_for_status()
                if hashlib.sha256(archive.content).hexdigest() != checksum.text.split()[0]:
                    raise ValueError(f"Checksum incorrecto: {name}")
                with zipfile.ZipFile(io.BytesIO(archive.content)) as z:
                    with z.open(name[:-4]+".csv") as f:
                        raw = pd.read_csv(f)
                stamp = pd.to_datetime(raw.calc_time, unit="ms", utc=True)
                if not ((stamp.dt.year == 2025) & (stamp.dt.month == month)).all():
                    raise ValueError(f"Fecha fuera del archivo {name}")
                rates = pd.to_numeric(raw.last_funding_rate, errors="raise")
                if not np.isfinite(rates).all() or rates.empty:
                    raise ValueError(f"Funding inválido en {name}")
                months.append(pd.DataFrame({"date":stamp, "funding_rate":rates, "symbol":symbol,
                                            "interval_hours":raw.funding_interval_hours}))
            data = pd.concat(months).sort_values("date")
            if data.date.duplicated().any():
                raise ValueError(f"Funding duplicado: {symbol}")
            with tempfile.NamedTemporaryFile(dir=dest,delete=False,suffix=".csv",mode="w",newline="") as temp:
                data.to_csv(temp,index=False)
            os.replace(temp.name,dest/f"{symbol}.csv")
            print(f"{symbol}: {len(data)} liquidaciones verificadas",flush=True)


if __name__ == "__main__":
    main()

