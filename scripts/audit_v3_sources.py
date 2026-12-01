"""Audit the local futures candles and funding without modifying observations."""
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_engine.validators.multiscale_validator import MultiscaleQualityValidator


def main():
    raw = ROOT / "data/raw"
    out = ROOT / "reports/validation"
    validator = MultiscaleQualityValidator()
    rows = []
    exclusions = []
    timeframes = ("15m", "1h", "4h", "1d", "3d", "1w")
    cross_pairs = (("15m", "1h"), ("1h", "4h"), ("4h", "1d"), ("1d", "3d"), ("1d", "1w"))
    for path in sorted((raw / "futures/1d").glob("*.parquet")):
        symbol = path.stem
        series = {}
        rows_by_tf = {}
        for tf in timeframes:
            frame = pd.read_parquet(raw / "futures" / tf / path.name,
                                    columns=["date", "open", "high", "low", "close", "volume"])
            row = validator.validate_series(symbol, frame, tf)
            for stamp in row.pop("mismatch_dates", []):
                exclusions.append({"symbol": symbol, "timeframe": tf, "date": stamp})
            rows.append(row)
            series[tf] = frame
            rows_by_tf[tf] = row
        for source_tf, target_tf in cross_pairs:
            result = validator.validate_cross_consistency(
                series[source_tf], series[target_tf], symbol,
                source_tf=source_tf, target_tf=target_tf,
            )
            target_row = rows_by_tf[target_tf]
            target_row.update({
                key: value for key, value in result.items()
                if key != "symbol" and key != "mismatch_dates"
            })
            if result.get("cross_consistency") not in ("PASS", "INSUFFICIENT_COMMON_BARS"):
                target_row["status"] = "WARNING"
            for stamp in result.get("mismatch_dates", []):
                exclusions.append({"symbol": symbol, "timeframe": target_tf, "date": stamp})
    quarantine = pd.DataFrame(exclusions, columns=["symbol", "timeframe", "date"])
    quarantine = quarantine.drop_duplicates(["symbol", "timeframe", "date"])
    quarantined_counts = quarantine.groupby(["symbol", "timeframe"]).size()
    for row in rows:
        row["quarantined_bars"] = int(
            quarantined_counts.get((row["symbol"], row["timeframe"]), 0)
        )
    pd.DataFrame(rows).to_csv(out / "audit_v3.csv", index=False)
    quarantine.to_csv(out / "quarantine_v3.csv", index=False)


if __name__ == "__main__":
    main()
