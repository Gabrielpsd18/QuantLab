"""Repeat the original HGB/TCN/GRU benchmark on a wider, pre-2025 event sample.

Select dates using signal identities only, never wins/losses. Replay original
plans from executable opens. Preserve the delivered benchmark as a reference.
"""
from pathlib import Path
import argparse
import sys
import tempfile

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.compare_specialist_architectures_v3 import run_comparison, STYLE_CONFIG as SEQUENCES
from src.data_engine.reserved_assets import load_reserved_assets
from src.experts import EXPERT_CLASSES
from src.simulator.v3_episode_generator import V3EpisodeGenerator, STYLE_CONFIG

OUT = ROOT / "experiments/v3/specialists/sequence_recheck"
END = pd.Timestamp("2025-01-01", tz="UTC")


def replay(style, directory):
    config = STYLE_CONFIG[style]
    tf = config["decision_tf"]
    lower = {
        "swing_short":"15m", "swing_positional":"1h", "tactical":None,
        "swing_3d":"1h", "swing_7d":"1h",
    }[style]
    path = ROOT/f"data/episodes/causal_v3/v3_episodes_{style}.parquet"
    signals = pd.read_parquet(path, columns=["symbol","expert_name","decision_date"])
    signals = signals.loc[(~signals.symbol.isin(load_reserved_assets())) &
                          signals.decision_date.ge("2022") & signals.decision_date.lt(END)]
    rng = np.random.default_rng(42)
    generator = V3EpisodeGenerator()
    features, episodes = [], []
    columns = {"date","symbol","open","high","low","close","atr_relative","dist_to_sma_20"}
    for cls in EXPERT_CLASSES:
        columns.update(cls().get_confirmation_feature_names())
    for symbol, group in signals.groupby("symbol"):
        dates = []
        for _, subset in group.groupby(["expert_name",group.decision_date.dt.year]):
            unique = subset.decision_date.drop_duplicates().sort_values()
            dates.extend(unique.iloc[rng.choice(len(unique),min(24,len(unique)),replace=False)])
        frame = pd.read_parquet(ROOT/f"data/features/crypto/features_{tf}.parquet",columns=sorted(columns),
                                filters=[("symbol","=",symbol),("date","<",END)])
        frame = frame.sort_values("date").reset_index(drop=True)
        raw = ROOT/"data/raw/futures"
        def bars(scale):
            return pd.read_parquet(raw/scale/f"{symbol}.parquet",columns=["date","open","high","low","close"],
                                   filters=[("date","<",END),("date",">=",signals.decision_date.min())])
        funding = pd.read_csv(ROOT/f"data/raw/funding/{symbol}_funding.csv")
        funding["date"] = pd.to_datetime(funding.date,format="mixed",utc=True).dt.round("s")
        result = generator.generate_episodes_for_series(symbol,frame,management_df=bars(config["management_tf"]),
                  lower_tf_df=bars(lower) if lower else None, funding_df=funding,style=style,
                  decision_dates=pd.DatetimeIndex(dates))
        if result.empty:
            continue
        result = result[result.exit_date.lt(END)]
        episodes.append(result)
        ends = np.flatnonzero(frame.date.isin(result.decision_date))
        window = SEQUENCES[style]["window_size"]
        indices = np.unique((ends[:,None]-np.arange(window)).clip(min=0))
        features.append(frame.iloc[indices])
    pd.concat(features).to_parquet(directory/f"features_{tf}.parquet",index=False)
    pd.concat(episodes).to_parquet(directory/f"v3_episodes_{style}.parquet",index=False)


def main():
    parser = argparse.ArgumentParser(description="Repite el benchmark causal de modelos secuenciales V3.")
    parser.add_argument(
        "--style",
        action="append",
        choices=list(STYLE_CONFIG),
        dest="styles",
        help="Estilo a reevaluar; puede repetirse. Por defecto procesa todos.",
    )
    args = parser.parse_args()
    styles = args.styles or list(STYLE_CONFIG)
    if len(set(styles)) != len(styles):
        parser.error("--style no se puede repetir con valores duplicados.")

    torch.set_num_threads(2)
    OUT.mkdir(parents=True,exist_ok=True)
    for style in styles:
        with tempfile.TemporaryDirectory(dir=OUT) as tmp, threadpool_limits(limits=2):
            directory = Path(tmp)
            replay(style,directory)
            print(f"{style}: replay causal listo",flush=True)
            run_comparison(style,directory,directory,OUT,42)
            print(f"{style}: benchmark terminado",flush=True)


if __name__ == "__main__":
    main()

