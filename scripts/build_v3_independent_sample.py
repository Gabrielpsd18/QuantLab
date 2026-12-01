"""Build the non-overlapping E4 research sample from the causal event replay."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.simulator.cusum import compute_concurrency_and_uniqueness, sample_weights_by_uniqueness

STYLES = ("tactical","swing_short","swing_positional","swing_3d","swing_7d")
OUT = ROOT/"data/episodes/independent_v3"


def sample_group(group):
    # At the entry clock, admit a plan only after the prior position has closed.
    # Filtered plans never opened. Censored and liquidated positions occupy time too.
    group = group.dropna(subset=["entry_date"]).sort_values(["entry_date","episode_id"])
    keep = []
    last_exit = None
    for row in group.itertuples():
        if pd.isna(row.exit_date) or row.exit_date < row.entry_date:
            raise ValueError("Intervalo del replay inválido")
        if last_exit is None or row.entry_date > last_exit:
            keep.append(row.Index)
            last_exit = row.exit_date
    chosen = group.loc[keep].copy()
    intervals = list(zip(chosen.entry_date, chosen.exit_date))
    scores, mean = compute_concurrency_and_uniqueness(intervals)
    chosen["uniqueness_score"] = scores
    chosen["mean_dataset_uniqueness"] = mean
    chosen["sample_weight"] = sample_weights_by_uniqueness(scores)
    return chosen


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    summary = []
    for style in STYLES:
        data = pd.read_parquet(ROOT/f"data/episodes/causal_v3/v3_episodes_{style}.parquet")
        parts = [sample_group(group) for _,group in data.groupby(["symbol","expert_name"])]
        sample = pd.concat(parts,ignore_index=True)
        for name, original in data.groupby("expert_name"):
            before = original[original.outcome_status=="resolved"]
            after = sample[sample.expert_name==name]
            resolved = after[after.outcome_status=="resolved"]
            if not len(resolved) or resolved.uniqueness_score.mean() <= .60:
                raise ValueError(f"Muestra E4 insuficiente: {style}/{name}")
            summary.append(dict(style=style,expert=name,before=len(before),resolved=len(resolved),
                                kept=len(after),before_uniqueness=float(before.uniqueness_score.mean()),
                                uniqueness=float(resolved.uniqueness_score.mean())))
        target=OUT/f"v3_episodes_{style}.parquet"
        sample.to_parquet(target.with_suffix(".tmp"),index=False)
        target.with_suffix(".tmp").replace(target)
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
    print("E4:",sum(row["kept"] for row in summary),"episodios")

if __name__=="__main__":
    main()
