"""Index one walk-forward fold's episodes using only its own representation artifacts."""

import argparse
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.case_journal import CaseJournal
from src.data_engine.reserved_assets import load_reserved_assets
from src.feature_engine.labels import HORIZON_WINDOWS
from src.validation.splits import DEFAULT_WALK_FORWARD_FOLDS, split_episode_fold


def _fold_by_id(fold_id: str):
    for fold in DEFAULT_WALK_FORWARD_FOLDS:
        if fold.fold_id == fold_id:
            return fold
    raise ValueError(f"Pliegue no registrado: {fold_id}")


def _attach_embeddings(
    episodes: pd.DataFrame,
    embedding_root: Path,
    fold_id: str,
    horizon: int,
    expected_partition: str,
) -> pd.DataFrame:
    window = HORIZON_WINDOWS[horizon]
    path = (
        embedding_root / f"fold_{fold_id}" / f"window_{window}" / "market_embeddings.csv"
    )
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró la representación del pliegue: {path}")
    embeddings = pd.read_csv(path)
    if "partition" not in embeddings:
        raise ValueError(f"Falta partition en {path}")
    embeddings = embeddings[embeddings["partition"] == expected_partition].copy()
    embedding_cols = sorted(
        (column for column in embeddings if column.startswith("emb_")),
        key=lambda column: (
            0 if column[4:].isdigit() else 1,
            int(column[4:]) if column[4:].isdigit() else column[4:],
        ),
    )
    if not embedding_cols:
        raise ValueError(f"No hay vectores emb_* en {path}")
    embeddings["date"] = pd.to_datetime(embeddings["date"], utc=True).dt.strftime("%Y-%m-%d")
    source = episodes.copy()
    source["date"] = pd.to_datetime(source["decision_date"], utc=True).dt.strftime("%Y-%m-%d")
    source = source.merge(
        embeddings[["symbol", "date"] + embedding_cols],
        on=["symbol", "date"],
        how="left",
        validate="many_to_one",
    )
    source["embedding"] = source[embedding_cols].values.tolist()
    missing = source[embedding_cols].isna().any(axis=1)
    source.loc[missing, "embedding"] = None
    return source.drop(columns=["date"] + embedding_cols)


def main() -> None:
    parser = argparse.ArgumentParser(description="Indexa casos con embeddings del mismo pliegue.")
    parser.add_argument(
        "--episodes",
        type=Path,
        default=PROJECT_ROOT / "data" / "episodes" / "v2_episode_candidates.csv",
    )
    parser.add_argument(
        "--embedding-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "scenarios" / "embeddings",
    )
    parser.add_argument("--fold-id", default="F1")
    parser.add_argument("--database", type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.fold_id):
        parser.error("--fold-id solo puede contener letras, números, guion y guion bajo")
    if not args.episodes.is_file():
        raise FileNotFoundError(f"No se encontró el dataset de episodios: {args.episodes}")

    episodes = pd.read_csv(args.episodes)
    episodes["decision_date"] = pd.to_datetime(episodes["decision_date"], utc=True, errors="raise")
    episodes["episode_end_date"] = pd.to_datetime(
        episodes["episode_end_date"], utc=True, errors="raise"
    )
    fold = _fold_by_id(args.fold_id)
    partitions = split_episode_fold(
        episodes,
        fold,
        reserved_assets=load_reserved_assets(),
        embargo_days=7,
    )
    database_path = args.database or (
        PROJECT_ROOT / "data" / "episodes" / "case_journal"
        / f"fold_{args.fold_id}" / "cases.sqlite3"
    )
    journal = CaseJournal(database_path)
    indexed = 0
    missing_embeddings = 0

    for horizon in sorted(episodes["horizon_days"].unique()):
        for partition, embedding_partition, journal_partition in (
            ("train", "train", "train"),
            ("validation", "val", "validation"),
            ("reserved_validation", "holdout", "reserved"),
        ):
            subset = partitions[partition]
            subset = subset[subset["horizon_days"] == horizon].copy()
            if subset.empty:
                continue
            subset = _attach_embeddings(
                subset,
                args.embedding_root,
                args.fold_id,
                int(horizon),
                embedding_partition,
            )
            missing_embeddings += int(subset["embedding"].isna().sum())
            indexed += journal.record_cases(
                subset,
                partition=journal_partition,
                fold_id=args.fold_id,
                reserved_assets=load_reserved_assets(),
            )

    print(f"Casos indexados en {database_path}: {indexed:,}")
    print(f"Casos sin embedding recuperable: {missing_embeddings:,}")


if __name__ == "__main__":
    main()
