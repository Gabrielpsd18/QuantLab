"""Review a new asset against data-quality, liquidity, history, and train-only OOD evidence."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.data_engine.validators.coin_admission import CoinAdmissionReporter
from src.validation.admission import AssetAdmissionReviewer


def _read_embedding_matrix(
    path: Path,
    require_train: bool,
    symbol: str = "",
) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo de embeddings: {path}")
    frame = pd.read_csv(path)
    if require_train:
        if "partition" not in frame.columns:
            raise ValueError("Los embeddings de referencia deben incluir la columna partition")
        frame = frame[frame["partition"] == "train"]
        if frame.empty:
            raise ValueError("No hay embeddings de la partición train para calibrar OOD")
    elif symbol and "symbol" in frame.columns:
        frame = frame[frame["symbol"] == symbol]
        if frame.empty:
            raise ValueError(f"No hay embeddings candidatos para {symbol}")
    columns = sorted(
        (column for column in frame if column.startswith("emb_")),
        key=lambda column: (
            0 if column[4:].isdigit() else 1,
            int(column[4:]) if column[4:].isdigit() else column[4:],
        ),
    )
    if not columns:
        raise ValueError(f"No se encontraron columnas emb_* en {path}")
    values = frame[columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    values = values[np.isfinite(values).all(axis=1)]
    if not len(values):
        raise ValueError(f"No hay embeddings finitos en {path}")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description="Emite una decisión de admisión V2 auditable.")
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--train-embeddings", type=Path, required=True)
    parser.add_argument("--candidate-embeddings", type=Path, required=True)
    parser.add_argument("--liquidity-threshold-usdt", type=float, required=True)
    parser.add_argument("--daily-csv", type=Path)
    parser.add_argument("--intraday-csv", type=Path)
    args = parser.parse_args()
    if args.liquidity_threshold_usdt < 0:
        parser.error("--liquidity-threshold-usdt no puede ser negativo")

    train_embeddings = _read_embedding_matrix(args.train_embeddings, require_train=True)
    candidate_embeddings = _read_embedding_matrix(
        args.candidate_embeddings,
        require_train=False,
        symbol=args.symbol,
    )
    reporter = CoinAdmissionReporter(
        minimum_median_quote_volume_usdt=args.liquidity_threshold_usdt
    )
    reviewer = AssetAdmissionReviewer(
        reporter=reporter,
        training_embeddings=train_embeddings,
        liquidity_threshold_usdt=args.liquidity_threshold_usdt,
    )
    decision = reviewer.evaluate(
        args.symbol,
        daily_path=args.daily_csv,
        intraday_path=args.intraday_csv,
        candidate_embeddings=candidate_embeddings,
    )
    report_path = reporter.write_report(
        args.symbol,
        daily_path=args.daily_csv,
        intraday_path=args.intraday_csv,
    )
    decision_path = reviewer.write_decision(decision)
    print(f"Decisión: {decision['decision']}")
    print(f"Evidencia: {report_path}")
    print(f"Decisión V2: {decision_path}")
    if decision["reasons"]:
        print("Observaciones: " + ", ".join(decision["reasons"]))


if __name__ == "__main__":
    main()
