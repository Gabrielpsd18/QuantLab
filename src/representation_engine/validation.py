"""
Conjunto de validación del motor de representación del mercado.
Implementa la prueba obligatoria de fuga de identidad y las comprobaciones de
consistencia de vecinos más cercanos.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.neighbors import NearestNeighbors


def validate_identity_leakage(
    df_embeddings: pd.DataFrame,
    emb_cols: Optional[List[str]] = None,
    train_frac: float = 0.70,
    random_state: int = 42,
) -> Dict[str, float | str]:
    """Comprueba si la representación latente z_t filtra la identidad del activo.

    Regla del Módulo 03:
    Si un clasificador predice fácilmente qué criptomoneda generó z_t,
    entonces el autoencoder memorizó el activo en lugar de aprender la estructura
    universal del mercado.
    """
    if emb_cols is None:
        emb_cols = [c for c in df_embeddings.columns if c.startswith("emb_")]

    if "partition" in df_embeddings.columns:
        train_df = df_embeddings[df_embeddings["partition"] == "train"].copy()
        eval_df = df_embeddings[df_embeddings["partition"] == "val"].copy()
        if train_df.empty or eval_df.empty:
            raise ValueError("La prueba de fuga requiere particiones train y val no vacías")
        known_symbols = set(train_df["symbol"].unique())
        eval_df = eval_df[eval_df["symbol"].isin(known_symbols)]
        evaluation_partition = "val"
    else:
        df_test = df_embeddings.copy()
        if df_test.empty:
            raise ValueError("No hay embeddings disponibles para validar fuga de identidad")
        symbols = df_test["symbol"].unique()
        if len(symbols) < 2:
            raise ValueError("Se requieren al menos dos activos para validar fuga de identidad")
        if not 0.0 < train_frac < 1.0:
            raise ValueError("train_frac debe estar entre 0 y 1")
        dates = np.sort(df_test["date"].unique())
        split_idx = int(len(dates) * train_frac)
        if split_idx <= 0 or split_idx >= len(dates):
            raise ValueError("Se requieren fechas suficientes para validar la fuga de identidad")
        train_df = df_test[df_test["date"] <= dates[split_idx - 1]]
        eval_df = df_test[df_test["date"] > dates[split_idx - 1]]
        evaluation_partition = "temporal_holdout"

    if train_df.empty or eval_df.empty:
        raise ValueError("No hay muestras suficientes para validar fuga de identidad")
    symbols = train_df["symbol"].unique()
    n_classes = len(symbols)
    if n_classes < 2:
        raise ValueError("Se requieren al menos dos activos para validar fuga de identidad")
    random_guess_acc = 1.0 / max(1, n_classes)
    if not emb_cols or set(emb_cols).difference(df_embeddings.columns):
        raise ValueError("No se encontraron columnas de embedding válidas para la prueba")

    X_train = train_df[emb_cols].to_numpy()
    y_train = train_df["symbol"].to_numpy()
    X_eval = eval_df[emb_cols].to_numpy()
    y_eval = eval_df["symbol"].to_numpy()

    # Entrenar la regresión logística para predecir el símbolo del activo a partir de z_t
    clf = LogisticRegression(max_iter=500, random_state=random_state)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_eval)
    eval_acc = float(accuracy_score(y_eval, y_pred))

    # Allow a small tolerance over chance, independent of the number of assets.
    leakage_status = (
        "MINIMAL (PASSED)"
        if eval_acc <= random_guess_acc * 1.5
        else "MODERATE (WARNING)"
    )

    return {
        "n_symbols_evaluated": n_classes,
        "n_train_samples": int(len(train_df)),
        "n_eval_samples": int(len(eval_df)),
        "evaluation_partition": evaluation_partition,
        "random_guess_accuracy": round(random_guess_acc, 4),
        "classifier_eval_accuracy": round(eval_acc, 4),
        "leakage_ratio_vs_random": round(eval_acc / max(1e-6, random_guess_acc), 2),
        "leakage_status": leakage_status,
    }


def find_nearest_neighbors(
    df_embeddings: pd.DataFrame,
    query_idx: int = 0,
    n_neighbors: int = 5,
    emb_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Encuentra las ventanas de mercado más similares en el espacio latente."""
    if emb_cols is None:
        emb_cols = [c for c in df_embeddings.columns if c.startswith("emb_")]

    X = df_embeddings[emb_cols].to_numpy()
    nn = NearestNeighbors(n_neighbors=n_neighbors + 1, metric="cosine")
    nn.fit(X)

    distances, indices = nn.kneighbors([X[query_idx]])
    match_indices = indices[0][1:]  # Excluir la propia ventana
    match_distances = distances[0][1:]

    results = []
    for idx, dist in zip(match_indices, match_distances):
        row = df_embeddings.iloc[idx]
        results.append({
            "neighbor_date": row["date"],
            "neighbor_symbol": row["symbol"],
            "cosine_distance": round(float(dist), 4),
            "similarity": round(1.0 - float(dist), 4),
        })

    return pd.DataFrame(results)
