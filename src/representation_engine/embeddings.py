"""
Extracción y almacenamiento de representaciones para el motor de representación del
mercado. Calcula el vector latente z_t para cada ventana cronológica del mercado.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .dataset import MarketWindowDataset
from .models import TemporalAutoencoder


class EmbeddingExtractor:
    """Extrae y guarda representaciones latentes de un autoencoder entrenado."""

    def __init__(
        self,
        model: TemporalAutoencoder,
        device: str = "cpu",
        output_dir: Optional[Path] = None,
    ):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.output_dir = output_dir or (
            Path(__file__).resolve().parents[2] / "data" / "scenarios" / "embeddings"
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def extract_from_dataset(
        self,
        dataset: MarketWindowDataset,
        batch_size: int = 256,
    ) -> pd.DataFrame:
        """Extrae representaciones latentes para todas las ventanas de un conjunto de datos."""
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        all_embeddings = []
        all_dates = []
        all_symbols = []

        with torch.no_grad():
            for batch_x, dates, symbols in loader:
                batch_x = batch_x.to(self.device)
                z = self.model.encode(batch_x)
                all_embeddings.append(z.cpu().numpy())
                all_dates.extend(dates)
                all_symbols.extend(symbols)

        emb_matrix = np.vstack(all_embeddings)
        dim = emb_matrix.shape[1]
        emb_cols = [f"emb_{i:02d}" for i in range(dim)]

        df_emb = pd.DataFrame(emb_matrix, columns=emb_cols)
        df_emb.insert(0, "symbol", all_symbols)
        df_emb.insert(0, "date", all_dates)

        return df_emb

    def extract_and_save_all(
        self,
        datasets: Dict[str, MarketWindowDataset],
        save_consolidated: bool = True,
    ) -> pd.DataFrame:
        """Extrae representaciones de todas las particiones y guarda los resultados consolidados."""
        dfs = []
        for name in ["train", "selection", "val", "test", "holdout"]:
            ds = datasets.get(name)
            if ds is not None and len(ds) > 0:
                print(f"[*] Extrayendo representaciones para la partición '{name}' ({len(ds):,} ventanas)...")
                df_part = self.extract_from_dataset(ds)
                df_part["partition"] = "train" if name == "selection" else name
                dfs.append(df_part)

        full_df = pd.concat(dfs, ignore_index=True)
        full_df = full_df.sort_values(["date", "symbol"]).reset_index(drop=True)

        if save_consolidated:
            out_csv = self.output_dir / "market_embeddings.csv"
            full_df.to_csv(out_csv, index=False)
            print(f"[OK] Representaciones consolidadas guardadas en: {out_csv} ({full_df.shape[0]:,} filas x {full_df.shape[1]} columnas)")

            # Guardar también por símbolo
            for sym, group in full_df.groupby("symbol"):
                sym_file = self.output_dir / f"{sym}_embeddings.csv"
                group.to_csv(sym_file, index=False)

        return full_df
