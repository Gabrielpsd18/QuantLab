"""
Generador de conjuntos de datos de ventanas deslizantes para el motor de representación
del mercado. Convierte series temporales multi-activo normalizadas en tensores secuenciales (B, W, F).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from src.data_engine.reserved_assets import load_reserved_assets
from src.feature_engine.labels import FEATURE_WARMUP_DAYS, HORIZON_WINDOWS

# Subconjunto predeterminado de características que representa la geometría normalizada del mercado
DEFAULT_FEATURE_COLS = [
    "log_return",
    "simple_return",
    "intraday_range",
    "body_ratio",
    "gap",
    "high_low_pos",
    "dist_to_sma_20",
    "dist_to_sma_50",
    "dist_to_sma_200",
    "sma_slope_20",
    "dist_to_ema_12",
    "dist_to_ema_26",
    "dist_to_ema_50",
    "macd_line",
    "macd_signal",
    "macd_histogram",
    "adx_14",
    "higher_highs_ratio_20",
    "lower_lows_ratio_20",
    "rsi_14",
    "roc_5",
    "roc_10",
    "roc_20",
    "stoch_k_14",
    "atr_relative",
    "volatility_ratio_20",
    "bollinger_pctb",
    "bollinger_bandwidth",
    "bollinger_squeeze",
    "keltner_upper_dist",
    "keltner_lower_dist",
    "vol_realized_10d",
    "vol_realized_20d",
    "vol_realized_60d",
    "volume_relative_20",
    "obv_zscore_60",
    "volume_change",
    "taker_buy_ratio",
    "quote_volume_relative_20",
    "donchian_dist_upper_20",
    "donchian_dist_lower_20",
    "donchian_width_20",
    "range_compression_20",
    "sr_dist_support",
    "sr_dist_resistance",
    "sr_strength_support",
    "sr_strength_resistance",
]

# Activos excluidos por completo del entrenamiento para probar la generalización entre activos
DEFAULT_HOLDOUT_ASSETS = load_reserved_assets()


class MarketWindowDataset(Dataset):
    """Conjunto de datos PyTorch de ventanas secuenciales del mercado."""

    def __init__(
        self,
        windows: np.ndarray,
        dates: List[str],
        symbols: List[str],
    ):
        """
        Parámetros
        ----------
        windows : np.ndarray
            Arreglo de forma (N, W, F) con valores normalizados.
        dates : list of str
            Fecha objetivo t correspondiente al final de cada ventana.
        symbols : list of str
            Símbolo del activo para cada ventana.
        """
        self.windows = torch.as_tensor(windows, dtype=torch.float32)
        self.dates = dates
        self.symbols = symbols

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str, str]:
        return self.windows[idx], self.dates[idx], self.symbols[idx]


def prepare_sliding_windows(
    features_dir: Path | str,
    window_size: int = 60,
    feature_cols: Optional[List[str]] = None,
    train_end_date: str = "2022-10-19",
    val_end_date: str = "2024-05-25",
    holdout_assets: Optional[List[str]] = None,
    selection_days: int = 0,
) -> Dict[str, MarketWindowDataset]:
    """Genera conjuntos de entrenamiento/validación/prueba cronológicos y entre activos.

    Parámetros
    ----------
    features_dir : Path or str
        Directorio con archivos de características por activo (p. ej., data/features/crypto/).
    window_size : int
        Cantidad de velas históricas por ventana (predeterminado: 60).
    feature_cols : list of str, optional
        Lista de nombres de columnas de características.
    train_end_date : str
        Fecha de corte del conjunto de entrenamiento.
    val_end_date : str
        Fecha de corte del conjunto de validación.
    holdout_assets : list of str, optional
        Activos reservados para la evaluación zero-shot entre activos.

    Devuelve
    -------
    Diccionario con las claves: 'train', 'val', 'test', 'holdout', 'feature_cols'
    """
    f_dir = Path(features_dir)
    if window_size <= 0:
        raise ValueError("window_size debe ser un entero positivo")
    if selection_days < 0:
        raise ValueError("selection_days no puede ser negativo")
    if pd.Timestamp(train_end_date) >= pd.Timestamp(val_end_date):
        raise ValueError("El corte de entrenamiento debe preceder al fin externo")
    fit_end = (pd.Timestamp(train_end_date) - pd.Timedelta(days=selection_days)).date().isoformat()
    feature_files = sorted(f_dir.glob("*_features.csv"))
    if not feature_files:
        raise FileNotFoundError(f"No feature files found in {f_dir}")

    holdout = set(DEFAULT_HOLDOUT_ASSETS if holdout_assets is None else holdout_assets)

    # Primera pasada: comprobar las características disponibles
    sample_df = pd.read_csv(feature_files[0], nrows=10)
    cols = [c for c in (feature_cols or DEFAULT_FEATURE_COLS) if c in sample_df.columns]
    if not cols:
        raise ValueError(f"No hay características solicitadas disponibles en {feature_files[0]}")
    print(f"[*] Preparando ventanas deslizantes (W={window_size}, F={len(cols)} características)...")

    # Contenedores de almacenamiento
    splits = {
        "train": {"windows": [], "dates": [], "symbols": []},
        "selection": {"windows": [], "dates": [], "symbols": []},
        "val": {"windows": [], "dates": [], "symbols": []},
        "test": {"windows": [], "dates": [], "symbols": []},
        "holdout": {"windows": [], "dates": [], "symbols": []},
    }

    # Estadísticas de escalado estándar calculadas exclusivamente con ventanas de entrenamiento
    train_values_accumulator = []
    minimum_history_days = FEATURE_WARMUP_DAYS + window_size

    for f in feature_files:
        sym = f.stem.replace("_features", "")
        df = pd.read_csv(f)
        df["date"] = pd.to_datetime(df["date"], utc=True).dt.strftime("%Y-%m-%d")
        df = df.sort_values("date").reset_index(drop=True)
        if selection_days:
            df = df.loc[df["date"].le(val_end_date)]
        if not df.empty:
            history_days = (
                pd.to_datetime(df["date"].iloc[-1]) - pd.to_datetime(df["date"].iloc[0])
            ).days + 1
            if history_days < minimum_history_days:
                print(
                    f" [!] Se omite {sym}: {history_days} días de historial; "
                    f"se requieren al menos {minimum_history_days} para W={window_size}."
                )
                continue

        # Descartar las filas NaN iniciales antes de crear ventanas
        sub_df = df[["date"] + cols].dropna().reset_index(drop=True)
        if len(sub_df) < window_size:
            continue

        feat_matrix = sub_df[cols].to_numpy(dtype=np.float32)
        date_array = sub_df["date"].to_numpy()

        # Creación de ventanas deslizantes
        n_windows = len(feat_matrix) - window_size + 1
        for i in range(n_windows):
            w = feat_matrix[i : i + window_size]
            end_date = date_array[i + window_size - 1]

            if sym in holdout:
                splits["holdout"]["windows"].append(w)
                splits["holdout"]["dates"].append(end_date)
                splits["holdout"]["symbols"].append(sym)
            else:
                if end_date <= fit_end:
                    splits["train"]["windows"].append(w)
                    splits["train"]["dates"].append(end_date)
                    splits["train"]["symbols"].append(sym)
                    train_values_accumulator.append(w[-1])                      # Muestra para las estadísticas de escalado
                elif end_date <= train_end_date:
                    splits["selection"]["windows"].append(w)
                    splits["selection"]["dates"].append(end_date)
                    splits["selection"]["symbols"].append(sym)
                elif end_date <= val_end_date:
                    splits["val"]["windows"].append(w)
                    splits["val"]["dates"].append(end_date)
                    splits["val"]["symbols"].append(sym)
                else:
                    splits["test"]["windows"].append(w)
                    splits["test"]["dates"].append(end_date)
                    splits["test"]["symbols"].append(sym)

    # Calcular la media y desviación estándar globales del conjunto de entrenamiento para normalizar las características de forma robusta
    if not train_values_accumulator:
        raise ValueError(
            f"No se generaron ventanas de entrenamiento para W={window_size}; "
            "revise el historial, las fechas de corte y las características."
        )
    train_vals = np.array(train_values_accumulator)
    mean_vec = np.nanmean(train_vals, axis=0)
    std_vec = np.nanstd(train_vals, axis=0)
    std_vec[std_vec < 1e-6] = 1.0      # Evitar la división por cero

    # Normalizar todas las particiones con las estadísticas de entrenamiento y limitar los valores atípicos extremos
    datasets = {}
    for key in splits:
        raw_arr = np.array(splits[key]["windows"], dtype=np.float32)
        if len(raw_arr) > 0:
            norm_arr = (raw_arr - mean_vec) / std_vec
            norm_arr = np.clip(norm_arr, -5.0, 5.0)              # Limitar los valores atípicos al intervalo [-5, +5]
            # Reemplazar por 0 los NaN que queden
            norm_arr = np.nan_to_num(norm_arr, nan=0.0)
            datasets[key] = MarketWindowDataset(
                windows=norm_arr,
                dates=splits[key]["dates"],
                symbols=splits[key]["symbols"],
            )
            print(f" [OK] Conjunto {key.capitalize()}: {len(datasets[key]):,} ventanas ({window_size}x{len(cols)})")
        else:
            datasets[key] = MarketWindowDataset(np.empty((0, window_size, len(cols))), [], [])

    datasets["feature_cols"] = cols
    datasets["scaler_mean"] = mean_vec
    datasets["scaler_std"] = std_vec
    datasets["window_size"] = window_size
    datasets["fit_end_date"] = fit_end
    datasets["minimum_history_days"] = minimum_history_days
    datasets["horizons"] = [
        horizon for horizon, required_window in HORIZON_WINDOWS.items()
        if required_window == window_size
    ]

    return datasets
