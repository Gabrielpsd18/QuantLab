"""
QuantLab ML — Motor de representación del mercado (Fase 3)
===================================================
Convierte ventanas secuenciales del mercado (p. ej., 60 velas) en representaciones
latentes compactas z_t que capturan la geometría temporal y la estructura del
mercado sin filtrar la identidad del activo.
"""

from .dataset import MarketWindowDataset, prepare_sliding_windows
from .models import (
    CausalResidualBlock,
    TemporalAutoencoder,
    V3TemporalAutoencoder,
    CNN1DEncoder,
    CNN1DDecoder,
)
from .trainer import RepresentationTrainer
from .embeddings import EmbeddingExtractor
from .validation import validate_identity_leakage, find_nearest_neighbors

__all__ = [
    "MarketWindowDataset",
    "prepare_sliding_windows",
    "TemporalAutoencoder",
    "V3TemporalAutoencoder",
    "CausalResidualBlock",
    "CNN1DEncoder",
    "CNN1DDecoder",
    "RepresentationTrainer",
    "EmbeddingExtractor",
    "validate_identity_leakage",
    "find_nearest_neighbors",
]
