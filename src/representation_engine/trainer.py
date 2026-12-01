"""
Entrenador del motor de representación del mercado (Fase 3).
Gestiona el ciclo de entrenamiento, la detención temprana, la programación de la tasa
de aprendizaje y la evaluación en varias particiones.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .dataset import MarketWindowDataset
from .models import TemporalAutoencoder, V3TemporalAutoencoder


class RepresentationTrainer:
    """Entrena TemporalAutoencoder con secuencias del mercado."""

    def __init__(
        self,
        model: TemporalAutoencoder | V3TemporalAutoencoder,
        device: str = "cpu",
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        checkpoint_dir: Optional[Path] = None,
    ):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.criterion = nn.SmoothL1Loss()  # Robusta ante cambios bruscos del mercado
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=3
        )
        self.checkpoint_dir = checkpoint_dir or (
            Path(__file__).resolve().parents[2] / "experiments" / "representation_engine"
        )
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.best_checkpoint_path = self.checkpoint_dir / "autoencoder_best.pt"

    def evaluate(self, dataloader: DataLoader) -> float:
        """Calcula la pérdida de reconstrucción promedio de un conjunto de datos."""
        if len(dataloader.dataset) == 0:
            return 0.0

        self.model.eval()
        total_loss = 0.0
        n_batches = 0

        with torch.no_grad():
            for batch_x, _, _ in dataloader:
                batch_x = batch_x.to(self.device)
                x_hat, _ = self.model(batch_x)
                loss = self.criterion(x_hat, batch_x)
                total_loss += loss.item()
                n_batches += 1

        return total_loss / max(1, n_batches)

    def fit(
        self,
        train_dataset: MarketWindowDataset,
        val_dataset: MarketWindowDataset,
        test_dataset: Optional[MarketWindowDataset] = None,
        holdout_dataset: Optional[MarketWindowDataset] = None,
        epochs: int = 25,
        batch_size: int = 128,
        patience: int = 6,
        checkpoint_metadata: Optional[Dict[str, object]] = None,
    ) -> Dict[str, list]:
        """Entrena el autoencoder con detención temprana y evaluación en varias particiones."""
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        history = {
            "epoch": [],
            "train_loss": [],
            "val_loss": [],
            "test_loss": [],
            "holdout_loss": [],
            "lr": [],
        }

        best_val_loss = float("inf")
        epochs_no_improve = 0

        print(f"\n[*] Iniciando entrenamiento de TemporalAutoencoder (representación de {self.model.latent_dim} dimensiones)...")
        print(f"    Ventanas de entrenamiento: {len(train_dataset):,} | Ventanas de validación: {len(val_dataset):,}")

        for epoch in range(1, epochs + 1):
            self.model.train()
            train_loss = 0.0
            n_batches = 0

            for batch_x, _, _ in train_loader:
                batch_x = batch_x.to(self.device)
                self.optimizer.zero_grad()

                x_hat, _ = self.model(batch_x)
                loss = self.criterion(x_hat, batch_x)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

                train_loss += loss.item()
                n_batches += 1

            avg_train_loss = train_loss / max(1, n_batches)
            avg_val_loss = self.evaluate(val_loader)
            self.scheduler.step(avg_val_loss)

            current_lr = self.optimizer.param_groups[0]["lr"]
            history["epoch"].append(epoch)
            history["train_loss"].append(avg_train_loss)
            history["val_loss"].append(avg_val_loss)
            history["lr"].append(current_lr)

            # Guardar el punto de control del mejor modelo
            improved = False
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                epochs_no_improve = 0
                torch.save(
                    {
                        "model_state_dict": self.model.state_dict(),
                        "latent_dim": self.model.latent_dim,
                        "window_size": self.model.window_size,
                        "epoch": epoch,
                        "val_loss": best_val_loss,
                        "metadata": checkpoint_metadata or {},
                    },
                    self.best_checkpoint_path,
                )
                improved = True
            else:
                epochs_no_improve += 1

            star = " (*)" if improved else ""
            print(
                f"  Época {epoch:02d}/{epochs:02d} | Pérdida de entrenamiento: {avg_train_loss:.5f} | "
                f"Pérdida de validación: {avg_val_loss:.5f} | LR: {current_lr:.1e}{star}"
            )

            if epochs_no_improve >= patience:
                print(f"[*] Se activó la detención temprana tras {patience} épocas sin mejoras.")
                break

        # Cargar los mejores pesos
        if self.best_checkpoint_path.exists():
            checkpoint = torch.load(self.best_checkpoint_path, map_location=self.device)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            print(f"[OK] Se cargó el mejor modelo (pérdida de validación = {best_val_loss:.5f})")

        # Evaluación final en los conjuntos de prueba y reserva
        if test_dataset and len(test_dataset) > 0:
            test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
            history["final_test_loss"] = self.evaluate(test_loader)
            print(f"[OK] Pérdida final de prueba (fuera de muestra temporal): {history['final_test_loss']:.5f}")

        if holdout_dataset and len(holdout_dataset) > 0:
            holdout_loader = DataLoader(holdout_dataset, batch_size=batch_size, shuffle=False)
            history["final_holdout_loss"] = self.evaluate(holdout_loader)
            print(f"[OK] Pérdida final de reserva (activos no vistos): {history['final_holdout_loss']:.5f}")

        return history
