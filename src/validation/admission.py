"""V2 admission decisions combining data evidence and train-only OOD support."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from sklearn.neighbors import NearestNeighbors

from src.data_engine.validators.coin_admission import CoinAdmissionReporter


class AssetAdmissionReviewer:
    """Make an explicit admit/warn/reject decision; never auto-admit missing evidence."""

    def __init__(
        self,
        reporter: Optional[CoinAdmissionReporter] = None,
        training_embeddings: Optional[np.ndarray] = None,
        warning_ood_score: float = 1.0,
        reject_ood_score: float = 2.0,
        liquidity_threshold_usdt: Optional[float] = None,
    ):
        if warning_ood_score <= 0 or reject_ood_score <= warning_ood_score:
            raise ValueError("Los umbrales OOD deben ser positivos y el de rechazo mayor")
        if liquidity_threshold_usdt is not None and liquidity_threshold_usdt < 0:
            raise ValueError("El umbral de liquidez no puede ser negativo")
        self.reporter = reporter or CoinAdmissionReporter(
            minimum_median_quote_volume_usdt=liquidity_threshold_usdt
        )
        self.warning_ood_score = float(warning_ood_score)
        self.reject_ood_score = float(reject_ood_score)
        self.training_embeddings = None
        self.neighbor_model: Optional[NearestNeighbors] = None
        self.training_support_threshold: Optional[float] = None
        if training_embeddings is not None:
            self.fit_training_support(training_embeddings)

    def fit_training_support(self, training_embeddings: np.ndarray) -> "AssetAdmissionReviewer":
        embeddings = np.asarray(training_embeddings, dtype=float)
        if (
            embeddings.ndim != 2
            or embeddings.shape[0] < 2
            or embeddings.shape[1] == 0
            or not np.isfinite(embeddings).all()
        ):
            raise ValueError("Se requieren al menos dos embeddings de train, finitos y bidimensionales")
        self.training_embeddings = embeddings
        self.neighbor_model = NearestNeighbors(n_neighbors=2, metric="euclidean").fit(embeddings)
        distances, _ = self.neighbor_model.kneighbors(embeddings)
        leave_one_out_distances = distances[:, 1]
        self.training_support_threshold = float(np.quantile(leave_one_out_distances, 0.95) * 1.3)
        if self.training_support_threshold <= 0:
            positive = leave_one_out_distances[leave_one_out_distances > 0]
            if not len(positive):
                raise ValueError("Embeddings de train degenerados: no se pudo fijar soporte OOD")
            self.training_support_threshold = float(np.quantile(positive, 0.95) * 1.3)
        return self

    def score_embeddings(self, candidate_embeddings: np.ndarray) -> Dict[str, Any]:
        if self.neighbor_model is None or self.training_support_threshold is None:
            raise RuntimeError("El soporte OOD debe ajustarse solo con embeddings de train")
        candidates = np.asarray(candidate_embeddings, dtype=float)
        if (
            candidates.ndim != 2
            or candidates.shape[1] != self.training_embeddings.shape[1]
            or not np.isfinite(candidates).all()
        ):
            raise ValueError("Los embeddings candidatos no coinciden con la dimensión de train")
        if len(candidates) == 0:
            return {
                "status": "unassessed",
                "reason": "no hay ventanas candidatas",
                "n_embeddings": 0,
            }
        distances = self.neighbor_model.kneighbors(candidates, n_neighbors=1)[0][:, 0]
        scores = distances / self.training_support_threshold
        return {
            "status": "scored",
            "threshold_train_p95_x1_3": self.training_support_threshold,
            "median_distance": float(np.median(distances)),
            "max_ood_score": float(np.max(scores)) if len(scores) else None,
            "median_ood_score": float(np.median(scores)) if len(scores) else None,
            "fraction_above_support": float(np.mean(scores > 1.0)) if len(scores) else None,
            "n_embeddings": int(len(scores)),
        }

    def evaluate(
        self,
        symbol: str,
        daily_path: Optional[Path] = None,
        intraday_path: Optional[Path] = None,
        candidate_embeddings: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        evidence = self.reporter.analyze(
            symbol,
            daily_path=daily_path,
            intraday_path=intraday_path,
        )
        ood = (
            self.score_embeddings(candidate_embeddings)
            if candidate_embeddings is not None
            else {"status": "unassessed", "reason": "faltan embeddings del activo"}
        )
        reasons = []

        hard_blockers = []
        if not evidence["history_sufficient"]:
            hard_blockers.append("historial_insuficiente")
        if (
            evidence["duplicate_timestamps"]
            or evidence["invalid_ohlc_rows"]
            or evidence["nonpositive_price_rows"]
            or evidence["null_values"]
            or evidence["infinite_values"]
        ):
            hard_blockers.append("calidad_critica_de_datos")
        if (
            evidence["liquidity_status"] == "below_configured_threshold"
            or evidence["liquidity_status"] == "quote_volume_unavailable"
        ):
            hard_blockers.append("liquidez_no_admisible")
        if (
            ood.get("status") == "scored"
            and ood["max_ood_score"] is not None
            and ood["max_ood_score"] >= self.reject_ood_score
        ):
            hard_blockers.append("fuera_de_soporte_de_entrenamiento")

        if evidence["daily_gaps"] or evidence["imputed_days"]:
            reasons.append("huecos_o_dias_imputados")
        if evidence["zero_volume_days"]:
            reasons.append("dias_sin_volumen")
        if evidence["extreme_returns_count"] or evidence["extreme_wicks_count"]:
            reasons.append("movimientos_extremos_requieren_revision")
        if evidence["liquidity_status"] == "threshold_not_configured":
            reasons.append("umbral_de_liquidez_no_configurado")
        if evidence["intraday_quality"] is None:
            reasons.append("sin_evidencia_4h")
        elif evidence["intraday_quality"]["status"] != "PASSED":
            reasons.append("calidad_4h_requiere_revision")
        if ood.get("status") != "scored":
            reasons.append("soporte_ood_no_evaluado")
        elif (
            ood["max_ood_score"] is not None
            and ood["max_ood_score"] > self.warning_ood_score
        ):
            reasons.append("parte_de_las_ventanas_fuera_del_soporte")
        if evidence["review_status"] != "ready_for_module_14_review":
            reasons.append("evidencia_de_datos_requiere_revision")

        if hard_blockers:
            decision = "no_admitida"
        elif reasons:
            decision = "admitida_con_advertencia"
        else:
            decision = "admitida"

        return {
            "symbol": symbol,
            "decision": decision,
            "reasons": sorted(set(hard_blockers + reasons)),
            "hard_blockers": hard_blockers,
            "data_evidence": evidence,
            "ood_evidence": ood,
            "policy": {
                "minimum_history_after_warmup_days": self.reporter.required_history_after_warmup_days,
                "minimum_median_quote_volume_usdt": self.reporter.minimum_median_quote_volume_usdt,
                "warning_ood_score": self.warning_ood_score,
                "reject_ood_score": self.reject_ood_score,
                "training_support_source": "solo embeddings de train",
            },
        }

    def write_decision(self, decision: Dict[str, Any]) -> Path:
        symbol = decision.get("symbol")
        if not isinstance(symbol, str) or not re.fullmatch(r"[A-Z0-9_]{2,30}", symbol):
            raise ValueError("La decisión requiere un symbol válido")
        output_path = self.reporter.reports_dir / f"{symbol}_v2_admission_decision.json"
        output_path.write_text(
            json.dumps(decision, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        return output_path

    @staticmethod
    def detect_drift(
        baseline: Dict[str, float],
        current: Dict[str, float],
        volume_change_threshold: float = 0.50,
        ood_score_threshold: float = 1.0,
    ) -> Dict[str, Any]:
        """Flag material liquidity or support drift for a fresh admission review."""
        for key in ("median_quote_volume_usdt", "median_ood_score"):
            if key not in baseline or key not in current:
                raise ValueError(f"Falta {key} en el baseline o en el estado actual")
        base_volume = float(baseline["median_quote_volume_usdt"])
        current_volume = float(current["median_quote_volume_usdt"])
        if base_volume <= 0 or current_volume < 0:
            raise ValueError("Los volúmenes de monitoreo deben ser válidos")
        volume_change = abs(current_volume / base_volume - 1.0)
        current_ood = float(current["median_ood_score"])
        reasons = []
        if volume_change >= volume_change_threshold:
            reasons.append("deriva_de_liquidez")
        if current_ood >= ood_score_threshold:
            reasons.append("deriva_ood")
        return {
            "reevaluate": bool(reasons),
            "reasons": reasons,
            "relative_volume_change": volume_change,
            "median_ood_score": current_ood,
        }
