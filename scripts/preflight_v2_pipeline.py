"""Read-only readiness checks for the V2 replay, OOF, and case-indexing pipeline."""

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from scripts.build_v2_episodes import (
    required_feature_columns,
)
from scripts.train_specialist_models_v2 import _read_episodes
from src.data_engine.reserved_assets import load_reserved_assets
from src.experts import EXPERT_CLASSES
from src.representation_engine.dataset import DEFAULT_FEATURE_COLS
from src.simulator import ExecutionCosts
from src.validation.splits import (
    DEFAULT_WALK_FORWARD_FOLDS,
    FinalTestGuard,
    split_episode_fold,
    split_train_calibration,
)


WINDOW_SIZES = (30, 60, 120)
REQUIRED_EPISODE_COLUMNS = {"cost_fraction", "plan"}
BASE_FEATURE_COLUMNS = {"date", "symbol", "open", "high", "low", "close"}


@dataclass(frozen=True)
class Finding:
    status: str
    name: str
    detail: str


def validate_cost_inputs(
    fee_bps_per_side: Optional[float],
    spread_bps_per_side: Optional[float],
    slippage_bps_per_side: Optional[float],
) -> Finding:
    supplied = (
        fee_bps_per_side,
        spread_bps_per_side,
        slippage_bps_per_side,
    )
    if all(value is None for value in supplied):
        return Finding(
            "BLOCKED",
            "Costos del replay",
            "Faltan comisión, spread y deslizamiento por lado; deben aprobarse explícitamente.",
        )
    if any(value is None for value in supplied):
        return Finding(
            "BLOCKED",
            "Costos del replay",
            "Se deben proporcionar los tres costos por lado, no solo una parte.",
        )
    try:
        costs = ExecutionCosts(*supplied)
    except (TypeError, ValueError) as exc:
        return Finding("BLOCKED", "Costos del replay", str(exc))
    return Finding(
        "READY",
        "Costos del replay",
        f"Costos explícitos válidos; round-trip={costs.round_trip_fraction:.6f} del notional.",
    )


def inspect_feature_file(
    path: Path,
    reserved_assets: Iterable[str],
    required_columns: Optional[Iterable[str]] = None,
    chunksize: int = 100_000,
) -> Tuple[List[Finding], Optional[Dict[str, object]]]:
    findings: List[Finding] = []
    path = Path(path)
    if not path.is_file():
        return [Finding("BLOCKED", "Features", f"No existe el archivo: {path}")], None

    try:
        columns = set(pd.read_csv(path, nrows=0).columns)
    except (OSError, UnicodeDecodeError, pd.errors.ParserError, ValueError) as exc:
        return [Finding("BLOCKED", "Features", f"No se pudo leer el encabezado: {exc}")], None

    required = set(required_columns) if required_columns is not None else (
        BASE_FEATURE_COLUMNS | required_feature_columns()
    )
    missing = sorted(required.difference(columns))
    if missing:
        return [
            Finding(
                "BLOCKED",
                "Esquema de features",
                f"Faltan {len(missing)} columnas requeridas: {missing}",
            )
        ], None
    findings.append(
        Finding("READY", "Esquema de features", f"Columnas requeridas presentes ({len(required)}).")
    )

    row_count = 0
    invalid_dates = 0
    invalid_symbols = 0
    symbols = set()
    year_counts: Dict[int, int] = {}
    min_date = None
    max_date = None
    try:
        for chunk in pd.read_csv(
            path,
            usecols=["date", "symbol"],
            chunksize=chunksize,
        ):
            dates = pd.to_datetime(chunk["date"], utc=True, errors="coerce")
            symbol_values = chunk["symbol"].fillna("").astype(str).str.strip()
            invalid_dates += int(dates.isna().sum())
            invalid_symbols += int(symbol_values.eq("").sum())
            valid_dates = dates.dropna()
            if not valid_dates.empty:
                chunk_min = valid_dates.min()
                chunk_max = valid_dates.max()
                min_date = chunk_min if min_date is None else min(min_date, chunk_min)
                max_date = chunk_max if max_date is None else max(max_date, chunk_max)
                counts = valid_dates.dt.year.value_counts()
                for year, count in counts.items():
                    year_counts[int(year)] = year_counts.get(int(year), 0) + int(count)
            symbols.update(symbol_values[symbol_values.ne("")].unique())
            row_count += len(chunk)
    except (OSError, UnicodeDecodeError, pd.errors.ParserError, ValueError) as exc:
        findings.append(Finding("BLOCKED", "Lectura de features", f"Falló el escaneo por bloques: {exc}"))
        return findings, None

    if row_count == 0:
        findings.append(Finding("BLOCKED", "Contenido de features", "El archivo no contiene filas."))
        return findings, None
    if invalid_dates or invalid_symbols:
        findings.append(Finding(
            "BLOCKED",
            "Integridad básica de features",
            f"{invalid_dates} fechas inválidas y {invalid_symbols} símbolos vacíos.",
        ))
    else:
        findings.append(Finding(
            "READY",
            "Integridad básica de features",
            f"{row_count:,} filas escaneadas sin fechas inválidas ni símbolos vacíos.",
        ))

    absent_reserved = sorted(set(reserved_assets).difference(symbols))
    if absent_reserved:
        findings.append(Finding(
            "BLOCKED",
            "Activos reservados",
            f"No aparecen en features: {absent_reserved}",
        ))
    else:
        findings.append(Finding(
            "READY",
            "Activos reservados",
            f"Los {len(set(reserved_assets))} activos del manifiesto están presentes.",
        ))

    missing_validation_years = [
        year for year in range(2021, 2025) if year_counts.get(year, 0) == 0
    ]
    if missing_validation_years:
        findings.append(Finding(
            "BLOCKED",
            "Cobertura de folds",
            f"No hay filas en años de validación: {missing_validation_years}",
        ))
    else:
        fold_counts = ", ".join(
            f"F{index}: {year_counts.get(year, 0):,}"
            for index, year in enumerate(range(2021, 2025), start=1)
        )
        findings.append(Finding(
            "READY",
            "Cobertura de folds",
            f"Hay observaciones en todos los años de validación ({fold_counts}).",
        ))

    profile: Dict[str, object] = {
        "row_count": row_count,
        "symbols": symbols,
        "year_counts": year_counts,
        "min_date": min_date,
        "max_date": max_date,
        "valid": not invalid_dates and not invalid_symbols and not absent_reserved
            and not missing_validation_years,
    }
    return findings, profile


def inspect_representation_sources(
    features_dir: Path,
    expected_symbols: Iterable[str],
) -> List[Finding]:
    features_dir = Path(features_dir)
    if not features_dir.is_dir():
        return [Finding("BLOCKED", "Features por activo", f"No existe el directorio: {features_dir}")]

    feature_files = {
        path.name.removesuffix("_features.csv"): path
        for path in features_dir.glob("*_features.csv")
        if path.name != "features_consolidated.csv"
    }
    missing_assets = sorted(set(expected_symbols).difference(feature_files))
    unexpected_assets = sorted(set(feature_files).difference(expected_symbols))
    findings = []
    if missing_assets:
        findings.append(Finding(
            "BLOCKED",
            "Features por activo",
            f"Faltan archivos para {len(missing_assets)} activos: {missing_assets}",
        ))
    elif unexpected_assets:
        findings.append(Finding(
            "WARNING",
            "Features por activo",
            f"Hay {len(unexpected_assets)} archivos fuera del universo consolidado: {unexpected_assets}",
        ))
    else:
        findings.append(Finding(
            "READY",
            "Features por activo",
            f"Hay un archivo individual por cada uno de los {len(feature_files)} activos.",
        ))

    required = {"date", *DEFAULT_FEATURE_COLS}
    malformed = []
    for symbol in sorted(set(expected_symbols).intersection(feature_files)):
        try:
            columns = set(pd.read_csv(feature_files[symbol], nrows=0).columns)
        except (OSError, UnicodeDecodeError, pd.errors.ParserError, ValueError):
            malformed.append(f"{symbol}: no se pudo leer el encabezado")
            continue
        absent = sorted(required.difference(columns))
        if absent:
            malformed.append(f"{symbol}: faltan {absent}")
    if malformed:
        findings.append(Finding(
            "BLOCKED",
            "Esquema de features por activo",
            "; ".join(malformed[:5]) + ("; ..." if len(malformed) > 5 else ""),
        ))
    else:
        findings.append(Finding(
            "READY",
            "Esquema de features por activo",
            f"Los archivos contienen date y las {len(DEFAULT_FEATURE_COLS)} variables del encoder.",
        ))
    return findings


def inspect_episode_file(
    path: Path,
    reserved_assets: Iterable[str],
    calibration_days: int = 365,
) -> Tuple[List[Finding], bool]:
    path = Path(path)
    if not path.is_file():
        return [
            Finding(
                "BLOCKED",
                "Dataset de episodios",
                f"No existe {path}; primero se necesita ejecutar el replay con costos aprobados.",
            )
        ], False

    try:
        episodes = _read_episodes(path)
    except (OSError, UnicodeDecodeError, pd.errors.ParserError, ValueError) as exc:
        return [Finding("BLOCKED", "Dataset de episodios", str(exc))], False

    findings = []
    missing = REQUIRED_EPISODE_COLUMNS.difference(episodes.columns)
    feature_columns = {
        column
        for expert_class in EXPERT_CLASSES
        for column in expert_class().get_confirmation_feature_names()
    }
    missing.update(feature_columns.difference(episodes.columns))
    if missing:
        return [
            Finding(
                "BLOCKED",
                "Esquema de episodios",
                f"Faltan columnas requeridas para entrenamiento V2: {sorted(missing)}",
            )
        ], False

    cost_fractions = pd.to_numeric(episodes["cost_fraction"], errors="coerce")
    if cost_fractions.isna().any() or (cost_fractions < 0).any() or not cost_fractions.map(math.isfinite).all():
        return [
            Finding(
                "BLOCKED",
                "Costos en episodios",
                "cost_fraction contiene valores ausentes, negativos o no finitos.",
            )
        ], False

    invalid_plans = 0
    for value in episodes["plan"]:
        try:
            plan = json.loads(value) if isinstance(value, str) else value
        except (TypeError, json.JSONDecodeError):
            invalid_plans += 1
            continue
        if not isinstance(plan, dict):
            invalid_plans += 1
    if invalid_plans:
        return [
            Finding(
                "BLOCKED",
                "Planes de episodios",
                f"{invalid_plans} planes no son objetos JSON válidos.",
            )
        ], False

    findings.append(Finding(
        "READY",
        "Dataset de episodios",
        f"{len(episodes):,} filas; esquema, identificadores, costos y planes válidos.",
    ))

    combinations = episodes[["expert", "horizon_days"]].drop_duplicates()
    eligible_models = 0
    blocked_models = []
    reserved = set(reserved_assets)
    for fold in DEFAULT_WALK_FORWARD_FOLDS:
        parts = split_episode_fold(episodes, fold, reserved_assets=reserved, embargo_days=7)
        for item in combinations.to_dict("records"):
            expert = item["expert"]
            horizon = item["horizon_days"]
            validation = parts["validation"]
            validation = validation[
                validation["expert"].eq(expert) & validation["horizon_days"].eq(horizon)
            ]
            reserved_validation = parts["reserved_validation"]
            reserved_validation = reserved_validation[
                reserved_validation["expert"].eq(expert)
                & reserved_validation["horizon_days"].eq(horizon)
            ]
            if validation.empty and reserved_validation.empty:
                continue

            train = parts["train"]
            train = train[train["expert"].eq(expert) & train["horizon_days"].eq(horizon)]
            try:
                sets = split_train_calibration(train, calibration_days=calibration_days)
            except ValueError as exc:
                blocked_models.append(f"{fold.fold_id}/{expert}/{horizon}d: {exc}")
                continue

            fit = sets["fit"]
            fit = fit[
                fit["outcome_status"].eq("resolved")
                & fit["playbook_state"].eq("disparado")
                & pd.to_numeric(fit["episode_return_R"], errors="coerce").notna()
            ]
            returns = pd.to_numeric(fit["episode_return_R"], errors="coerce")
            classes = (returns > 0).nunique()
            if len(fit) < 30 or classes < 2:
                blocked_models.append(
                    f"{fold.fold_id}/{expert}/{horizon}d: "
                    f"{len(fit)} fit outcomes; need >=30 and both classes"
                )
                continue
            eligible_models += 1

    if blocked_models:
        findings.append(Finding(
            "BLOCKED",
            "Viabilidad OOF",
            f"{len(blocked_models)} combinaciones no entrenables; "
            + "; ".join(blocked_models[:8])
            + ("; ..." if len(blocked_models) > 8 else ""),
        ))
    elif eligible_models:
        findings.append(Finding(
            "READY",
            "Viabilidad OOF",
            f"{eligible_models} combinaciones fold/experto/horizonte cumplen el mínimo de entrenamiento.",
        ))
    else:
        findings.append(Finding(
            "BLOCKED",
            "Viabilidad OOF",
            "No hay combinaciones con validación que puedan producir predicciones.",
        ))
    return findings, not blocked_models and eligible_models > 0


def inspect_fold_artifacts(embedding_root: Path) -> Tuple[List[Finding], bool]:
    findings = []
    missing_embeddings = []
    malformed_embeddings = []
    missing_catalogs = []
    for fold in DEFAULT_WALK_FORWARD_FOLDS:
        for window in WINDOW_SIZES:
            embeddings_path = (
                embedding_root / f"fold_{fold.fold_id}" / f"window_{window}" / "market_embeddings.csv"
            )
            if not embeddings_path.is_file():
                missing_embeddings.append(str(embeddings_path))
            else:
                try:
                    columns = set(pd.read_csv(embeddings_path, nrows=0).columns)
                except (OSError, UnicodeDecodeError, pd.errors.ParserError, ValueError):
                    malformed_embeddings.append(str(embeddings_path))
                    continue
                if not {"symbol", "date", "partition"}.issubset(columns) or not any(
                    column.startswith("emb_") for column in columns
                ):
                    malformed_embeddings.append(str(embeddings_path))

            catalog = (
                embedding_root.parent
                / f"fold_{fold.fold_id}"
                / f"window_{window}"
                / "scenario_registry.json"
            )
            if not catalog.is_file():
                missing_catalogs.append(str(catalog))

    if malformed_embeddings:
        findings.append(Finding(
            "BLOCKED",
            "Embeddings por fold/escala",
            f"Artefactos con esquema inválido: {malformed_embeddings[:5]}",
        ))
    elif missing_embeddings:
        findings.append(Finding(
            "BLOCKED",
            "Embeddings por fold/escala",
            f"Faltan {len(missing_embeddings)} de {len(DEFAULT_WALK_FORWARD_FOLDS) * len(WINDOW_SIZES)} "
            f"artefactos; primero: {missing_embeddings[0]}",
        ))
    else:
        findings.append(Finding(
            "READY",
            "Embeddings por fold/escala",
            f"Los {len(DEFAULT_WALK_FORWARD_FOLDS) * len(WINDOW_SIZES)} artefactos tienen esquema válido.",
        ))

    if missing_catalogs:
        findings.append(Finding(
            "BLOCKED",
            "Catálogos de escenarios",
            f"Faltan {len(missing_catalogs)} de {len(DEFAULT_WALK_FORWARD_FOLDS) * len(WINDOW_SIZES)} "
            f"catálogos; primero: {missing_catalogs[0]}",
        ))
    else:
        findings.append(Finding(
            "READY",
            "Catálogos de escenarios",
            f"Los {len(DEFAULT_WALK_FORWARD_FOLDS) * len(WINDOW_SIZES)} catálogos están presentes.",
        ))
    return findings, not missing_embeddings and not malformed_embeddings and not missing_catalogs


def run_preflight(args: argparse.Namespace) -> Tuple[List[Finding], Dict[str, bool]]:
    findings = [
        validate_cost_inputs(
            args.fee_bps_per_side,
            args.spread_bps_per_side,
            args.slippage_bps_per_side,
        )
    ]
    reserved_assets = load_reserved_assets(args.reserved_manifest)
    feature_findings, feature_profile = inspect_feature_file(
        args.features,
        reserved_assets,
        chunksize=args.chunksize,
    )
    findings.extend(feature_findings)
    representation_findings = inspect_representation_sources(
        args.feature_dir,
        feature_profile["symbols"] if feature_profile else (),
    )
    findings.extend(representation_findings)
    episode_findings, oof_ready = inspect_episode_file(
        args.episodes,
        reserved_assets,
        calibration_days=args.calibration_days,
    )
    findings.extend(episode_findings)
    artifact_findings, artifacts_ready = inspect_fold_artifacts(args.embedding_root)
    findings.extend(artifact_findings)

    guard = FinalTestGuard(args.final_test_guard)
    if guard.state_path.exists():
        findings.append(Finding(
            "WARNING",
            "Test final",
            f"Ya existe un registro de consumo ({guard.state_path}); preflight no lo modifica.",
        ))
    else:
        findings.append(Finding(
            "INFO",
            "Test final",
            "No se ejecutó ni se reservó el test final; sigue protegido por confirmación explícita.",
        ))

    costs_ready = findings[0].status == "READY"
    features_ready = bool(feature_profile and feature_profile["valid"])
    readiness = {
        "replay": costs_ready and features_ready,
        "representation_inputs": bool(representation_findings) and not any(
            finding.status == "BLOCKED" for finding in representation_findings
        ),
        "oof": oof_ready,
        "journal_and_scenarios": artifacts_ready,
    }
    return findings, readiness


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Auditoría de solo lectura; no genera episodios, modelos ni consume el test final."
    )
    parser.add_argument(
        "--features",
        type=Path,
        default=PROJECT_ROOT / "data" / "features" / "crypto" / "features_consolidated.csv",
    )
    parser.add_argument(
        "--episodes",
        type=Path,
        default=PROJECT_ROOT / "data" / "episodes" / "v2_episode_candidates.csv",
    )
    parser.add_argument(
        "--feature-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "features" / "crypto",
    )
    parser.add_argument(
        "--embedding-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "scenarios" / "embeddings",
    )
    parser.add_argument(
        "--reserved-manifest",
        type=Path,
        default=PROJECT_ROOT / "config" / "reserved_assets_v2.json",
    )
    parser.add_argument(
        "--final-test-guard",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "validation" / "final_test_v2_consumed.json",
    )
    parser.add_argument("--fee-bps-per-side", type=float)
    parser.add_argument("--spread-bps-per-side", type=float)
    parser.add_argument("--slippage-bps-per-side", type=float)
    parser.add_argument("--calibration-days", type=int, default=365)
    parser.add_argument("--chunksize", type=int, default=100_000)
    args = parser.parse_args()
    if args.chunksize <= 0:
        parser.error("--chunksize debe ser positivo")
    if args.calibration_days <= 0:
        parser.error("--calibration-days debe ser positivo")

    findings, readiness = run_preflight(args)
    print("Preflight V2 (solo lectura)")
    for finding in findings:
        print(f"[{finding.status}] {finding.name}: {finding.detail}")
    print("\nDisponibilidad por etapa:")
    for stage, ready in readiness.items():
        print(f"  {stage}: {'LISTO' if ready else 'BLOQUEADO'}")
    complete = all(readiness.values()) and all(
        finding.status not in {"BLOCKED"} for finding in findings
    )
    print(f"\nResultado general: {'LISTO' if complete else 'BLOQUEADO'}")
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
