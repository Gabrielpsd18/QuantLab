"""Evidence checks for the integrated evaluation; missing inputs never pass."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from src.experts import EXPERT_CLASSES


def sequence_status(root):
    status = {}
    styles = ("tactical","swing_short","swing_positional","swing_3d","swing_7d")
    for directory in ("architecture_comparison","sequence_recheck"):
        blocked, completed, total = [], [], 0
        comparisons = []
        for style in styles:
            path = root/f"experiments/v3/specialists/{directory}/architecture_comparison_{style}.json"
            if not path.exists():
                continue
            benchmark = json.loads(path.read_text(encoding="utf8"))
            records = benchmark["experts"]
            completed.append(style)
            total += len(records)
            expected_names = {cls.__name__ for cls in EXPERT_CLASSES}
            for name in sorted(expected_names.symmetric_difference(records)):
                blocked.append(f"{style}/{name}")
            for name, row in records.items():
                if row["status"] != "evaluated_diagnostic_only":
                    blocked.append(f"{style}/{name}")
                if directory == "sequence_recheck":
                    scores = {model: candidate["metrics"]["brier"]
                              for model, candidate in row["architectures"].items()}
                    sample = row["architectures"].get("Null", {}).get("metrics", {})
                    blockers = []
                    for fold, reasons in row["blocking_reasons_by_fold"].items():
                        counts = benchmark["folds"][fold]["experts"][name]["rows"]
                        blockers.append(dict(fold=fold, **counts, reasons=reasons))
                    comparisons.append(dict(style=style, expert=name, status=row["status"],
                                            folds=row["ready_folds"], total_folds=row["total_folds"],
                                            samples=sample.get("n_samples", 0), assets=sample.get("n_assets", 0),
                                            brier=scores, blockers=blockers))
        status[directory] = {"styles":completed,"count":total,"blocked":blocked}
        if directory == "sequence_recheck":
            status[directory]["comparisons"] = comparisons
    return status


def confirm(root, forecasts, reports, experts, expected_assets, curve, trades, control, p_value):
    reasons = []
    seq = sequence_status(root)
    benchmark = seq["sequence_recheck"]
    if benchmark["count"] != 25 or benchmark["blocked"]:
        reasons.append("Benchmark secuencial con pliegues o combinaciones pendientes.")
    expected_styles = {"tactical","swing_short","swing_positional","swing_3d","swing_7d"}
    styles = [row.get("style") for row in reports]
    if len(styles) != len(expected_styles) or set(styles) != expected_styles:
        reasons.append("Se requiere exactamente un resumen por cada estilo previsto.")
    scope = set(forecasts["style"]) == expected_styles and set(forecasts.symbol)==set(expected_assets)
    dates = (forecasts.date.ge("2025") & forecasts.exit_date.lt("2026") &
             forecasts.entry_date.gt(forecasts.date) & forecasts.exit_date.gt(forecasts.entry_date))
    if not scope or not dates.all() or any(set(r["holdout_assets"])!=set(expected_assets) for r in reports):
        reasons.append("La prueba reservada no cubre los activos, estilos o fechas previstos.")
    if len(trades)<30 or trades.entry_date.nunique()<30 or (len(trades) and trades.entry_date.dt.strftime("%Y-%m").nunique()<6):
        reasons.append("Menos de 30 entradas distintas o menos de seis meses con operaciones.")
    if trades.missing.sum() or control.missing.sum():
        reasons.append("Hay liquidaciones de funding sin observación en el libro de 2025.")
    if any(not r["scenario_check"]["stable"] for r in reports):
        reasons.append("Estabilidad o soporte de escenarios insuficiente.")
    if any(not r["baseline_pass"] for r in reports):
        reasons.append("El nivel 0 no supera la referencia incondicional en todos los bloques requeridos.")
    if any(not np.isfinite(r["coverage"]) or r["coverage"] < .80 for r in reports):
        reasons.append("Cobertura P10–P90 inferior al 80 % en al menos un estilo.")
    expected_pairs = {(style, cls.__name__) for style in expected_styles for cls in EXPERT_CLASSES}
    pairs = [(row.get("style"), row.get("expert")) for row in experts]
    if len(pairs) != len(expected_pairs) or set(pairs) != expected_pairs:
        reasons.append("Se requiere exactamente una evaluación por cada combinación de estilo y especialista.")
    if not all(e["sufficient"] for e in experts):
        reasons.append("Evidencia por experto y estilo insuficiente.")
    if not np.isfinite(p_value) or p_value >= .05 or curve.equity.iloc[-1]<=10000:
        reasons.append("Ventaja neta sin confirmación estadística.")
    audit = pd.read_csv(root/"reports/validation/audit_v3.csv")
    q = pd.read_csv(root/"reports/validation/quarantine_v3.csv")
    counts = q.groupby(["symbol","timeframe"]).size()
    quality = audit.set_index(["symbol","timeframe"])
    expected = quality.get("quarantined_bars", quality.mismatched_bars).fillna(0)
    covered = (expected.eq(counts.reindex(expected.index,fill_value=0)).all()
               and int(expected.sum())==len(q) and not q.duplicated().any())
    warning_causes = (
        quality.misaligned_bars.gt(0)
        | quality.mismatched_bars.fillna(0).gt(0)
        | quality[
            [
                "duplicates", "out_of_order_bars", "missing_bars_in_grid", "nan_values",
                "non_positive_prices", "invalid_high_low", "negative_volume",
            ]
        ].fillna(0).gt(0).any(axis=1)
    )
    status_contained = quality.status.eq(np.where(warning_causes, "WARNING", "PASS")).all()
    hard_quality = quality.missing_bars_in_grid.fillna(0).eq(0).all()
    if len(audit)!=150 or not covered or not status_contained or not hard_quality:
        reasons.append("Auditoría de series incompleta o advertencias sin contención.")
    hours = pd.date_range("2025","2026",freq="h",tz="UTC")
    if not pd.DatetimeIndex(curve.date).equals(hours) or not np.isfinite(curve.equity).all():
        reasons.append("Equity horario incompleto.")
    return {"benchmark":seq,"quarantined":len(q),"quarantine_accounted":bool(covered),
            "reserved_assets":sorted(expected_assets),"hours":len(curve),"control_trades":len(control),
            "control_missing_funding":int(control.missing.sum()),"deflated_p_value":float(p_value),
            "holdout_previously_inspected":True,"independent_replication_required":True,
            "verdict":"bloqueado" if reasons else "requiere réplica independiente",
            "reasons":reasons}

