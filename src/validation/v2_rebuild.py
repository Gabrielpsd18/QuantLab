"""Paths and progress shared by the V2 rebuild and its dashboard."""

import json
from pathlib import Path


RUNS_ROOT = Path(__file__).resolve().parents[2] / "experiments" / "v2_corrected"
STAGES = {
    "replay": "Episodios con simulación corregida",
    "specialists": "Especialistas fuera de muestra",
    "representation": "Representación con selección interna",
    "scenarios": "Catálogos de escenarios",
    "journal": "Diarios de casos",
    "competence": "Matriz de competencia A",
    "evaluation": "Evaluación de políticas",
}


def read_progress(run: Path) -> dict:
    return json.loads((run / "progress.json").read_text(encoding="utf-8"))


def write_progress(run: Path, progress: dict) -> None:
    target = run / "progress.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(progress, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(target)
