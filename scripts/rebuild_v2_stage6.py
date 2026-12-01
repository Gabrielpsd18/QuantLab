"""Regenerate the V2 chain in a new run directory without using a final test."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import platform
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def run_script(name, *arguments):
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / name), *map(str, arguments)],
        cwd=ROOT,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fee-bps-per-side", type=float)
    parser.add_argument("--spread-bps-per-side", type=float)
    parser.add_argument("--slippage-bps-per-side", type=float)
    parser.add_argument("--resume-specialists", metavar="RUN_ID", help="Reanudar una ejecución local detenida en especialistas")
    parser.add_argument("--seed", type=int, default=42, help="Semilla del entrenamiento de representación")
    args = parser.parse_args()

    from src.feature_engine.labels import HORIZON_WINDOWS
    from src.simulator import ExecutionCosts
    from src.validation.splits import DEFAULT_WALK_FORWARD_FOLDS
    from src.validation.v2_rebuild import RUNS_ROOT, STAGES, read_progress, write_progress

    costs = {
        "fee_bps_per_side": args.fee_bps_per_side,
        "spread_bps_per_side": args.spread_bps_per_side,
        "slippage_bps_per_side": args.slippage_bps_per_side,
    }
    folds = DEFAULT_WALK_FORWARD_FOLDS
    if args.resume_specialists and not re.fullmatch(r"\d{8}T\d{12}Z", args.resume_specialists):
        parser.error("El identificador de ejecución no tiene un formato válido")
    if not args.resume_specialists:
        if any(value is None for value in costs.values()):
            parser.error("Una ejecución nueva requiere comisión, spread y deslizamiento por lado")
        ExecutionCosts(**costs)
    run = RUNS_ROOT / (args.resume_specialists or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    if not args.resume_specialists:
        run.mkdir(parents=True)
    episodes = run / "data" / "episodes" / "v2_episode_candidates.csv"
    oof = episodes.with_name("v2_specialist_oof.csv")
    scenarios = run / "data" / "scenarios"
    competence = run / "experiments" / "meta_model" / "v2_competence"
    experts_reports = run / "reports" / "experts"
    progress = {
        "run_id": run.name,
        "data_end": folds[-1].validation_end,
        "costs_bps_per_side": costs,
        "representation_seed": args.seed,
        "python": platform.python_version(),
        "libraries": {name: version(name) for name in ("pandas", "numpy", "scipy", "scikit-learn", "torch", "hdbscan")},
        "stages": dict.fromkeys(STAGES, "pending"),
    }
    if args.resume_specialists:
        previous = read_progress(run)
        states = previous["stages"]
        if (
            states["replay"] != "complete" or states["specialists"] not in ("running", "failed")
            or any(states[key] != "pending" for key in STAGES if key not in {"replay", "specialists"})
            or not episodes.is_file() or previous["libraries"] != progress["libraries"]
            or previous["python"] != progress["python"]
        ):
            parser.error("Esta ejecución no puede reanudarse desde especialistas con el entorno actual")
        progress = previous
    commands = {
        "replay": [(
            "build_v2_episodes.py", "--output", episodes, "--end-date", progress["data_end"],
            "--summary-output", run / "reports" / "replay_summary.csv",
            *(value for key, number in costs.items() for value in ("--" + key.replace("_", "-"), number)),
        )],
        "specialists": [(
            "train_specialist_models_v2.py", "--episodes", episodes, "--oof-output", oof,
            "--model-dir", run / "experiments" / "specialists",
            "--metrics-output", experts_reports / "specialist_walk_forward_v2.csv",
            *(("--reuse-models",) if args.resume_specialists else ()),
        )],
        "representation": [
            ("train_representation_engine.py", "--fold-id", fold.fold_id, "--output-root", run,
             "--seed", progress["representation_seed"])
            for fold in folds
        ],
        "scenarios": [
            ("run_scenario_discovery.py", "--fold-id", fold.fold_id, "--window-size", window,
             "--train-end-date", fold.train_end, "--validation-start-date", fold.validation_start,
             "--validation-end-date", fold.validation_end, "--output-root", run)
            for fold in folds for window in sorted(set(HORIZON_WINDOWS.values()))
        ],
        "journal": [
            ("index_v2_cases.py", "--episodes", episodes, "--embedding-root", scenarios / "embeddings",
             "--fold-id", fold.fold_id, "--database",
             episodes.parent / "case_journal" / f"fold_{fold.fold_id}" / "cases.sqlite3")
            for fold in folds
        ],
        "competence": [(
            "build_v2_meta_model.py", "--oof", oof, "--scenario-root", scenarios,
            "--output-dir", competence, "--report", experts_reports / "meta_model_v2_competence.csv",
        )],
        "evaluation": [(
            "evaluate_v2_policies.py", "--oof", oof, "--scenario-root", scenarios,
            "--competence-root", competence, "--report-dir", run / "reports" / "evaluation",
        )],
    }
    print(f"Ejecución V2: {run}", flush=True)
    progress.pop("failed_script", None)
    for stage, steps in commands.items():
        if progress["stages"][stage] == "complete":
            continue
        progress["stages"][stage] = "running"
        write_progress(run, progress)
        print(f"Etapa: {STAGES[stage]}", flush=True)
        for step in steps:
            try:
                run_script(*step)
            except (subprocess.CalledProcessError, OSError, KeyboardInterrupt):
                progress["stages"][stage] = "failed"
                progress["failed_script"] = step[0]
                write_progress(run, progress)
                raise
        progress["stages"][stage] = "complete"
        write_progress(run, progress)


if __name__ == "__main__":
    main()
