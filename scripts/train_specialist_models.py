"""Compatibility entrypoint for the episode-based V2 specialist pipeline."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))

from train_specialist_models_v2 import main


if __name__ == "__main__":
    main()
