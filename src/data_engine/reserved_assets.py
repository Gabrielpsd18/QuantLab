"""Load the versioned asset holdout shared by training components."""

import json
from pathlib import Path
from typing import List, Optional, Union


DEFAULT_RESERVED_ASSETS_MANIFEST = (
    Path(__file__).resolve().parents[2] / "config" / "reserved_assets_v2.json"
)


def load_reserved_assets(
    manifest_path: Optional[Union[Path, str]] = None,
) -> List[str]:
    """Return the manifest's unique, non-empty uppercase asset symbols."""
    path = Path(manifest_path) if manifest_path is not None else DEFAULT_RESERVED_ASSETS_MANIFEST
    with path.open(encoding="utf-8") as manifest_file:
        manifest = json.load(manifest_file)

    assets = manifest.get("assets")
    if manifest.get("version") != "v2":
        raise ValueError(f"Versión de manifiesto de holdout no soportada: {manifest.get('version')}")
    if not isinstance(assets, list) or not assets:
        raise ValueError(f"El manifiesto no contiene activos reservados: {path}")
    if any(not isinstance(symbol, str) or not symbol or symbol != symbol.upper() for symbol in assets):
        raise ValueError(f"El manifiesto contiene símbolos inválidos: {path}")
    if len(set(assets)) != len(assets):
        raise ValueError(f"El manifiesto contiene activos duplicados: {path}")
    return assets
