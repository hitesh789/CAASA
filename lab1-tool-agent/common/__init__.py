"""Shared helpers for the CAASA lab kits: model access with a call/token meter, and the ClaimsDesk back end."""
from pathlib import Path

KIT_ROOT = Path(__file__).resolve().parents[1]


def out_dir(script_file: str) -> Path:
    """out/<starter|solution>/ for the script's folder, so starter and solution runs never mix."""
    here = Path(script_file).resolve()
    variant = next((p.name for p in here.parents if p.name in ("starter", "solution")), here.parent.name)
    path = KIT_ROOT / "out" / variant
    path.mkdir(parents=True, exist_ok=True)
    return path
