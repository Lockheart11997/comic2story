from dataclasses import dataclass
from pathlib import Path

@dataclass
class Paths:
    project_root: Path
    data_root: Path
    raw_root: Path
    debug_root: Path
    pages_root: Path
    compiled_root: Path
    models_root: Path

def get_paths(project_root: Path | None = None) -> Paths:
    pr = project_root or Path(__file__).resolve().parents[2]
    data_root = pr / "data"
    debug_root = data_root / "_debug"
    return Paths(
        project_root=pr,
        data_root=data_root,
        raw_root=data_root / "comic_raw",
        debug_root=debug_root,
        pages_root=debug_root / "pages",
        compiled_root=debug_root / "compiled",
        models_root=pr / "models",
    )
