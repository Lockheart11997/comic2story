from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import shutil

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p

def list_images(folder: Path) -> list[Path]:
    return sorted([p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS])

def copy_images(src_paths: Iterable[Path], dst_dir: Path) -> list[Path]:
    ensure_dir(dst_dir)
    out = []
    for p in src_paths:
        dst = dst_dir / p.name
        shutil.copyfile(p, dst)
        out.append(dst)
    return out

def safe_slug(s: str) -> str:
    import re
    s = s.strip().lower()
    s = re.sub(r"[^a-z0-9_-]+", "_", s)
    return s.strip("_") or "session"
