"""Chemins des données : tout vit sur le NAS (Z:) sauf surcharge par DATA_ROOT."""
from __future__ import annotations

import os
from pathlib import Path


def data_root() -> Path:
    return Path(os.environ.get("DATA_ROOT", r"Z:\essai_mlops\llm-finetuning-hf"))


def resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else data_root() / p
