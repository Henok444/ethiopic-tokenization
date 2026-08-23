"""Small shared utilities: seeding, corpus loading, config loading."""

from __future__ import annotations

import random
from pathlib import Path
from typing import List

try:
    import numpy as np
except ImportError:  # numpy may not be installed in every environment
    np = None


def set_seed(seed: int) -> None:
    random.seed(seed)
    if np is not None:
        np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_lines(path: str) -> List[str]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Expected corpus file at {p}, but it does not exist yet. "
            "Data files are added separately under data/ before running "
            "corpus-dependent scripts."
        )
    with p.open("r", encoding="utf-8") as f:
        lines = [line.rstrip("\n") for line in f]
    return [line for line in lines if line.strip()]


def load_config(path: str) -> dict:
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
