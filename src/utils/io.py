"""Small, dependency-light I/O helpers: seeding, JSONL, config loading, paths."""
from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:  # torch is optional for data-only stages
        pass


def derive_seed(*parts: Any, base: int = 0) -> int:
    """Deterministic per-sample seed: stable across runs, machines and Python versions."""
    h = hashlib.sha256(("|".join(map(str, parts)) + f"|{base}").encode()).hexdigest()
    return int(h[:8], 16)


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = str(path)
    return cfg


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]], append: bool = False) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "a" if append else "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path, skip_bad: bool = False) -> Iterator[dict[str, Any]]:
    """``skip_bad`` drops unparsable lines (a write cut off by a Colab disconnect)."""
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                if not skip_bad:
                    raise
                print(f"warning: skipped unparsable line {n} in {path}")


def config_fingerprint(cfg: dict[str, Any], ignore: tuple[str, ...] = ()) -> str:
    """Stable hash of the config keys that change what a sample looks like."""
    keep = {k: v for k, v in cfg.items() if not k.startswith("_") and k not in ignore}
    return hashlib.sha256(json.dumps(keep, sort_keys=True, default=str).encode()).hexdigest()[:16]
