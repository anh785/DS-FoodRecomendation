"""Common utilities for configuration, paths, and data loading."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd


def get_project_root(start: Path | None = None) -> Path:
    """Locate the NEW_CODE root directory containing config.json."""
    cur = (start or Path.cwd()).resolve()
    for candidate in [cur, *cur.parents]:
        if (candidate / "config.json").is_file():
            return candidate
    fallback = Path(__file__).resolve().parent.parent
    if (fallback / "config.json").is_file():
        return fallback
    raise FileNotFoundError("Could not find config.json in current, parent, or package directories.")


def load_config(root: Path | None = None) -> Dict[str, Any]:
    """Load project configuration from config.json."""
    project_root = get_project_root(root)
    with open(project_root / "config.json", "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_path(rel_path: str | Path, root: Path | None = None) -> Path:
    """Resolve a path relative to the NEW_CODE root directory."""
    project_root = get_project_root(root)
    return (project_root / rel_path).resolve()


def ensure_dir(path: str | Path) -> Path:
    """Ensure directory exists and return its Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_raw_data(cfg: Dict[str, Any] | None = None, root: Path | None = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw foods.csv and ratings.csv without modifying them."""
    cfg = cfg or load_config(root)
    foods = pd.read_csv(resolve_path(cfg["paths"]["raw_foods"], root))
    ratings = pd.read_csv(resolve_path(cfg["paths"]["raw_ratings"], root))
    return foods, ratings


def load_processed_data(
    cfg: Dict[str, Any] | None = None,
    root: Path | None = None,
    include_test: bool = False,
) -> Dict[str, pd.DataFrame]:
    """Load processed datasets. Test is only loaded when include_test=True."""
    cfg = cfg or load_config(root)
    proc_dir = resolve_path(cfg["paths"]["processed_dir"], root)
    data = {
        "foods": pd.read_csv(proc_dir / "foods_clean.csv", dtype={"duplicate_group_id": "Int64"}),
        "train": pd.read_csv(proc_dir / "train.csv"),
        "validation": pd.read_csv(proc_dir / "validation.csv"),
    }
    if include_test:
        data["test"] = pd.read_csv(proc_dir / "test.csv")
    return data


def normalize_text_key(text: Any) -> str:
    """Normalize Vietnamese text for duplicate detection (NFC, lowercase, single spaces)."""
    if pd.isna(text):
        return ""
    s = unicodedata.normalize("NFC", str(text)).strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s
