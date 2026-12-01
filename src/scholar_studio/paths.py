"""Clean path resolution for config, migrations, and eval datasets.

Avoids the old codebase's brittle `Path(__file__).resolve().parents[4]` hack by
supporting an explicit `SCHOLAR_STUDIO_HOME` env var with safe root discovery.
"""

from __future__ import annotations

import os
from pathlib import Path


def studio_root() -> Path:
    env_home = os.environ.get("SCHOLAR_STUDIO_HOME", "").strip()
    if env_home:
        return Path(env_home).expanduser().resolve()
    # Walk upward from this module until we find pyproject.toml + config/.
    current = Path(__file__).resolve().parent
    for candidate in (current, *current.parents):
        if (candidate / "config").is_dir() and (candidate / "migrations").is_dir():
            return candidate
    return Path.cwd().resolve()


def config_dir(root: Path | None = None) -> Path:
    return (root or studio_root()) / "config"


def migrations_dir(root: Path | None = None) -> Path:
    return (root or studio_root()) / "migrations"


def evals_dir(root: Path | None = None) -> Path:
    return (root or studio_root()) / "evals"
