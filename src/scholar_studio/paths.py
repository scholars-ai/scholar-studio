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


def load_dotenv(path: Path | None = None) -> Path | None:
    """Load KEY=VALUE pairs from `.env` without overwriting existing env vars."""
    env_file = path or (studio_root() / ".env")
    if not env_file.is_file():
        return None
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key.startswith("export "):
            key = key.removeprefix("export ").strip()
        val = value.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
            val = val[1:-1]
        if key:
            os.environ.setdefault(key, val)
    return env_file
