"""Real versioned asset loader for prompts, rubrics, profiles, and sources.

Fixes the old codebase's fake versioning: passing `topic_scout@v2` actually
loads `config/prompts/topic_scout.v2.md` instead of just changing a DB label!
"""

from __future__ import annotations

from pathlib import Path

import yaml
from scholar_runtime.errors import ConfigError
from scholar_runtime.eval import EvalRubric

from scholar_studio.domain.models import Platform, PlatformProfile, SourceConfig
from scholar_studio.paths import config_dir


def _split_version(ref: str) -> tuple[str, str]:
    name, sep, version = ref.strip().partition("@")
    if not sep or not name or not version:
        raise ConfigError(f"invalid versioned ref {ref!r}; expected 'name@version'")
    return name, version


class AssetLoader:
    """Loads versioned business assets from `config/`."""

    def __init__(self, base_dir: Path | None = None) -> None:
        self.base_dir = base_dir or config_dir()

    def load_prompt(self, ref: str) -> str:
        """Load `config/prompts/{name}.{version}.md` for ref like `topic_scout@v1`."""
        name, version = _split_version(ref)
        path = self.base_dir / "prompts" / f"{name}.{version}.md"
        if not path.is_file():
            raise ConfigError(f"prompt asset not found: {path}")
        return path.read_text(encoding="utf-8").strip()

    def load_rubric(self, ref: str) -> EvalRubric:
        """Load `config/rubrics/{name}.{version}.yaml` for ref like `topic@v1`."""
        name, version = _split_version(ref)
        path = self.base_dir / "rubrics" / f"{name}.{version}.yaml"
        return EvalRubric.from_yaml(path)

    def load_profile(self, platform: Platform, version: str = "v1") -> PlatformProfile:
        """Load `config/profiles/{platform}.{version}.yaml` including exemplars."""
        path = self.base_dir / "profiles" / f"{platform}.{version}.yaml"
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
            profile = PlatformProfile.model_validate(raw)
        except (OSError, ValueError) as exc:
            raise ConfigError(f"failed to load platform profile {path}: {exc}") from exc
        if profile.platform != platform:
            raise ConfigError(
                f"profile {path} declares platform {profile.platform!r}, expected {platform!r}"
            )
        return profile

    def load_sources(self) -> list[SourceConfig]:
        path = self.base_dir / "sources.yaml"
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
            entries = raw.get("sources", []) if isinstance(raw, dict) else []
            return [SourceConfig.model_validate(item) for item in entries]
        except (OSError, ValueError) as exc:
            raise ConfigError(f"failed to load sources {path}: {exc}") from exc

    def routing_path(self) -> Path:
        return self.base_dir / "routing.yaml"
