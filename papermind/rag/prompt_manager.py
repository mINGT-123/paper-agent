from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class PromptSpec:
    name: str
    description: str
    system: str
    user_template: str


class PromptManager:
    def __init__(self, prompt_file: Path) -> None:
        self.prompt_file = prompt_file
        self._cache: dict[str, PromptSpec] = {}
        self.reload()

    def reload(self) -> None:
        with self.prompt_file.open("r", encoding="utf-8") as f:
            raw: dict[str, dict[str, Any]] = yaml.safe_load(f) or {}
        self._cache = {
            name: PromptSpec(
                name=name,
                description=str(data.get("description", "")),
                system=str(data.get("system", "")).strip(),
                user_template=str(data.get("user_template", "")).strip(),
            )
            for name, data in raw.items()
        }

    def list_versions(self) -> list[str]:
        return sorted(self._cache.keys())

    def get(self, version: str) -> PromptSpec:
        if version not in self._cache:
            raise KeyError(f"Unknown prompt version: {version}")
        return self._cache[version]
