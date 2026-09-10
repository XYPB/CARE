from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    pass


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict[str, Any]:
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise ConfigError(f"Config does not exist: {path}")
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not isinstance(config, dict):
        raise ConfigError("The YAML root must be a mapping")
    config = copy.deepcopy(config)
    config["_config_path"] = str(path)
    config["_config_dir"] = str(path.parent)
    for override in overrides or []:
        if "=" not in override:
            raise ConfigError(f"Override must use dotted.path=value: {override}")
        key, raw = override.split("=", 1)
        _set_dotted(config, key, yaml.safe_load(raw))
    return config


def require(config: dict[str, Any], *keys: str) -> None:
    missing = [key for key in keys if key not in config or config[key] in (None, "")]
    if missing:
        raise ConfigError(f"Missing required config fields: {', '.join(missing)}")


def _set_dotted(config: dict[str, Any], dotted: str, value: Any) -> None:
    cursor = config
    parts = dotted.split(".")
    for part in parts[:-1]:
        child = cursor.setdefault(part, {})
        if not isinstance(child, dict):
            raise ConfigError(f"Cannot override through non-mapping field: {part}")
        cursor = child
    cursor[parts[-1]] = value

