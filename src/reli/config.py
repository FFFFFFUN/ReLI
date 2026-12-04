"""Strict YAML configuration helpers for the public ReLI commands."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping


class ConfigError(ValueError):
    """Raised when a ReLI configuration is incomplete or ambiguous."""


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML mapping while keeping PyYAML an import-time optional dependency."""

    try:
        import yaml
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "YAML configuration support requires PyYAML. Install reli-vdr "
            "with its preprocessing or training dependencies."
        ) from error

    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, Mapping):
        raise ConfigError(f"{path} must contain a YAML mapping")
    return {str(key): value for key, value in payload.items()}


def strict_mapping(
    value: Any,
    *,
    required: set[str],
    optional: set[str] | None = None,
    context: str,
) -> dict[str, Any]:
    """Validate a mapping and reject every unknown field."""

    if not isinstance(value, Mapping):
        raise ConfigError(f"{context} must be a mapping")
    normalized = {str(key): child for key, child in value.items()}
    optional = optional or set()
    missing = required - set(normalized)
    unknown = set(normalized) - required - optional
    if missing:
        raise ConfigError(f"{context} is missing fields: {sorted(missing)}")
    if unknown:
        raise ConfigError(f"{context} has unknown fields: {sorted(unknown)}")
    return normalized


def positive_int(value: Any, *, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ConfigError(f"{field} must be a positive integer")
    return value


def nonempty_string(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{field} must be a nonempty string")
    return value


__all__ = [
    "ConfigError",
    "load_yaml",
    "nonempty_string",
    "positive_int",
    "strict_mapping",
]
