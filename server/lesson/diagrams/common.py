"""Forgiving readers for model-written diagram specs."""
from __future__ import annotations

import math
import re
from typing import Any


class DiagramError(ValueError):
    """The spec has nothing drawable in it."""


def first(spec: Any, *keys: str, default: Any = None) -> Any:
    if isinstance(spec, dict):
        for key in keys:
            value = spec.get(key)
            if value is not None and value != "":
                return value
    return default


def text_of(value: Any, limit: int = 60) -> str:
    if value is None or isinstance(value, (dict, bool)):
        return ""
    if isinstance(value, (list, tuple)):
        return "\n".join(t for t in (text_of(v, limit) for v in value) if t)[:limit]
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return re.sub(r"[^\S\n]+", " ", str(value)).strip()[:limit]


def as_list(value: Any, limit: int = 60) -> list:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)[:limit]
    return [value]


def number(value: Any, default: float | None = None) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return result if math.isfinite(result) else default


def snap(value: float, grid: int = 10) -> int:
    return int(round(value / grid)) * grid
