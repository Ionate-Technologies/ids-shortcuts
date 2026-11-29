"""Model registry: ``@register("name")`` on a BaseModel subclass, ``get_model("name")`` to get it.

Model modules are imported by ``ids_shortcuts.models`` (see ``MODEL_MODULES``).
A module whose optional dependency (xgboost, torch, ...) is missing is skipped
and recorded in ``UNAVAILABLE``, so the core install still works.
"""

from __future__ import annotations

from ids_shortcuts.models.base import BaseModel

_REGISTRY: dict[str, type[BaseModel]] = {}
UNAVAILABLE: dict[str, str] = {}  # module name -> import error


def register(name: str):
    def deco(cls: type[BaseModel]) -> type[BaseModel]:
        if name in _REGISTRY and _REGISTRY[name] is not cls:
            raise ValueError(f"model name {name!r} already registered")
        cls.name = name
        _REGISTRY[name] = cls
        return cls

    return deco


def get_model(name: str) -> type[BaseModel]:
    import ids_shortcuts.models  # noqa: F401  (populates the registry)

    if name not in _REGISTRY:
        hint = f" Unavailable modules: {UNAVAILABLE}" if UNAVAILABLE else ""
        raise KeyError(f"unknown model {name!r}; registered: {sorted(_REGISTRY)}.{hint}")
    return _REGISTRY[name]


def list_models() -> list[str]:
    import ids_shortcuts.models  # noqa: F401

    return sorted(_REGISTRY)
