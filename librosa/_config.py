#!/usr/bin/env python
"""Internal runtime configuration context for librosa.

This module is intentionally private in v1.2 to avoid locking in a public
top-level configuration surface before v2.0 Array API usage patterns stabilize.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from .exceptions import ParameterTypeError, ParameterValueError

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = [
    "config_context",
    "get_config",
    "get_strict_array_api",
    "get_validate_finite",
]

_TRUTHY_ENV_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSY_ENV_VALUES = frozenset({"0", "false", "no", "off"})


@dataclass(frozen=True)
class _Config:
    """Immutable tri-state configuration overrides (``None`` defers to env vars)."""

    strict_array_api: bool | None = None
    validate_finite: bool | None = None


_DEFAULT_CONFIG = _Config()
_CONFIG: ContextVar[_Config | None] = ContextVar("librosa_config", default=None)


def _parse_env_bool(env_var: str, *, default: bool) -> bool:
    """Parse a boolean environment variable with a default fallback.

    Parameters
    ----------
    env_var : str
        Name of the environment variable to inspect.
    default : bool
        Value returned when the environment variable is unset or empty.

    Returns
    -------
    value : bool
        Parsed boolean setting.

    Raises
    ------
    ParameterValueError
        If the environment variable is set to an unrecognized string.
    """
    raw = os.environ.get(env_var)
    if raw is None or raw.strip() == "":
        return default
    normalized = raw.strip().lower()
    if normalized in _TRUTHY_ENV_VALUES:
        return True
    if normalized in _FALSY_ENV_VALUES:
        return False
    raise ParameterValueError(
        f"Invalid boolean value {raw!r} for environment variable {env_var}; "
        f"expected one of '1', '0', 'true', 'false', 'yes', 'no', 'on', or 'off'."
    )


def get_strict_array_api() -> bool:
    """Return the active ``strict_array_api`` configuration setting.

    Returns
    -------
    strict_array_api : bool
        ``True`` if Array API host fallbacks and host/device bounces should raise
        instead of emitting :class:`~librosa.ArrayAPIFallbackWarning`.
        Defaults to ``False`` unless overridden by :func:`config_context` or
        the ``LIBROSA_ARRAY_API_STRICT`` environment variable.
    """
    current = _CONFIG.get()
    if current is not None and current.strict_array_api is not None:
        return current.strict_array_api
    return _parse_env_bool("LIBROSA_ARRAY_API_STRICT", default=False)


def get_validate_finite() -> bool:
    """Return the active ``validate_finite`` configuration setting.

    Returns
    -------
    validate_finite : bool
        ``True`` if audio/array finiteness checks are enabled.
        Defaults to ``True`` unless overridden by :func:`config_context` or
        the ``LIBROSA_VALIDATE_FINITE`` environment variable.
    """
    current = _CONFIG.get()
    if current is not None and current.validate_finite is not None:
        return current.validate_finite
    return _parse_env_bool("LIBROSA_VALIDATE_FINITE", default=True)


def get_config() -> dict[str, bool]:
    """Return a snapshot of all active librosa runtime configuration settings.

    Returns
    -------
    config : dict of str to bool
        Mapping with keys ``"strict_array_api"`` and ``"validate_finite"``.
    """
    return {
        "strict_array_api": get_strict_array_api(),
        "validate_finite": get_validate_finite(),
    }


@contextmanager
def config_context(
    *,
    strict_array_api: bool | None = None,
    validate_finite: bool | None = None,
) -> Iterator[None]:
    """Context manager for scoped internal librosa runtime configuration.

    Settings are backed by a single immutable :class:`contextvars.ContextVar`,
    making nested contexts atomic and safe across threads and asynchronous tasks.
    Any parameter left as ``None`` inherits the enclosing context or environment
    variable default.

    Parameters
    ----------
    strict_array_api : bool, optional
        When ``True``, Array API host fallbacks and host/device bounces raise
        :class:`~librosa.LibrosaNotImplementedError` instead of emitting
        :class:`~librosa.ArrayAPIFallbackWarning`.
        When unset, falls back to ``LIBROSA_ARRAY_API_STRICT`` (default ``False``).
    validate_finite : bool, optional
        When ``False``, skips optional finite-value validation checks where
        supported.
        When unset, falls back to ``LIBROSA_VALIDATE_FINITE`` (default ``True``).

    Yields
    ------
    None

    Raises
    ------
    ParameterTypeError
        If a non-``bool`` value is passed for ``strict_array_api`` or
        ``validate_finite``.
    """
    if strict_array_api is not None and not isinstance(strict_array_api, bool):
        raise ParameterTypeError(f"strict_array_api must be a bool or None, got {type(strict_array_api).__name__}.")
    if validate_finite is not None and not isinstance(validate_finite, bool):
        raise ParameterTypeError(f"validate_finite must be a bool or None, got {type(validate_finite).__name__}.")

    updates: dict[str, bool] = {}
    if strict_array_api is not None:
        updates["strict_array_api"] = strict_array_api
    if validate_finite is not None:
        updates["validate_finite"] = validate_finite

    if not updates:
        yield
        return

    current = _CONFIG.get() or _DEFAULT_CONFIG
    token = _CONFIG.set(replace(current, **updates))
    try:
        yield
    finally:
        _CONFIG.reset(token)
