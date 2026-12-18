#!/usr/bin/env python
"""Entry-point discovery, inspection, filtering, and loading for librosa plugins."""

from __future__ import annotations

import importlib.metadata
import warnings
from typing import TYPE_CHECKING, Any, Final, Literal

from ..exceptions import ParameterKeyError, ParameterTypeError, ParameterValueError
from .runner import Plugin
from .specs import (
    _VALID_NAMESPACES,
    ArrayOutputSpec,
    BoppOutputSpec,
    EntryPointInfo,
    NamespaceName,
    PluginInfo,
    _validate_non_empty_str,
    _validate_plugin_class,
)

if TYPE_CHECKING:
    import builtins

__all__ = [
    "ENTRY_POINT_GROUP",
    "list",
    "info",
    "find",
    "load",
]

ENTRY_POINT_GROUP: Final[str] = "librosa.plugins"
_VALID_OUTPUT_TYPES: Final[frozenset[str]] = frozenset({"bopp", "array"})


def _entry_point_to_info(ep: Any) -> EntryPointInfo:
    """Convert an ``importlib.metadata.EntryPoint`` (or compatible mock) to :class:`EntryPointInfo`."""
    dist = getattr(ep, "dist", None)
    dist_name = getattr(dist, "name", None) if dist is not None else None
    dist_version = getattr(dist, "version", None) if dist is not None else None
    return EntryPointInfo(
        name=str(ep.name),
        value=str(ep.value),
        dist_name=str(dist_name) if dist_name is not None else None,
        dist_version=str(dist_version) if dist_version is not None else None,
    )


def _format_entry_point(ep_info: EntryPointInfo) -> str:
    """Format an entry point with optional distribution provenance for diagnostics."""
    if ep_info.dist_name is None:
        return repr(ep_info.value)
    ver = f"=={ep_info.dist_version}" if ep_info.dist_version is not None else ""
    return f"{ep_info.value!r} ({ep_info.dist_name}{ver})"


def _scan_entry_points() -> tuple[dict[str, tuple[Any, EntryPointInfo]], dict[str, builtins.list[EntryPointInfo]]]:
    """Scan ``librosa.plugins`` entry points lazily without calling ``ep.load()``.

    Returns
    -------
    entries : dict of str to (EntryPoint, EntryPointInfo)
        First discovered entry point per plugin name.
    conflicts : dict of str to list of EntryPointInfo
        Conflicting registrations for any plugin name registered by multiple
        distinct entry points.
    """
    entries: dict[str, tuple[Any, EntryPointInfo]] = {}
    seen_keys: dict[str, set[tuple[str, str | None, str | None]]] = {}
    conflicts: dict[str, builtins.list[EntryPointInfo]] = {}

    for ep in importlib.metadata.entry_points(group=ENTRY_POINT_GROUP):
        ep_info = _entry_point_to_info(ep)
        dedup_key = (ep_info.value, ep_info.dist_name, ep_info.dist_version)

        if ep_info.name not in entries:
            entries[ep_info.name] = (ep, ep_info)
            seen_keys[ep_info.name] = {dedup_key}
            continue

        if dedup_key in seen_keys[ep_info.name]:
            continue

        seen_keys[ep_info.name].add(dedup_key)
        if ep_info.name not in conflicts:
            conflicts[ep_info.name] = [entries[ep_info.name][1]]
        conflicts[ep_info.name].append(ep_info)

    return entries, conflicts


def _resolve_entry_point(name: str) -> tuple[Any, EntryPointInfo]:
    """Resolve a single unambiguous entry point for ``name``."""
    _validate_non_empty_str(name, field_name="plugin name")
    entries, conflicts = _scan_entry_points()
    if name in conflicts:
        details = ", ".join(_format_entry_point(ep_info) for ep_info in conflicts[name])
        raise ParameterValueError(
            f"Conflicting plugin registrations detected for {name!r} in group {ENTRY_POINT_GROUP!r}: {details}."
        )
    if name not in entries:
        raise ParameterKeyError(f"Plugin {name!r} not found in entry-point group {ENTRY_POINT_GROUP!r}.")
    return entries[name]


def _load_and_validate_class(ep: Any, *, ep_name: str, warn_name_mismatch: bool = True) -> Any:
    """Load an entry point and validate its :class:`PluginProtocol` class attributes."""
    cls = ep.load()
    _validate_plugin_class(cls, ep_name=ep_name)
    if warn_name_mismatch and cls.name != ep_name:
        warnings.warn(
            f"Plugin class {cls.__name__!r} declares name={cls.name!r}, which differs from "
            f"entry-point name {ep_name!r}.",
            UserWarning,
            stacklevel=3,
        )
    return cls


def _output_matches(
    spec: BoppOutputSpec | ArrayOutputSpec,
    *,
    payload: str | None,
    extent: str | None,
    disjoint: bool | None,
    exhaustive: bool | None,
    grouping: str | None,
    output_type: Literal["bopp", "array"] | None,
) -> bool:
    """Return ``True`` if a single output spec satisfies all requested output filters."""
    if output_type == "bopp" and not isinstance(spec, BoppOutputSpec):
        return False
    if output_type == "array" and not isinstance(spec, ArrayOutputSpec):
        return False

    has_bopp_filter = any(val is not None for val in (payload, extent, disjoint, exhaustive, grouping))
    if not has_bopp_filter:
        return True
    if not isinstance(spec, BoppOutputSpec):
        return False

    if payload is not None and spec.payload != payload:
        return False
    if extent is not None and spec.extent != extent:
        return False
    if disjoint is not None and spec.disjoint is not disjoint:
        return False
    if exhaustive is not None and spec.exhaustive is not exhaustive:
        return False
    return not (grouping is not None and grouping not in spec.groupings)


def list() -> dict[str, EntryPointInfo]:
    """List discovered plugins without importing their entry-point targets.

    Inspects :func:`importlib.metadata.entry_points` for group
    ``"librosa.plugins"`` without calling ``ep.load()``. Duplicate plugin names
    registered across distributions emit a :class:`UserWarning` rather than
    raising during discovery.

    Returns
    -------
    plugins : dict of str to EntryPointInfo
        Mapping from plugin entry-point names to lightweight
        :class:`EntryPointInfo` records.
    """
    entries, conflicts = _scan_entry_points()
    for name, conflicting_eps in conflicts.items():
        details = ", ".join(_format_entry_point(ep_info) for ep_info in conflicting_eps)
        warnings.warn(
            f"Duplicate plugin registrations detected for {name!r} in group {ENTRY_POINT_GROUP!r}: {details}. "
            "Resolving this plugin via info() or load() will raise an error.",
            UserWarning,
            stacklevel=2,
        )
    return {name: entries[name][1] for name in sorted(entries)}


def info(name: str) -> PluginInfo:
    """Inspect static metadata for plugin ``name`` without instantiating it.

    Resolves ``name`` in entry-point group ``"librosa.plugins"``, imports the
    plugin class via ``ep.load()``, validates its required
    :class:`PluginProtocol` class attributes, and returns a frozen
    :class:`PluginInfo` snapshot.

    Parameters
    ----------
    name : str
        Registered plugin entry-point name.

    Returns
    -------
    plugin_info : PluginInfo
        Validated static plugin specification and distribution metadata.

    Raises
    ------
    ParameterKeyError
        If no plugin named ``name`` is registered.
    ParameterValueError
        If ``name`` is empty, has conflicting registrations across
        distributions, or declares empty ``outputs``.
    ParameterTypeError
        If ``name`` is not a ``str`` or the loaded entry point does not satisfy
        :class:`PluginProtocol` class attribute requirements.
    """
    ep, ep_info = _resolve_entry_point(name)
    cls = _load_and_validate_class(ep, ep_name=name)
    return PluginInfo(
        name=cls.name,
        description=cls.description,
        input_spec=cls.input_spec,
        outputs=cls.outputs,
        dist_name=ep_info.dist_name,
        dist_version=ep_info.dist_version,
    )


def find(
    *,
    payload: str | None = None,
    extent: str | None = None,
    disjoint: bool | None = None,
    exhaustive: bool | None = None,
    grouping: str | None = None,
    output_type: Literal["bopp", "array"] | None = None,
    namespace: NamespaceName | None = None,
) -> builtins.list[str]:
    """Search installed plugins matching declarative input and output criteria.

    Loads and validates each unambiguous discovered plugin class without
    instantiating it. Conflicting or broken entry points emit a
    :class:`UserWarning` and are skipped.

    Parameters
    ----------
    payload : str, optional
        Match plugins with at least one :class:`BoppOutputSpec` whose
        ``payload`` equals ``payload``.
    extent : str, optional
        Match plugins with at least one :class:`BoppOutputSpec` whose
        ``extent`` equals ``extent``.
    disjoint : bool, optional
        Match plugins with at least one :class:`BoppOutputSpec` whose
        ``disjoint`` flag equals ``disjoint``.
    exhaustive : bool, optional
        Match plugins with at least one :class:`BoppOutputSpec` whose
        ``exhaustive`` flag equals ``exhaustive``.
    grouping : str, optional
        Match plugins with at least one :class:`BoppOutputSpec` whose
        ``groupings`` contains ``grouping``.
    output_type : {"bopp", "array"}, optional
        Match plugins with at least one :class:`BoppOutputSpec` (``"bopp"``) or
        :class:`ArrayOutputSpec` (``"array"``).
    namespace : NamespaceName, optional
        Match plugins whose ``input_spec.namespaces`` accepts ``namespace``
        (including plugins declaring the ``"array_api"`` wildcard).

    Returns
    -------
    names : list of str
        Sorted list of matching plugin entry-point names.

    Raises
    ------
    ParameterTypeError
        If ``disjoint``, ``exhaustive``, or string filter arguments have an
        invalid type.
    ParameterValueError
        If ``output_type``, ``namespace``, or a string filter argument has an
        invalid value.
    """
    for param_name, param_val in (("payload", payload), ("extent", extent), ("grouping", grouping)):
        if param_val is not None:
            _validate_non_empty_str(param_val, field_name=param_name)
    if disjoint is not None and not isinstance(disjoint, bool):
        raise ParameterTypeError(f"disjoint must be a bool or None, got {type(disjoint).__name__}.")
    if exhaustive is not None and not isinstance(exhaustive, bool):
        raise ParameterTypeError(f"exhaustive must be a bool or None, got {type(exhaustive).__name__}.")
    if output_type is not None and (not isinstance(output_type, str) or output_type not in _VALID_OUTPUT_TYPES):
        raise ParameterValueError(
            f"Invalid output_type {output_type!r}; expected one of {sorted(_VALID_OUTPUT_TYPES)}."
        )
    if namespace is not None and (not isinstance(namespace, str) or namespace not in _VALID_NAMESPACES):
        raise ParameterValueError(f"Invalid namespace {namespace!r}; expected one of {sorted(_VALID_NAMESPACES)}.")

    entries, conflicts = _scan_entry_points()
    matched: builtins.list[str] = []

    for name, (ep, _ep_info) in entries.items():
        if name in conflicts:
            details = ", ".join(_format_entry_point(ci) for ci in conflicts[name])
            warnings.warn(
                f"Skipping conflicting plugin {name!r} in find(): {details}.",
                UserWarning,
                stacklevel=2,
            )
            continue

        try:
            cls = _load_and_validate_class(ep, ep_name=name, warn_name_mismatch=False)
        except Exception as exc:
            warnings.warn(
                f"Skipping broken plugin {name!r} during find(): {type(exc).__name__}: {exc}",
                UserWarning,
                stacklevel=2,
            )
            continue

        if namespace is not None:
            declared_ns = cls.input_spec.namespaces
            if namespace not in declared_ns and "array_api" not in declared_ns:
                continue

        if any(
            _output_matches(
                out_spec,
                payload=payload,
                extent=extent,
                disjoint=disjoint,
                exhaustive=exhaustive,
                grouping=grouping,
                output_type=output_type,
            )
            for out_spec in cls.outputs.values()
        ):
            matched.append(name)

    return sorted(matched)


def load(name: str, **init_kwargs: Any) -> Plugin:
    """Load, validate, and instantiate plugin ``name``.

    Each call instantiates a fresh backend instance (no global instance cache)
    and wraps it in :class:`Plugin`.

    Parameters
    ----------
    name : str
        Registered plugin entry-point name.
    **init_kwargs : Any
        Keyword arguments forwarded to the plugin class constructor.

    Returns
    -------
    plugin : Plugin
        Instantiated plugin wrapped in :class:`Plugin`.

    Raises
    ------
    ParameterKeyError
        If no plugin named ``name`` is registered.
    ParameterValueError
        If ``name`` is empty, has conflicting registrations across
        distributions, or declares invalid static metadata.
    ParameterTypeError
        If ``name`` is not a ``str`` or the loaded entry point does not satisfy
        :class:`PluginProtocol` class attribute requirements.
    """
    ep, ep_info = _resolve_entry_point(name)
    cls = _load_and_validate_class(ep, ep_name=name)
    backend = cls(**init_kwargs)
    return Plugin(backend, ep_info=ep_info, init_kwargs=init_kwargs)
