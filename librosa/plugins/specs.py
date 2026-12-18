#!/usr/bin/env python
"""Declarative specifications and structural protocol for librosa plugins."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Final, Literal, Protocol

from ..exceptions import ParameterTypeError, ParameterValueError

if TYPE_CHECKING:
    from collections.abc import Sequence

    import bopp  # noqa: F401

__all__ = [
    "NamespaceName",
    "PluginInputSpec",
    "BoppOutputSpec",
    "ArrayOutputSpec",
    "EntryPointInfo",
    "PluginInfo",
    "PluginProtocol",
]

NamespaceName = Literal["numpy", "torch", "jax", "cupy", "array_api"]
_VALID_NAMESPACES: frozenset[str] = frozenset({"numpy", "torch", "jax", "cupy", "array_api"})
_MISSING: Final[object] = object()


def _validate_non_empty_str(value: Any, *, field_name: str) -> None:
    """Validate that ``value`` is a non-empty string."""
    if not isinstance(value, str):
        raise ParameterTypeError(f"{field_name} must be a str, got {type(value).__name__}.")
    if not value.strip():
        raise ParameterValueError(f"{field_name} must be a non-empty string.")


def _validate_optional_non_empty_str(value: Any, *, field_name: str) -> None:
    """Validate that ``value`` is ``None`` or a non-empty string."""
    if value is not None:
        _validate_non_empty_str(value, field_name=field_name)


def _validate_optional_positive_int(value: Any, *, field_name: str) -> None:
    """Validate that ``value`` is ``None`` or a positive ``int`` (excluding ``bool``)."""
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int):
        raise ParameterTypeError(f"{field_name} must be an int or None, got {type(value).__name__}.")
    if value <= 0:
        raise ParameterValueError(f"{field_name} must be positive, got {value}.")


@dataclass(frozen=True)
class PluginInputSpec:
    """Declarative audio input constraints for a librosa plugin.

    Parameters
    ----------
    namespaces : frozenset of NamespaceName, default=frozenset({"numpy"})
        Accepted canonical Array API backend namespaces. Including
        ``"array_api"`` acts as a wildcard accepting any Array API namespace.
    dtypes : tuple of str, default=("float32",)
        Permitted input dtype names in preference order; the first entry is the
        preferred target dtype when casting is required.
    sr : int, optional
        Required input sampling rate in Hz, or ``None`` if the plugin accepts
        arbitrary sampling rates.
    channels : int, optional
        Required input channel count (default ``1`` for mono), or ``None`` if
        the plugin accepts arbitrary channel counts.
    batchable : bool, default=False
        Whether the plugin accepts a leading batch axis.
    requires_contiguous : bool, default=True
        Whether the plugin requires C-contiguous, positively-strided input
        buffers.
    """

    namespaces: frozenset[NamespaceName] = frozenset({"numpy"})
    dtypes: tuple[str, ...] = ("float32",)
    sr: int | None = None
    channels: int | None = 1
    batchable: bool = False
    requires_contiguous: bool = True

    def __post_init__(self) -> None:
        """Validate input specification fields."""
        if not isinstance(self.namespaces, frozenset):
            raise ParameterTypeError(f"namespaces must be a frozenset, got {type(self.namespaces).__name__}.")
        if not self.namespaces:
            raise ParameterValueError("namespaces must contain at least one canonical namespace.")
        invalid_ns = [ns for ns in self.namespaces if not isinstance(ns, str) or ns not in _VALID_NAMESPACES]
        if invalid_ns:
            raise ParameterValueError(
                f"Invalid namespace(s) {invalid_ns!r}; expected a subset of {sorted(_VALID_NAMESPACES)}."
            )

        if not isinstance(self.dtypes, tuple):
            raise ParameterTypeError(f"dtypes must be a tuple of str, got {type(self.dtypes).__name__}.")
        if not self.dtypes:
            raise ParameterValueError("dtypes must contain at least one dtype name.")
        for dt in self.dtypes:
            _validate_non_empty_str(dt, field_name="dtypes entry")

        _validate_optional_positive_int(self.sr, field_name="sr")
        _validate_optional_positive_int(self.channels, field_name="channels")

        if not isinstance(self.batchable, bool):
            raise ParameterTypeError(f"batchable must be a bool, got {type(self.batchable).__name__}.")
        if not isinstance(self.requires_contiguous, bool):
            raise ParameterTypeError(
                f"requires_contiguous must be a bool, got {type(self.requires_contiguous).__name__}."
            )


@dataclass(frozen=True)
class BoppOutputSpec:
    """Declarative specification for a BOPP annotation plugin output.

    Fields set to ``None`` are unconstrained (not statically guaranteed by the
    plugin). ``groupings`` specifies a required subset of grouping keys that
    emitted annotations are guaranteed to carry.

    Parameters
    ----------
    description : str
        Human-readable summary of this output.
    payload : str
        BOPP payload type identifier (e.g. ``"beat"``, ``"chord"``, ``"note"``).
    extent : str, optional
        Guaranteed BOPP extent type identifier (e.g. ``"time"``,
        ``"time_interval"``), or ``None`` if unconstrained.
    confidence : str, optional
        Guaranteed BOPP confidence type identifier (e.g. ``"likelihood"``), or
        ``None`` if unconstrained.
    disjoint : bool, optional
        Whether emitted intervals are guaranteed disjoint, or ``None`` if
        unconstrained.
    exhaustive : bool, optional
        Whether emitted intervals are guaranteed exhaustive, or ``None`` if
        unconstrained.
    groupings : frozenset of str, default=frozenset()
        Required subset of grouping names guaranteed to be present on emitted
        annotations.
    """

    description: str
    payload: str
    extent: str | None = None
    confidence: str | None = None
    disjoint: bool | None = None
    exhaustive: bool | None = None
    groupings: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        """Validate BOPP output specification fields."""
        _validate_non_empty_str(self.description, field_name="description")
        _validate_non_empty_str(self.payload, field_name="payload")
        _validate_optional_non_empty_str(self.extent, field_name="extent")
        _validate_optional_non_empty_str(self.confidence, field_name="confidence")

        if self.disjoint is not None and not isinstance(self.disjoint, bool):
            raise ParameterTypeError(f"disjoint must be a bool or None, got {type(self.disjoint).__name__}.")
        if self.exhaustive is not None and not isinstance(self.exhaustive, bool):
            raise ParameterTypeError(f"exhaustive must be a bool or None, got {type(self.exhaustive).__name__}.")
        if not isinstance(self.groupings, frozenset):
            raise ParameterTypeError(f"groupings must be a frozenset of str, got {type(self.groupings).__name__}.")
        for grp in self.groupings:
            _validate_non_empty_str(grp, field_name="groupings entry")


@dataclass(frozen=True)
class ArrayOutputSpec:
    """Declarative specification for a dense array plugin output.

    ``axes`` documents the trailing semantic axes of the returned array; when
    present, ``"time"`` must appear last.

    Parameters
    ----------
    description : str
        Human-readable summary of this output.
    axes : tuple of str, default=()
        Documentary trailing axis labels (e.g. ``("freq", "time")`` or
        ``("embedding", "time")``). When ``"time"`` is present, it must be the
        final axis.
    rate : float or {"input"}, optional
        Output temporal frame rate in Hz, ``"input"`` if it matches the input
        sampling rate, or ``None`` if non-temporal / variable.
    """

    description: str
    axes: tuple[str, ...] = ()
    rate: float | Literal["input"] | None = None

    def __post_init__(self) -> None:
        """Validate dense array output specification fields."""
        _validate_non_empty_str(self.description, field_name="description")

        if not isinstance(self.axes, tuple):
            raise ParameterTypeError(f"axes must be a tuple of str, got {type(self.axes).__name__}.")
        for axis in self.axes:
            _validate_non_empty_str(axis, field_name="axes entry")
        if "time" in self.axes and (self.axes[-1] != "time" or self.axes.count("time") != 1):
            raise ParameterValueError(
                f"axes may include 'time' at most once and only as the last axis; got {self.axes!r}."
            )

        if self.rate is not None and self.rate != "input":
            if isinstance(self.rate, bool) or not isinstance(self.rate, (int, float)):
                raise ParameterTypeError(
                    f"rate must be a positive float, 'input', or None, got {type(self.rate).__name__}."
                )
            if not math.isfinite(self.rate) or self.rate <= 0:
                raise ParameterValueError(f"rate must be a positive finite number, got {self.rate!r}.")


@dataclass(frozen=True)
class EntryPointInfo:
    """Metadata for a discovered plugin entry point without importing it.

    Parameters
    ----------
    name : str
        Registered entry-point name in the ``"librosa.plugins"`` group.
    value : str
        Entry-point target specification (``"package.module:ClassName"``).
    dist_name : str, optional
        Providing distribution name, if available from package metadata.
    dist_version : str, optional
        Providing distribution version, if available from package metadata.
    """

    name: str
    value: str
    dist_name: str | None
    dist_version: str | None

    def __post_init__(self) -> None:
        """Validate entry-point metadata fields."""
        _validate_non_empty_str(self.name, field_name="name")
        _validate_non_empty_str(self.value, field_name="value")
        _validate_optional_non_empty_str(self.dist_name, field_name="dist_name")
        _validate_optional_non_empty_str(self.dist_version, field_name="dist_version")


@dataclass(frozen=True)
class PluginInfo:
    """Validated static metadata for a loaded plugin class.

    Parameters
    ----------
    name : str
        Canonical plugin identifier declared by ``cls.name``.
    description : str
        Human-readable summary declared by ``cls.description``.
    input_spec : PluginInputSpec
        Input constraints declared by ``cls.input_spec``.
    outputs : Mapping[str, BoppOutputSpec | ArrayOutputSpec]
        Read-only mapping of output names to declarative output specifications.
    dist_name : str, optional
        Providing distribution name, if available from package metadata.
    dist_version : str, optional
        Providing distribution version, if available from package metadata.
    """

    name: str
    description: str
    input_spec: PluginInputSpec
    outputs: Mapping[str, BoppOutputSpec | ArrayOutputSpec]
    dist_name: str | None
    dist_version: str | None

    def __post_init__(self) -> None:
        """Validate metadata fields and freeze ``outputs`` into a read-only proxy."""
        _validate_non_empty_str(self.name, field_name="name")
        _validate_non_empty_str(self.description, field_name="description")
        if not isinstance(self.input_spec, PluginInputSpec):
            raise ParameterTypeError(f"input_spec must be a PluginInputSpec, got {type(self.input_spec).__name__}.")
        _validate_outputs_mapping(self.outputs, context="PluginInfo")
        _validate_optional_non_empty_str(self.dist_name, field_name="dist_name")
        _validate_optional_non_empty_str(self.dist_version, field_name="dist_version")
        object.__setattr__(self, "outputs", MappingProxyType(dict(self.outputs)))


def _validate_outputs_mapping(outputs: Any, *, context: str) -> None:
    """Validate that ``outputs`` is a non-empty mapping of valid output specs."""
    if not isinstance(outputs, Mapping):
        raise ParameterTypeError(f"{context} attribute 'outputs' must be a Mapping, got {type(outputs).__name__}.")
    if not outputs:
        raise ParameterValueError(f"{context} attribute 'outputs' must be non-empty.")
    for out_name, out_spec in outputs.items():
        _validate_non_empty_str(out_name, field_name=f"{context} output name")
        if not isinstance(out_spec, (BoppOutputSpec, ArrayOutputSpec)):
            raise ParameterTypeError(
                f"{context} output {out_name!r} must be a BoppOutputSpec or ArrayOutputSpec, "
                f"got {type(out_spec).__name__}."
            )


def _validate_plugin_class(cls: Any, *, ep_name: str) -> None:
    """Validate that ``cls`` satisfies required :class:`PluginProtocol` class attributes."""
    if not isinstance(cls, type):
        raise ParameterTypeError(f"Plugin entry point {ep_name!r} must resolve to a class, got {type(cls).__name__}.")

    attrs: dict[str, Any] = {}
    for attr in ("name", "description", "input_spec", "outputs"):
        val = getattr(cls, attr, _MISSING)
        if val is _MISSING:
            raise ParameterTypeError(
                f"Plugin class {cls.__name__!r} (entry point {ep_name!r}) "
                f"is missing required class attribute {attr!r}."
            )
        attrs[attr] = val

    _validate_non_empty_str(attrs["name"], field_name=f"Plugin {ep_name!r} attribute 'name'")
    _validate_non_empty_str(attrs["description"], field_name=f"Plugin {ep_name!r} attribute 'description'")

    input_spec = attrs["input_spec"]
    if not isinstance(input_spec, PluginInputSpec):
        raise ParameterTypeError(
            f"Plugin {ep_name!r} attribute 'input_spec' must be a PluginInputSpec, got {type(input_spec).__name__}."
        )

    _validate_outputs_mapping(attrs["outputs"], context=f"Plugin {ep_name!r}")

    if not callable(getattr(cls, "predict", None)):
        raise ParameterTypeError(
            f"Plugin class {cls.__name__!r} (entry point {ep_name!r}) must define a callable 'predict' method."
        )

    grad_capable = getattr(cls, "grad_capable", _MISSING)
    if grad_capable is not _MISSING and not isinstance(grad_capable, bool):
        raise ParameterTypeError(
            f"Plugin {ep_name!r} attribute 'grad_capable' must be a bool, got {type(grad_capable).__name__}."
        )


class PluginProtocol(Protocol):
    """Structural protocol implemented by librosa plugin backend classes.

    Plugin authors do not need to inherit from this protocol; any class
    defining the required class attributes and :meth:`predict` method satisfies
    it structurally.

    Notes
    -----
    Optional hooks queried via ``getattr`` by the :class:`Plugin` execution
    wrapper:

    - ``grad_capable: ClassVar[bool] = False`` — set to ``True`` if the backend
      preserves PyTorch autograd gradients when ``allow_grad=True``.
    - ``device: Any`` (instance attribute, default ``"cpu"``) — target device
      where the backend executes. JAX and generic ``"array_api"`` backends that
      preserve the caller's device/sharding should set ``device = None``.
    - ``resolve_output_spec(self, output: str) -> BoppOutputSpec | ArrayOutputSpec`` —
      optional instance hook returning a refined output specification after
      initialization (e.g. parameter-dependent frame rate or groupings).
    - ``get_params(self) -> dict[str, Any]`` — optional instance hook returning
      serializable configuration parameters for provenance/metadata recording.
    """

    name: ClassVar[str]
    description: ClassVar[str]
    input_spec: ClassVar[PluginInputSpec]
    outputs: ClassVar[Mapping[str, BoppOutputSpec | ArrayOutputSpec]]

    def predict(
        self,
        y: Any,
        sr: int,
        *,
        outputs: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run model inference on coerced audio ``y`` at sampling rate ``sr``.

        Parameters
        ----------
        y : Any
            Coerced audio array satisfying ``input_spec``.
        sr : int
            Sampling rate of ``y`` in Hz.
        outputs : Sequence of str, optional
            Optional subset of requested output keys from ``self.outputs``.
        **kwargs : Any
            Additional backend-specific inference keyword arguments.

        Returns
        -------
        results : dict of str to Any
            Mapping from output names to raw BOPP annotation payloads or dense
            arrays matching ``self.outputs``.
        """
        ...
