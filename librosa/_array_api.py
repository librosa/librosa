#!/usr/bin/env python
"""Internal Array API boundary, device, and coercion helpers.

This module establishes the minimal Array API foundation shared by v1.2
``librosa.plugins`` / ``librosa.display`` boundaries and the v2.0 Array API
migration. It uses :mod:`array_api_compat` exclusively for namespace and device
dispatch and never eagerly imports optional backends (``torch``, ``jax``,
``cupy``).
"""

from __future__ import annotations

import contextlib
import importlib
import sys
import warnings
from collections.abc import Callable, Sequence
from collections.abc import Set as AbstractSet
from typing import TYPE_CHECKING, Any, cast

import array_api_compat
import array_api_compat.numpy as _np_compat
import numpy as np

from ._config import get_strict_array_api
from .exceptions import (
    ArrayAPIFallbackWarning,
    LibrosaNotImplementedError,
    ParameterTypeError,
    ParameterValueError,
)

if TYPE_CHECKING:
    from types import ModuleType

    from ._typing import CanonicalNamespace

__all__ = [
    "get_namespace",
    "canonical_namespace",
    "array_device",
    "to_device",
    "_to_numpy",
    "is_jax_tracer",
    "torch_requires_grad",
    "coerce_array",
    "_fallback_to_numpy",
]

_VALID_CANONICAL_NAMESPACES: frozenset[str] = frozenset({"numpy", "torch", "jax", "cupy", "array_api"})
_BACKEND_MODULES: dict[str, str] = {
    "torch": "array_api_compat.torch",
    "cupy": "array_api_compat.cupy",
    "jax": "jax.numpy",
}
_NUMPY_SENTINEL: np.ndarray[tuple[int], np.dtype[np.float64]] = np.empty(0, dtype=np.float64)


# ---------------------------------------------------------------------------
# Namespace, device, and host conversion primitives
# ---------------------------------------------------------------------------


def get_namespace(*arrays: Any) -> tuple[ModuleType, bool]:
    """Return the common Array API namespace and whether it is NumPy.

    Python and NumPy scalars (``bool``, ``int``, ``float``, ``complex``,
    ``np.generic``) and ``None`` are ignored when determining the namespace. Python sequences (``list``,
    ``tuple``, ``memoryview``) are treated as NumPy array-likes without copying
    (and therefore raise ``TypeError`` if mixed with non-NumPy arrays; callers
    should not pass list-valued configuration arguments into ``get_namespace``).
    If no array inputs remain, the NumPy compatibility namespace is returned.

    Parameters
    ----------
    *arrays : Any
        One or more arrays, array-likes, scalars, or ``None``.

    Returns
    -------
    xp : types.ModuleType
        The Array API compatible namespace module from
        :func:`array_api_compat.array_namespace`.
    is_numpy : bool
        ``True`` if ``xp`` is a NumPy namespace according to
        :func:`array_api_compat.is_numpy_namespace`.

    Raises
    ------
    TypeError
        If inputs mix arrays from incompatible namespaces or include an
        unsupported non-array object.
    """
    filtered: list[Any] = []
    saw_numpy_like = False
    for arr in arrays:
        if arr is None or isinstance(arr, (bool, int, float, complex, np.generic)):
            continue
        if isinstance(arr, (list, tuple, memoryview)):
            saw_numpy_like = True
        else:
            filtered.append(arr)

    if not filtered:
        return _np_compat, True

    if saw_numpy_like:
        filtered.append(_NUMPY_SENTINEL)

    xp = array_api_compat.array_namespace(*filtered)
    return xp, bool(array_api_compat.is_numpy_namespace(xp))


def canonical_namespace(xp: ModuleType) -> CanonicalNamespace:
    """Classify an Array API namespace into a canonical backend identifier.

    Uses :func:`array_api_compat.is_numpy_namespace`,
    :func:`array_api_compat.is_torch_namespace`,
    :func:`array_api_compat.is_jax_namespace`, and
    :func:`array_api_compat.is_cupy_namespace` without inspecting raw
    ``xp.__name__`` strings or triggering eager backend imports.

    Parameters
    ----------
    xp : types.ModuleType
        An Array API namespace module (native or ``array_api_compat`` wrapper).

    Returns
    -------
    name : {"numpy", "torch", "jax", "cupy", "array_api"}
        Canonical backend label.
    """
    if array_api_compat.is_numpy_namespace(xp):
        return "numpy"
    if array_api_compat.is_torch_namespace(xp):
        return "torch"
    if array_api_compat.is_jax_namespace(xp):
        return "jax"
    if array_api_compat.is_cupy_namespace(xp):
        return "cupy"
    return "array_api"


def array_device(x: Any) -> Any:
    """Return the Array API device of ``x`` via :func:`array_api_compat.device`.

    Parameters
    ----------
    x : Any
        An Array API compatible array instance.

    Returns
    -------
    dev : Any
        The device object reported by :func:`array_api_compat.device`.
    """
    return array_api_compat.device(x)


def to_device(x: Any, dev: Any, *, stream: int | Any | None = None) -> Any:
    """Move ``x`` to ``dev`` via :func:`array_api_compat.to_device`.

    Parameters
    ----------
    x : Any
        An Array API compatible array instance.
    dev : Any
        Target device accepted by the array's backend.
    stream : int or Any, optional
        Optional backend stream passed through to
        :func:`array_api_compat.to_device`.

    Returns
    -------
    moved : Any
        Array located on ``dev``.
    """
    return array_api_compat.to_device(x, dev, stream=stream)


def _to_numpy(x: Any) -> np.ndarray[Any, Any]:
    """Convert an array from any supported backend to a host NumPy ``ndarray``.

    NumPy arrays are returned directly without copying. PyTorch tensors are
    transferred via ``x.detach().cpu().numpy()``, CuPy arrays via ``x.get()``,
    JAX and Dask arrays via ``np.asarray(x)``, and generic Array API arrays via
    DLPack (moving to the backend's default CPU device first if needed).

    .. note::
        This is an internal, unguarded host-conversion primitive (it silently
        detaches PyTorch autograd graphs). Display/serialization boundaries may
        call it directly, whereas computational callers must enforce
        :func:`is_jax_tracer` and :func:`torch_requires_grad` guards first
        (via :func:`coerce_array` or :func:`_fallback_to_numpy`).

    Parameters
    ----------
    x : Any
        Input array or array-like.

    Returns
    -------
    array : np.ndarray
        Host NumPy array view or copy.
    """
    if isinstance(x, np.ndarray):
        return x
    if array_api_compat.is_torch_array(x):
        return cast("np.ndarray[Any, Any]", x.detach().resolve_conj().resolve_neg().cpu().numpy())
    if array_api_compat.is_cupy_array(x):
        return cast("np.ndarray[Any, Any]", x.get())
    if array_api_compat.is_jax_array(x) or array_api_compat.is_dask_array(x):
        return np.asarray(x)

    if hasattr(x, "__dlpack__"):
        try:
            return np.from_dlpack(x)
        except (BufferError, TypeError, ValueError, RuntimeError):
            if hasattr(x, "__array_namespace__"):
                try:
                    xp = array_api_compat.array_namespace(x)
                    if not _is_cpu_device(array_device(x)):
                        x_cpu = to_device(x, _resolve_device_for_xp(xp, "cpu"))
                        try:
                            return np.from_dlpack(x_cpu)
                        except (BufferError, TypeError, ValueError, RuntimeError):
                            return np.from_dlpack(xp.asarray(x_cpu, copy=True))
                    return np.from_dlpack(xp.asarray(x, copy=True))
                except (BufferError, TypeError, ValueError, RuntimeError):
                    if not hasattr(x, "__array__"):
                        raise
            if hasattr(x, "__array__"):
                return np.asarray(x)
            raise

    return np.asarray(x)


# ---------------------------------------------------------------------------
# Lazy safety predicates
# ---------------------------------------------------------------------------


def is_jax_tracer(x: Any) -> bool:
    """Return ``True`` if ``x`` is an active JAX tracer (e.g. inside ``jax.jit``).

    This check is lazy: if ``jax`` has not been imported, it returns ``False``
    immediately without importing JAX.

    Parameters
    ----------
    x : Any
        Object to inspect.

    Returns
    -------
    is_tracer : bool
        ``True`` if ``x`` is an instance of ``jax.core.Tracer``.
    """
    if isinstance(x, (np.ndarray, np.generic)) or ("jax" not in sys.modules and "jax.core" not in sys.modules):
        return False

    jax_core = sys.modules.get("jax.core") or getattr(sys.modules.get("jax"), "core", None)
    tracer_cls = getattr(jax_core, "Tracer", None)
    return isinstance(tracer_cls, type) and isinstance(x, tracer_cls)


def torch_requires_grad(x: Any) -> bool:
    """Return ``True`` if ``x`` is a PyTorch tensor tracking autograd gradients.

    This check is lazy: if ``torch`` has not been imported, it returns ``False``
    immediately without importing PyTorch. Non-PyTorch objects with a
    ``requires_grad`` attribute return ``False``.

    Parameters
    ----------
    x : Any
        Object to inspect.

    Returns
    -------
    requires_grad : bool
        ``True`` if ``x`` belongs to the PyTorch namespace and has
        ``requires_grad=True``.
    """
    return bool(array_api_compat.is_torch_array(x) and getattr(x, "requires_grad", False))


# ---------------------------------------------------------------------------
# Internal normalization, device, dtype, and bridging helpers
# ---------------------------------------------------------------------------


def _device_key(dev: Any) -> tuple[str, int | None]:
    """Normalize a backend device descriptor to ``(device_type, device_index)``."""
    if dev is None:
        return ("unknown", None)

    if isinstance(dev, str):
        text = dev.strip().lower()
        if text in {"cpu", "cpu_device"}:
            return ("cpu", None)
        if ":" in text:
            kind, idx_str = text.split(":", 1)
            if kind == "cpu":
                return ("cpu", None)
            if idx_str.isdigit():
                return (kind, int(idx_str))
        return (text, None)

    dev_type = getattr(dev, "type", None)
    if isinstance(dev_type, str):
        kind = dev_type.lower()
        if kind == "cpu":
            return ("cpu", None)
        idx = getattr(dev, "index", None)
        return (kind, int(idx) if isinstance(idx, int) else None)

    platform = getattr(dev, "platform", None)
    if isinstance(platform, str):
        plat = platform.lower()
        if plat == "cpu":
            return ("cpu", None)
        if plat == "gpu":
            plat = "cuda"
        dev_id = getattr(dev, "id", None)
        return (plat, int(dev_id) if isinstance(dev_id, int) else None)

    if type(dev).__module__.startswith("cupy") and hasattr(dev, "id"):
        return ("cuda", int(dev.id))

    text = str(dev).strip().lower()
    if text == "cpu_device" or "cpu_device" in repr(dev).lower():
        return ("cpu", None)
    return (text, None)


def _is_cpu_device(dev: Any) -> bool:
    """Return ``True`` if ``dev`` denotes a host CPU device."""
    return _device_key(dev)[0] == "cpu"


def _default_device_index(kind: str, *, ns: CanonicalNamespace | None = None) -> int:
    """Return the active default device index for ``kind`` (respecting ``ns``)."""
    if kind == "cuda":
        if ns in (None, "torch"):
            torch_mod = sys.modules.get("torch")
            cuda = getattr(torch_mod, "cuda", None)
            if cuda is not None and cuda.is_available():
                return int(cuda.current_device())
        if ns in (None, "cupy"):
            cupy_mod = sys.modules.get("cupy")
            if cupy_mod is not None:
                try:
                    return int(cupy_mod.cuda.Device().id)
                except (AttributeError, RuntimeError):
                    pass
    return 0


def _devices_match(src_dev: Any, dst_dev: Any, *, ns: CanonicalNamespace | None = None) -> bool:
    """Return ``True`` if ``src_dev`` satisfies ``dst_dev`` (``None`` matches any device)."""
    if dst_dev is None or src_dev == dst_dev:
        return True

    src_kind, src_idx = _device_key(src_dev)
    dst_kind, dst_idx = _device_key(dst_dev)
    if src_kind == "unknown":
        return False
    if src_kind != dst_kind and not (ns in (None, "jax") and {src_kind, dst_kind} == {"cuda", "gpu"}):
        return False
    if src_kind == "cpu":
        return True
    resolved_src_idx = _default_device_index(src_kind, ns=ns) if src_idx is None else src_idx
    resolved_dst_idx = _default_device_index(dst_kind, ns=ns) if dst_idx is None else dst_idx
    return resolved_src_idx == resolved_dst_idx


def _namespace_devices(xp: ModuleType) -> list[Any] | None:
    """Return devices advertised by ``xp.__array_namespace_info__()``, or ``None``."""
    info_fn = getattr(xp, "__array_namespace_info__", None)
    if not callable(info_fn):
        return None
    info = info_fn()
    devices_fn = getattr(info, "devices", None)
    if callable(devices_fn):
        return list(devices_fn())
    default_fn = getattr(info, "default_device", None)
    if callable(default_fn):
        return [default_fn()]
    return None


def _namespace_supports_device(
    ns: CanonicalNamespace,
    target_device: Any,
    *,
    xp: ModuleType | None = None,
) -> bool:
    """Return ``True`` if canonical namespace ``ns`` can reside on ``target_device``."""
    if target_device is None:
        return True
    kind, _ = _device_key(target_device)
    if ns == "numpy":
        return kind == "cpu"
    if ns == "cupy":
        return kind == "cuda"
    if ns == "torch":
        return kind not in {"tpu", "gpu"}
    if ns == "jax":
        return kind in {"cpu", "cuda", "gpu", "tpu"}
    devices = _namespace_devices(xp) if xp is not None else None
    return True if devices is None else any(_devices_match(dev, target_device) for dev in devices)


def _resolve_device_for_xp(xp: ModuleType, target_device: Any) -> Any:
    """Translate ``target_device`` into a device object accepted by ``xp``."""
    ns = canonical_namespace(xp)
    if ns == "numpy":
        if target_device is None or _is_cpu_device(target_device):
            return "cpu"
        raise ParameterValueError(
            f"Target namespace 'numpy' only supports CPU devices, got target_device={target_device!r}."
        )

    if ns == "torch":
        torch_mod = importlib.import_module("torch")
        if isinstance(target_device, torch_mod.device):
            return target_device
        if target_device is None or _is_cpu_device(target_device):
            return torch_mod.device("cpu")
        kind, idx = _device_key(target_device)
        try:
            return torch_mod.device(kind) if idx is None else torch_mod.device(kind, idx)
        except RuntimeError as exc:
            raise ParameterValueError(f"Unsupported PyTorch device {target_device!r}.") from exc

    if ns == "cupy":
        cupy_mod = importlib.import_module("cupy")
        if target_device is None:
            return cupy_mod.cuda.Device(_default_device_index("cuda", ns="cupy"))
        if isinstance(target_device, cupy_mod.cuda.Device):
            return target_device
        kind, idx = _device_key(target_device)
        if kind != "cuda":
            raise ParameterValueError(
                f"Target namespace 'cupy' only supports CUDA devices, got target_device={target_device!r}."
            )
        return cupy_mod.cuda.Device(_default_device_index("cuda", ns="cupy") if idx is None else idx)

    if ns == "jax":
        if target_device is None or getattr(target_device, "platform", None) is not None:
            return target_device
        jax_mod = importlib.import_module("jax")
        kind, idx = _device_key(target_device)
        backend = "gpu" if kind == "cuda" else kind
        try:
            devices = jax_mod.devices(backend)
        except RuntimeError as exc:
            raise ParameterValueError(f"Requested JAX device {target_device!r} is unavailable.") from exc
        dev_idx = 0 if idx is None else idx
        if not (0 <= dev_idx < len(devices)):
            raise ParameterValueError(
                f"Requested JAX device {target_device!r} is unavailable (found {len(devices)} {backend!r} devices)."
            )
        return devices[dev_idx]

    if ns == "array_api" and target_device is not None:
        devices = _namespace_devices(xp)
        if devices is not None:
            for dev in devices:
                if _devices_match(dev, target_device):
                    return dev
            if _is_cpu_device(target_device):
                raise ParameterValueError("Namespace 'array_api' does not expose a CPU device.")

    return target_device


def _canonical_dtype_name(dtype: Any) -> str:
    """Extract a backend-agnostic canonical dtype name (e.g. ``"float32"``)."""
    if isinstance(dtype, np.dtype):
        return str(dtype.name)
    if isinstance(dtype, (type, str)):
        raw = dtype.strip().rsplit(".", 1)[-1] if isinstance(dtype, str) else dtype
        try:
            return str(np.dtype(raw).name)
        except TypeError:
            return str(raw)
    text = str(dtype)
    if "." in text:
        text = text.rsplit(".", 1)[-1]
    return text.strip("'>\"")


def _resolve_dtype(xp: ModuleType, dtype: Any) -> Any:
    """Resolve a target dtype object for namespace ``xp``."""
    name = _canonical_dtype_name(dtype)
    if array_api_compat.is_numpy_namespace(xp):
        try:
            resolved_np = np.dtype(name)
        except TypeError as exc:
            raise ParameterValueError(f"Unsupported NumPy dtype {dtype!r}.") from exc
        if resolved_np.type.__module__ != "numpy":
            raise ParameterValueError(f"Unsupported native NumPy dtype {dtype!r}.")
        return resolved_np

    if array_api_compat.is_jax_namespace(xp) and name in {"float64", "complex128", "int64", "uint64"}:
        jax_cfg = getattr(sys.modules.get("jax"), "config", None)
        if jax_cfg is not None and not getattr(jax_cfg, "x64_enabled", getattr(jax_cfg, "jax_enable_x64", True)):
            raise ParameterValueError(f"Target dtype {dtype!r} requires JAX x64 mode (jax_enable_x64=True).")

    resolved = getattr(xp, name, None) or (getattr(xp, "bool_", None) if name == "bool" else None)
    if resolved is not None:
        return resolved

    raise ParameterValueError(
        f"Target dtype {dtype!r} (canonical {name!r}) is not supported by namespace {canonical_namespace(xp)!r}."
    )


def _dtype_matches(x: Any, target_dtypes: tuple[Any, ...] | None) -> bool:
    """Return ``True`` if ``x.dtype`` satisfies ``target_dtypes``."""
    if target_dtypes is None:
        return True
    src_name = _canonical_dtype_name(x.dtype)
    return src_name in {_canonical_dtype_name(dt) for dt in target_dtypes}


def _normalize_target_namespaces(
    target_namespaces: Sequence[CanonicalNamespace] | AbstractSet[CanonicalNamespace] | CanonicalNamespace,
) -> tuple[CanonicalNamespace, ...]:
    """Validate and normalize ``target_namespaces`` to a non-empty tuple."""
    is_set = isinstance(target_namespaces, AbstractSet)
    raw_items: tuple[Any, ...] = (
        (target_namespaces,) if isinstance(target_namespaces, str) else tuple(target_namespaces)
    )

    if not raw_items:
        raise ParameterValueError("target_namespaces must contain at least one namespace.")
    for item in raw_items:
        if not isinstance(item, str) or item not in _VALID_CANONICAL_NAMESPACES:
            raise ParameterValueError(
                f"Invalid target namespace {item!r}; expected one of {sorted(_VALID_CANONICAL_NAMESPACES)}."
            )
    if is_set:
        raw_items = tuple(sorted(raw_items, key=lambda ns: (ns != "numpy" and ns not in sys.modules, ns)))
    return cast("tuple[CanonicalNamespace, ...]", raw_items)


def _normalize_target_dtypes(
    target_dtypes: Sequence[Any] | AbstractSet[Any] | Any | None,
) -> tuple[Any, ...] | None:
    """Normalize ``target_dtypes`` to ``None`` or a non-empty tuple."""
    if target_dtypes is None:
        return None
    if isinstance(target_dtypes, (str, np.dtype, type)):
        return (target_dtypes,)
    if isinstance(target_dtypes, AbstractSet):
        items = tuple(sorted(target_dtypes, key=_canonical_dtype_name))
    elif isinstance(target_dtypes, Sequence):
        items = tuple(target_dtypes)
    else:
        return (target_dtypes,)

    if not items:
        raise ParameterValueError("target_dtypes must be None or a non-empty collection of dtypes.")
    return items


def _select_target(
    target_namespaces: tuple[CanonicalNamespace, ...],
    target_device: Any,
    target_dtypes: tuple[Any, ...] | None = None,
) -> tuple[CanonicalNamespace, ModuleType, tuple[Any, ...] | None]:
    """Select a concrete ``(namespace, module, filtered_dtypes)`` satisfying device and dtype constraints."""
    concrete = [ns for ns in target_namespaces if ns != "array_api"]
    if not concrete:
        raise ParameterValueError(
            "Cannot materialize a concrete array for generic target namespace 'array_api' "
            "from a different source namespace."
        )
    device_compatible = [ns for ns in concrete if _namespace_supports_device(ns, target_device)]
    if not device_compatible:
        raise ParameterValueError(
            f"None of target namespace(s) {target_namespaces!r} support target_device={target_device!r}."
        )

    dtype_err = ParameterValueError(
        f"None of target namespace(s) {target_namespaces!r} support target_device={target_device!r} "
        f"with target_dtypes={target_dtypes!r}."
    )
    last_error: Exception = dtype_err
    saw_dtype_mismatch = False
    for candidate in device_compatible:
        try:
            cand_xp = _get_namespace_module(candidate)
        except ImportError as exc:
            if not saw_dtype_mismatch:
                last_error = exc
            continue
        try:
            filtered_dtypes = _filter_target_dtypes(cand_xp, target_dtypes)
        except ParameterValueError:
            saw_dtype_mismatch = True
            last_error = dtype_err
            continue
        return candidate, cand_xp, filtered_dtypes

    raise last_error


def _get_namespace_module(target_ns: CanonicalNamespace) -> ModuleType:
    """Lazily import and return the compatibility namespace module for ``target_ns``."""
    if target_ns == "numpy":
        return _np_compat
    mod_name = _BACKEND_MODULES.get(target_ns)
    if mod_name is not None:
        return importlib.import_module(mod_name)
    raise ParameterValueError(
        "Cannot materialize a concrete array for generic target namespace 'array_api' "
        "from a different source namespace."
    )


def _is_contiguous(x: Any) -> bool:
    """Return ``True`` if ``x`` is C-contiguous with non-negative strides."""
    if isinstance(x, np.ndarray):
        return bool(x.flags.c_contiguous) and all(stride >= 0 for stride in x.strides)
    is_contig = getattr(x, "is_contiguous", None)
    if callable(is_contig):
        return bool(is_contig())
    flags = getattr(x, "flags", None)
    if flags is not None and hasattr(flags, "c_contiguous"):
        strides = getattr(x, "strides", None)
        non_neg = True if not isinstance(strides, tuple) else all(stride >= 0 for stride in strides)
        return bool(flags.c_contiguous) and non_neg
    return True


def _finalize_dtype_and_contiguity(
    x: Any,
    xp: ModuleType,
    target_dtypes: tuple[Any, ...] | None,
    requires_contiguous: bool,
) -> Any:
    """Apply target dtype casting and C-contiguity in namespace ``xp``."""
    needs_cast = target_dtypes is not None and not _dtype_matches(x, target_dtypes)
    needs_contig = requires_contiguous and not _is_contiguous(x)

    if needs_cast and target_dtypes is not None and needs_contig and array_api_compat.is_numpy_namespace(xp):
        return np.array(x, dtype=_resolve_dtype(xp, target_dtypes[0]), order="C", copy=True)

    out = x
    if needs_cast and target_dtypes is not None:
        out = xp.astype(out, _resolve_dtype(xp, target_dtypes[0]), copy=False)
        if not _dtype_matches(out, target_dtypes):
            raise ParameterValueError(
                f"Namespace {canonical_namespace(xp)!r} could not cast array to any of "
                f"target_dtypes={target_dtypes!r} (got {out.dtype!r})."
            )
    if requires_contiguous and not _is_contiguous(out):
        ns = canonical_namespace(xp)
        if ns == "numpy":
            out = np.array(out, order="C", copy=True)
        elif ns == "torch":
            out = out.contiguous()
        elif ns == "cupy":
            out = xp.array(out, order="C", copy=True)
        else:
            out = xp.asarray(out, copy=True)
    return out


def _filter_target_dtypes(
    target_xp: ModuleType,
    target_dtypes: tuple[Any, ...] | None,
) -> tuple[Any, ...] | None:
    """Filter ``target_dtypes`` to entries supported by ``target_xp``."""
    if target_dtypes is None:
        return None
    supported: list[Any] = []
    for dt in target_dtypes:
        try:
            _resolve_dtype(target_xp, dt)
        except ParameterValueError:
            continue
        supported.append(dt)
    if not supported:
        raise ParameterValueError(
            f"None of target_dtypes={target_dtypes!r} are supported by namespace {canonical_namespace(target_xp)!r}."
        )
    return tuple(supported)


def _try_precast_in_source(
    x: Any,
    src_xp: ModuleType,
    target_dtypes: tuple[Any, ...] | None,
    *,
    requires_contiguous: bool = False,
) -> Any:
    """Cast ``x`` to the preferred target dtype in ``src_xp`` when supported."""
    if target_dtypes is None or _dtype_matches(x, target_dtypes):
        return x
    try:
        src_dt = _resolve_dtype(src_xp, target_dtypes[0])
    except ParameterValueError:
        return x
    if requires_contiguous and array_api_compat.is_numpy_namespace(src_xp):
        return np.array(x, dtype=src_dt, order="C", copy=True)
    try:
        return src_xp.astype(x, src_dt, copy=False)
    except (TypeError, RuntimeError):
        return x


def _ensure_safe_numpy(
    arr: np.ndarray[Any, Any],
    *,
    require_writeable: bool = False,
    require_contiguous: bool = False,
) -> np.ndarray[Any, Any]:
    """Return a native-byte-order, positively-strided NumPy buffer satisfying backend constraints."""
    non_native = not arr.dtype.isnative
    bad_layout = (not _is_contiguous(arr)) if require_contiguous else any(stride < 0 for stride in arr.strides)
    if (require_writeable and not arr.flags.writeable) or non_native or bad_layout:
        native_dtype = arr.dtype.newbyteorder("=") if non_native else arr.dtype
        return np.array(arr, dtype=native_dtype, order="C", copy=True)
    return arr


def _bridge_dlpack(
    x: Any,
    src_xp: ModuleType,
    target_ns: CanonicalNamespace,
    target_xp: ModuleType,
) -> Any:
    """Bridge ``x`` to ``target_ns`` on the same device via DLPack without host copies.

    Zero-copy when the source buffer is compatible and writable; performs a
    same-device copy when required by the target (e.g., immutable sources such
    as JAX bridged to PyTorch, strided/non-native buffers bridged to JAX, or
    opaque backends such as ``array_api_strict`` with negative strides).
    """

    def _load_with_contig_retry(loader: Callable[[Any], Any], obj: Any, *, already_copied: bool = False) -> Any:
        if not hasattr(obj, "__dlpack__"):
            raise BufferError(
                f"Cannot bridge {type(obj).__name__} to {target_ns!r} via DLPack: "
                "object does not implement __dlpack__."
            )
        try:
            return loader(obj)
        except (BufferError, TypeError, ValueError, RuntimeError):
            if already_copied or isinstance(obj, np.ndarray) or not hasattr(obj, "__array_namespace__"):
                raise
            return loader(src_xp.asarray(obj, copy=True))

    if target_ns == "torch":
        needs_clone = False
        already_copied = False
        if isinstance(x, np.ndarray):
            x_ready: Any = _ensure_safe_numpy(x, require_writeable=True)
        else:
            strides = getattr(x, "strides", None)
            if isinstance(strides, tuple) and any(s < 0 for s in strides):
                x_ready = src_xp.asarray(x, copy=True)
                already_copied = True
            else:
                x_ready = x
            needs_clone = not array_api_compat.is_writeable_array(x_ready)

        torch_mod = importlib.import_module("torch")
        try:
            out = _load_with_contig_retry(torch_mod.from_dlpack, x_ready, already_copied=already_copied)
        except (BufferError, TypeError, ValueError, RuntimeError):
            if isinstance(x_ready, np.ndarray):
                out = torch_mod.from_numpy(x_ready)
            else:
                raise
        return out.clone() if needs_clone else out

    if array_api_compat.is_torch_array(x):
        x = x.resolve_conj().resolve_neg()

    if target_ns == "numpy":
        return _load_with_contig_retry(np.from_dlpack, x)

    if target_ns == "jax":
        already_copied = False
        if isinstance(x, np.ndarray):
            x = _ensure_safe_numpy(x, require_contiguous=True)
        elif not _is_contiguous(x):
            x = x.contiguous() if array_api_compat.is_torch_array(x) else src_xp.asarray(x, copy=True)
            already_copied = True
        from_dlpack = getattr(target_xp, "from_dlpack", None)
        loader = from_dlpack if callable(from_dlpack) else importlib.import_module("jax.dlpack").from_dlpack
        return _load_with_contig_retry(loader, x, already_copied=already_copied)

    if target_ns == "cupy":
        return _load_with_contig_retry(importlib.import_module("cupy").from_dlpack, x)

    raise BufferError(f"DLPack bridging to target namespace {target_ns!r} is not supported.")


def _from_numpy(
    arr: np.ndarray[Any, Any],
    target_ns: CanonicalNamespace,
    target_xp: ModuleType,
    target_device: Any,
) -> Any:
    """Wrap a host NumPy array onto ``(target_xp, target_device)``."""
    if target_ns == "numpy":
        if target_device is not None and not _is_cpu_device(target_device):
            raise ParameterValueError(
                f"Target namespace 'numpy' only supports CPU devices, got target_device={target_device!r}."
            )
        return arr

    resolved_dev = None if target_device is None else _resolve_device_for_xp(target_xp, target_device)

    if target_ns == "torch":
        out: Any = importlib.import_module("torch").from_numpy(_ensure_safe_numpy(arr, require_writeable=True))
        if resolved_dev is not None and not _devices_match(array_device(out), resolved_dev, ns="torch"):
            out = to_device(out, resolved_dev)
        return out

    if resolved_dev is not None:
        try:
            return target_xp.asarray(arr, device=resolved_dev)
        except TypeError:
            pass

    out = target_xp.asarray(arr)
    if resolved_dev is not None and not _devices_match(array_device(out), resolved_dev, ns=target_ns):
        out = to_device(out, resolved_dev)
    return out


def _check_safety_guards(
    x: Any,
    *,
    src_ns: CanonicalNamespace,
    allow_jax_tracer: bool,
    allow_torch_grad: bool,
    action: str,
    grad_detail: str = "",
) -> None:
    """Enforce unconditional JAX tracer and PyTorch ``requires_grad`` safety guards."""
    if not allow_jax_tracer and is_jax_tracer(x):
        raise LibrosaNotImplementedError(
            f"Cannot {action} with a JAX tracer inside a JAX transformation (jit/vmap/grad)."
        )
    if not allow_torch_grad and src_ns == "torch" and torch_requires_grad(x):
        detail = f" ({grad_detail})" if grad_detail else ""
        raise ParameterTypeError(
            f"Cannot {action} with a PyTorch tensor that has requires_grad=True{detail}; call .detach() explicitly."
        )


def _warn_or_raise_fallback(message: str, *, stacklevel: int) -> None:
    """Emit :class:`~librosa.ArrayAPIFallbackWarning` or raise in strict mode."""
    if get_strict_array_api():
        raise LibrosaNotImplementedError(message)
    warnings.warn(message, ArrayAPIFallbackWarning, stacklevel=stacklevel)


def _map_containers(obj: Any, fn: Callable[[Any], Any]) -> Any:
    """Recursively apply ``fn`` to leaves inside tuples, namedtuples, lists, and dicts."""
    if isinstance(obj, tuple):
        mapped = tuple(_map_containers(item, fn) for item in obj)
        return type(obj)(*mapped) if hasattr(obj, "_fields") else mapped
    if isinstance(obj, list):
        return [_map_containers(item, fn) for item in obj]
    if isinstance(obj, dict):
        return {key: _map_containers(val, fn) for key, val in obj.items()}
    return fn(obj)


# ---------------------------------------------------------------------------
# Boundary coercion and NumPy fallback
# ---------------------------------------------------------------------------


def coerce_array(
    x: Any,
    *,
    target_namespaces: Sequence[CanonicalNamespace] | AbstractSet[CanonicalNamespace] | CanonicalNamespace,
    target_device: Any,
    target_dtypes: Sequence[Any] | AbstractSet[Any] | Any | None = None,
    requires_contiguous: bool = True,
    allow_grad: bool = False,
    warn_on_device_transfer: bool = True,
    stacklevel: int = 2,
) -> Any:
    """Coerce an array to satisfy namespace, device, dtype, and contiguity constraints.

    Parameters
    ----------
    x : Any
        Input array (Array API compatible array or NumPy array-like).
    target_namespaces : CanonicalNamespace or Sequence or Set of CanonicalNamespace
        Permitted canonical destination namespaces (e.g. ``("numpy",)`` or
        ``("torch", "numpy")``). Including ``"array_api"`` acts as a wildcard
        that accepts any Array API compatible source namespace in place.
    target_device : Any
        Required destination device (e.g. ``"cpu"``, ``"cuda:0"``, a backend
        device object, or ``None`` to preserve the source device). Pass
        ``target_device=None`` when accepting traced JAX inputs (e.g. inside
        ``jax.jit``/``jax.vmap``/``jax.grad``) whose concrete device is not
        fixed at trace time.
    target_dtypes : Any, optional
        Optional allowed dtype or collection of dtypes. If ``x.dtype`` is not
        in ``target_dtypes``, the array is cast to the first entry.
    requires_contiguous : bool, default=True
        If ``True``, ensures the returned array is C-contiguous with
        non-negative strides.
    allow_grad : bool, default=False
        If ``False``, PyTorch tensors with ``requires_grad=True`` are rejected
        unconditionally. When ``True``, same-namespace PyTorch operations
        (including differentiable ``to_device`` moves, dtype casts, and
        ``.contiguous()``) preserve autograd, while any cross-framework
        transfer raises :class:`~librosa.ParameterTypeError`.
    warn_on_device_transfer : bool, default=True
        If ``True``, cross-device moves and host/device transfers emit
        :class:`~librosa.ArrayAPIFallbackWarning` (or raise under
        ``strict_array_api=True``). Set to ``False`` for callers that perform
        explicit, user-requested device placement (e.g. uploading CPU audio to
        a GPU plugin); same-device DLPack fallbacks and safety guards remain
        enforced regardless.
    stacklevel : int, default=2
        Stack level forwarded to :func:`warnings.warn`.

    Returns
    -------
    coerced : Any
        Array satisfying all target constraints. Returns ``x`` unchanged on the
        fast path when all constraints are already met.

    Raises
    ------
    LibrosaNotImplementedError
        If ``x`` is a JAX tracer requiring non-JAX or host coercion, or if a
        host/device bounce is required while ``strict_array_api=True``.
    ParameterTypeError
        If ``x`` is not a supported array type, or if ``torch_requires_grad(x)``
        is ``True`` and either ``allow_grad=False`` or a cross-framework
        transfer is required.
    ParameterValueError
        If ``target_namespaces``, ``target_device``, or ``target_dtypes`` is
        invalid or mutually incompatible.
    ImportError
        If all compatible destination backends in ``target_namespaces`` are not
        installed.
    """
    target_ns_tuple = _normalize_target_namespaces(target_namespaces)
    target_dtypes_tuple = _normalize_target_dtypes(target_dtypes)

    if isinstance(x, np.generic) or not array_api_compat.is_array_api_obj(x):
        if isinstance(x, (np.generic, list, tuple, memoryview, bool, int, float, complex)):
            x = np.asarray(x)
        else:
            raise ParameterTypeError(f"Expected an Array API compatible array or sequence, got {type(x).__name__}.")

    src_xp, _ = get_namespace(x)
    src_ns = canonical_namespace(src_xp)
    is_tracer = is_jax_tracer(x)
    if is_tracer:
        try:
            src_dev: Any = array_device(x)
        except (AttributeError, TypeError, ValueError, RuntimeError):
            src_dev = None
    else:
        src_dev = array_device(x)
    effective_device = src_dev if target_device is None else target_device

    other_targets = tuple(ns for ns in target_ns_tuple if ns != src_ns and ns != "array_api")
    same_ns_dtypes: tuple[Any, ...] | None = None
    ns_ok = ("array_api" in target_ns_tuple) or (src_ns in target_ns_tuple)
    if ns_ok and target_device is not None and not _namespace_supports_device(src_ns, effective_device, xp=src_xp):
        if not other_targets:
            raise ParameterValueError(
                f"Target namespace {src_ns!r} does not support target_device={effective_device!r}."
            )
        ns_ok = False
    if ns_ok:
        try:
            same_ns_dtypes = _filter_target_dtypes(src_xp, target_dtypes_tuple)
        except ParameterValueError:
            if not other_targets:
                raise
            ns_ok = False
    dev_ok = _devices_match(src_dev, effective_device, ns=src_ns)
    dtype_ok = _dtype_matches(x, same_ns_dtypes if ns_ok else target_dtypes_tuple)
    contig_ok = (not requires_contiguous) or _is_contiguous(x)

    # 1. Unconditional safety guards (enforced even when strict_array_api=False).
    if is_tracer or (src_ns == "torch" and torch_requires_grad(x)):
        grad_detail = (
            "allow_grad=False" if not allow_grad else f"cross-framework target_namespaces={target_ns_tuple!r}"
        )
        _check_safety_guards(
            x,
            src_ns=src_ns,
            allow_jax_tracer=ns_ok and (target_device is None or dev_ok),
            allow_torch_grad=allow_grad and ns_ok,
            action=f"coerce array to namespace(s) {target_ns_tuple!r} on device {effective_device!r}",
            grad_detail=grad_detail,
        )

    # 2. Fast-path pass-through when all constraints are already satisfied.
    if ns_ok and dev_ok and dtype_ok and contig_ok:
        return x

    # 3. Same-namespace path.
    if ns_ok:
        out = x
        if not dev_ok:
            resolved_dev = _resolve_device_for_xp(src_xp, effective_device)
            if warn_on_device_transfer:
                _warn_or_raise_fallback(
                    f"Moving array in namespace {src_ns!r} across devices ({src_dev!r} -> {effective_device!r}).",
                    stacklevel=stacklevel + 1,
                )
            if same_ns_dtypes is not None and not _dtype_matches(out, same_ns_dtypes):
                with contextlib.suppress(TypeError, RuntimeError):
                    out = src_xp.astype(out, _resolve_dtype(src_xp, same_ns_dtypes[0]), copy=False)
            out = to_device(out, resolved_dev)
        return _finalize_dtype_and_contiguity(out, src_xp, same_ns_dtypes, requires_contiguous)

    # 4. Cross-framework path.
    target_ns, target_xp, effective_dtypes = _select_target(target_ns_tuple, effective_device, target_dtypes_tuple)
    target_dev_ok = _devices_match(src_dev, effective_device, ns=target_ns)

    # 4a. Same-device DLPack bridge (zero-copy when writable; device-side clone for immutable sources).
    bridged = False
    x_precast: Any = x
    if target_dev_ok:
        x_precast = _try_precast_in_source(x, src_xp, effective_dtypes, requires_contiguous=requires_contiguous)
        try:
            out = _bridge_dlpack(x_precast, src_xp, target_ns, target_xp)
            bridged = True
        except (BufferError, TypeError, ValueError, RuntimeError):
            bridged = False

    if bridged:
        return _finalize_dtype_and_contiguity(out, target_xp, effective_dtypes, requires_contiguous)

    # 4b. Host<->device bounce (or non-DLPack fallback): warn or raise in strict mode.
    if target_dev_ok or warn_on_device_transfer:
        if target_dev_ok:
            reason = (
                "DLPack bridge is unavailable; falling back to NumPy copy"
                if _is_cpu_device(src_dev)
                else "DLPack bridge is unavailable; falling back to host conversion"
            )
        else:
            reason = "requires a host transfer"
        _warn_or_raise_fallback(
            f"Coercing array from namespace {src_ns!r} (device={src_dev!r}) to "
            f"{target_ns!r} (device={effective_device!r}) {reason}.",
            stacklevel=stacklevel + 1,
        )
    if not target_dev_ok:
        x_precast = _try_precast_in_source(x, src_xp, effective_dtypes, requires_contiguous=requires_contiguous)
    out = _from_numpy(_to_numpy(x_precast), target_ns, target_xp, effective_device)
    return _finalize_dtype_and_contiguity(out, target_xp, effective_dtypes, requires_contiguous)


def _fallback_to_numpy(
    func: Callable[..., Any],
    *arrays: Any,
    reason: str | None = None,
    wrap_output: bool = True,
    stacklevel: int = 2,
    **kwargs: Any,
) -> Any:
    """Execute a NumPy-only callable on Array API inputs with safety and warning guards.

    When all inputs already belong to NumPy, ``func`` is called directly with no
    warning or wrapping overhead. For non-NumPy Array API inputs, this helper
    enforces the same unconditional JAX tracer and PyTorch ``requires_grad``
    guards as :func:`coerce_array`, emits :class:`~librosa.ArrayAPIFallbackWarning`
    (or raises :class:`~librosa.LibrosaNotImplementedError` when
    ``strict_array_api=True``), converts array inputs via :func:`_to_numpy`,
    invokes ``func``, and optionally wraps NumPy array outputs back onto the
    input namespace and device.

    Parameters
    ----------
    func : callable
        NumPy-backed function to execute.
    *arrays : Any
        Positional arguments forwarded to ``func`` (arrays are converted to NumPy
        when falling back; scalars and ``None`` pass through unchanged).
    reason : str, optional
        Optional human-readable explanation included in the fallback warning or
        strict-mode error message.
    wrap_output : bool, default=True
        If ``True``, recursively wrap ``np.ndarray`` outputs (including inside
        tuples, namedtuples, lists, and dicts) back onto the source namespace
        and device.
    stacklevel : int, default=2
        Stack level forwarded to :func:`warnings.warn`.
    **kwargs : Any
        Additional keyword arguments forwarded to ``func``. Any Array API objects
        in ``kwargs`` (including inside nested lists, tuples, or dicts) are
        checked by the same namespace/tracer/grad guards and converted to NumPy
        on fallback.

    Returns
    -------
    result : Any
        Return value of ``func``, wrapped onto the source namespace/device when
        ``wrap_output=True`` and a fallback occurred.

    Raises
    ------
    LibrosaNotImplementedError
        If any input is a JAX tracer, or if a non-NumPy fallback is attempted
        while ``strict_array_api=True``.
    ParameterTypeError
        If any input is a PyTorch tensor with ``requires_grad=True``.
    ParameterValueError
        If input arrays reside on different devices.
    """

    def _is_array_obj(val: Any) -> bool:
        return not isinstance(val, np.generic) and array_api_compat.is_array_api_obj(val)

    all_inputs: list[Any] = []

    def _collect_arrays(obj: Any) -> None:
        if _is_array_obj(obj):
            all_inputs.append(obj)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _collect_arrays(item)
        elif isinstance(obj, dict):
            for item in obj.values():
                _collect_arrays(item)

    _collect_arrays(arrays)
    _collect_arrays(kwargs)

    xp, is_numpy = get_namespace(*all_inputs)
    if is_numpy:
        return func(*arrays, **kwargs)

    src_ns = canonical_namespace(xp)
    func_name = getattr(func, "__qualname__", repr(func))

    # 1. Unconditional safety guards (even when strict_array_api=False).
    for item in all_inputs:
        _check_safety_guards(
            item,
            src_ns=src_ns,
            allow_jax_tracer=False,
            allow_torch_grad=False,
            action=f"fall back to NumPy for {func_name}",
        )

    src_dev = array_device(all_inputs[0])
    for item in all_inputs[1:]:
        other_dev = array_device(item)
        if not _devices_match(other_dev, src_dev, ns=src_ns):
            raise ParameterValueError(
                f"Inputs to {func_name} reside on different devices ({src_dev!r} vs {other_dev!r})."
            )

    # 2. Emit ArrayAPIFallbackWarning or raise under strict_array_api=True.
    detail = f": {reason}" if reason else ""
    _warn_or_raise_fallback(
        f"Falling back to NumPy for {func_name} from namespace {src_ns!r} (device={src_dev!r}){detail}.",
        stacklevel=stacklevel + 1,
    )

    # 3. Convert array inputs to host NumPy and invoke func.
    def _to_np_leaf(val: Any) -> Any:
        return _to_numpy(val) if _is_array_obj(val) else val

    np_arrays = _map_containers(arrays, _to_np_leaf)
    np_kwargs = _map_containers(kwargs, _to_np_leaf)
    result = func(*np_arrays, **np_kwargs)

    if not wrap_output:
        return result
    return _map_containers(result, lambda v: _from_numpy(v, src_ns, xp, src_dev) if isinstance(v, np.ndarray) else v)
