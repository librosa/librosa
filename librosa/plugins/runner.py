#!/usr/bin/env python
"""Execution wrapper for loaded librosa plugins.

Provides the :class:`Plugin` runner returned by :func:`librosa.plugins.load`,
handling input channel adaptation, resampling, Array API boundary coercion,
output shape/rate post-processing, BOPP contract validation, algorithm metadata
injection, and conditioning/intra-dict provenance ``parents`` remapping.
"""

from __future__ import annotations

import math
import os
import sys
from collections.abc import Mapping, Sequence
from types import MappingProxyType, ModuleType
from typing import TYPE_CHECKING, Any, Literal, cast

import array_api_compat
import numpy as np

from .._array_api import (
    _check_safety_guards,
    _devices_match,
    _fallback_to_numpy,
    _from_numpy,
    _is_cpu_device,
    _to_numpy,
    _warn_or_raise_fallback,
    array_device,
    canonical_namespace,
    coerce_array,
    get_namespace,
    is_jax_tracer,
    to_device,
    torch_requires_grad,
)
from ..core import audio as core_audio
from ..exceptions import (
    LibrosaNotImplementedError,
    ParameterKeyError,
    ParameterShapeError,
    ParameterTypeError,
    ParameterValueError,
)
from .specs import (
    _VALID_NAMESPACES,
    ArrayOutputSpec,
    BoppOutputSpec,
    EntryPointInfo,
    PluginInfo,
    PluginInputSpec,
    PluginProtocol,
    _validate_plugin_class,
)

if TYPE_CHECKING:
    from bopp.models.v1.annotation import Annotation as _BoppAnnotation

    from .specs import NamespaceName

__all__ = ["Plugin"]

_VALID_CHANNEL_MODES: frozenset[str] = frozenset({"mono", "independent", "error"})


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _import_bopp() -> Any:
    """Lazily import ``bopp`` with an actionable installation hint if missing."""
    try:
        import bopp
    except ImportError as exc:
        raise ImportError(
            "The 'bopp' package is required for BOPP annotation plugin outputs. "
            "Install it with `pip install 'librosa[plugins]'` or `pip install bopp>=0.1`."
        ) from exc
    return bopp


def _is_unset(val: Any) -> bool:
    """Return ``True`` if a BOPP/msgspec field is ``None`` or ``msgspec.UNSET``."""
    return val is None or (type(val).__name__ == "UnsetType" and type(val).__module__ == "msgspec")


def _bopp_tag(struct: Any) -> str | None:
    """Extract the msgspec discriminator tag from a BOPP facet struct."""
    if _is_unset(struct):
        return None
    config = getattr(struct, "__struct_config__", None)
    if config is not None:
        return cast("str | None", getattr(config, "tag", None))
    return None


def _validate_positive_sr(sr: Any, *, name: str = "sr") -> float:
    """Validate that ``sr`` is a finite positive real scalar (excluding ``bool``)."""
    if isinstance(sr, bool) or not isinstance(sr, (int, float, np.integer, np.floating)):
        raise ParameterTypeError(f"{name} must be a positive real number, got {type(sr).__name__}.")
    sr_float = float(sr)
    if not math.isfinite(sr_float) or sr_float <= 0.0:
        raise ParameterValueError(f"{name} must be a finite positive number, got {sr!r}.")
    return sr_float


def _safe_array_device(x: Any) -> Any:
    """Return ``array_device(x)``, yielding ``None`` for JAX tracers without a concrete device."""
    if is_jax_tracer(x):
        try:
            return array_device(x)
        except (AttributeError, TypeError, ValueError, RuntimeError):
            return None
    return array_device(x)


def _is_power_of_two_ratio(orig_sr: float, target_sr: float) -> bool:
    """Return ``True`` if ``target_sr / orig_sr`` is an exact power of 2."""
    if orig_sr == target_sr:
        return True
    ratio = orig_sr / target_sr if orig_sr > target_sr else target_sr / orig_sr
    if not math.isfinite(ratio):
        return False
    ratio_int = round(ratio)
    return (
        ratio_int >= 2
        and math.isclose(ratio, ratio_int, rel_tol=1e-12, abs_tol=0.0)
        and (ratio_int & (ratio_int - 1)) == 0
    )


def _resample_audio(
    arr: Any,
    *,
    orig_sr: float,
    target_sr: float,
    wrap_output: bool = True,
    stacklevel: int,
) -> Any:
    """Resample ``arr`` along axis -1, using ``kaiser2x`` for power-of-2 ratios else ``soxr_hq``."""
    if orig_sr == target_sr:
        return arr
    res_type = "kaiser2x" if _is_power_of_two_ratio(orig_sr, target_sr) else "soxr_hq"
    return _fallback_to_numpy(
        core_audio.resample,
        arr,
        orig_sr=orig_sr,
        target_sr=target_sr,
        res_type=res_type,
        axis=-1,
        reason=f"resampling audio from {orig_sr} Hz to {target_sr} Hz ({res_type})",
        wrap_output=wrap_output,
        stacklevel=stacklevel + 1,
    )


def _fix_length_axis_last(arr: Any, *, size: int) -> Any:
    """Trim or zero-pad ``arr`` along its trailing axis to ``size`` in its own namespace."""
    current = int(arr.shape[-1])
    if current == size:
        return arr
    if current > size:
        return arr[..., :size]

    pad_len = size - current
    arr_xp, arr_is_np = get_namespace(arr)
    pad_shape = (*arr.shape[:-1], pad_len)
    if arr_is_np:
        zeros: Any = np.zeros(pad_shape, dtype=arr.dtype)
        return np.concatenate([arr, zeros], axis=-1)

    arr_dev = _safe_array_device(arr)
    if arr_dev is not None:
        try:
            zeros = arr_xp.zeros(pad_shape, dtype=arr.dtype, device=arr_dev)
        except TypeError:
            zeros = arr_xp.zeros(pad_shape, dtype=arr.dtype)
    else:
        zeros = arr_xp.zeros(pad_shape, dtype=arr.dtype)
    return arr_xp.concat([arr, zeros], axis=-1)


def _json_sanitize(obj: Any) -> Any:
    """Recursively convert parameter values into JSON-serializable primitives."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else str(obj)
    if isinstance(obj, np.generic):
        return _json_sanitize(obj.item())
    if isinstance(obj, os.PathLike):
        raw_path = os.fspath(obj)
        return raw_path.decode(errors="replace") if isinstance(raw_path, bytes) else raw_path
    if isinstance(obj, Mapping):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return [_json_sanitize(v) for v in sorted(obj, key=repr)]
    return repr(obj)


def _collect_conditioning_parent_ids(kwargs: Mapping[str, Any]) -> list[str]:
    """Extract deterministic BOPP annotation IDs from any conditioning annotations in ``kwargs``."""
    if "bopp" not in sys.modules:
        return []
    bopp = sys.modules["bopp"]
    bopp_base = getattr(getattr(bopp, "base", None), "BoppBase", None)
    if bopp_base is None:
        return []

    found: list[str] = []

    def _walk(obj: Any) -> None:
        if isinstance(obj, bopp_base):
            ann_id = getattr(obj, "id", None)
            if _is_unset(ann_id):
                found.append(str(bopp.compute_annotation_id(obj)))
            else:
                found.append(str(ann_id))
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _walk(item)
        elif isinstance(obj, Mapping):
            for item in obj.values():
                _walk(item)

    _walk(kwargs)
    return list(dict.fromkeys(found))


def _resolve_output_target(
    xp: Any,
    device: Any,
    *,
    src_ns: NamespaceName,
    src_xp: ModuleType,
    src_dev: Any,
) -> tuple[NamespaceName, ModuleType | None, Any]:
    """Resolve destination ``(canonical_ns, concrete_xp, device)`` for array outputs."""
    if xp is None:
        out_ns: NamespaceName = src_ns
        out_xp: ModuleType | None = src_xp
    elif isinstance(xp, str):
        if xp not in _VALID_NAMESPACES:
            raise ParameterValueError(f"Invalid xp namespace {xp!r}; expected one of {sorted(_VALID_NAMESPACES)}.")
        out_ns = cast("NamespaceName", xp)
        out_xp = None
    elif isinstance(xp, ModuleType) or callable(getattr(xp, "asarray", None)):
        out_ns = canonical_namespace(xp)
        out_xp = xp
    else:
        raise ParameterTypeError(
            f"xp must be None, a canonical namespace name, or an Array API module, got {type(xp).__name__}."
        )

    if device is not None:
        out_dev = device
    elif xp is not None and out_ns != src_ns:
        out_dev = "cpu" if out_ns == "numpy" else src_dev
    else:
        out_dev = src_dev

    return out_ns, out_xp, out_dev


def _coerce_output_array(
    arr: Any,
    *,
    target_ns: NamespaceName,
    target_xp: ModuleType | None,
    target_dev: Any,
    allow_grad: bool,
    warn_on_device_transfer: bool,
    stacklevel: int,
) -> Any:
    """Coerce an array output back to the caller's ``(xp, device)`` container."""
    arr_xp, _ = get_namespace(arr)
    arr_ns = canonical_namespace(arr_xp)
    arr_dev = _safe_array_device(arr)

    if target_ns != "array_api":
        return coerce_array(
            arr,
            target_namespaces=(target_ns,),
            target_device=target_dev,
            target_dtypes=None,
            requires_contiguous=False,
            allow_grad=allow_grad,
            warn_on_device_transfer=warn_on_device_transfer,
            stacklevel=stacklevel + 1,
        )

    # Generic "array_api" target (target_xp is None) or same concrete non-core module (e.g. array_api_strict).
    if (
        target_xp is None
        or arr_xp is target_xp
        or (
            getattr(arr_xp, "__name__", None) is not None
            and getattr(arr_xp, "__name__", None) == getattr(target_xp, "__name__", None)
        )
    ):
        if target_dev is None or _devices_match(arr_dev, target_dev, ns=arr_ns):
            return arr
        if warn_on_device_transfer:
            _warn_or_raise_fallback(
                f"Moving output array in namespace {arr_ns!r} across devices ({arr_dev!r} -> {target_dev!r}).",
                stacklevel=stacklevel + 1,
            )
        return to_device(arr, target_dev)

    if is_jax_tracer(arr) or (arr_ns == "torch" and torch_requires_grad(arr)):
        _check_safety_guards(
            arr,
            src_ns=arr_ns,
            allow_jax_tracer=False,
            allow_torch_grad=False,
            action=f"coerce output array to {getattr(target_xp, '__name__', repr(target_xp))}",
            grad_detail="cross-framework output coercion",
        )

    same_dev = target_dev is None or _devices_match(arr_dev, target_dev, ns=arr_ns)
    from_dlpack = getattr(target_xp, "from_dlpack", None)
    if same_dev and callable(from_dlpack) and hasattr(arr, "__dlpack__"):
        dl_src = arr.resolve_conj().resolve_neg() if array_api_compat.is_torch_array(arr) else arr
        try:
            return from_dlpack(dl_src)
        except (BufferError, TypeError, ValueError, RuntimeError):
            try:
                copied = (
                    np.array(dl_src, order="C", copy=True)
                    if isinstance(dl_src, np.ndarray)
                    else arr_xp.asarray(dl_src, copy=True)
                )
                return from_dlpack(copied)
            except (BufferError, TypeError, ValueError, RuntimeError):
                pass

    if same_dev or warn_on_device_transfer:
        reason = (
            "DLPack bridge is unavailable; falling back to host conversion" if same_dev else "requires a host transfer"
        )
        _warn_or_raise_fallback(
            f"Coercing output array from namespace {arr_ns!r} (device={arr_dev!r}) to "
            f"{getattr(target_xp, '__name__', repr(target_xp))} (device={target_dev!r}) {reason}.",
            stacklevel=stacklevel + 1,
        )
    return _from_numpy(_to_numpy(arr), "array_api", target_xp, target_dev)


# ---------------------------------------------------------------------------
# Plugin runner wrapper
# ---------------------------------------------------------------------------


class Plugin:
    """Execution wrapper around an instantiated plugin backend.

    Handles audio channel adaptation, resampling, Array API boundary coercion,
    output validation, BOPP metadata/provenance wiring, and strict return-type
    entry points (:meth:`run`, :meth:`annotate`, and :meth:`extract`).

    Parameters
    ----------
    backend : PluginProtocol
        Instantiated backend object implementing :class:`PluginProtocol`.
    ep_info : EntryPointInfo, optional
        Entry-point discovery metadata for the plugin, if loaded via
        :func:`librosa.plugins.load`.
    init_kwargs : Mapping of str to Any, optional
        Keyword arguments forwarded to the backend constructor at load time.
    """

    def __init__(
        self,
        backend: PluginProtocol,
        *,
        ep_info: EntryPointInfo | None = None,
        init_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        if isinstance(backend, type):
            raise ParameterTypeError(f"Plugin expects an instantiated backend object, got class {backend.__name__!r}.")
        if ep_info is not None and not isinstance(ep_info, EntryPointInfo):
            raise ParameterTypeError(f"ep_info must be an EntryPointInfo or None, got {type(ep_info).__name__}.")
        backend_cls = type(backend)
        label = ep_info.name if ep_info is not None else backend_cls.__name__
        _validate_plugin_class(backend_cls, ep_name=label)

        self.backend = backend
        self.ep_info = ep_info
        self.init_kwargs: Mapping[str, Any] = MappingProxyType(dict(init_kwargs or {}))
        self._outputs: Mapping[str, BoppOutputSpec | ArrayOutputSpec] = MappingProxyType(dict(backend.outputs))

    @property
    def name(self) -> str:
        """Canonical plugin name declared by the backend.

        Returns
        -------
        name : str
            Canonical plugin identifier.
        """
        return self.backend.name

    @property
    def description(self) -> str:
        """Human-readable description declared by the backend.

        Returns
        -------
        description : str
            Plugin description text.
        """
        return self.backend.description

    @property
    def input_spec(self) -> PluginInputSpec:
        """Input specification declared by the backend.

        Returns
        -------
        input_spec : PluginInputSpec
            Declarative audio input constraints.
        """
        return self.backend.input_spec

    @property
    def outputs(self) -> Mapping[str, BoppOutputSpec | ArrayOutputSpec]:
        """Read-only mapping of output specifications declared by the backend.

        Returns
        -------
        outputs : Mapping[str, BoppOutputSpec | ArrayOutputSpec]
            Read-only mapping from output names to specifications.
        """
        return self._outputs

    @property
    def info(self) -> PluginInfo:
        """Static :class:`PluginInfo` snapshot for this plugin.

        Returns
        -------
        info : PluginInfo
            Frozen plugin metadata snapshot.
        """
        return PluginInfo(
            name=self.backend.name,
            description=self.backend.description,
            input_spec=self.backend.input_spec,
            outputs=self.backend.outputs,
            dist_name=self.ep_info.dist_name if self.ep_info is not None else None,
            dist_version=self.ep_info.dist_version if self.ep_info is not None else None,
        )

    def resolve_output_spec(self, output: str) -> BoppOutputSpec | ArrayOutputSpec:
        """Return the effective output specification for ``output``.

        Delegates to ``backend.resolve_output_spec(output)`` when defined on
        the instantiated backend, otherwise returns the static entry from
        :attr:`outputs`.

        Parameters
        ----------
        output : str
            Output name declared in :attr:`outputs`.

        Returns
        -------
        spec : BoppOutputSpec or ArrayOutputSpec
            Resolved output specification for ``output``.

        Raises
        ------
        ParameterTypeError
            If ``output`` is not a ``str`` or the backend resolver returns an
            incompatible specification object.
        ParameterKeyError
            If ``output`` is not declared in :attr:`outputs`.
        """
        if not isinstance(output, str):
            raise ParameterTypeError(f"output must be a str, got {type(output).__name__}.")
        if output not in self._outputs:
            raise ParameterKeyError(
                f"Unknown output {output!r} for plugin {self.name!r}; available outputs: {sorted(self._outputs)}."
            )
        static_spec = self._outputs[output]
        resolver = getattr(self.backend, "resolve_output_spec", None)
        if not callable(resolver):
            return static_spec

        resolved = resolver(output)
        if not isinstance(resolved, (BoppOutputSpec, ArrayOutputSpec)):
            raise ParameterTypeError(
                f"Plugin {self.name!r} resolve_output_spec({output!r}) must return a "
                f"BoppOutputSpec or ArrayOutputSpec, got {type(resolved).__name__}."
            )
        if type(resolved) is not type(static_spec):
            raise ParameterTypeError(
                f"Plugin {self.name!r} resolve_output_spec({output!r}) returned {type(resolved).__name__}, "
                f"contradicting static {type(static_spec).__name__}."
            )
        return resolved

    def rate(self, output: str, *, sr: float | None = None) -> float | None:
        """Return the temporal sampling/frame rate in Hz for array output ``output``.

        Parameters
        ----------
        output : str
            Name of an :class:`ArrayOutputSpec` output declared by this plugin.
        sr : float, optional
            Input audio sampling rate in Hz. Required when the output's
            resolved ``rate`` is ``"input"``.

        Returns
        -------
        frame_rate : float or None
            Output temporal rate in Hz, or ``None`` if the output is
            non-temporal or variable-rate.

        Raises
        ------
        ParameterKeyError
            If ``output`` is not declared by this plugin.
        ParameterTypeError
            If ``output`` maps to a :class:`BoppOutputSpec` or ``sr`` has an
            invalid type.
        ParameterValueError
            If ``spec.rate == "input"`` and ``sr`` is ``None`` or non-positive.
        """
        spec = self.resolve_output_spec(output)
        if isinstance(spec, BoppOutputSpec):
            raise ParameterTypeError(
                f"Output {output!r} of plugin {self.name!r} is a BoppOutputSpec and does not have an array frame rate."
            )
        if spec.rate == "input":
            if sr is None:
                raise ParameterValueError(
                    f"Output {output!r} of plugin {self.name!r} has rate='input'; pass sr=... to compute its rate."
                )
            return _validate_positive_sr(sr, name="sr")
        return spec.rate

    def run(
        self,
        y: Any,
        sr: float,
        *,
        outputs: Sequence[str] | None = None,
        channel_mode: Literal["mono", "independent", "error"] = "mono",
        xp: Any = None,
        device: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run the plugin on audio ``y`` and return a dict of validated outputs.

        Parameters
        ----------
        y : array-like
            Input audio signal with time on the trailing axis (``shape=(..., N)``).
            May be a NumPy array or any Array API compatible array.
        sr : float
            Sampling rate of ``y`` in Hz.
        outputs : Sequence of str, optional
            Subset of output keys from :attr:`outputs` to compute. If ``None``,
            all declared outputs are requested.
        channel_mode : {"mono", "independent", "error"}, default="mono"
            Policy when input channel layout differs from ``input_spec.channels``:

            - ``"mono"``: downmix multi-channel audio to mono for ``channels=1``
              plugins, or promote mono/single-channel audio to stereo for
              ``channels=2`` plugins.
            - ``"independent"``: for ``channels=1`` plugins, run independently
              across leading axes and reshape/merge outputs.
            - ``"error"``: raise :class:`~librosa.ParameterError` whenever input
              channels do not already match ``input_spec.channels``.
        xp : str or ModuleType, optional
            Optional target Array API namespace override for returned array
            outputs (defaults to the caller's input namespace).
        device : Any, optional
            Optional target device override for returned array outputs
            (defaults to the caller's input device).
        **kwargs : Any
            Additional keyword arguments forwarded to ``backend.predict``. Any
            BOPP annotations passed here are recorded as conditioning ``parents``
            on returned BOPP annotations.

        Returns
        -------
        results : dict of str to Any
            Mapping from each requested output name to its validated BOPP
            annotation or coerced array output.

        Raises
        ------
        ParameterError
            If outputs, channel layout, sampling rate, or backend return values
            violate the plugin's declared specifications.
        LibrosaNotImplementedError
            If strict Array API mode blocks a required host fallback, a JAX
            tracer requires non-JAX coercion, or multichannel independent BOPP
            merging is requested without ``bopp.concat`` (``bopp>=0.2``).
        ImportError
            If a BOPP output is requested and ``bopp`` is not installed.
        """
        return self._run_impl(
            y,
            sr,
            outputs=outputs,
            channel_mode=channel_mode,
            xp=xp,
            device=device,
            stacklevel=3,
            kwargs=kwargs,
        )

    def _run_impl(
        self,
        y: Any,
        sr: float,
        *,
        outputs: Sequence[str] | None,
        channel_mode: Literal["mono", "independent", "error"],
        xp: Any,
        device: Any,
        stacklevel: int,
        kwargs: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Execute the plugin pipeline for :meth:`run`, :meth:`annotate`, and :meth:`extract`."""
        sr_val = _validate_positive_sr(sr, name="sr")
        if not isinstance(channel_mode, str) or channel_mode not in _VALID_CHANNEL_MODES:
            raise ParameterValueError(
                f"Invalid channel_mode {channel_mode!r}; expected one of {sorted(_VALID_CHANNEL_MODES)}."
            )

        requested, resolved_specs = self._resolve_requested_outputs(outputs)
        y_arr = self._normalize_input_array(y)
        src_xp, is_numpy = get_namespace(y_arr)
        src_ns = canonical_namespace(src_xp)
        src_dev = _safe_array_device(y_arr)
        out_target_ns, out_target_xp, out_target_dev = _resolve_output_target(
            xp, device, src_ns=src_ns, src_xp=src_xp, src_dev=src_dev
        )

        if not requested:
            return {}

        orig_n_samples = int(y_arr.shape[-1])
        bopp_keys = tuple(k for k in requested if isinstance(resolved_specs[k], BoppOutputSpec))
        array_keys = tuple(k for k in requested if isinstance(resolved_specs[k], ArrayOutputSpec))

        # Adapt channels according to input_spec.channels and channel_mode.
        y_adapted, leading_shape = self._adapt_channels(
            y_arr,
            src_xp=src_xp,
            is_numpy=is_numpy,
            channel_mode=channel_mode,
            has_bopp_outputs=bool(bopp_keys),
        )

        backend_device = self._resolve_backend_device()
        allow_grad = bool(getattr(self.backend, "grad_capable", False))

        # Resample if the backend requires a fixed sampling rate.
        target_sr = self.input_spec.sr
        if target_sr is not None and sr_val != float(target_sr):
            # Avoid bouncing a resampled NumPy array back to a non-CPU source device
            # when the backend already accepts CPU NumPy directly.
            keep_numpy_after_resample = "numpy" in self.input_spec.namespaces and (
                backend_device is None or _is_cpu_device(backend_device)
            )
            y_resampled = _resample_audio(
                y_adapted,
                orig_sr=sr_val,
                target_sr=float(target_sr),
                wrap_output=not keep_numpy_after_resample,
                stacklevel=stacklevel + 1,
            )
            effective_sr: int | float = target_sr
        else:
            y_resampled = y_adapted
            effective_sr = int(sr_val) if sr_val.is_integer() else sr_val

        # Uploading CPU audio to an explicit accelerator backend is intentional placement,
        # whereas downloading accelerator audio to a CPU-only backend should warn/raise in strict mode.
        cpu_to_accel = (
            src_dev is not None
            and _is_cpu_device(src_dev)
            and backend_device is not None
            and not _is_cpu_device(backend_device)
        )
        warn_input_transfer = not cpu_to_accel
        warn_output_transfer = (device is None) and not cpu_to_accel

        cond_parent_ids = _collect_conditioning_parent_ids(kwargs) if bopp_keys else []
        bopp_mod = _import_bopp() if bopp_keys else None

        # Dispatch execution (single call, batched independent, or per-channel iteration).
        if leading_shape is None:
            raw = self._invoke_single(
                y_resampled,
                effective_sr=effective_sr,
                requested=requested,
                backend_device=backend_device,
                allow_grad=allow_grad,
                warn_on_device_transfer=warn_input_transfer,
                stacklevel=stacklevel + 1,
                kwargs=kwargs,
            )
            bopp_out = (
                self._postprocess_bopp_outputs(
                    {k: raw[k] for k in bopp_keys},
                    resolved_specs=resolved_specs,
                    cond_parent_ids=cond_parent_ids,
                    bopp_mod=bopp_mod,
                )
                if bopp_keys
                else {}
            )
            array_out = {
                k: self._postprocess_array_output(
                    raw[k],
                    output_name=k,
                    spec=cast("ArrayOutputSpec", resolved_specs[k]),
                    leading_shape=(),
                    caller_sr=sr_val,
                    effective_sr=float(effective_sr),
                    orig_n_samples=orig_n_samples,
                    target_ns=out_target_ns,
                    target_xp=out_target_xp,
                    target_dev=out_target_dev,
                    allow_grad=allow_grad,
                    warn_on_device_transfer=warn_output_transfer,
                    stacklevel=stacklevel + 1,
                )
                for k in array_keys
            }
        else:
            bopp_out, array_out = self._run_independent(
                y_resampled,
                leading_shape=leading_shape,
                effective_sr=effective_sr,
                caller_sr=sr_val,
                orig_n_samples=orig_n_samples,
                requested=requested,
                bopp_keys=bopp_keys,
                array_keys=array_keys,
                resolved_specs=resolved_specs,
                backend_device=backend_device,
                allow_grad=allow_grad,
                warn_input_transfer=warn_input_transfer,
                warn_output_transfer=warn_output_transfer,
                out_target_ns=out_target_ns,
                out_target_xp=out_target_xp,
                out_target_dev=out_target_dev,
                cond_parent_ids=cond_parent_ids,
                bopp_mod=bopp_mod,
                stacklevel=stacklevel + 1,
                kwargs=kwargs,
            )

        return {k: (bopp_out[k] if k in bopp_out else array_out[k]) for k in requested}

    def annotate(
        self,
        y: Any,
        sr: float,
        *,
        output: str | None = None,
        channel_mode: Literal["mono", "independent", "error"] = "mono",
        **kwargs: Any,
    ) -> _BoppAnnotation:
        """Run the plugin and return a single validated BOPP annotation.

        Parameters
        ----------
        y : array-like
            Input audio signal with time on the trailing axis.
        sr : float
            Sampling rate of ``y`` in Hz.
        output : str, optional
            Name of the :class:`BoppOutputSpec` output to return. If ``None``,
            resolves automatically when the plugin declares exactly one BOPP
            output.
        channel_mode : {"mono", "independent", "error"}, default="mono"
            Channel adaptation policy (see :meth:`run`).
        **kwargs : Any
            Additional keyword arguments forwarded to :meth:`run`.

        Returns
        -------
        annotation : bopp.Annotation
            Validated BOPP annotation for the selected output.

        Raises
        ------
        ParameterKeyError
            If ``output`` is not declared by this plugin.
        ParameterTypeError
            If ``output`` maps to an :class:`ArrayOutputSpec` (subclass of
            ``TypeError``) or is not a ``str``.
        ParameterValueError
            If ``output is None`` and the plugin has zero or multiple BOPP
            outputs.
        """
        target = self._resolve_single_typed_output(output, expected=BoppOutputSpec, method="annotate")
        result = self._run_impl(
            y,
            sr,
            outputs=(target,),
            channel_mode=channel_mode,
            xp=None,
            device=None,
            stacklevel=3,
            kwargs=kwargs,
        )
        return cast("_BoppAnnotation", result[target])

    def extract(
        self,
        y: Any,
        sr: float,
        *,
        output: str | None = None,
        channel_mode: Literal["mono", "independent", "error"] = "mono",
        xp: Any = None,
        device: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Run the plugin and return a single dense array output.

        Parameters
        ----------
        y : array-like
            Input audio signal with time on the trailing axis.
        sr : float
            Sampling rate of ``y`` in Hz.
        output : str, optional
            Name of the :class:`ArrayOutputSpec` output to return. If ``None``,
            resolves automatically when the plugin declares exactly one array
            output.
        channel_mode : {"mono", "independent", "error"}, default="mono"
            Channel adaptation policy (see :meth:`run`).
        xp : str or ModuleType, optional
            Optional target Array API namespace override for the returned array.
        device : Any, optional
            Optional target device override for the returned array.
        **kwargs : Any
            Additional keyword arguments forwarded to :meth:`run`.

        Returns
        -------
        array : Any
            Extracted array coerced back to the caller's ``(xp, device)`` (or
            the explicit ``xp``/``device`` override).

        Raises
        ------
        ParameterKeyError
            If ``output`` is not declared by this plugin.
        ParameterTypeError
            If ``output`` maps to a :class:`BoppOutputSpec` (subclass of
            ``TypeError``) or is not a ``str``.
        ParameterValueError
            If ``output is None`` and the plugin has zero or multiple array
            outputs.
        """
        target = self._resolve_single_typed_output(output, expected=ArrayOutputSpec, method="extract")
        result = self._run_impl(
            y,
            sr,
            outputs=(target,),
            channel_mode=channel_mode,
            xp=xp,
            device=device,
            stacklevel=3,
            kwargs=kwargs,
        )
        return result[target]

    def __repr__(self) -> str:
        """Return a concise developer representation of the plugin."""
        return f"Plugin(name={self.name!r}, backend={type(self.backend).__name__})"

    # -----------------------------------------------------------------------
    # Private orchestration helpers
    # -----------------------------------------------------------------------

    def _resolve_backend_device(self) -> Any:
        """Return the backend's declared execution device (default ``"cpu"`` or ``None`` for JAX/generic)."""
        if hasattr(self.backend, "device"):
            return self.backend.device
        if self.input_spec.namespaces <= {"jax", "array_api"}:
            return None
        return "cpu"

    def _resolve_requested_outputs(
        self,
        outputs: Sequence[str] | None,
    ) -> tuple[tuple[str, ...], dict[str, BoppOutputSpec | ArrayOutputSpec]]:
        """Validate requested output keys upfront and resolve their specs."""
        if outputs is None:
            requested = tuple(self._outputs.keys())
        else:
            if isinstance(outputs, (str, bytes)) or not isinstance(outputs, Sequence):
                raise ParameterTypeError(f"outputs must be a sequence of str or None, got {type(outputs).__name__}.")
            seen: list[str] = []
            for name in outputs:
                if not isinstance(name, str):
                    raise ParameterTypeError(f"output must be a str, got {type(name).__name__}.")
                if name not in seen:
                    seen.append(name)
            requested = tuple(seen)
        resolved = {name: self.resolve_output_spec(name) for name in requested}
        return requested, resolved

    def _resolve_single_typed_output(
        self,
        output: str | None,
        *,
        expected: type[BoppOutputSpec | ArrayOutputSpec],
        method: str,
    ) -> str:
        """Resolve ``output`` for :meth:`annotate` or :meth:`extract` with strict type enforcement."""
        kind_label = "BoppOutputSpec" if expected is BoppOutputSpec else "ArrayOutputSpec"
        if output is None:
            matching = [k for k, spec in self._outputs.items() if isinstance(spec, expected)]
            if len(matching) == 1:
                return matching[0]
            if not matching:
                raise ParameterValueError(f"Plugin {self.name!r} declares no {kind_label} outputs for {method}().")
            raise ParameterValueError(
                f"Plugin {self.name!r} declares multiple {kind_label} outputs ({matching}); "
                f"pass output=... explicitly to {method}()."
            )

        spec = self.resolve_output_spec(output)
        if not isinstance(spec, expected):
            raise ParameterTypeError(
                f"Output {output!r} of plugin {self.name!r} is a {type(spec).__name__}, "
                f"expected {kind_label} for {method}()."
            )
        return output

    def _normalize_input_array(self, y: Any) -> Any:
        """Convert plain Python sequences to NumPy and validate audio dimensionality."""
        if isinstance(y, np.generic) or not array_api_compat.is_array_api_obj(y):
            if isinstance(y, (list, tuple, memoryview)):
                arr: Any = np.asarray(y)
            else:
                raise ParameterTypeError(
                    f"Expected an Array API compatible array or sequence for audio y, got {type(y).__name__}."
                )
        else:
            arr = y
        if arr.ndim < 1:
            raise ParameterShapeError(f"Input audio y must be at least 1-dimensional, got shape {arr.shape}.")
        return arr

    def _adapt_channels(
        self,
        y: Any,
        *,
        src_xp: ModuleType,
        is_numpy: bool,
        channel_mode: Literal["mono", "independent", "error"],
        has_bopp_outputs: bool,
    ) -> tuple[Any, tuple[int, ...] | None]:
        """Adapt input channel axes to satisfy ``self.input_spec.channels``.

        Returns ``(y_adapted, leading_shape)`` where ``leading_shape`` is ``None``
        for standard single-call execution, or the original leading shape
        ``y.shape[:-1]`` when ``channel_mode == "independent"`` flattened
        multi-channel inputs into ``(M, N)``.
        """
        req_channels = self.input_spec.channels
        if req_channels is None:
            return y, None

        if req_channels == 1:
            if y.ndim == 1:
                return y, None
            if channel_mode == "error":
                raise ParameterShapeError(
                    f"Plugin {self.name!r} requires mono (1D) audio, got shape {y.shape} with channel_mode='error'."
                )
            if channel_mode == "mono":
                if is_numpy:
                    return core_audio.to_mono(y), None
                y_mean_src = y
                if not src_xp.isdtype(y_mean_src.dtype, ("real floating", "complex floating")):
                    y_mean_src = src_xp.astype(y_mean_src, src_xp.float32)
                return src_xp.mean(y_mean_src, axis=tuple(range(y_mean_src.ndim - 1))), None

            # channel_mode == "independent" with y.ndim >= 2
            leading_shape = tuple(int(dim) for dim in y.shape[:-1])
            if any(dim == 0 for dim in leading_shape):
                raise ParameterShapeError(
                    f"Input audio y has an empty channel axis (shape {y.shape}) for channel_mode='independent'."
                )
            if has_bopp_outputs:
                if y.ndim > 2:
                    raise ParameterShapeError(
                        f"channel_mode='independent' with BOPP output(s) supports at most 2D "
                        f"(channels, samples) audio, got shape {y.shape}."
                    )
                bopp_mod = _import_bopp()
                if not hasattr(bopp_mod, "concat"):
                    raise LibrosaNotImplementedError(
                        "Multichannel independent BOPP annotation merging requires bopp>=0.2 "
                        "(bopp.concat is unavailable in the installed bopp version)."
                    )
            n_items = math.prod(leading_shape)
            n_samples = int(y.shape[-1])
            y_flat = y.reshape((n_items, n_samples)) if is_numpy else src_xp.reshape(y, (n_items, n_samples))
            return y_flat, leading_shape

        if req_channels == 2:
            if y.ndim == 1:
                if channel_mode == "error":
                    raise ParameterShapeError(
                        f"Plugin {self.name!r} requires stereo (2, N) audio, "
                        f"got mono shape {y.shape} with channel_mode='error'."
                    )
                if is_numpy:
                    return core_audio.to_stereo(left=y, right=y), None
                return src_xp.stack([y, y], axis=0), None
            if y.ndim == 2:
                n_ch = int(y.shape[0])
                if n_ch == 2:
                    return y, None
                if n_ch == 1:
                    if channel_mode == "error":
                        raise ParameterShapeError(
                            f"Plugin {self.name!r} requires stereo (2, N) audio, "
                            f"got shape {y.shape} with channel_mode='error'."
                        )
                    if is_numpy:
                        return core_audio.to_stereo(left=y, right=y), None
                    return src_xp.concat([y, y], axis=0), None
                raise ParameterShapeError(
                    f"Plugin {self.name!r} requires stereo (2-channel) audio, got {n_ch} channels (shape {y.shape})."
                )
            raise ParameterShapeError(
                f"Plugin {self.name!r} requires 1D or 2D (<=2 channel) audio, got shape {y.shape}."
            )

        # General positive channel count (req_channels > 2)
        if y.ndim == 2 and int(y.shape[0]) == req_channels:
            return y, None
        raise ParameterShapeError(
            f"Plugin {self.name!r} requires {req_channels}-channel 2D audio, got shape {y.shape}."
        )

    def _invoke_single(
        self,
        y_input: Any,
        *,
        effective_sr: float,
        requested: tuple[str, ...],
        backend_device: Any,
        allow_grad: bool,
        warn_on_device_transfer: bool,
        stacklevel: int,
        kwargs: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        """Coerce ``y_input``, call ``backend.predict``, and verify returned mapping keys."""
        y_coerced = coerce_array(
            y_input,
            target_namespaces=self.input_spec.namespaces,
            target_device=backend_device,
            target_dtypes=self.input_spec.dtypes,
            requires_contiguous=self.input_spec.requires_contiguous,
            allow_grad=allow_grad,
            warn_on_device_transfer=warn_on_device_transfer,
            stacklevel=stacklevel + 1,
        )
        raw = self.backend.predict(y_coerced, cast("int", effective_sr), outputs=requested, **kwargs)
        if not isinstance(raw, Mapping):
            raise ParameterTypeError(
                f"Plugin {self.name!r} predict() must return a Mapping, got {type(raw).__name__}."
            )
        missing = [k for k in requested if k not in raw]
        if missing:
            raise ParameterKeyError(f"Plugin {self.name!r} predict() omitted requested output(s): {missing!r}.")
        return raw

    def _run_independent(
        self,
        y_flat: Any,
        *,
        leading_shape: tuple[int, ...],
        effective_sr: float,
        caller_sr: float,
        orig_n_samples: int,
        requested: tuple[str, ...],
        bopp_keys: tuple[str, ...],
        array_keys: tuple[str, ...],
        resolved_specs: Mapping[str, BoppOutputSpec | ArrayOutputSpec],
        backend_device: Any,
        allow_grad: bool,
        warn_input_transfer: bool,
        warn_output_transfer: bool,
        out_target_ns: NamespaceName,
        out_target_xp: ModuleType | None,
        out_target_dev: Any,
        cond_parent_ids: list[str],
        bopp_mod: Any,
        stacklevel: int,
        kwargs: Mapping[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Execute ``channel_mode='independent'`` via batching or per-channel iteration."""
        n_items = int(y_flat.shape[0])

        # Fast batched path when only ArrayOutputSpec outputs are requested and backend is batchable.
        if not bopp_keys and self.input_spec.batchable:
            raw = self._invoke_single(
                y_flat,
                effective_sr=effective_sr,
                requested=requested,
                backend_device=backend_device,
                allow_grad=allow_grad,
                warn_on_device_transfer=warn_input_transfer,
                stacklevel=stacklevel + 1,
                kwargs=kwargs,
            )
            array_out: dict[str, Any] = {}
            for k in array_keys:
                arr = raw[k]
                if isinstance(arr, np.generic) or not array_api_compat.is_array_api_obj(arr):
                    raise ParameterTypeError(
                        f"Plugin {self.name!r} array output {k!r} must be an Array API array, "
                        f"got {type(arr).__name__}."
                    )
                if arr.ndim < 1 or int(arr.shape[0]) != n_items:
                    raise ParameterShapeError(
                        f"Batchable plugin {self.name!r} output {k!r} expected leading batch size "
                        f"{n_items}, got shape {arr.shape}."
                    )
                arr_xp, arr_is_np = get_namespace(arr)
                reshaped_shape = (*leading_shape, *arr.shape[1:])
                arr_reshaped = arr.reshape(reshaped_shape) if arr_is_np else arr_xp.reshape(arr, reshaped_shape)
                array_out[k] = self._postprocess_array_output(
                    arr_reshaped,
                    output_name=k,
                    spec=cast("ArrayOutputSpec", resolved_specs[k]),
                    leading_shape=leading_shape,
                    caller_sr=caller_sr,
                    effective_sr=float(effective_sr),
                    orig_n_samples=orig_n_samples,
                    target_ns=out_target_ns,
                    target_xp=out_target_xp,
                    target_dev=out_target_dev,
                    allow_grad=allow_grad,
                    warn_on_device_transfer=warn_output_transfer,
                    stacklevel=stacklevel + 1,
                )
            return {}, array_out

        # Per-channel / per-slice iteration.
        per_channel_bopp: dict[str, list[Any]] = {k: [] for k in bopp_keys}
        per_slice_array: dict[str, list[Any]] = {k: [] for k in array_keys}

        for idx in range(n_items):
            raw_i = self._invoke_single(
                y_flat[idx],
                effective_sr=effective_sr,
                requested=requested,
                backend_device=backend_device,
                allow_grad=allow_grad,
                warn_on_device_transfer=warn_input_transfer,
                stacklevel=stacklevel + 1,
                kwargs=kwargs,
            )
            if bopp_keys:
                processed_bopp = self._postprocess_bopp_outputs(
                    {k: raw_i[k] for k in bopp_keys},
                    resolved_specs=resolved_specs,
                    cond_parent_ids=cond_parent_ids,
                    bopp_mod=bopp_mod,
                )
                for k in bopp_keys:
                    per_channel_bopp[k].append(processed_bopp[k])
            for k in array_keys:
                arr_i = raw_i[k]
                if isinstance(arr_i, np.generic) or not array_api_compat.is_array_api_obj(arr_i):
                    raise ParameterTypeError(
                        f"Plugin {self.name!r} array output {k!r} must be an Array API array, "
                        f"got {type(arr_i).__name__}."
                    )
                per_slice_array[k].append(arr_i)

        bopp_out: dict[str, Any] = {}
        for k in bopp_keys:
            bopp_out[k] = bopp_mod.concat(per_channel_bopp[k], group_key="channel")

        array_out = {}
        for k in array_keys:
            slices = per_slice_array[k]
            core_shape = slices[0].shape
            if any(s.shape != core_shape for s in slices[1:]):
                raise ParameterShapeError(
                    f"Plugin {self.name!r} output {k!r} produced inconsistent shapes across channels: "
                    f"{[s.shape for s in slices]}."
                )
            arr_xp, arr_is_np = get_namespace(*slices)
            stacked = np.stack(slices, axis=0) if arr_is_np else arr_xp.stack(slices, axis=0)
            reshaped_shape = (*leading_shape, *core_shape)
            arr_reshaped = stacked.reshape(reshaped_shape) if arr_is_np else arr_xp.reshape(stacked, reshaped_shape)
            array_out[k] = self._postprocess_array_output(
                arr_reshaped,
                output_name=k,
                spec=cast("ArrayOutputSpec", resolved_specs[k]),
                leading_shape=leading_shape,
                caller_sr=caller_sr,
                effective_sr=float(effective_sr),
                orig_n_samples=orig_n_samples,
                target_ns=out_target_ns,
                target_xp=out_target_xp,
                target_dev=out_target_dev,
                allow_grad=allow_grad,
                warn_on_device_transfer=warn_output_transfer,
                stacklevel=stacklevel + 1,
            )

        return bopp_out, array_out

    def _postprocess_array_output(
        self,
        arr: Any,
        *,
        output_name: str,
        spec: ArrayOutputSpec,
        leading_shape: tuple[int, ...],
        caller_sr: float,
        effective_sr: float,
        orig_n_samples: int,
        target_ns: NamespaceName,
        target_xp: ModuleType | None,
        target_dev: Any,
        allow_grad: bool,
        warn_on_device_transfer: bool,
        stacklevel: int,
    ) -> Any:
        """Validate shape, restore input rate/length when ``rate == 'input'``, and coerce container."""
        if isinstance(arr, np.generic) or not array_api_compat.is_array_api_obj(arr):
            raise ParameterTypeError(
                f"Plugin {self.name!r} output {output_name!r} expected an Array API array, got {type(arr).__name__}."
            )

        core_ndim = arr.ndim - len(leading_shape)
        if spec.axes and core_ndim < len(spec.axes):
            raise ParameterShapeError(
                f"Plugin {self.name!r} output {output_name!r} expected at least {len(spec.axes)} core "
                f"dimension(s) for axes={spec.axes!r}, got shape {arr.shape}."
            )

        out = arr
        if spec.rate == "input":
            if effective_sr != caller_sr:
                out = _resample_audio(
                    out,
                    orig_sr=effective_sr,
                    target_sr=caller_sr,
                    wrap_output=(target_ns != "numpy"),
                    stacklevel=stacklevel + 1,
                )
            out = _fix_length_axis_last(out, size=orig_n_samples)

        return _coerce_output_array(
            out,
            target_ns=target_ns,
            target_xp=target_xp,
            target_dev=target_dev,
            allow_grad=allow_grad,
            warn_on_device_transfer=warn_on_device_transfer,
            stacklevel=stacklevel + 1,
        )

    def _build_algorithm_metadata(self, bopp_mod: Any) -> Any:
        """Construct BOPP ``algorithm`` metadata from entry-point info and backend parameters."""
        qualname = type(self.backend).__qualname__
        if self.ep_info is not None and self.ep_info.dist_name:
            algorithm_id = f"{self.ep_info.dist_name}:{qualname}"
        else:
            algorithm_id = qualname
        version = self.ep_info.dist_version if (self.ep_info is not None and self.ep_info.dist_version) else "unknown"

        get_params = getattr(self.backend, "get_params", None)
        if callable(get_params):
            raw_params = get_params()
            if not isinstance(raw_params, Mapping):
                raise ParameterTypeError(
                    f"Plugin {self.name!r} get_params() must return a Mapping, got {type(raw_params).__name__}."
                )
            params = _json_sanitize(dict(raw_params))
        else:
            params = _json_sanitize(dict(self.init_kwargs))

        return bopp_mod.create_metadata(
            "algorithm",
            algorithm_id=algorithm_id,
            version=version,
            parameters=params,
        )

    def _validate_bopp_annotation(
        self,
        ann: Any,
        *,
        output_name: str,
        spec: BoppOutputSpec,
        bopp_mod: Any,
    ) -> None:
        """Verify that ``ann`` is a valid BOPP annotation matching ``spec``."""
        bopp_base = bopp_mod.base.BoppBase
        if not isinstance(ann, bopp_base):
            raise ParameterTypeError(
                f"Plugin {self.name!r} output {output_name!r} expected a bopp Annotation, got {type(ann).__name__}."
            )

        actual_payload = _bopp_tag(getattr(ann, "payload", None))
        if actual_payload != spec.payload:
            raise ParameterValueError(
                f"Plugin {self.name!r} output {output_name!r} declared payload={spec.payload!r}, "
                f"got {actual_payload!r}."
            )

        extent = getattr(ann, "extent", None)
        if spec.extent is not None:
            actual_extent = _bopp_tag(extent)
            if actual_extent != spec.extent:
                raise ParameterValueError(
                    f"Plugin {self.name!r} output {output_name!r} declared extent={spec.extent!r}, "
                    f"got {actual_extent!r}."
                )

        if spec.confidence is not None:
            actual_conf = _bopp_tag(getattr(ann, "confidence", None))
            if actual_conf != spec.confidence:
                raise ParameterValueError(
                    f"Plugin {self.name!r} output {output_name!r} declared confidence={spec.confidence!r}, "
                    f"got {actual_conf!r}."
                )

        if spec.disjoint is not None:
            if _is_unset(extent):
                raise ParameterValueError(
                    f"Plugin {self.name!r} output {output_name!r} declared disjoint={spec.disjoint}, "
                    "but the returned annotation has no extent."
                )
            actual_disjoint = getattr(extent, "disjoint", None)
            if actual_disjoint is not spec.disjoint:
                raise ParameterValueError(
                    f"Plugin {self.name!r} output {output_name!r} declared disjoint={spec.disjoint}, "
                    f"got {actual_disjoint!r}."
                )

        if spec.exhaustive is not None:
            if _is_unset(extent):
                raise ParameterValueError(
                    f"Plugin {self.name!r} output {output_name!r} declared exhaustive={spec.exhaustive}, "
                    "but the returned annotation has no extent."
                )
            actual_exhaustive = getattr(extent, "exhaustive", None)
            if actual_exhaustive is not spec.exhaustive:
                raise ParameterValueError(
                    f"Plugin {self.name!r} output {output_name!r} declared exhaustive={spec.exhaustive}, "
                    f"got {actual_exhaustive!r}."
                )

        if spec.groupings:
            raw_groupings = getattr(ann, "groupings", None)
            present = set() if (raw_groupings is None or _is_unset(raw_groupings)) else {g.name for g in raw_groupings}
            if not (spec.groupings <= present):
                missing = sorted(spec.groupings - present)
                raise ParameterValueError(
                    f"Plugin {self.name!r} output {output_name!r} missing required grouping(s) "
                    f"{missing!r}; found {sorted(present)!r}."
                )

    def _postprocess_bopp_outputs(
        self,
        raw_bopp: Mapping[str, Any],
        *,
        resolved_specs: Mapping[str, BoppOutputSpec | ArrayOutputSpec],
        cond_parent_ids: list[str],
        bopp_mod: Any,
    ) -> dict[str, Any]:
        """Validate BOPP outputs, inject metadata, merge conditioning parents, and remap intra-dict IDs."""
        import msgspec

        # 1. Validate each annotation against its BoppOutputSpec and record original IDs.
        orig_ids: dict[str, str] = {}
        working: dict[str, Any] = {}
        for k, ann in raw_bopp.items():
            spec = cast("BoppOutputSpec", resolved_specs[k])
            self._validate_bopp_annotation(ann, output_name=k, spec=spec, bopp_mod=bopp_mod)
            ann_id = getattr(ann, "id", None)
            orig_ids[k] = str(bopp_mod.compute_annotation_id(ann)) if _is_unset(ann_id) else str(ann_id)
            working[k] = ann

        # 2. Pass 1: inject missing algorithm metadata and merge conditioning parent IDs.
        algo_metadata: Any | None = None
        id_map: dict[str, str] = {}
        for k, ann in working.items():
            updates: dict[str, Any] = {}
            if _is_unset(getattr(ann, "metadata", None)):
                if algo_metadata is None:
                    algo_metadata = self._build_algorithm_metadata(bopp_mod)
                updates["metadata"] = algo_metadata

            raw_parents = getattr(ann, "parents", None)
            existing_parents: list[str] = [] if (raw_parents is None or _is_unset(raw_parents)) else list(raw_parents)
            if cond_parent_ids:
                merged = list(dict.fromkeys([*existing_parents, *cond_parent_ids]))
                if merged != existing_parents:
                    updates["parents"] = merged

            if updates or _is_unset(getattr(ann, "id", None)):
                updated = msgspec.structs.replace(ann, id=msgspec.UNSET, **updates)
                updated.id = bopp_mod.compute_annotation_id(updated)
                working[k] = updated
                id_map[orig_ids[k]] = str(updated.id)
            else:
                id_map[orig_ids[k]] = orig_ids[k]

        # 3. Pass 2 (converging over DAG chains): remap intra-dict parent IDs after content-hash updates.
        max_passes = max(1, len(working))
        for _ in range(max_passes):
            changed = False
            for k, ann in working.items():
                raw_parents = getattr(ann, "parents", None)
                if _is_unset(raw_parents) or not raw_parents:
                    continue
                remapped = list(dict.fromkeys(id_map.get(pid, pid) for pid in raw_parents))
                if remapped != list(raw_parents):
                    old_cur_id = str(ann.id)
                    updated = msgspec.structs.replace(ann, parents=remapped, id=msgspec.UNSET)
                    updated.id = bopp_mod.compute_annotation_id(updated)
                    working[k] = updated
                    new_id = str(updated.id)
                    id_map[orig_ids[k]] = new_id
                    id_map[old_cur_id] = new_id
                    changed = True
            if not changed:
                break

        # 4. Final schema validation on every returned annotation.
        for ann in working.values():
            bopp_mod.validate(ann)

        return working
