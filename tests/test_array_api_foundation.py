#!/usr/bin/env python
"""Unit tests for librosa's Array API boundary, warning, and config foundation."""

from __future__ import annotations

import asyncio
import contextvars
import importlib
import subprocess
import sys
import threading
import types
import warnings
from contextlib import contextmanager, nullcontext
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Iterator

import array_api_compat
import numpy as np
import pytest

import librosa
import librosa.exceptions
import librosa.util.exceptions
from librosa._array_api import (
    _bridge_dlpack,
    _canonical_dtype_name,
    _device_key,
    _devices_match,
    _fallback_to_numpy,
    _finalize_dtype_and_contiguity,
    _from_numpy,
    _get_namespace_module,
    _is_contiguous,
    _normalize_target_namespaces,
    _resolve_device_for_xp,
    _resolve_dtype,
    _select_target,
    _to_numpy,
    array_device,
    canonical_namespace,
    coerce_array,
    get_namespace,
    is_jax_tracer,
    to_device,
    torch_requires_grad,
)
from librosa._config import config_context, get_config, get_strict_array_api, get_validate_finite
from librosa.exceptions import (
    ArrayAPIFallbackWarning,
    LibrosaError,
    LibrosaNotImplementedError,
    ParameterTypeError,
    ParameterValueError,
)

pytestmark = pytest.mark.array_api


# ---------------------------------------------------------------------------
# Shared lightweight test doubles (mirror array_api_strict / foreign devices)
# ---------------------------------------------------------------------------


@contextmanager
def _assert_no_warnings(*, strict: bool = False) -> Iterator[None]:
    """Assert that a block emits zero warnings (optionally with strict_array_api=True)."""
    ctx = config_context(strict_array_api=True) if strict else nullcontext()
    with ctx, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            yield
        finally:
            assert not caught


class _FakeDevice:
    """Device sentinel analogous to array_api_strict.Device."""

    def __init__(self, name: str) -> None:
        self.name = name

    def __repr__(self) -> str:
        return f"Device({self.name!r})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _FakeDevice) and self.name == other.name

    def __hash__(self) -> int:
        return hash(self.name)


_FAKE_CPU = _FakeDevice("CPU_DEVICE")
_FAKE_DEV1 = _FakeDevice("device1")


class _MockTypeDevice:
    """PyTorch-style device descriptor with ``.type`` and ``.index``."""

    def __init__(self, dev_type: str, index: int | None = None) -> None:
        self.type = dev_type
        self.index = index


class _MockJaxDevice:
    """JAX-style device descriptor with ``.platform``, ``.id``, and ``.device_kind``."""

    def __init__(self, platform: str, dev_id: int, device_kind: str = "") -> None:
        self.platform = platform
        self.id = dev_id
        self.device_kind = device_kind


class _FakeNamespaceInfo:
    def __init__(
        self,
        default: _FakeDevice = _FAKE_CPU,
        devices: list[_FakeDevice] | None = None,
    ) -> None:
        self._default = default
        self._devices = [_FAKE_CPU, _FAKE_DEV1] if devices is None else devices

    def default_device(self) -> _FakeDevice:
        return self._default

    def devices(self) -> list[_FakeDevice]:
        return list(self._devices)


class _FakeArray:
    """Minimal Array API array (no __array__, supports __dlpack__ on CPU only)."""

    def __init__(
        self,
        data: np.ndarray[Any, Any],
        *,
        device: _FakeDevice = _FAKE_CPU,
        namespace: types.ModuleType,
    ) -> None:
        self._data: np.ndarray[tuple[int, ...], np.dtype[Any]] = np.asarray(data)
        self._device = device
        self._namespace = namespace

    @property
    def dtype(self) -> np.dtype[Any]:
        return self._data.dtype

    @property
    def shape(self) -> tuple[int, ...]:
        return self._data.shape

    @property
    def device(self) -> _FakeDevice:
        return self._device

    def __array_namespace__(self, api_version: str | None = None) -> types.ModuleType:
        return self._namespace

    def to_device(self, device: _FakeDevice, *, stream: int | Any | None = None) -> _FakeArray:  # noqa: ARG002
        if not isinstance(device, _FakeDevice):
            raise ValueError(f"Unsupported device {device!r}")
        return _FakeArray(self._data.copy(), device=device, namespace=self._namespace)

    def __dlpack__(self, **kwargs: Any) -> Any:
        if self._device != _FAKE_CPU:
            raise BufferError("DLPack export is only supported on CPU_DEVICE")
        return self._data.__dlpack__(**kwargs)

    def __dlpack_device__(self) -> tuple[int, int]:
        if self._device != _FAKE_CPU:
            raise BufferError("DLPack device export is only supported on CPU_DEVICE")
        return self._data.__dlpack_device__()


def _make_fake_array_api_module(
    *,
    default_device: _FakeDevice = _FAKE_CPU,
    devices: list[_FakeDevice] | None = None,
) -> types.ModuleType:
    """Construct a minimal Array API namespace module with configurable devices."""
    mod = types.ModuleType("fake_array_api")
    for name in ("float32", "float64", "int32", "int64", "complex64", "bool"):
        setattr(mod, name, np.dtype(name))

    info = _FakeNamespaceInfo(default=default_device, devices=devices)

    def __array_namespace_info__() -> _FakeNamespaceInfo:
        return info

    def asarray(
        obj: Any,
        *,
        dtype: Any = None,
        device: _FakeDevice | None = None,
        copy: bool | None = None,
    ) -> _FakeArray:
        if isinstance(obj, _FakeArray):
            arr = obj._data.copy() if copy else obj._data
            dev = obj._device if device is None else device
        else:
            arr = np.array(obj, dtype=dtype, copy=bool(copy))
            dev = default_device if device is None else device
        if dtype is not None:
            arr = arr.astype(dtype, copy=bool(copy))
        return _FakeArray(arr, device=dev, namespace=mod)

    def astype(x: _FakeArray, dtype: Any, *, copy: bool = True) -> _FakeArray:
        return _FakeArray(x._data.astype(dtype, copy=copy), device=x._device, namespace=mod)

    mod.__array_namespace_info__ = __array_namespace_info__  # type: ignore[attr-defined]
    mod.asarray = asarray  # type: ignore[attr-defined]
    mod.astype = astype  # type: ignore[attr-defined]
    return mod


# ---------------------------------------------------------------------------
# 1. Exports, Warning Hierarchy, and Lazy Imports
# ---------------------------------------------------------------------------


def test_exports_and_warning_hierarchy():
    assert librosa.ArrayAPIFallbackWarning is ArrayAPIFallbackWarning
    assert librosa.exceptions.ArrayAPIFallbackWarning is ArrayAPIFallbackWarning
    assert librosa.util.exceptions.ArrayAPIFallbackWarning is ArrayAPIFallbackWarning
    assert issubclass(ArrayAPIFallbackWarning, UserWarning)
    librosa_all = getattr(librosa, "__all__", [])
    assert "ArrayAPIFallbackWarning" in librosa_all
    assert "config_context" not in librosa_all
    assert not hasattr(librosa, "config_context")


def test_no_eager_optional_backend_imports():
    """Importing librosa._array_api and using NumPy / array_api_strict paths must not import torch/jax/cupy."""
    code = """
import importlib.util
import sys
import warnings
import numpy as np
import librosa
from librosa._array_api import (
    _fallback_to_numpy,
    _to_numpy,
    array_device,
    canonical_namespace,
    coerce_array,
    get_namespace,
    is_jax_tracer,
    torch_requires_grad,
)

x = np.arange(8, dtype=np.float32)
xp, is_np = get_namespace(x)
assert is_np
assert canonical_namespace(xp) == "numpy"
assert array_device(x) == "cpu"
assert _to_numpy(x) is x
assert not is_jax_tracer(x)
assert not torch_requires_grad(x)
assert coerce_array(x, target_namespaces=("numpy",), target_device="cpu") is x
assert np.array_equal(_fallback_to_numpy(lambda a: a * 2, x), x * 2)

if importlib.util.find_spec("array_api_strict") is not None:
    import array_api_strict as strict_xp

    sx = strict_xp.asarray(x)
    sxp, s_is_np = get_namespace(sx)
    assert not s_is_np and canonical_namespace(sxp) == "array_api"
    assert array_device(sx) == strict_xp.__array_namespace_info__().default_device()
    assert np.array_equal(_to_numpy(sx), x)
    assert not is_jax_tracer(sx) and not torch_requires_grad(sx)
    assert coerce_array(sx, target_namespaces=("array_api",), target_device="cpu") is sx
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert np.array_equal(_to_numpy(_fallback_to_numpy(lambda a: a * 2, sx)), x * 2)

for mod in ("torch", "jax", "cupy"):
    assert mod not in sys.modules, f"{mod} was eagerly imported!"
"""
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


# ---------------------------------------------------------------------------
# 2. Internal config_context & Environment Variable Defaults
# ---------------------------------------------------------------------------


def test_config_defaults_env_vars_and_decorator(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("LIBROSA_ARRAY_API_STRICT", raising=False)
    monkeypatch.delenv("LIBROSA_VALIDATE_FINITE", raising=False)

    assert get_config() == {"strict_array_api": False, "validate_finite": True}

    with config_context():
        assert get_config() == {"strict_array_api": False, "validate_finite": True}

    @config_context(strict_array_api=True)
    def _decorated() -> bool:
        return get_strict_array_api()

    assert _decorated() is True
    assert _decorated() is True
    assert get_strict_array_api() is False

    monkeypatch.setenv("LIBROSA_ARRAY_API_STRICT", "1")
    monkeypatch.setenv("LIBROSA_VALIDATE_FINITE", "0")
    assert get_strict_array_api() is True
    assert get_validate_finite() is False

    monkeypatch.setenv("LIBROSA_ARRAY_API_STRICT", "false")
    monkeypatch.setenv("LIBROSA_VALIDATE_FINITE", "true")
    assert get_strict_array_api() is False
    assert get_validate_finite() is True

    monkeypatch.setenv("LIBROSA_ARRAY_API_STRICT", "  ")
    monkeypatch.setenv("LIBROSA_VALIDATE_FINITE", "")
    assert get_strict_array_api() is False
    assert get_validate_finite() is True

    monkeypatch.setenv("LIBROSA_ARRAY_API_STRICT", "maybe")
    with pytest.raises(ParameterValueError):
        get_strict_array_api()


def test_config_context_nesting_exceptions_and_validation(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LIBROSA_ARRAY_API_STRICT", "0")
    monkeypatch.setenv("LIBROSA_VALIDATE_FINITE", "1")

    with config_context(strict_array_api=True):
        assert get_config() == {"strict_array_api": True, "validate_finite": True}
        with config_context(validate_finite=False):
            assert get_config() == {"strict_array_api": True, "validate_finite": False}
            with config_context(strict_array_api=False):
                assert get_config() == {"strict_array_api": False, "validate_finite": False}
            assert get_config() == {"strict_array_api": True, "validate_finite": False}
        assert get_config() == {"strict_array_api": True, "validate_finite": True}
    assert get_config() == {"strict_array_api": False, "validate_finite": True}

    with (
        pytest.raises(RuntimeError, match="boom"),
        config_context(strict_array_api=True, validate_finite=False),
    ):
        assert get_config() == {"strict_array_api": True, "validate_finite": False}
        raise RuntimeError("boom")
    assert get_config() == {"strict_array_api": False, "validate_finite": True}

    with pytest.raises(ParameterTypeError), config_context(strict_array_api=1):  # type: ignore[arg-type]
        pass
    with pytest.raises(ParameterTypeError), config_context(validate_finite="0"):  # type: ignore[arg-type]
        pass


def test_config_context_isolation_threads_and_async(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("LIBROSA_ARRAY_API_STRICT", raising=False)
    monkeypatch.delenv("LIBROSA_VALIDATE_FINITE", raising=False)

    ctx = contextvars.copy_context()
    with config_context(strict_array_api=True):
        assert get_strict_array_api() is True
        assert ctx.run(get_strict_array_api) is False

    observed: list[bool] = []
    barrier = threading.Barrier(2)

    def worker() -> None:
        barrier.wait()
        observed.append(get_strict_array_api())

    thread = threading.Thread(target=worker)
    thread.start()
    with config_context(strict_array_api=True):
        barrier.wait()
        thread.join()
    assert observed == [False]

    async def run_tasks() -> list[bool]:
        async def task_a() -> bool:
            with config_context(strict_array_api=True):
                await asyncio.sleep(0.01)
                return get_strict_array_api()

        async def task_b() -> bool:
            await asyncio.sleep(0.005)
            return get_strict_array_api()

        return list(await asyncio.gather(task_a(), task_b()))

    assert asyncio.run(run_tasks()) == [True, False]


# ---------------------------------------------------------------------------
# 3. NumPy Namespace, Device, Coercion, and Fallback
# ---------------------------------------------------------------------------


def test_numpy_namespace_device_and_to_numpy(rng: np.random.Generator):
    arr = rng.standard_normal(16).astype(np.float32)

    xp, is_np = get_namespace(arr)
    assert is_np is True
    assert array_api_compat.is_numpy_namespace(xp)
    assert canonical_namespace(xp) == "numpy"
    assert canonical_namespace(np) == "numpy"

    for args in [(None, 1.0, 2, True), ([1.0, 2.0],), (arr, [1.0, 2.0]), ()]:
        xp_i, is_np_i = get_namespace(*args)
        assert is_np_i is True
        assert canonical_namespace(xp_i) == "numpy"

    with pytest.raises(TypeError):
        get_namespace(object())

    assert array_device(arr) == "cpu"
    assert to_device(arr, "cpu") is arr
    assert _to_numpy(arr) is arr
    assert np.array_equal(_to_numpy([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))


def test_numpy_coerce_array_dtypes_buffers_and_scalars(rng: np.random.Generator):
    arr = rng.standard_normal((4, 6)).astype(np.float32)

    assert coerce_array(arr, target_namespaces=("numpy",), target_device="cpu") is arr
    assert (
        coerce_array(
            arr,
            target_namespaces=("numpy",),
            target_device="cpu",
            target_dtypes=(np.float64, np.float32),
        )
        is arr
    )

    for target_dt in ((np.float64,), (float,)):
        out_cast = coerce_array(arr, target_namespaces=("numpy",), target_device="cpu", target_dtypes=target_dt)
        assert out_cast.dtype == np.float64
        assert np.allclose(out_cast, arr)

    # Wildcard "array_api" accepts NumPy in place; unsupported device raises ParameterValueError
    assert coerce_array(arr, target_namespaces=("array_api",), target_device="cpu") is arr
    with pytest.raises(ParameterValueError):
        coerce_array(arr, target_namespaces=("array_api",), target_device="cuda:0")

    # Transposed non-contiguous array (with and without cast)
    transposed = arr.T
    assert not transposed.flags.c_contiguous
    assert (
        coerce_array(transposed, target_namespaces=("numpy",), target_device="cpu", requires_contiguous=False)
        is transposed
    )
    out_contig = coerce_array(transposed, target_namespaces=("numpy",), target_device="cpu", requires_contiguous=True)
    assert out_contig.flags.c_contiguous
    assert np.array_equal(out_contig, transposed)

    out_t_cast = coerce_array(
        transposed,
        target_namespaces=("numpy",),
        target_device="cpu",
        target_dtypes=(np.float64,),
        requires_contiguous=True,
    )
    assert out_t_cast.dtype == np.float64
    assert out_t_cast.flags.c_contiguous
    assert np.allclose(out_t_cast, transposed)

    # Negatively-strided arrays (multi-element and length-1 where NumPy marks c_contiguous=True)
    for neg in (arr[::-1], np.arange(1, dtype=np.float32)[::-1]):
        assert not _is_contiguous(neg)
        out_neg = coerce_array(neg, target_namespaces=("numpy",), target_device="cpu", requires_contiguous=True)
        assert _is_contiguous(out_neg)
        assert all(stride >= 0 for stride in out_neg.strides)
        assert np.array_equal(out_neg, neg)

    # Read-only NumPy buffer passes through safely in NumPy
    read_only = arr.copy()
    read_only.flags.writeable = False
    assert coerce_array(read_only, target_namespaces=("numpy",), target_device="cpu") is read_only

    # NumPy scalar normalizes consistently to 0-D ndarray
    scalar_out = coerce_array(np.float32(2.5), target_namespaces=("numpy",), target_device="cpu")
    assert isinstance(scalar_out, np.ndarray)
    assert scalar_out.shape == ()
    assert scalar_out.dtype == np.float32
    assert float(scalar_out) == 2.5


def test_numpy_coerce_array_validation_and_fallback(rng: np.random.Generator):
    arr = rng.standard_normal(10).astype(np.float64)

    with pytest.raises(ParameterValueError):
        coerce_array(arr, target_namespaces=(), target_device="cpu")
    with pytest.raises(ParameterValueError):
        coerce_array(arr, target_namespaces=("invalid",), target_device="cpu")  # type: ignore[arg-type]
    with pytest.raises(ParameterValueError):
        coerce_array(arr, target_namespaces=("numpy",), target_device="cuda:0")
    with pytest.raises(ParameterValueError):
        coerce_array(arr, target_namespaces=("numpy",), target_device="cpu", target_dtypes=())
    with pytest.raises(ParameterTypeError):
        coerce_array(object(), target_namespaces=("numpy",), target_device="cpu")

    # _fallback_to_numpy is a zero-warning pass-through for NumPy (including positional non-array args)
    with _assert_no_warnings(strict=True):
        scaled = _fallback_to_numpy(lambda x, scale=2.0: x * scale, arr, scale=3.0)
        padded = _fallback_to_numpy(np.pad, np.array([1.0, 2.0]), (1, 1), "reflect")
    assert np.allclose(scaled, arr * 3.0)
    assert np.array_equal(padded, [2.0, 1.0, 2.0, 1.0])


# ---------------------------------------------------------------------------
# 4. Generic Array API & array_api_strict Semantics
# ---------------------------------------------------------------------------


def test_generic_array_api_dlpack_device_bounce_and_fallback(rng: np.random.Generator):
    fake_xp = _make_fake_array_api_module()
    raw = rng.standard_normal(12).astype(np.float32)

    cpu_arr = _FakeArray(raw, device=_FAKE_CPU, namespace=fake_xp)
    dev1_arr = _FakeArray(raw, device=_FAKE_DEV1, namespace=fake_xp)

    xp, is_np = get_namespace(cpu_arr)
    assert xp is fake_xp and is_np is False
    assert canonical_namespace(xp) == "array_api"
    assert array_device(cpu_arr) == _FAKE_CPU
    assert array_device(dev1_arr) == _FAKE_DEV1

    # Same-device CPU -> NumPy via DLPack: zero warning, succeeds under strict_array_api
    with _assert_no_warnings(strict=True):
        bridged = coerce_array(cpu_arr, target_namespaces=("numpy",), target_device="cpu")
    assert isinstance(bridged, np.ndarray) and np.shares_memory(bridged, raw)

    # Non-CPU -> NumPy CPU bounce warns or raises in strict mode; target_device=None rejects NumPy
    with pytest.warns(ArrayAPIFallbackWarning):
        bounced = coerce_array(dev1_arr, target_namespaces=("numpy",), target_device="cpu")
    assert isinstance(bounced, np.ndarray) and np.array_equal(bounced, raw)

    with config_context(strict_array_api=True), pytest.raises(LibrosaNotImplementedError):
        coerce_array(dev1_arr, target_namespaces=("numpy",), target_device="cpu")
    with pytest.raises(ParameterValueError):
        coerce_array(dev1_arr, target_namespaces=("numpy",), target_device=None)

    # Same-namespace device bounce (dev1 -> cpu in "array_api"), warn_on_device_transfer=False, and stacklevel
    with pytest.warns(ArrayAPIFallbackWarning):
        moved = coerce_array(dev1_arr, target_namespaces="array_api", target_device="cpu")
    assert isinstance(moved, _FakeArray) and array_device(moved) == _FAKE_CPU
    with config_context(strict_array_api=True), pytest.raises(LibrosaNotImplementedError):
        coerce_array(dev1_arr, target_namespaces="array_api", target_device="cpu")

    with _assert_no_warnings(strict=True):
        moved_ok = coerce_array(
            dev1_arr, target_namespaces="array_api", target_device="cpu", warn_on_device_transfer=False
        )
        bounced_ok = coerce_array(
            dev1_arr, target_namespaces=("numpy",), target_device="cpu", warn_on_device_transfer=False
        )
    assert isinstance(moved_ok, _FakeArray) and array_device(moved_ok) == _FAKE_CPU
    assert isinstance(bounced_ok, np.ndarray) and np.array_equal(bounced_ok, raw)

    def _wrapper_coerce(arr_in: Any) -> Any:
        return coerce_array(arr_in, target_namespaces=("numpy",), target_device="cpu", stacklevel=3)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        caller_line = _wrapper_coerce.__code__.co_firstlineno
        _wrapper_coerce(dev1_arr)
    assert len(caught) == 1 and caught[0].filename == __file__ and caught[0].lineno > caller_line + 1

    def _wrapper_fallback(arr_in: Any) -> Any:
        return _fallback_to_numpy(lambda a: a * 2.0, arr_in, stacklevel=3)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fb_caller_line = _wrapper_fallback.__code__.co_firstlineno
        _wrapper_fallback(cpu_arr)
    assert len(caught) == 1 and caught[0].filename == __file__ and caught[0].lineno > fb_caller_line + 1

    # GPU-only "array_api" backend routes "cpu" request to "numpy" instead of trapping in same-namespace path
    gpu_only_xp = _make_fake_array_api_module(default_device=_FAKE_DEV1, devices=[_FAKE_DEV1])
    gpu_only_arr = _FakeArray(raw, device=_FAKE_DEV1, namespace=gpu_only_xp)
    with config_context(strict_array_api=True), pytest.raises(LibrosaNotImplementedError, match="to 'numpy'"):
        coerce_array(gpu_only_arr, target_namespaces=("array_api", "numpy"), target_device="cpu")

    # _fallback_to_numpy wraps tuple, NamedTuple, list, and dict outputs back onto dev1; rejects mixed devices
    with pytest.raises(ParameterValueError, match="different devices"):
        _fallback_to_numpy(lambda a, b: a + b, cpu_arr, dev1_arr)
    with pytest.raises(ParameterValueError, match="different devices"):
        _fallback_to_numpy(lambda d: d["a"] + d["b"], d={"a": cpu_arr, "b": dev1_arr})

    class _Pair(NamedTuple):
        values: Any
        total: float

    with pytest.warns(ArrayAPIFallbackWarning):
        out_arr, out_scalar = _fallback_to_numpy(
            lambda a, offset=1.0: (a + offset, float(np.sum(a))), dev1_arr, offset=2.0
        )
    assert isinstance(out_arr, _FakeArray) and array_device(out_arr) == _FAKE_DEV1
    assert np.allclose(_to_numpy(out_arr), raw + 2.0) and np.isclose(out_scalar, float(np.sum(raw)))

    with pytest.warns(ArrayAPIFallbackWarning):
        nt_out = _fallback_to_numpy(lambda a: _Pair(a * 2.0, float(np.sum(a))), dev1_arr)
    assert (
        isinstance(nt_out, _Pair)
        and isinstance(nt_out.values, _FakeArray)
        and array_device(nt_out.values) == _FAKE_DEV1
    )

    with pytest.warns(ArrayAPIFallbackWarning):
        list_out = _fallback_to_numpy(lambda a: [a, a + 1.0], dev1_arr)
    assert isinstance(list_out, list) and all(
        isinstance(i, _FakeArray) and array_device(i) == _FAKE_DEV1 for i in list_out
    )

    with pytest.warns(ArrayAPIFallbackWarning):
        dict_out = _fallback_to_numpy(lambda a: {"audio": a * 2.0, "n": len(a)}, dev1_arr)
    assert isinstance(dict_out["audio"], _FakeArray) and array_device(dict_out["audio"]) == _FAKE_DEV1
    assert dict_out["n"] == len(raw)

    with config_context(strict_array_api=True), pytest.raises(LibrosaNotImplementedError):
        _fallback_to_numpy(lambda a: a * 2.0, cpu_arr, reason="SciPy-only kernel")

    # Source astype raising TypeError (e.g. MPS float32 -> NumPy float64) defers casting until after host transfer
    no_f64_xp = _make_fake_array_api_module()

    def _reject_f64_astype(a: _FakeArray, dt: Any, *, copy: bool = True) -> _FakeArray:
        if np.dtype(dt) == np.float64:
            raise TypeError("device does not support float64")
        return _FakeArray(a._data.astype(dt, copy=copy), device=a._device, namespace=no_f64_xp)

    no_f64_xp.astype = _reject_f64_astype  # type: ignore[attr-defined]
    no_f64_arr = _FakeArray(raw, device=_FAKE_DEV1, namespace=no_f64_xp)
    with pytest.warns(ArrayAPIFallbackWarning):
        out_deferred_f64 = coerce_array(
            no_f64_arr, target_namespaces=("numpy",), target_device="cpu", target_dtypes=(np.float64,)
        )
    assert isinstance(out_deferred_f64, np.ndarray) and out_deferred_f64.dtype == np.float64
    assert np.allclose(out_deferred_f64, raw)

    # Silent dtype truncation (e.g. JAX with x64 disabled) raises ParameterValueError
    trunc_xp = _make_fake_array_api_module()

    def _truncating_astype(a: _FakeArray, _dt: Any, *, copy: bool = True) -> _FakeArray:
        return _FakeArray(a._data.astype(np.float32, copy=copy), device=a._device, namespace=trunc_xp)

    trunc_xp.astype = _truncating_astype  # type: ignore[attr-defined]
    trunc_arr = _FakeArray(raw, device=_FAKE_CPU, namespace=trunc_xp)
    with pytest.raises(ParameterValueError, match="could not cast"):
        coerce_array(trunc_arr, target_namespaces=("array_api",), target_device="cpu", target_dtypes=(np.float64,))


def test_array_api_strict_integration(rng: np.random.Generator):
    """Run full boundary checks against the reference array_api_strict library."""
    strict_xp = pytest.importorskip("array_api_strict")
    raw = rng.standard_normal(16).astype(np.float32)

    cpu_arr = strict_xp.asarray(raw)
    xp, is_np = get_namespace(cpu_arr)
    assert is_np is False and canonical_namespace(xp) == "array_api"

    info = strict_xp.__array_namespace_info__()
    cpu_dev = info.default_device()
    assert array_device(cpu_arr) == cpu_dev

    with _assert_no_warnings(strict=True):
        assert coerce_array(cpu_arr, target_namespaces=("array_api",), target_device="cpu") is cpu_arr
        np_out = coerce_array(cpu_arr, target_namespaces=("numpy",), target_device="cpu")
        flipped = strict_xp.flip(cpu_arr)
        np_flipped = coerce_array(flipped, target_namespaces=("numpy",), target_device="cpu")
    assert isinstance(np_out, np.ndarray) and np.array_equal(np_out, raw)
    assert isinstance(np_flipped, np.ndarray) and np.array_equal(np_flipped, raw[::-1])

    # Opaque negatively-strided array_api_strict array bridges to Torch/JAX via same-device retry without warning
    for backend_name in ("torch", "jax"):
        try:
            importlib.import_module(backend_name)
        except ImportError:
            continue
        with _assert_no_warnings(strict=True):
            bridged_flip = coerce_array(flipped, target_namespaces=(backend_name,), target_device="cpu")
        assert np.array_equal(_to_numpy(bridged_flip), raw[::-1])

    dev1 = next(dev for dev in info.devices() if dev != cpu_dev)
    dev1_arr = to_device(cpu_arr, dev1)
    assert array_device(dev1_arr) == dev1

    with pytest.warns(ArrayAPIFallbackWarning):
        bounced = coerce_array(dev1_arr, target_namespaces=("numpy",), target_device="cpu")
    assert isinstance(bounced, np.ndarray) and np.array_equal(bounced, raw)

    with config_context(strict_array_api=True), pytest.raises(LibrosaNotImplementedError):
        coerce_array(dev1_arr, target_namespaces=("numpy",), target_device="cpu")

    with pytest.warns(ArrayAPIFallbackWarning):
        res = _fallback_to_numpy(lambda a: a * 2.0, dev1_arr)
    assert array_device(res) == dev1 and np.allclose(_to_numpy(res), raw * 2.0)


# ---------------------------------------------------------------------------
# 5. Dask (conditional)
# ---------------------------------------------------------------------------


def test_dask_to_numpy_and_fallback(rng: np.random.Generator):
    da = pytest.importorskip("dask.array")
    raw = rng.standard_normal(16).astype(np.float32)
    darr = da.from_array(raw, chunks=8)

    xp, is_np = get_namespace(darr)
    assert is_np is False and canonical_namespace(xp) == "array_api"
    assert np.array_equal(_to_numpy(darr), raw)

    with pytest.warns(ArrayAPIFallbackWarning, match="NumPy copy"):
        coerced = coerce_array(darr, target_namespaces=("numpy",), target_device="cpu")
    assert isinstance(coerced, np.ndarray) and np.array_equal(coerced, raw)

    # Same-device DLPack unavailability still warns/raises even with warn_on_device_transfer=False
    with config_context(strict_array_api=True), pytest.raises(LibrosaNotImplementedError):
        coerce_array(darr, target_namespaces=("numpy",), target_device="cpu", warn_on_device_transfer=False)

    with pytest.warns(ArrayAPIFallbackWarning):
        d_out = _fallback_to_numpy(lambda a: a * 2.0, darr)
    assert isinstance(d_out, da.Array) and np.allclose(_to_numpy(d_out), raw * 2.0)


# ---------------------------------------------------------------------------
# 6. PyTorch (conditional: CPU, DLPack, buffers, dtypes, requires_grad, GPU)
# ---------------------------------------------------------------------------


def test_torch_namespace_dlpack_and_dtypes(monkeypatch: pytest.MonkeyPatch, rng: np.random.Generator):
    torch = pytest.importorskip("torch")
    raw = rng.standard_normal((4, 6)).astype(np.float32)
    tensor = torch.tensor(raw)

    xp, is_np = get_namespace(tensor)
    assert is_np is False and canonical_namespace(xp) == "torch"
    assert array_device(tensor) == torch.device("cpu")

    with pytest.raises(TypeError):
        get_namespace(raw, tensor)
    with pytest.raises(TypeError):
        get_namespace([1.0, 2.0], tensor)
    xp_scalar, is_np_scalar = get_namespace(tensor, np.float32(1.0), np.int64(2))
    assert is_np_scalar is False and canonical_namespace(xp_scalar) == "torch"

    # Fast-path & contiguity (including "array_api" wildcard)
    assert coerce_array(tensor, target_namespaces=("torch",), target_device="cpu") is tensor
    assert coerce_array(tensor, target_namespaces=("array_api",), target_device="cpu") is tensor
    assert coerce_array(tensor, target_namespaces={"array_api", "numpy"}, target_device="cpu") is tensor
    transposed = tensor.T
    assert not transposed.is_contiguous()
    assert (
        coerce_array(transposed, target_namespaces="torch", target_device="cpu", requires_contiguous=False)
        is transposed
    )
    out_contig = coerce_array(transposed, target_namespaces="torch", target_device="cpu", requires_contiguous=True)
    assert out_contig.is_contiguous() and torch.equal(out_contig, transposed)

    # Zero-copy DLPack bridges (NumPy <-> Torch) under strict_array_api=True
    with _assert_no_warnings(strict=True):
        as_torch = coerce_array(raw, target_namespaces=("torch",), target_device="cpu")
        as_np = coerce_array(tensor, target_namespaces=("numpy",), target_device="cpu")
        as_np_set = coerce_array(tensor, target_namespaces={"cupy", "numpy"}, target_device="cpu")
        t_py_float = coerce_array(tensor, target_namespaces="torch", target_device="cpu", target_dtypes=(float,))
        t_set_dt = coerce_array(
            tensor, target_namespaces="torch", target_device="cpu", target_dtypes={np.float64, np.float32}
        )
        t_single_dt = coerce_array(tensor, target_namespaces="torch", target_device="cpu", target_dtypes=torch.float32)
        t_str_dt = coerce_array(tensor, target_namespaces="torch", target_device="cpu", target_dtypes="float32")
    assert as_torch.data_ptr() == raw.ctypes.data and np.array_equal(as_torch.numpy(), raw)
    assert np.shares_memory(as_np, tensor.numpy()) and np.array_equal(as_np, raw)
    assert np.array_equal(as_np_set, raw)
    assert t_py_float.dtype == torch.float64 and t_set_dt is tensor and t_single_dt is tensor and t_str_dt is tensor

    # Invalid target_dtypes fails directly without warning
    with _assert_no_warnings(strict=True), pytest.raises(ParameterValueError):
        coerce_array(tensor, target_namespaces=("numpy",), target_device="cpu", target_dtypes=("not_a_dtype",))

    # Complex conjugate view & lazy negated view (conj / neg bits in PyTorch)
    t_conj = torch.tensor([1.0 + 2.0j, 3.0 - 4.0j], dtype=torch.complex64).conj()
    t_neg_view = t_conj.imag
    assert t_conj.is_conj() and t_neg_view.is_neg()
    expected_conj = np.array([1.0 - 2.0j, 3.0 + 4.0j], dtype=np.complex64)
    expected_neg = np.array([-2.0, 4.0], dtype=np.float32)
    assert np.array_equal(_to_numpy(t_conj), expected_conj)
    assert np.array_equal(_to_numpy(t_neg_view), expected_neg)
    with _assert_no_warnings(strict=True):
        np_conj = coerce_array(t_conj, target_namespaces=("numpy",), target_device="cpu")
        np_neg = coerce_array(t_neg_view, target_namespaces=("numpy",), target_device="cpu")
    assert np.array_equal(np_conj, expected_conj)
    assert np.array_equal(np_neg, expected_neg)

    # bfloat16 interop: Torch->NumPy pre-cast (single & multi-backend target_dtypes) and NumPy->Torch routing
    t_bf16 = torch.tensor([1.0, -2.5, 3.0], dtype=torch.bfloat16)
    with _assert_no_warnings(strict=True):
        np_from_bf16 = coerce_array(
            t_bf16, target_namespaces=("numpy",), target_device="cpu", target_dtypes=(np.float32,)
        )
        np_filtered = coerce_array(
            t_bf16, target_namespaces=("numpy",), target_device="cpu", target_dtypes=(torch.bfloat16, np.float32)
        )
        t_to_bf16 = coerce_array(
            np.array([1.0, 2.0], dtype=np.float32),
            target_namespaces=("numpy", "torch"),
            target_device="cpu",
            target_dtypes=(torch.bfloat16,),
        )
        np_same_filtered = coerce_array(
            np.array([1, 2], dtype=np.int32),
            target_namespaces=("numpy", "torch"),
            target_device="cpu",
            target_dtypes=(torch.bfloat16, np.float32),
        )
    assert np_from_bf16.dtype == np.float32 and np.allclose(np_from_bf16, [1.0, -2.5, 3.0])
    assert np_filtered.dtype == np.float32 and np.allclose(np_filtered, [1.0, -2.5, 3.0])
    assert isinstance(t_to_bf16, torch.Tensor) and t_to_bf16.dtype == torch.bfloat16
    assert isinstance(np_same_filtered, np.ndarray) and np_same_filtered.dtype == np.float32

    # Step 3 casts before moving across devices (prevents MPS float64 crashes & cuts PCIe bandwidth)
    seen_dtypes_in_move: list[Any] = []

    def _mock_mps_to_device(t: Any, dev: Any) -> Any:
        seen_dtypes_in_move.append((t.dtype, dev))
        if t.dtype == torch.float64 and dev.type == "mps":
            raise TypeError("MPS does not support float64")
        return t

    monkeypatch.setattr(librosa._array_api, "to_device", _mock_mps_to_device)
    with _assert_no_warnings(strict=True):
        moved_f32 = coerce_array(
            torch.tensor([1.0, 2.0], dtype=torch.float64),
            target_namespaces=("torch",),
            target_device="mps",
            target_dtypes=(np.float32,),
            warn_on_device_transfer=False,
        )
    assert moved_f32.dtype == torch.float32 and seen_dtypes_in_move == [(torch.float32, torch.device("mps"))]
    monkeypatch.undo()

    # bfloat16 -> NumPy when DLPack fails still succeeds via pre-cast before _to_numpy
    monkeypatch.setattr(np, "from_dlpack", lambda _x: (_ for _ in ()).throw(BufferError("simulated")))
    with pytest.warns(ArrayAPIFallbackWarning):
        out_np_fb = coerce_array(
            t_bf16, target_namespaces=("numpy",), target_device="cpu", target_dtypes=(np.float32,)
        )
    assert out_np_fb.dtype == np.float32 and np.allclose(out_np_fb, [1.0, -2.5, 3.0])


def test_torch_safe_numpy_buffers_and_scalars(rng: np.random.Generator):
    torch = pytest.importorskip("torch")
    raw = rng.standard_normal(12).astype(np.float32)

    # Read-only (including non-contiguous) NumPy buffers copy once into C-contiguous Torch tensors
    read_only = raw.copy()
    read_only.flags.writeable = False
    read_only_2d = raw.reshape(3, 4).copy()
    read_only_2d.flags.writeable = False
    with _assert_no_warnings(strict=True):
        t_ro = coerce_array(read_only, target_namespaces=("torch",), target_device="cpu")
        t_ro_t = coerce_array(read_only_2d.T, target_namespaces=("torch",), target_device="cpu")
    assert t_ro.data_ptr() != read_only.ctypes.data
    assert t_ro_t.is_contiguous() and np.array_equal(t_ro_t.numpy(), read_only_2d.T)
    t_ro[0] = 999.0
    assert read_only[0] == raw[0]

    # Strided, negative-stride, big-endian, transposed cast+contig, and 0-D scalars (with and without cast)
    with _assert_no_warnings(strict=True):
        t_strided_nc = coerce_array(
            raw[::2], target_namespaces=("torch",), target_device="cpu", requires_contiguous=False
        )
        t_strided_c = coerce_array(
            raw[::2], target_namespaces=("torch",), target_device="cpu", requires_contiguous=True
        )
        t_neg = coerce_array(raw[::-1], target_namespaces=("torch",), target_device="cpu", requires_contiguous=False)
        t_be = coerce_array(raw.astype(">f4"), target_namespaces=("torch",), target_device="cpu")
        arr_t = np.arange(6, dtype=np.float64).reshape(2, 3).T
        t_cast_c = coerce_array(arr_t, target_namespaces=("torch",), target_device="cpu", target_dtypes=(np.float32,))
        t_sc32 = coerce_array(np.float32(2.5), target_namespaces=("torch",), target_device="cpu")
        t_sc64 = coerce_array(
            np.float32(2.5), target_namespaces=("torch",), target_device="cpu", target_dtypes=(np.float64,)
        )
    assert np.array_equal(t_strided_nc.numpy(), raw[::2])
    assert t_strided_c.is_contiguous() and np.array_equal(t_strided_c.numpy(), raw[::2])
    assert np.array_equal(t_neg.numpy(), raw[::-1])
    assert t_be.dtype == torch.float32 and np.allclose(t_be.numpy(), raw)
    assert t_cast_c.dtype == torch.float32 and t_cast_c.is_contiguous() and np.allclose(t_cast_c.numpy(), arr_t)
    assert t_sc32.shape == () and t_sc32.dtype == torch.float32 and float(t_sc32) == 2.5
    assert t_sc64.shape == () and t_sc64.dtype == torch.float64 and float(t_sc64) == 2.5


def test_torch_requires_grad_guards_and_fallback(monkeypatch: pytest.MonkeyPatch, rng: np.random.Generator):
    torch = pytest.importorskip("torch")
    raw = rng.standard_normal(8).astype(np.float32)

    t_no_grad = torch.tensor(raw, requires_grad=False)
    t_grad = torch.tensor(raw, requires_grad=True)
    assert torch_requires_grad(t_no_grad) is False
    assert torch_requires_grad(t_grad) is True
    assert torch_requires_grad(t_grad * 2.0) is True
    assert torch_requires_grad(t_grad.detach()) is False

    assert torch_requires_grad(types.SimpleNamespace(requires_grad=True)) is False
    assert torch_requires_grad(raw) is False
    assert torch_requires_grad(_FakeArray(raw, namespace=_make_fake_array_api_module())) is False
    assert np.array_equal(_to_numpy(t_grad), raw)

    # Unconditional safety guards (even with strict_array_api=False)
    with config_context(strict_array_api=False):
        with pytest.raises(ParameterTypeError):
            coerce_array(t_grad, target_namespaces=("torch",), target_device="cpu", allow_grad=False)
        with pytest.raises(ParameterTypeError):
            coerce_array(t_grad, target_namespaces=("numpy",), target_device="cpu", allow_grad=True)
        with pytest.raises(ParameterTypeError):
            _fallback_to_numpy(lambda a: a + 1.0, t_grad)
        with pytest.raises(ParameterTypeError):
            _fallback_to_numpy(lambda a, b: a + b, t_no_grad, b=t_grad)
        with pytest.raises(ParameterTypeError):
            _fallback_to_numpy(np.concatenate, [t_no_grad, t_grad])
        with pytest.raises(ParameterTypeError):
            _fallback_to_numpy(lambda d: d["x"] + 1.0, d={"x": t_grad})

    # allow_grad=True preserves autograd (.grad_fn & backward); invalid single-ns targets raise ParameterValueError
    assert coerce_array(t_grad, target_namespaces=("torch",), target_device="cpu", allow_grad=True) is t_grad
    out_cast = coerce_array(
        t_grad,
        target_namespaces=("torch",),
        target_device="cpu",
        target_dtypes=(np.float64,),
        allow_grad=True,
    )
    assert out_cast.dtype == torch.float64 and out_cast.requires_grad is True and out_cast.grad_fn is not None
    out_cast.sum().backward()
    assert t_grad.grad is not None and torch.allclose(t_grad.grad, torch.ones_like(t_grad))

    t_2d = torch.tensor(rng.standard_normal((3, 4)).astype(np.float32), requires_grad=True)
    out_contig_grad = coerce_array(
        t_2d.T, target_namespaces=("torch",), target_device="cpu", requires_contiguous=True, allow_grad=True
    )
    assert out_contig_grad.is_contiguous() and out_contig_grad.requires_grad and out_contig_grad.grad_fn is not None
    out_contig_grad.sum().backward()
    assert t_2d.grad is not None and torch.allclose(t_2d.grad, torch.ones_like(t_2d))
    with pytest.raises(ParameterValueError):
        coerce_array(
            t_grad, target_namespaces=("torch",), target_device="cpu", target_dtypes=("not_a_dtype",), allow_grad=True
        )
    with pytest.raises(ParameterValueError):
        coerce_array(t_grad, target_namespaces=("torch",), target_device="tpu:0", allow_grad=True)

    # Differentiable same-namespace PyTorch cross-device move with allow_grad=True warns (or raises in strict mode)
    # and succeeds silently when warn_on_device_transfer=False; allow_grad=False still raises ParameterTypeError
    moved_grad_devs: list[Any] = []

    def _mock_to_device(t: Any, dev: Any) -> Any:
        moved_grad_devs.append(dev)
        return t

    monkeypatch.setattr(librosa._array_api, "to_device", _mock_to_device)
    with pytest.raises(ParameterTypeError):
        coerce_array(t_grad, target_namespaces=("torch",), target_device="cuda:0", allow_grad=False)
    with config_context(strict_array_api=True), pytest.raises(LibrosaNotImplementedError):
        coerce_array(t_grad, target_namespaces=("torch",), target_device="cuda:0", allow_grad=True)
    with pytest.warns(ArrayAPIFallbackWarning):
        moved_warn = coerce_array(t_grad, target_namespaces=("torch",), target_device="cuda:0", allow_grad=True)
    with _assert_no_warnings(strict=True):
        moved_silent = coerce_array(
            t_grad,
            target_namespaces=("torch",),
            target_device="cuda:0",
            allow_grad=True,
            warn_on_device_transfer=False,
        )
    assert moved_warn is t_grad and moved_silent is t_grad
    assert moved_grad_devs == [torch.device("cuda", 0), torch.device("cuda", 0)]
    monkeypatch.undo()

    # _fallback_to_numpy on Torch: scalar/dict/list inputs, reversed read-only output, wrap_output=False
    with pytest.warns(ArrayAPIFallbackWarning):
        out_dict_in = _fallback_to_numpy(lambda d: d["x"] + 2.0, d={"x": t_no_grad})
    assert isinstance(out_dict_in, torch.Tensor) and np.allclose(out_dict_in.numpy(), raw + 2.0)
    with pytest.warns(ArrayAPIFallbackWarning):
        out_fb = _fallback_to_numpy(lambda a, offset=0.0: a + offset, t_no_grad, offset=np.float32(1.0))
    assert isinstance(out_fb, torch.Tensor) and np.allclose(out_fb.numpy(), raw + 1.0)

    with pytest.warns(ArrayAPIFallbackWarning):
        t_padded = _fallback_to_numpy(np.pad, torch.tensor([1.0, 2.0]), (1, 1), "reflect")
    assert isinstance(t_padded, torch.Tensor) and np.array_equal(t_padded.numpy(), [2.0, 1.0, 2.0, 1.0])

    with pytest.warns(ArrayAPIFallbackWarning):
        t_concat = _fallback_to_numpy(np.concatenate, [t_no_grad, t_no_grad])
    assert isinstance(t_concat, torch.Tensor) and np.allclose(t_concat.numpy(), np.concatenate([raw, raw]))

    def _rev_ro(a: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        view = a[::-1]
        view.flags.writeable = False
        return view

    with pytest.warns(ArrayAPIFallbackWarning):
        out_rev = _fallback_to_numpy(_rev_ro, t_no_grad)
    assert isinstance(out_rev, torch.Tensor) and np.allclose(out_rev.numpy(), raw[::-1])

    with pytest.warns(ArrayAPIFallbackWarning):
        out_raw = _fallback_to_numpy(lambda a: a + 1.0, t_no_grad, wrap_output=False)
    assert isinstance(out_raw, np.ndarray) and np.allclose(out_raw, raw + 1.0)

    with config_context(strict_array_api=True), pytest.raises(LibrosaNotImplementedError):
        _fallback_to_numpy(lambda a: a + 1.0, t_no_grad)


def _available_torch_accelerators() -> list[str]:
    try:
        torch: Any = importlib.import_module("torch")
    except ImportError:
        return []
    devices: list[str] = []
    if torch.cuda.is_available():
        devices.append("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devices.append("mps")
    return devices


@pytest.mark.parametrize("accel_device", _available_torch_accelerators())
def test_torch_accelerator_host_bounce_and_guards(accel_device: str, rng: np.random.Generator):
    torch = pytest.importorskip("torch")
    raw = rng.standard_normal(16).astype(np.float32)
    t_dev = torch.tensor(raw, device=accel_device)

    assert coerce_array(t_dev, target_namespaces=("torch",), target_device=accel_device) is t_dev

    # Explicit CPU NumPy -> GPU upload with warn_on_device_transfer=False succeeds silently under strict_array_api=True
    with _assert_no_warnings(strict=True):
        uploaded = coerce_array(
            raw, target_namespaces=("torch",), target_device=accel_device, warn_on_device_transfer=False
        )
    assert isinstance(uploaded, torch.Tensor) and uploaded.device.type == accel_device
    assert np.allclose(uploaded.cpu().numpy(), raw)

    with pytest.warns(ArrayAPIFallbackWarning):
        np_out = coerce_array(t_dev, target_namespaces=("numpy",), target_device="cpu")
    assert isinstance(np_out, np.ndarray) and np.allclose(np_out, raw)

    with config_context(strict_array_api=True), pytest.raises(LibrosaNotImplementedError):
        coerce_array(t_dev, target_namespaces=("numpy",), target_device="cpu")

    t_grad_dev = torch.tensor(raw, device=accel_device, requires_grad=True)
    with config_context(strict_array_api=False):
        with pytest.raises(ParameterTypeError):
            coerce_array(t_grad_dev, target_namespaces=("torch",), target_device="cpu", allow_grad=False)
        with pytest.raises(ParameterTypeError):
            coerce_array(t_grad_dev, target_namespaces=("numpy",), target_device="cpu", allow_grad=True)
        with pytest.warns(ArrayAPIFallbackWarning):
            t_grad_cpu = coerce_array(t_grad_dev, target_namespaces=("torch",), target_device="cpu", allow_grad=True)
        assert t_grad_cpu.device.type == "cpu" and t_grad_cpu.requires_grad and t_grad_cpu.grad_fn is not None
    with config_context(strict_array_api=True), pytest.raises(LibrosaNotImplementedError):
        coerce_array(t_grad_dev, target_namespaces=("torch",), target_device="cpu", allow_grad=True)
    with _assert_no_warnings(strict=True):
        t_grad_cpu_ok = coerce_array(
            t_grad_dev,
            target_namespaces=("torch",),
            target_device="cpu",
            allow_grad=True,
            warn_on_device_transfer=False,
        )
    assert t_grad_cpu_ok.device.type == "cpu" and t_grad_cpu_ok.requires_grad and t_grad_cpu_ok.grad_fn is not None

    with pytest.warns(ArrayAPIFallbackWarning):
        out_dev = _fallback_to_numpy(lambda a: a * 3.0, t_dev)
    assert isinstance(out_dev, torch.Tensor) and out_dev.device.type == accel_device
    assert np.allclose(out_dev.cpu().numpy(), raw * 3.0)


# ---------------------------------------------------------------------------
# 7. JAX Tracer Guard (synthetic fallback + real JAX when installed)
# ---------------------------------------------------------------------------


def test_jax_tracer_guard_synthetic(monkeypatch: pytest.MonkeyPatch):
    """Verify is_jax_tracer and unconditional NotImplementedError guards without requiring JAX."""
    fake_jax = types.ModuleType("jax")
    fake_jax_core = types.ModuleType("jax.core")
    fake_jnp = types.ModuleType("jax.numpy")

    class _FakeJaxArray:
        pass

    class _FakeTracer:
        dtype = np.dtype("float32")
        shape = (4,)
        device = None

        def __array_namespace__(self, api_version: str | None = None) -> types.ModuleType:
            return fake_jnp

    fake_jax.Array = _FakeJaxArray  # type: ignore[attr-defined]
    fake_jax_core.Tracer = _FakeTracer  # type: ignore[attr-defined]
    fake_jax.core = fake_jax_core  # type: ignore[attr-defined]
    fake_jax.numpy = fake_jnp  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    monkeypatch.setitem(sys.modules, "jax.core", fake_jax_core)
    monkeypatch.setitem(sys.modules, "jax.numpy", fake_jnp)

    class _RaisingDeviceTracer(_FakeTracer):
        @property
        def device(self) -> Any:  # type: ignore[override]
            raise TypeError("tracer has no concrete device")

    tracer = _FakeTracer()
    assert is_jax_tracer(tracer) is True
    assert is_jax_tracer(np.zeros(4)) is False

    with config_context(strict_array_api=False):
        with pytest.raises(NotImplementedError) as exc_info:
            coerce_array(tracer, target_namespaces=("numpy",), target_device="cpu")
        assert isinstance(exc_info.value, LibrosaError)
        with pytest.raises(NotImplementedError):
            coerce_array(_RaisingDeviceTracer(), target_namespaces=("numpy",), target_device="cpu")
        with pytest.raises(NotImplementedError):
            _fallback_to_numpy(lambda a: a * 2, tracer)
    # Wildcard "array_api" with target_device=None allows JAX tracer through without raising
    assert coerce_array(_RaisingDeviceTracer(), target_namespaces=("array_api",), target_device=None) is not None


def test_jax_jit_tracer_guard_and_eager_fallback(rng: np.random.Generator):
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    raw = rng.standard_normal(8).astype(np.float32)
    j_arr = jnp.asarray(raw)

    xp, is_np = get_namespace(j_arr)
    assert is_np is False and canonical_namespace(xp) == "jax"
    assert is_jax_tracer(j_arr) is False
    assert np.allclose(_to_numpy(j_arr), raw)

    with pytest.warns(ArrayAPIFallbackWarning):
        out_eager = _fallback_to_numpy(lambda a: a + 1.0, j_arr)
    assert canonical_namespace(get_namespace(out_eager)[0]) == "jax"
    assert np.allclose(_to_numpy(out_eager), raw + 1.0)

    # NumPy <-> JAX buffers (strided, reversed, read-only, big-endian) and wildcard under strict_array_api=True
    read_only = raw.copy()
    read_only.flags.writeable = False
    with _assert_no_warnings(strict=True):
        j_from_strided = coerce_array(raw[::2], target_namespaces=("jax",), target_device="cpu")
        j_from_neg = coerce_array(raw[::-1], target_namespaces=("jax",), target_device="cpu")
        j_from_ro = coerce_array(read_only, target_namespaces=("jax",), target_device="cpu")
        j_from_be = coerce_array(raw.astype(">f4"), target_namespaces=("jax",), target_device="cpu")
        np_from_jax = coerce_array(j_arr, target_namespaces=("numpy",), target_device="cpu")
        j_wild = coerce_array(j_arr, target_namespaces=("array_api",), target_device="cpu")
    assert canonical_namespace(get_namespace(j_from_strided)[0]) == "jax"
    assert np.allclose(_to_numpy(j_from_strided), raw[::2])
    assert np.allclose(_to_numpy(j_from_neg), raw[::-1])
    assert np.allclose(_to_numpy(j_from_ro), raw)
    assert np.allclose(_to_numpy(j_from_be), raw)
    assert isinstance(np_from_jax, np.ndarray) and np.allclose(np_from_jax, raw)
    assert j_wild is j_arr

    # JAX -> Torch DLPack bridge isolates mutations from the immutable JAX source
    try:
        torch: Any = importlib.import_module("torch")
    except ImportError:
        torch = None
    if torch is not None:
        with _assert_no_warnings(strict=True):
            t_from_jax = coerce_array(j_arr, target_namespaces=("torch",), target_device="cpu")
        assert isinstance(t_from_jax, torch.Tensor) and np.allclose(t_from_jax.numpy(), raw)
        orig_first = float(j_arr[0])
        t_from_jax[0] = orig_first + 100.0
        assert float(j_arr[0]) == orig_first

    # With default jax_enable_x64=False, float64 target routes cleanly to numpy fallback
    if not jax.config.jax_enable_x64:
        with config_context(strict_array_api=True):
            np_f64 = coerce_array(
                raw.astype(np.float64),
                target_namespaces=("jax", "numpy"),
                target_device="cpu",
                target_dtypes=(np.float64,),
            )
        assert isinstance(np_f64, np.ndarray) and np_f64.dtype == np.float64

    with config_context(strict_array_api=True), pytest.raises(LibrosaNotImplementedError):
        _fallback_to_numpy(lambda a: a + 1.0, j_arr)

    def _bad_non_jax(x: Any) -> Any:
        assert is_jax_tracer(x)
        return coerce_array(x, target_namespaces=("numpy",), target_device="cpu")

    def _bad_torch(x: Any) -> Any:
        return coerce_array(x, target_namespaces=("torch",), target_device="cpu")

    def _bad_host_device(x: Any) -> Any:
        return coerce_array(x, target_namespaces=("jax",), target_device="cpu")

    def _bad_fallback(x: Any) -> Any:
        return _fallback_to_numpy(lambda a: a + 1.0, x)

    def _good_stay_in_jax(x: Any) -> Any:
        return coerce_array(x, target_namespaces=("jax",), target_device=None)

    def _good_wildcard(x: Any) -> Any:
        return coerce_array(x, target_namespaces=("array_api",), target_device=None)

    def _good_grad(x: Any) -> Any:
        return jnp.sum(coerce_array(x, target_namespaces=("jax",), target_device=None) ** 2)

    def _bad_grad(x: Any) -> Any:
        return jnp.sum(coerce_array(x, target_namespaces=("numpy",), target_device="cpu") ** 2)

    j_batch = jnp.stack([j_arr, j_arr * 2.0])
    with config_context(strict_array_api=False):
        with pytest.raises(NotImplementedError):
            jax.jit(_bad_non_jax)(j_arr)
        with pytest.raises(NotImplementedError):
            jax.jit(_bad_torch)(j_arr)
        with pytest.raises(NotImplementedError):
            jax.jit(_bad_host_device)(j_arr)
        with pytest.raises(NotImplementedError):
            jax.jit(_bad_fallback)(j_arr)
        with pytest.raises(NotImplementedError):
            jax.vmap(_bad_non_jax)(j_batch)
        with pytest.raises(NotImplementedError):
            jax.grad(_bad_grad)(j_arr)

    assert np.allclose(_to_numpy(jax.jit(_good_stay_in_jax)(j_arr)), raw)
    assert np.allclose(_to_numpy(jax.jit(_good_wildcard)(j_arr)), raw)
    assert np.allclose(_to_numpy(jax.vmap(_good_stay_in_jax)(j_batch)), np.stack([raw, raw * 2.0]))
    assert np.allclose(_to_numpy(jax.grad(_good_grad)(j_arr)), 2.0 * raw)


# ---------------------------------------------------------------------------
# 8. Device, Dtype, Contiguity, Routing, and Synthetic Multi-Backend Helpers
# ---------------------------------------------------------------------------


def test_device_normalization_matching_and_resolution(monkeypatch: pytest.MonkeyPatch):
    torch = pytest.importorskip("torch")
    torch_xp, _ = get_namespace(torch.zeros(2))
    np_xp, _ = get_namespace(np.zeros(2))

    for dev, expected in [
        ("cpu", ("cpu", None)),
        ("cpu:0", ("cpu", None)),
        ("CPU_DEVICE", ("cpu", None)),
        ("cuda:1", ("cuda", 1)),
        ("mps", ("mps", None)),
        ("cuda:bad", ("cuda:bad", None)),
        (None, ("unknown", None)),
        (_MockTypeDevice("cpu"), ("cpu", None)),
        (_MockTypeDevice("cuda", 0), ("cuda", 0)),
        (_MockTypeDevice("mps", None), ("mps", None)),
        (_MockJaxDevice("cpu", 0), ("cpu", None)),
        (_MockJaxDevice("gpu", 1, "NVIDIA A100"), ("cuda", 1)),
        (_MockJaxDevice("tpu", 2), ("tpu", 2)),
        (_FAKE_CPU, ("cpu", None)),
        (_FAKE_DEV1, ("device('device1')", None)),
    ]:
        assert _device_key(dev) == expected

    assert _devices_match(_MockTypeDevice("cuda", 0), "cuda") is True
    assert _devices_match(_MockTypeDevice("cuda", 1), "cuda") is False
    assert _devices_match(_MockTypeDevice("cuda", 1), "cuda:1") is True
    assert _devices_match(None, "cpu") is False and _devices_match(None, None) is True
    assert _devices_match(_MockJaxDevice("gpu", 0), "gpu", ns="jax") is True
    assert _devices_match(_MockTypeDevice("cuda", 0), "gpu", ns="torch") is False

    # Active CUDA device index resolution (isolated per namespace)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    assert _devices_match(torch.device("cuda", 0), "cuda") is False
    assert _devices_match(torch.device("cuda", 1), "cuda") is True
    assert _devices_match(torch.device("cuda", 1), torch.device("cuda")) is True
    assert _devices_match(_MockJaxDevice("gpu", 0), "cuda", ns="jax") is True
    monkeypatch.undo()

    # NumPy, Torch, and generic array_api resolution
    assert _resolve_device_for_xp(np_xp, "cpu") == "cpu"
    assert _resolve_device_for_xp(np_xp, None) == "cpu"
    with pytest.raises(ParameterValueError):
        _resolve_device_for_xp(np_xp, "cuda:0")

    for dev_in, expected_torch in [
        (torch.device("cpu"), torch.device("cpu")),
        (None, torch.device("cpu")),
        ("cpu", torch.device("cpu")),
        ("cuda:0", torch.device("cuda", 0)),
        (_MockTypeDevice("mps", None), torch.device("mps")),
        (_MockTypeDevice("cuda", 1), torch.device("cuda", 1)),
    ]:
        assert _resolve_device_for_xp(torch_xp, dev_in) == expected_torch
    with pytest.raises(ParameterValueError, match="Unsupported PyTorch device"):
        _resolve_device_for_xp(torch_xp, "bogus:0")

    assert _resolve_device_for_xp(types.ModuleType("bare_array_api"), "cpu") == "cpu"
    gpu_default_xp = _make_fake_array_api_module(default_device=_FAKE_DEV1, devices=[_FAKE_DEV1, _FAKE_CPU])
    assert _resolve_device_for_xp(gpu_default_xp, "cpu") == _FAKE_CPU
    gpu_only_xp = _make_fake_array_api_module(default_device=_FAKE_DEV1, devices=[_FAKE_DEV1])
    with pytest.raises(ParameterValueError, match="does not expose a CPU device"):
        _resolve_device_for_xp(gpu_only_xp, "cpu")

    default_only_xp = types.ModuleType("default_only_xp")
    default_only_xp.__array_namespace_info__ = lambda: types.SimpleNamespace(default_device=lambda: _FAKE_CPU)  # type: ignore[attr-defined]
    assert _resolve_device_for_xp(default_only_xp, "cpu") == _FAKE_CPU


def test_target_routing_dlpack_and_contiguity_helpers(monkeypatch: pytest.MonkeyPatch, rng: np.random.Generator):
    torch = pytest.importorskip("torch")
    torch_xp, _ = get_namespace(torch.zeros(2))
    fake_xp = _make_fake_array_api_module()
    raw = rng.standard_normal(6).astype(np.float32)

    # _select_target: device/dtype filtering and uninstalled backend skipping
    for targets, dev in [
        (("numpy", "torch"), "cuda:0"),
        (("cupy", "torch"), "cpu"),
        (("cupy", "torch"), "mps"),
        (("cupy", "torch"), "cuda:0"),  # skips uninstalled cupy
    ]:
        assert _select_target(targets, dev)[0] == "torch"  # type: ignore[arg-type]
    for bad_targets, bad_dev in [(("array_api",), "cpu"), (("cupy",), "cpu"), (("numpy",), "cuda:0")]:
        with pytest.raises(ParameterValueError):
            _select_target(bad_targets, bad_dev)  # type: ignore[arg-type]
    with pytest.raises(ImportError):
        _select_target(("cupy",), "cuda:0")
    with pytest.raises(ParameterValueError):
        _get_namespace_module("array_api")
    with pytest.raises(ParameterValueError):
        _from_numpy(np.zeros(2), "numpy", np, "cuda:0")

    # Device-incompatible source namespace routes to compatible allowed target
    with config_context(strict_array_api=True), pytest.raises(LibrosaNotImplementedError, match="to 'torch'"):
        coerce_array(raw, target_namespaces=("numpy", "torch"), target_device="cuda:0")
    dev1_arr = _FakeArray(raw, device=_FAKE_DEV1, namespace=fake_xp)
    with config_context(strict_array_api=True), pytest.raises(LibrosaNotImplementedError, match="to 'torch'"):
        coerce_array(dev1_arr, target_namespaces=("array_api", "torch"), target_device="cuda:0")

    # target_device=None preserves foreign cuda:1 device through DLPack fallback
    class _FakeCudaNoDlpack:
        dtype = np.dtype("float32")
        shape = (6,)
        device = _MockTypeDevice("cuda", 1)

        def __array_namespace__(self, api_version: str | None = None) -> types.ModuleType:
            return fake_xp

        def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray[Any, Any]:
            return np.asarray(raw, dtype=dtype)

    moved_devices: list[Any] = []

    def _record_to_device(x: Any, dev: Any) -> Any:
        moved_devices.append(dev)
        return x

    monkeypatch.setattr(librosa._array_api, "to_device", _record_to_device)
    with pytest.warns(ArrayAPIFallbackWarning):
        out_preserved = coerce_array(_FakeCudaNoDlpack(), target_namespaces=("torch",), target_device=None)
    assert isinstance(out_preserved, torch.Tensor) and moved_devices == [torch.device("cuda", 1)]
    monkeypatch.undo()

    # Unordered sets prioritize already-loaded backends (e.g. torch over uninstalled cupy)
    assert _normalize_target_namespaces({"cupy", "torch"}) == ("torch", "cupy")
    assert _normalize_target_namespaces({"numpy", "cupy"}) == ("numpy", "cupy")

    # _from_numpy passes device= directly to asarray (no default-device bounce), falling back to to_device on TypeError
    direct_calls: list[Any] = []
    direct_xp = _make_fake_array_api_module()
    orig_asarray = direct_xp.asarray

    def _recording_asarray(obj: Any, **kw: Any) -> Any:
        direct_calls.append(kw.get("device"))
        return orig_asarray(obj, **kw)

    direct_xp.asarray = _recording_asarray  # type: ignore[attr-defined]
    out_direct = _from_numpy(raw, "array_api", direct_xp, _FAKE_DEV1)
    assert isinstance(out_direct, _FakeArray) and array_device(out_direct) == _FAKE_DEV1
    assert direct_calls == [_FAKE_DEV1]

    no_dev_kw_xp = _make_fake_array_api_module()
    orig_nd_asarray = no_dev_kw_xp.asarray
    no_dev_kw_xp.asarray = lambda obj: orig_nd_asarray(obj)  # type: ignore[attr-defined]
    out_via_to_device = _from_numpy(raw, "array_api", no_dev_kw_xp, _FAKE_DEV1)
    assert isinstance(out_via_to_device, _FakeArray) and array_device(out_via_to_device) == _FAKE_DEV1

    # _bridge_dlpack edge cases: foreign neg-stride/non-writable, opaque retry, from_dlpack fallback, broken __dlpack__
    class _NegStridedForeign(_FakeArray):
        @property
        def strides(self) -> tuple[int, ...]:
            return (-4,)

    monkeypatch.setattr(array_api_compat, "is_writeable_array", lambda _obj: False)
    bridged = _bridge_dlpack(_NegStridedForeign(raw, device=_FAKE_CPU, namespace=fake_xp), fake_xp, "torch", torch_xp)
    assert isinstance(bridged, torch.Tensor) and np.array_equal(bridged.numpy(), raw)
    monkeypatch.undo()

    # Opaque foreign array whose initial __dlpack__ fails (e.g. hidden negative stride) succeeds on single copy retry
    class _OpaqueNegStrided(_FakeArray):
        def __dlpack__(self, **kwargs: Any) -> Any:
            raise ValueError("negative strides unsupported")

    bridged_retry = _bridge_dlpack(
        _OpaqueNegStrided(raw, device=_FAKE_CPU, namespace=fake_xp), fake_xp, "torch", torch_xp
    )
    assert isinstance(bridged_retry, torch.Tensor) and np.array_equal(bridged_retry.numpy(), raw)
    assert np.array_equal(_to_numpy(_OpaqueNegStrided(raw, device=_FAKE_CPU, namespace=fake_xp)), raw)

    # Non-CPU opaque array whose CPU copy still fails initial DLPack (e.g. negative strides) retries asarray(copy=True)
    class _NonCpuNegStrided(_FakeArray):
        def to_device(self, device: _FakeDevice, *, stream: int | Any | None = None) -> _FakeArray:  # noqa: ARG002
            return _OpaqueNegStrided(self._data, device=device, namespace=self._namespace)

    assert np.array_equal(_to_numpy(_NonCpuNegStrided(raw, device=_FAKE_DEV1, namespace=fake_xp)), raw)

    monkeypatch.setattr(torch, "from_dlpack", lambda _x: (_ for _ in ()).throw(BufferError("dlpack disabled")))
    assert np.array_equal(_bridge_dlpack(raw, np, "torch", torch_xp).numpy(), raw)
    monkeypatch.undo()

    broken_xp = _make_fake_array_api_module()

    class _BrokenDlpackForeign(_FakeArray):
        def __dlpack__(self, **kwargs: Any) -> Any:
            raise BufferError("broken")

    broken_xp.asarray = lambda obj, **_kw: _BrokenDlpackForeign(obj._data, device=obj._device, namespace=broken_xp)  # type: ignore[attr-defined]
    with pytest.raises(BufferError):
        _bridge_dlpack(_BrokenDlpackForeign(raw, device=_FAKE_CPU, namespace=broken_xp), broken_xp, "torch", torch_xp)

    for target_ns, target_xp in (("torch", torch_xp), ("numpy", np)):
        with pytest.raises(BufferError):
            _bridge_dlpack(object(), fake_xp, target_ns, target_xp)  # type: ignore[arg-type]
    with pytest.raises(BufferError):
        _bridge_dlpack(raw, np, "array_api", fake_xp)

    # Dtype, contiguity, and _to_numpy edge cases
    class _WeirdDtype:
        def __str__(self) -> str:
            return "custom_f32"

    assert _canonical_dtype_name(_WeirdDtype()) == "custom_f32"
    assert _canonical_dtype_name("custom_f32") == "custom_f32"

    bool_mod = types.ModuleType("bool_only_xp")
    bool_mod.bool_ = np.dtype("bool")  # type: ignore[attr-defined]
    assert _resolve_dtype(bool_mod, bool) == np.dtype("bool")
    with pytest.raises(ParameterValueError):
        _resolve_dtype(types.ModuleType("empty_xp"), bool)
    with pytest.raises(ParameterValueError):
        _resolve_dtype(bool_mod, "float128_nonexistent")

    class _NonContigFake(_FakeArray):
        def is_contiguous(self) -> bool:
            return False

    assert (
        _is_contiguous(types.SimpleNamespace(flags=types.SimpleNamespace(c_contiguous=True), strides=(-4,))) is False
    )
    non_contig_fake = _NonContigFake(raw, device=_FAKE_CPU, namespace=fake_xp)
    assert _is_contiguous(non_contig_fake) is False
    coerced_nc = coerce_array(
        non_contig_fake, target_namespaces="array_api", target_device="cpu", requires_contiguous=True
    )
    assert isinstance(coerced_nc, _FakeArray) and np.array_equal(_to_numpy(coerced_nc), raw)

    class _FailDlpackWithArray:
        def __dlpack__(self, **kwargs: Any) -> Any:
            raise BufferError("no dlpack")

        def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray[Any, Any]:
            return np.array([4.0, 5.0], dtype=dtype)

    class _FailDlpackNoArray:
        def __dlpack__(self, **kwargs: Any) -> Any:
            raise BufferError("no dlpack")

    class _GpuOnlyWithArray(_FakeArray):
        def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray[Any, Any]:
            return np.asarray(self._data, dtype=dtype)

    gpu_only_xp = _make_fake_array_api_module(default_device=_FAKE_DEV1, devices=[_FAKE_DEV1])
    assert np.array_equal(_to_numpy(_FailDlpackWithArray()), np.array([4.0, 5.0]))
    assert np.array_equal(_to_numpy(_GpuOnlyWithArray(raw, device=_FAKE_DEV1, namespace=gpu_only_xp)), raw)
    with pytest.raises(ParameterValueError, match="does not expose a CPU device"):
        _to_numpy(_FakeArray(raw, device=_FAKE_DEV1, namespace=gpu_only_xp))
    with pytest.raises(BufferError):
        _to_numpy(_FailDlpackNoArray())


def test_synthetic_cupy_and_jax_helper_paths(monkeypatch: pytest.MonkeyPatch):
    """Exercise CuPy and JAX internal helper branches deterministically without GPU/JAX installed."""
    torch = pytest.importorskip("torch")

    # --- Synthetic CuPy ---
    fake_cupy = types.ModuleType("cupy")
    fake_cupy_cuda = types.ModuleType("cupy.cuda")
    fake_compat_cupy = types.ModuleType("array_api_compat.cupy")

    class _FakeCupyDevice:
        def __init__(self, dev_id: int = 2) -> None:
            self.id = dev_id

    _FakeCupyDevice.__module__ = "cupy.cuda.device"
    fake_cupy_cuda.Device = _FakeCupyDevice  # type: ignore[attr-defined]
    fake_cupy.cuda = fake_cupy_cuda  # type: ignore[attr-defined]

    class _FakeCupyArray:
        def __init__(self, arr: np.ndarray[Any, Any]) -> None:
            self._arr = arr
            self.flags = arr.flags
            self.strides = arr.strides

        def get(self) -> np.ndarray[Any, Any]:
            return self._arr

    fake_cupy.ndarray = _FakeCupyArray  # type: ignore[attr-defined]
    fake_cupy.from_dlpack = lambda x: _FakeCupyArray(np.asarray(x))  # type: ignore[attr-defined]
    fake_compat_cupy.array = lambda x, order="C", copy=True: _FakeCupyArray(np.array(x._arr, order=order, copy=copy))  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "cupy", fake_cupy)
    monkeypatch.setitem(sys.modules, "cupy.cuda", fake_cupy_cuda)
    monkeypatch.setitem(sys.modules, "array_api_compat.cupy", fake_compat_cupy)
    orig_is_cupy_ns = array_api_compat.is_cupy_namespace
    orig_is_cupy_arr = array_api_compat.is_cupy_array
    monkeypatch.setattr(
        array_api_compat, "is_cupy_namespace", lambda xp: xp is fake_compat_cupy or orig_is_cupy_ns(xp)
    )
    monkeypatch.setattr(
        array_api_compat, "is_cupy_array", lambda x: isinstance(x, _FakeCupyArray) or orig_is_cupy_arr(x)
    )

    assert canonical_namespace(fake_compat_cupy) == "cupy"
    assert _get_namespace_module("cupy") is fake_compat_cupy
    assert _device_key(_FakeCupyDevice(2)) == ("cuda", 2)

    # CuPy active device takes precedence over Torch active device when ns="cupy"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert _devices_match(_FakeCupyDevice(2), "cuda", ns="cupy") is True
    assert _devices_match(_FakeCupyDevice(0), "cuda", ns="cupy") is False

    cp_dev = _FakeCupyDevice(1)
    assert _resolve_device_for_xp(fake_compat_cupy, cp_dev) is cp_dev
    assert _resolve_device_for_xp(fake_compat_cupy, None).id == 2
    assert _resolve_device_for_xp(fake_compat_cupy, "cuda:3").id == 3
    with pytest.raises(ParameterValueError):
        _resolve_device_for_xp(fake_compat_cupy, "cpu")

    arr = np.arange(6, dtype=np.float32).reshape(2, 3)
    cp_arr = _FakeCupyArray(arr)
    assert np.array_equal(_to_numpy(cp_arr), arr)
    assert _is_contiguous(cp_arr) is True
    cp_noncontig = _FakeCupyArray(arr.T)
    assert _is_contiguous(cp_noncontig) is False
    cp_fixed = _finalize_dtype_and_contiguity(cp_noncontig, fake_compat_cupy, None, requires_contiguous=True)
    assert _is_contiguous(cp_fixed) is True and np.array_equal(_to_numpy(cp_fixed), arr.T)
    assert isinstance(_bridge_dlpack(arr, np, "cupy", fake_compat_cupy), _FakeCupyArray)

    # --- Synthetic JAX ---
    fake_jax = types.ModuleType("jax")
    fake_jnp = types.ModuleType("jax.numpy")
    fake_jax_dlpack = types.ModuleType("jax.dlpack")

    cpu_devs = [_MockJaxDevice("cpu", 0)]
    gpu_devs = [_MockJaxDevice("gpu", 0, "NVIDIA A100")]

    def _fake_jax_devices(backend: str) -> list[_MockJaxDevice]:
        if backend == "cpu":
            return cpu_devs
        if backend == "gpu":
            return gpu_devs
        raise RuntimeError(f"Unknown backend: {backend!r}")

    fake_jax.devices = _fake_jax_devices  # type: ignore[attr-defined]
    fake_jax.config = types.SimpleNamespace(jax_enable_x64=False)  # type: ignore[attr-defined]
    fake_jnp.float32 = np.dtype("float32")  # type: ignore[attr-defined]
    fake_jnp.float64 = np.dtype("float64")  # type: ignore[attr-defined]
    fake_jax_dlpack.from_dlpack = lambda x: ("jax_dlpack", np.asarray(x))  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    monkeypatch.setitem(sys.modules, "jax.numpy", fake_jnp)
    monkeypatch.setitem(sys.modules, "jax.dlpack", fake_jax_dlpack)
    orig_is_jax_ns = array_api_compat.is_jax_namespace
    monkeypatch.setattr(array_api_compat, "is_jax_namespace", lambda xp: xp is fake_jnp or orig_is_jax_ns(xp))

    assert _get_namespace_module("jax") is fake_jnp
    assert _resolve_device_for_xp(fake_jnp, "cpu") is cpu_devs[0]
    assert _resolve_device_for_xp(fake_jnp, "cuda:0") is gpu_devs[0]
    assert _resolve_device_for_xp(fake_jnp, "gpu") is gpu_devs[0]
    assert _resolve_device_for_xp(fake_jnp, torch.device("cpu")) is cpu_devs[0]
    assert _resolve_device_for_xp(fake_jnp, torch.device("cuda", 0)) is gpu_devs[0]
    assert _resolve_device_for_xp(fake_jnp, gpu_devs[0]) is gpu_devs[0]
    with pytest.raises(ParameterValueError):
        _resolve_device_for_xp(fake_jnp, "cuda:5")
    with pytest.raises(ParameterValueError, match="unavailable"):
        _resolve_device_for_xp(fake_jnp, "tpu:0")

    # target_device=None preserves non-standard source devices (e.g. JAX Sharding objects) without capability rejection
    class _FakeJaxShardedArray:
        dtype = np.dtype("float32")
        shape = (4,)
        device = types.SimpleNamespace(mesh="2x2")

        def __array_namespace__(self, api_version: str | None = None) -> types.ModuleType:
            return fake_jnp

    fake_jax.Array = type("_FakeJaxArray", (), {})  # type: ignore[attr-defined]
    sharded = _FakeJaxShardedArray()
    assert coerce_array(sharded, target_namespaces=("jax",), target_device=None) is sharded
    assert coerce_array(sharded, target_namespaces=("array_api",), target_device=None) is sharded

    # jax_enable_x64=False rejects float64 and routes ("jax", "numpy") to "numpy"
    with pytest.raises(ParameterValueError, match="jax_enable_x64"):
        _resolve_dtype(fake_jnp, np.float64)
    assert _select_target(("jax", "numpy"), "cpu", (np.float64,))[0] == "numpy"

    # Non-contiguous/big-endian NumPy and non-contiguous Torch become contiguous before JAX DLPack
    received_jax: list[Any] = []

    def _capture_jax_dlpack(obj: Any) -> tuple[str, Any]:
        received_jax.append(obj)
        return ("jax_dlpack", obj)

    fake_jax_dlpack.from_dlpack = _capture_jax_dlpack  # type: ignore[attr-defined]
    assert _bridge_dlpack(arr.T, np, "jax", fake_jnp)[0] == "jax_dlpack"
    assert received_jax[-1].flags.c_contiguous
    assert _bridge_dlpack(arr.astype(">f4"), np, "jax", fake_jnp)[0] == "jax_dlpack"
    assert received_jax[-1].dtype.isnative
    assert _bridge_dlpack(torch.tensor(arr).T, torch, "jax", fake_jnp)[0] == "jax_dlpack"
    assert received_jax[-1].is_contiguous()
    fake_jnp.from_dlpack = lambda x: ("jnp_dlpack", np.asarray(x))  # type: ignore[attr-defined]
    assert _bridge_dlpack(arr, np, "jax", fake_jnp)[0] == "jnp_dlpack"
