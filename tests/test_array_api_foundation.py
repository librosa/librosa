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
from typing import Any, NamedTuple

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
    _resolve_device_for_xp,
    _resolve_dtype,
    _select_target_namespace,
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
# Minimal Array API-compliant mock (mirrors array_api_strict without __array__)
# ---------------------------------------------------------------------------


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


class _FakeNamespaceInfo:
    def default_device(self) -> _FakeDevice:
        return _FAKE_CPU

    def devices(self) -> list[_FakeDevice]:
        return [_FAKE_CPU, _FAKE_DEV1]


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


def _make_fake_array_api_module() -> types.ModuleType:
    """Construct a minimal Array API namespace module with CPU and non-CPU devices."""
    mod = types.ModuleType("fake_array_api")
    mod.float32 = np.dtype("float32")  # type: ignore[attr-defined]
    mod.float64 = np.dtype("float64")  # type: ignore[attr-defined]
    mod.int32 = np.dtype("int32")  # type: ignore[attr-defined]
    mod.int64 = np.dtype("int64")  # type: ignore[attr-defined]
    mod.complex64 = np.dtype("complex64")  # type: ignore[attr-defined]
    mod.bool = np.dtype("bool")  # type: ignore[attr-defined]

    def __array_namespace_info__() -> _FakeNamespaceInfo:
        return _FakeNamespaceInfo()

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
            dev = _FAKE_CPU if device is None else device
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
    # _config remains private in v1.2
    assert "config_context" not in librosa_all
    assert not hasattr(librosa, "config_context")


def test_no_eager_optional_backend_imports():
    """Importing librosa._array_api and using NumPy paths must not import torch/jax/cupy."""
    code = """
import sys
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
# 2. config_context & Environment Variable Defaults
# ---------------------------------------------------------------------------


def test_config_defaults_and_env_vars(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("LIBROSA_ARRAY_API_STRICT", raising=False)
    monkeypatch.delenv("LIBROSA_VALIDATE_FINITE", raising=False)

    assert get_strict_array_api() is False
    assert get_validate_finite() is True
    assert get_config() == {"strict_array_api": False, "validate_finite": True}

    # No-op context (both args None) leaves active settings unchanged
    with config_context():
        assert get_config() == {"strict_array_api": False, "validate_finite": True}

    # Decorator form is reusable across multiple invocations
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


def test_config_context_nesting_and_restoration(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LIBROSA_ARRAY_API_STRICT", "0")
    monkeypatch.setenv("LIBROSA_VALIDATE_FINITE", "1")

    assert get_config() == {"strict_array_api": False, "validate_finite": True}

    with config_context(strict_array_api=True):
        assert get_strict_array_api() is True
        assert get_validate_finite() is True

        # Inner context leaves strict_array_api unchanged (None) and overrides validate_finite
        with config_context(validate_finite=False):
            assert get_strict_array_api() is True
            assert get_validate_finite() is False

            # Innermost overrides strict_array_api back to False
            with config_context(strict_array_api=False):
                assert get_strict_array_api() is False
                assert get_validate_finite() is False

            assert get_strict_array_api() is True
            assert get_validate_finite() is False

        assert get_strict_array_api() is True
        assert get_validate_finite() is True

    assert get_config() == {"strict_array_api": False, "validate_finite": True}

    # No-op context (both args None) leaves active settings unchanged
    with config_context():
        assert get_config() == {"strict_array_api": False, "validate_finite": True}

    # Decorator form is reusable across multiple invocations
    @config_context(strict_array_api=True)
    def _decorated() -> bool:
        return get_strict_array_api()

    assert _decorated() is True
    assert _decorated() is True
    assert get_strict_array_api() is False


def test_config_context_exception_and_validation(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("LIBROSA_ARRAY_API_STRICT", raising=False)
    monkeypatch.delenv("LIBROSA_VALIDATE_FINITE", raising=False)

    with (
        pytest.raises(RuntimeError, match="boom"),
        config_context(strict_array_api=True, validate_finite=False),
    ):
        assert get_strict_array_api() is True
        assert get_validate_finite() is False
        raise RuntimeError("boom")

    assert get_strict_array_api() is False
    assert get_validate_finite() is True

    with pytest.raises(ParameterTypeError), config_context(strict_array_api=1):  # type: ignore[arg-type]
        pass

    with pytest.raises(ParameterTypeError), config_context(validate_finite="0"):  # type: ignore[arg-type]
        pass


def test_config_context_isolation_threads_and_async(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("LIBROSA_ARRAY_API_STRICT", raising=False)
    monkeypatch.delenv("LIBROSA_VALIDATE_FINITE", raising=False)

    # ContextVar isolation across copied contexts
    ctx = contextvars.copy_context()
    with config_context(strict_array_api=True):
        assert get_strict_array_api() is True
        assert ctx.run(get_strict_array_api) is False

    # Thread isolation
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

    # Async task isolation
    async def run_tasks() -> tuple[bool, bool]:
        async def task_a() -> bool:
            with config_context(strict_array_api=True):
                await asyncio.sleep(0.01)
                return get_strict_array_api()

        async def task_b() -> bool:
            await asyncio.sleep(0.005)
            return get_strict_array_api()

        return await asyncio.gather(task_a(), task_b())

    res_a, res_b = asyncio.run(run_tasks())
    assert res_a is True
    assert res_b is False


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

    # Scalars, None, and sequences
    xp_none, is_np_none = get_namespace(None, 1.0, 2, True)
    assert is_np_none is True
    assert canonical_namespace(xp_none) == "numpy"

    xp_list, is_np_list = get_namespace([1.0, 2.0, 3.0])
    assert is_np_list is True
    assert canonical_namespace(xp_list) == "numpy"

    xp_np_list, is_np_np_list = get_namespace(arr, [1.0, 2.0])
    assert is_np_np_list is True
    assert canonical_namespace(xp_np_list) == "numpy"

    xp_empty, is_np_empty = get_namespace()
    assert is_np_empty is True
    assert canonical_namespace(xp_empty) == "numpy"

    with pytest.raises(TypeError):
        get_namespace(object())

    assert array_device(arr) == "cpu"
    assert to_device(arr, "cpu") is arr
    assert _to_numpy(arr) is arr


def test_numpy_coerce_array_fast_path_dtypes_and_buffers(rng: np.random.Generator):
    arr = rng.standard_normal((4, 6)).astype(np.float32)

    # Fast-path pass-through
    out = coerce_array(arr, target_namespaces=("numpy",), target_device="cpu")
    assert out is arr

    # Matching dtype in allowed tuple -> fast-path pass-through
    out_dtype = coerce_array(
        arr,
        target_namespaces=("numpy",),
        target_device="cpu",
        target_dtypes=(np.float64, np.float32),
    )
    assert out_dtype is arr

    # Non-matching dtype -> cast to first target dtype (including Python built-in types)
    out_cast = coerce_array(
        arr,
        target_namespaces=("numpy",),
        target_device="cpu",
        target_dtypes=(np.float64,),
    )
    assert out_cast.dtype == np.float64
    assert np.allclose(out_cast, arr)

    out_py_float = coerce_array(
        arr,
        target_namespaces=("numpy",),
        target_device="cpu",
        target_dtypes=(float,),
    )
    assert out_py_float.dtype == np.float64
    assert np.allclose(out_py_float, arr)

    # Non-contiguous transposed array
    transposed = arr.T
    assert not transposed.flags.c_contiguous
    out_noncontig = coerce_array(
        transposed,
        target_namespaces=("numpy",),
        target_device="cpu",
        requires_contiguous=False,
    )
    assert out_noncontig is transposed

    out_contig = coerce_array(
        transposed,
        target_namespaces=("numpy",),
        target_device="cpu",
        requires_contiguous=True,
    )
    assert out_contig.flags.c_contiguous
    assert np.array_equal(out_contig, transposed)

    # Negatively-strided NumPy array
    neg = arr[::-1]
    out_neg = coerce_array(
        neg,
        target_namespaces=("numpy",),
        target_device="cpu",
        requires_contiguous=True,
    )
    assert out_neg.flags.c_contiguous
    assert all(stride >= 0 for stride in out_neg.strides)
    assert np.array_equal(out_neg, neg)

    # Non-writable NumPy array staying in NumPy passes through safely
    ro = arr.copy()
    ro.flags.writeable = False
    out_ro = coerce_array(ro, target_namespaces=("numpy",), target_device="cpu")
    assert out_ro is ro

    # Transposed array needing BOTH dtype cast and contiguity produces C-contiguous target dtype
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

    # NumPy scalar normalizes consistently to 0-D ndarray
    scalar_out = coerce_array(np.float32(2.5), target_namespaces=("numpy",), target_device="cpu")
    assert isinstance(scalar_out, np.ndarray)
    assert scalar_out.shape == ()
    assert scalar_out.dtype == np.float32
    assert float(scalar_out) == 2.5


def test_numpy_coerce_array_validation_errors():
    arr = np.zeros(4, dtype=np.float32)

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


def test_fallback_to_numpy_noop_for_numpy_inputs(rng: np.random.Generator):
    arr = rng.standard_normal(10).astype(np.float64)

    with config_context(strict_array_api=True):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = _fallback_to_numpy(lambda x, scale=2.0: x * scale, arr, scale=3.0)
        assert not caught
    assert isinstance(result, np.ndarray)
    assert np.allclose(result, arr * 3.0)


# ---------------------------------------------------------------------------
# 4. Generic Array API & array_api_strict Semantics
# ---------------------------------------------------------------------------


def test_generic_array_api_dlpack_and_device_bounce(rng: np.random.Generator):
    """Exercise generic 'array_api' namespace, DLPack bridge, and host/device bounce."""
    fake_xp = _make_fake_array_api_module()
    raw = rng.standard_normal(12).astype(np.float32)

    cpu_arr = _FakeArray(raw, device=_FAKE_CPU, namespace=fake_xp)
    dev1_arr = _FakeArray(raw, device=_FAKE_DEV1, namespace=fake_xp)

    xp, is_np = get_namespace(cpu_arr)
    assert xp is fake_xp
    assert is_np is False
    assert canonical_namespace(xp) == "array_api"
    assert array_device(cpu_arr) == _FAKE_CPU
    assert array_device(dev1_arr) == _FAKE_DEV1

    # Same-device CPU -> NumPy via DLPack: zero warning, succeeds in strict mode
    with config_context(strict_array_api=True):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            bridged = coerce_array(cpu_arr, target_namespaces=("numpy",), target_device="cpu")
        assert not caught
    assert isinstance(bridged, np.ndarray)
    assert np.array_equal(bridged, raw)
    assert np.shares_memory(bridged, raw)

    # Non-CPU device -> NumPy CPU bounce: emits ArrayAPIFallbackWarning
    with pytest.warns(ArrayAPIFallbackWarning):
        bounced = coerce_array(dev1_arr, target_namespaces=("numpy",), target_device="cpu")
    assert isinstance(bounced, np.ndarray)
    assert np.array_equal(bounced, raw)

    # Under strict_array_api=True: host<->device bounce raises LibrosaNotImplementedError
    with config_context(strict_array_api=True), pytest.raises(LibrosaNotImplementedError):
        coerce_array(dev1_arr, target_namespaces=("numpy",), target_device="cpu")

    # _fallback_to_numpy on non-CPU Array API array warns and wraps output back to dev1
    def _pair_fn(a: np.ndarray[Any, Any], offset: float = 1.0) -> tuple[np.ndarray[Any, Any], float]:
        return a + offset, float(np.sum(a))

    with pytest.warns(ArrayAPIFallbackWarning):
        out_arr, out_scalar = _fallback_to_numpy(_pair_fn, dev1_arr, offset=2.0)
    assert isinstance(out_arr, _FakeArray)
    assert array_device(out_arr) == _FAKE_DEV1
    assert np.allclose(_to_numpy(out_arr), raw + 2.0)
    assert np.isclose(out_scalar, float(np.sum(raw)))

    # _fallback_to_numpy preserves NamedTuple and list outputs while wrapping ndarray fields
    class _Pair(NamedTuple):
        values: Any
        total: float

    with pytest.warns(ArrayAPIFallbackWarning):
        nt_out = _fallback_to_numpy(lambda a: _Pair(a * 2.0, float(np.sum(a))), dev1_arr)
    assert isinstance(nt_out, _Pair)
    assert isinstance(nt_out.values, _FakeArray)
    assert array_device(nt_out.values) == _FAKE_DEV1
    assert np.allclose(_to_numpy(nt_out.values), raw * 2.0)

    with pytest.warns(ArrayAPIFallbackWarning):
        list_out = _fallback_to_numpy(lambda a: [a, a + 1.0], dev1_arr)
    assert isinstance(list_out, list) and len(list_out) == 2
    assert all(isinstance(item, _FakeArray) and array_device(item) == _FAKE_DEV1 for item in list_out)

    # Same-namespace device bounce in coerce_array (dev1 -> cpu staying in "array_api")
    with pytest.warns(ArrayAPIFallbackWarning):
        moved_same_ns = coerce_array(dev1_arr, target_namespaces="array_api", target_device="cpu")
    assert isinstance(moved_same_ns, _FakeArray)
    assert array_device(moved_same_ns) == _FAKE_CPU
    assert np.array_equal(_to_numpy(moved_same_ns), raw)

    with config_context(strict_array_api=True), pytest.raises(LibrosaNotImplementedError):
        coerce_array(dev1_arr, target_namespaces="array_api", target_device="cpu")

    # _fallback_to_numpy under strict_array_api=True raises
    with config_context(strict_array_api=True), pytest.raises(LibrosaNotImplementedError):
        _fallback_to_numpy(_pair_fn, cpu_arr, reason="SciPy-only kernel")


def test_array_api_strict_integration(rng: np.random.Generator):
    """Run full boundary checks against the reference array_api_strict library."""
    strict_xp = pytest.importorskip("array_api_strict")
    raw = rng.standard_normal(16).astype(np.float32)

    cpu_arr = strict_xp.asarray(raw)
    xp, is_np = get_namespace(cpu_arr)
    assert is_np is False
    assert canonical_namespace(xp) == "array_api"

    info = strict_xp.__array_namespace_info__()
    cpu_dev = info.default_device()
    assert array_device(cpu_arr) == cpu_dev

    # Same-device DLPack bridge to NumPy (no warning, even in strict mode)
    with config_context(strict_array_api=True):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            np_out = coerce_array(cpu_arr, target_namespaces=("numpy",), target_device="cpu")
        assert not caught
    assert isinstance(np_out, np.ndarray)
    assert np.array_equal(np_out, raw)

    # Non-CPU device bounce
    dev1 = next(dev for dev in info.devices() if dev != cpu_dev)
    dev1_arr = to_device(cpu_arr, dev1)
    assert array_device(dev1_arr) == dev1

    with pytest.warns(ArrayAPIFallbackWarning):
        bounced = coerce_array(dev1_arr, target_namespaces=("numpy",), target_device="cpu")
    assert isinstance(bounced, np.ndarray)
    assert np.array_equal(bounced, raw)

    with config_context(strict_array_api=True), pytest.raises(LibrosaNotImplementedError):
        coerce_array(dev1_arr, target_namespaces=("numpy",), target_device="cpu")

    # _fallback_to_numpy wraps back to original device
    with pytest.warns(ArrayAPIFallbackWarning):
        res = _fallback_to_numpy(lambda a: a * 2.0, dev1_arr)
    assert array_device(res) == dev1
    assert np.allclose(_to_numpy(res), raw * 2.0)


# ---------------------------------------------------------------------------
# 5. Dask (conditional)
# ---------------------------------------------------------------------------


def test_dask_to_numpy_and_fallback(rng: np.random.Generator):
    da = pytest.importorskip("dask.array")
    raw = rng.standard_normal(16).astype(np.float32)
    darr = da.from_array(raw, chunks=8)

    xp, is_np = get_namespace(darr)
    assert is_np is False
    assert canonical_namespace(xp) == "array_api"

    np_arr = _to_numpy(darr)
    assert isinstance(np_arr, np.ndarray)
    assert np.array_equal(np_arr, raw)

    # Dask has no __dlpack__, so coercing to NumPy warns or raises in strict mode
    with pytest.warns(ArrayAPIFallbackWarning):
        coerced = coerce_array(darr, target_namespaces=("numpy",), target_device="cpu")
    assert isinstance(coerced, np.ndarray)
    assert np.array_equal(coerced, raw)

    with config_context(strict_array_api=True), pytest.raises(LibrosaNotImplementedError):
        coerce_array(darr, target_namespaces=("numpy",), target_device="cpu")


# ---------------------------------------------------------------------------
# 6. PyTorch (conditional: CPU, requires_grad, buffers, CUDA/MPS if available)
# ---------------------------------------------------------------------------


def test_torch_namespace_and_dlpack_bridges(rng: np.random.Generator):
    torch = pytest.importorskip("torch")
    raw = rng.standard_normal((4, 6)).astype(np.float32)
    tensor = torch.tensor(raw)

    xp, is_np = get_namespace(tensor)
    assert is_np is False
    assert canonical_namespace(xp) == "torch"
    assert array_device(tensor) == torch.device("cpu")

    # Mixing NumPy (or Python sequence) and PyTorch raises TypeError,
    # whereas NumPy scalars (np.float32 / np.int64) are ignored like Python scalars
    with pytest.raises(TypeError):
        get_namespace(raw, tensor)
    with pytest.raises(TypeError):
        get_namespace([1.0, 2.0], tensor)
    xp_with_scalar, is_np_scalar = get_namespace(tensor, np.float32(1.0), np.int64(2))
    assert is_np_scalar is False
    assert canonical_namespace(xp_with_scalar) == "torch"

    # Fast-path pass-through for Torch CPU tensor
    out_same = coerce_array(tensor, target_namespaces=("torch",), target_device="cpu")
    assert out_same is tensor

    # Non-contiguous Torch tensor
    transposed = tensor.T
    assert not transposed.is_contiguous()
    assert (
        coerce_array(transposed, target_namespaces=("torch",), target_device="cpu", requires_contiguous=False)
        is transposed
    )
    out_contig = coerce_array(transposed, target_namespaces=("torch",), target_device="cpu", requires_contiguous=True)
    assert out_contig.is_contiguous()
    assert torch.equal(out_contig, transposed)

    # Same-device DLPack bridge: NumPy -> Torch (zero-copy, no warning, works under strict_array_api)
    with config_context(strict_array_api=True):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            as_torch = coerce_array(raw, target_namespaces=("torch",), target_device="cpu")
        assert not caught
    assert isinstance(as_torch, torch.Tensor)
    assert as_torch.data_ptr() == raw.ctypes.data
    assert np.array_equal(as_torch.numpy(), raw)

    # Same-device DLPack bridge: Torch -> NumPy (zero-copy, no warning, works under strict_array_api)
    with config_context(strict_array_api=True):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            as_np = coerce_array(tensor, target_namespaces=("numpy",), target_device="cpu")
        assert not caught
    assert isinstance(as_np, np.ndarray)
    assert np.shares_memory(as_np, tensor.numpy())
    assert np.array_equal(as_np, raw)

    # Set containing generic "array_api" alongside "numpy" still picks concrete "numpy"
    as_np_from_set = coerce_array(tensor, target_namespaces={"array_api", "numpy"}, target_device="cpu")
    assert isinstance(as_np_from_set, np.ndarray)
    assert np.array_equal(as_np_from_set, raw)

    # Python built-in type in target_dtypes (e.g. float -> float64) works on Torch too
    t_py_float = coerce_array(tensor, target_namespaces=("torch",), target_device="cpu", target_dtypes=(float,))
    assert t_py_float.dtype == torch.float64
    assert np.allclose(t_py_float.numpy(), raw)

    # Complex conjugate view (lazy conj bit in PyTorch, common with STFT/cross-spectra)
    t_conj = torch.tensor([1.0 + 2.0j, 3.0 - 4.0j], dtype=torch.complex64).conj()
    expected_conj = np.array([1.0 - 2.0j, 3.0 + 4.0j], dtype=np.complex64)
    assert np.array_equal(_to_numpy(t_conj), expected_conj)
    with config_context(strict_array_api=True):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            np_conj = coerce_array(t_conj, target_namespaces=("numpy",), target_device="cpu")
        assert not caught
    assert np.array_equal(np_conj, expected_conj)

    # Unsupported NumPy source dtype (torch.bfloat16) pre-casts before DLPack/host conversion
    t_bf16 = torch.tensor([1.0, -2.5, 3.0], dtype=torch.bfloat16)
    with config_context(strict_array_api=True):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            np_from_bf16 = coerce_array(
                t_bf16,
                target_namespaces=("numpy",),
                target_device="cpu",
                target_dtypes=(np.float32,),
            )
        assert not caught
    assert isinstance(np_from_bf16, np.ndarray)
    assert np_from_bf16.dtype == np.float32
    assert np.allclose(np_from_bf16, [1.0, -2.5, 3.0])

    # Reverse direction: target_dtypes only supported by destination (bfloat16 on Torch)
    with config_context(strict_array_api=True):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            t_to_bf16 = coerce_array(
                np.array([1.0, 2.0], dtype=np.float32),
                target_namespaces=("torch",),
                target_device="cpu",
                target_dtypes=(torch.bfloat16,),
            )
        assert not caught
    assert isinstance(t_to_bf16, torch.Tensor)
    assert t_to_bf16.dtype == torch.bfloat16

    # Invalid target_dtypes on a valid same-device DLPack bridge must raise ParameterValueError
    # directly (not fall through into a strict_array_api fallback error or warning)
    with (
        config_context(strict_array_api=True),
        warnings.catch_warnings(record=True) as caught,
        pytest.raises(ParameterValueError),
    ):
        warnings.simplefilter("always")
        coerce_array(tensor, target_namespaces=("numpy",), target_device="cpu", target_dtypes=("not_a_dtype",))
    assert not caught


def test_torch_non_writable_and_negative_stride_numpy_buffers(rng: np.random.Generator):
    torch = pytest.importorskip("torch")
    raw = rng.standard_normal(12).astype(np.float32)

    # Read-only NumPy buffer -> Torch must copy before torch.from_dlpack/from_numpy (no warnings)
    ro = raw.copy()
    ro.flags.writeable = False
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t_ro = coerce_array(ro, target_namespaces=("torch",), target_device="cpu")
    assert not caught
    assert isinstance(t_ro, torch.Tensor)
    assert t_ro.data_ptr() != ro.ctypes.data
    assert np.array_equal(t_ro.numpy(), raw)
    t_ro[0] = 999.0
    assert ro[0] == raw[0]

    # Negatively-strided NumPy buffer -> Torch must copy before torch.from_dlpack/from_numpy
    neg = raw[::-1]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t_neg = coerce_array(neg, target_namespaces=("torch",), target_device="cpu", requires_contiguous=False)
    assert not caught
    assert isinstance(t_neg, torch.Tensor)
    assert np.array_equal(t_neg.numpy(), neg)

    # Big-endian (non-native byte order) NumPy buffer -> Torch must copy to native byte order
    big_endian = raw.astype(">f4")
    with config_context(strict_array_api=True):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            t_be = coerce_array(big_endian, target_namespaces=("torch",), target_device="cpu")
        assert not caught
    assert isinstance(t_be, torch.Tensor)
    assert t_be.dtype == torch.float32
    assert np.allclose(t_be.numpy(), raw)

    # NumPy scalar -> Torch bridges cleanly without fallback warning even in strict mode
    with config_context(strict_array_api=True):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            t_scalar = coerce_array(np.float32(2.5), target_namespaces=("torch",), target_device="cpu")
        assert not caught
    assert isinstance(t_scalar, torch.Tensor)
    assert t_scalar.shape == ()
    assert t_scalar.dtype == torch.float32
    assert float(t_scalar) == 2.5


def test_torch_requires_grad_guards_and_fallback(rng: np.random.Generator):
    torch = pytest.importorskip("torch")
    raw = rng.standard_normal(8).astype(np.float32)

    t_no_grad = torch.tensor(raw, requires_grad=False)
    t_grad = torch.tensor(raw, requires_grad=True)
    t_derived = t_grad * 2.0

    assert torch_requires_grad(t_no_grad) is False
    assert torch_requires_grad(t_grad) is True
    assert torch_requires_grad(t_derived) is True
    assert torch_requires_grad(t_grad.detach()) is False

    # Non-torch object with requires_grad=True must return False
    class _FakeGradObj:
        requires_grad = True

    assert torch_requires_grad(_FakeGradObj()) is False
    assert torch_requires_grad(raw) is False

    # _to_numpy detaches cleanly
    np_from_grad = _to_numpy(t_grad)
    assert isinstance(np_from_grad, np.ndarray)
    assert np.array_equal(np_from_grad, raw)

    # Unconditional safety guard: allow_grad=False raises ParameterTypeError even when strict_array_api=False
    with config_context(strict_array_api=False), pytest.raises(ParameterTypeError):
        coerce_array(t_grad, target_namespaces=("torch",), target_device="cpu", allow_grad=False)

    # allow_grad=True on same namespace & device passes through preserving autograd
    out_pass = coerce_array(t_grad, target_namespaces=("torch",), target_device="cpu", allow_grad=True)
    assert out_pass is t_grad
    assert out_pass.requires_grad is True

    # allow_grad=True with dtype cast stays in PyTorch and preserves autograd
    out_cast = coerce_array(
        t_grad,
        target_namespaces=("torch",),
        target_device="cpu",
        target_dtypes=(np.float64,),
        allow_grad=True,
    )
    assert out_cast.dtype == torch.float64
    assert out_cast.requires_grad is True

    # allow_grad=True STILL rejects cross-framework transfer unconditionally
    with config_context(strict_array_api=False), pytest.raises(ParameterTypeError):
        coerce_array(t_grad, target_namespaces=("numpy",), target_device="cpu", allow_grad=True)

    # _fallback_to_numpy rejects requires_grad=True unconditionally
    with config_context(strict_array_api=False), pytest.raises(ParameterTypeError):
        _fallback_to_numpy(lambda a: a + 1.0, t_grad)

    # _fallback_to_numpy on detached/no-grad Torch tensor warns and wraps back to Torch
    # (including when NumPy scalar kwargs like np.float32/np.int64 are passed alongside Torch)
    with pytest.warns(ArrayAPIFallbackWarning):
        out_fb = _fallback_to_numpy(lambda a, offset=0.0: a + offset, t_no_grad, offset=np.float32(1.0))
    assert isinstance(out_fb, torch.Tensor)
    assert out_fb.device == torch.device("cpu")
    assert np.allclose(out_fb.numpy(), raw + 1.0)

    # _fallback_to_numpy rejects requires_grad=True passed as a keyword array argument too
    with config_context(strict_array_api=False), pytest.raises(ParameterTypeError):
        _fallback_to_numpy(lambda a, b: a + b, t_no_grad, b=t_grad)

    # _fallback_to_numpy safely wraps reversed / read-only NumPy outputs back to Torch
    def _rev_readonly(a: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        view = a[::-1]
        view.flags.writeable = False
        return view

    with pytest.warns(ArrayAPIFallbackWarning):
        out_rev = _fallback_to_numpy(_rev_readonly, t_no_grad)
    assert isinstance(out_rev, torch.Tensor)
    assert np.allclose(out_rev.numpy(), raw[::-1])

    # _fallback_to_numpy with wrap_output=False returns raw NumPy ndarray
    with pytest.warns(ArrayAPIFallbackWarning):
        out_raw = _fallback_to_numpy(lambda a: a + 1.0, t_no_grad, wrap_output=False)
    assert isinstance(out_raw, np.ndarray)
    assert np.allclose(out_raw, raw + 1.0)

    # _fallback_to_numpy under strict_array_api=True raises LibrosaNotImplementedError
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

    # Fast-path on same accelerator device
    assert coerce_array(t_dev, target_namespaces=("torch",), target_device=accel_device) is t_dev

    # Accelerator -> NumPy CPU host bounce warns
    with pytest.warns(ArrayAPIFallbackWarning):
        np_out = coerce_array(t_dev, target_namespaces=("numpy",), target_device="cpu")
    assert isinstance(np_out, np.ndarray)
    assert np.allclose(np_out, raw)

    # Accelerator -> CPU under strict_array_api=True raises
    with config_context(strict_array_api=True), pytest.raises(LibrosaNotImplementedError):
        coerce_array(t_dev, target_namespaces=("numpy",), target_device="cpu")

    # Accelerator requires_grad=True rejects host transfer even with allow_grad=True
    t_grad_dev = torch.tensor(raw, device=accel_device, requires_grad=True)
    with config_context(strict_array_api=False):
        with pytest.raises(ParameterTypeError):
            coerce_array(t_grad_dev, target_namespaces=("torch",), target_device="cpu", allow_grad=True)
        with pytest.raises(ParameterTypeError):
            coerce_array(t_grad_dev, target_namespaces=("numpy",), target_device="cpu", allow_grad=True)

    # _fallback_to_numpy bounces through NumPy and wraps back onto accelerator device
    with pytest.warns(ArrayAPIFallbackWarning):
        out_dev = _fallback_to_numpy(lambda a: a * 3.0, t_dev)
    assert isinstance(out_dev, torch.Tensor)
    assert out_dev.device.type == accel_device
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

    tracer = _FakeTracer()
    assert is_jax_tracer(tracer) is True
    assert is_jax_tracer(np.zeros(4)) is False

    # Unconditional NotImplementedError even with strict_array_api=False
    with config_context(strict_array_api=False):
        with pytest.raises(NotImplementedError) as exc_info:
            coerce_array(tracer, target_namespaces=("numpy",), target_device="cpu")
        assert isinstance(exc_info.value, LibrosaError)

        with pytest.raises(NotImplementedError):
            _fallback_to_numpy(lambda a: a * 2, tracer)


def test_jax_jit_tracer_guard_and_eager_fallback(rng: np.random.Generator):
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    raw = rng.standard_normal(8).astype(np.float32)
    j_arr = jnp.asarray(raw)

    xp, is_np = get_namespace(j_arr)
    assert is_np is False
    assert canonical_namespace(xp) == "jax"
    assert is_jax_tracer(j_arr) is False
    assert np.allclose(_to_numpy(j_arr), raw)

    # Eager JAX array falls back to NumPy with warning and wraps back to JAX
    with pytest.warns(ArrayAPIFallbackWarning):
        out_eager = _fallback_to_numpy(lambda a: a + 1.0, j_arr)
    assert canonical_namespace(get_namespace(out_eager)[0]) == "jax"
    assert np.allclose(_to_numpy(out_eager), raw + 1.0)

    with config_context(strict_array_api=True), pytest.raises(LibrosaNotImplementedError):
        _fallback_to_numpy(lambda a: a + 1.0, j_arr)

    # Inside jax.jit: tracer detected; non-JAX or host coercion raises NotImplementedError unconditionally
    def _bad_non_jax(x: Any) -> Any:
        assert is_jax_tracer(x)
        return coerce_array(x, target_namespaces=("numpy",), target_device="cpu")

    def _bad_host_device(x: Any) -> Any:
        return coerce_array(x, target_namespaces=("jax",), target_device="cpu")

    def _bad_fallback(x: Any) -> Any:
        return _fallback_to_numpy(lambda a: a + 1.0, x)

    def _good_stay_in_jax(x: Any) -> Any:
        return coerce_array(x, target_namespaces=("jax",), target_device=None)

    bad_non_jax = jax.jit(_bad_non_jax)
    bad_host_device = jax.jit(_bad_host_device)
    bad_fallback = jax.jit(_bad_fallback)
    good_stay_in_jax = jax.jit(_good_stay_in_jax)

    with config_context(strict_array_api=False):
        with pytest.raises(NotImplementedError):
            bad_non_jax(j_arr)
        with pytest.raises(NotImplementedError):
            bad_host_device(j_arr)
        with pytest.raises(NotImplementedError):
            bad_fallback(j_arr)

    res_good = good_stay_in_jax(j_arr)
    assert np.allclose(_to_numpy(res_good), raw)


# ---------------------------------------------------------------------------
# 8. Internal Helper & Synthetic Multi-Backend Branch Coverage
# ---------------------------------------------------------------------------


def test_device_key_matching_and_resolution():
    # String device descriptors
    assert _device_key("cpu") == ("cpu", None)
    assert _device_key("cpu:0") == ("cpu", None)
    assert _device_key("CPU_DEVICE") == ("cpu", None)
    assert _device_key("cuda:1") == ("cuda", 1)
    assert _device_key("mps") == ("mps", None)
    assert _device_key("cuda:bad") == ("cuda:bad", None)
    assert _device_key(None) == ("unknown", None)

    # Object with .type / .index (PyTorch-like)
    class _TypeDev:
        def __init__(self, dev_type: str, index: int | None = None) -> None:
            self.type = dev_type
            self.index = index

    assert _device_key(_TypeDev("cpu")) == ("cpu", None)
    assert _device_key(_TypeDev("cuda", 0)) == ("cuda", 0)
    assert _device_key(_TypeDev("mps", None)) == ("mps", None)

    # Object with .platform / .device_kind / .id (JAX-like)
    class _JaxDev:
        def __init__(self, platform: str, dev_id: int, device_kind: str = "") -> None:
            self.platform = platform
            self.id = dev_id
            self.device_kind = device_kind

    assert _device_key(_JaxDev("cpu", 0)) == ("cpu", None)
    assert _device_key(_JaxDev("gpu", 1, "NVIDIA A100")) == ("cuda", 1)
    assert _device_key(_JaxDev("gpu", 0, "AMD Instinct MI250")) == ("rocm", 0)
    assert _device_key(_JaxDev("tpu", 2)) == ("tpu", 2)

    # Object named Device (array_api_strict-like)
    class Device:
        def __init__(self, label: str) -> None:
            self._label = label

        def __repr__(self) -> str:
            return f"Device({self._label!r})"

    assert _device_key(Device("CPU_DEVICE")) == ("cpu", None)
    assert _device_key(Device("device1")) == ("Device('device1')", None)

    # Device matching edge cases
    assert _devices_match(_TypeDev("cuda", 0), "cuda") is True
    assert _devices_match(_TypeDev("cuda", 0), "cuda:0") is True
    assert _devices_match(_TypeDev("cuda", 1), "cuda") is False
    assert _devices_match(_TypeDev("cuda", 1), "cuda:1") is True
    assert _devices_match(None, "cpu") is False
    assert _devices_match(None, None) is True

    # NumPy device resolution
    np_xp, _ = get_namespace(np.zeros(2))
    assert _resolve_device_for_xp(np_xp, "cpu") == "cpu"
    assert _resolve_device_for_xp(np_xp, None) == "cpu"
    with pytest.raises(ParameterValueError):
        _resolve_device_for_xp(np_xp, "cuda:0")

    # Generic array_api without __array_namespace_info__ returns target_device verbatim
    bare_mod = types.ModuleType("bare_array_api")
    assert _resolve_device_for_xp(bare_mod, "cpu") == "cpu"


def test_torch_device_and_dlpack_internal_paths(monkeypatch: pytest.MonkeyPatch, rng: np.random.Generator):
    torch = pytest.importorskip("torch")
    torch_xp, _ = get_namespace(torch.zeros(2))

    # _resolve_device_for_xp for torch
    assert _resolve_device_for_xp(torch_xp, torch.device("cpu")) == torch.device("cpu")
    assert _resolve_device_for_xp(torch_xp, None) == torch.device("cpu")
    assert _resolve_device_for_xp(torch_xp, "cpu") == torch.device("cpu")
    assert _resolve_device_for_xp(torch_xp, "cuda:0") == torch.device("cuda", 0)

    class _OtherDev:
        def __init__(self, dev_type: str, index: int | None = None) -> None:
            self.type = dev_type
            self.index = index

    assert _resolve_device_for_xp(torch_xp, _OtherDev("mps", None)) == torch.device("mps")
    assert _resolve_device_for_xp(torch_xp, _OtherDev("cuda", 1)) == torch.device("cuda", 1)

    # torch_requires_grad on a non-torch Array API object returns False
    fake_xp = _make_fake_array_api_module()
    fake_arr = _FakeArray(np.zeros(4, dtype=np.float32), device=_FAKE_CPU, namespace=fake_xp)
    assert torch_requires_grad(fake_arr) is False

    # _bridge_dlpack: non-NumPy source with negative strides & non-writable -> Torch copies & clones
    raw = rng.standard_normal(6).astype(np.float32)

    class _NegStridedForeign(_FakeArray):
        @property
        def strides(self) -> tuple[int, ...]:
            return (-4,)

    neg_foreign = _NegStridedForeign(raw, device=_FAKE_CPU, namespace=fake_xp)
    monkeypatch.setattr(array_api_compat, "is_writeable_array", lambda _obj: False)
    bridged = _bridge_dlpack(neg_foreign, fake_xp, "torch", torch_xp)
    assert isinstance(bridged, torch.Tensor)
    assert np.array_equal(bridged.numpy(), raw)
    monkeypatch.undo()

    # _bridge_dlpack: NumPy source when torch.from_dlpack raises falls back to torch.from_numpy
    def _boom(_x: Any) -> Any:
        raise BufferError("dlpack disabled")

    monkeypatch.setattr(torch, "from_dlpack", _boom)
    fallback_t = _bridge_dlpack(raw, np, "torch", torch_xp)
    assert isinstance(fallback_t, torch.Tensor)
    assert np.array_equal(fallback_t.numpy(), raw)

    # _bridge_dlpack: non-NumPy source whose __dlpack__ raises re-raises when targeting Torch
    class _BrokenDlpackForeign(_FakeArray):
        def __dlpack__(self, **kwargs: Any) -> Any:
            raise BufferError("broken foreign dlpack")

    broken_foreign = _BrokenDlpackForeign(raw, device=_FAKE_CPU, namespace=fake_xp)
    with pytest.raises(BufferError):
        _bridge_dlpack(broken_foreign, fake_xp, "torch", torch_xp)

    # Non-NumPy object without __dlpack__ targeting torch raises BufferError
    class _Opaque:
        pass

    with pytest.raises(BufferError):
        _bridge_dlpack(_Opaque(), fake_xp, "torch", torch_xp)
    with pytest.raises(BufferError):
        _bridge_dlpack(_Opaque(), fake_xp, "numpy", np)
    with pytest.raises(BufferError):
        _bridge_dlpack(raw, np, "array_api", fake_xp)

    # Single string/type/torch.dtype & set target_dtypes
    t32 = torch.tensor(raw)
    assert coerce_array(t32, target_namespaces="torch", target_device="cpu", target_dtypes=torch.float32) is t32
    assert coerce_array(t32, target_namespaces="torch", target_device="cpu", target_dtypes="float32") is t32
    t_set = coerce_array(
        t32,
        target_namespaces="torch",
        target_device="cpu",
        target_dtypes={np.float64, np.float32},
    )
    assert t_set is t32


def test_dtype_contiguity_and_to_numpy_edge_cases(rng: np.random.Generator):
    # _canonical_dtype_name on unknown custom object and plain string
    class _WeirdDtype:
        def __str__(self) -> str:
            return "custom_f32"

    assert _canonical_dtype_name(_WeirdDtype()) == "custom_f32"
    assert _canonical_dtype_name("custom_f32") == "custom_f32"

    # _resolve_dtype: backend exposing bool_ instead of bool, missing bool, and unsupported dtype error
    bool_mod = types.ModuleType("bool_only_xp")
    bool_mod.bool_ = np.dtype("bool")  # type: ignore[attr-defined]
    assert _resolve_dtype(bool_mod, bool) == np.dtype("bool")
    empty_mod = types.ModuleType("empty_xp")
    with pytest.raises(ParameterValueError):
        _resolve_dtype(empty_mod, bool)
    with pytest.raises(ParameterValueError):
        _resolve_dtype(bool_mod, "float128_nonexistent")

    # _select_target_namespace & _get_namespace_module edge cases
    with pytest.raises(ParameterValueError):
        _select_target_namespace(("array_api",), "cpu")
    assert _select_target_namespace(("numpy", "torch"), "cuda:0") == "torch"
    assert _select_target_namespace(("cupy", "torch"), "cpu") == "torch"
    assert _select_target_namespace(("cupy", "torch"), "mps") == "torch"
    with pytest.raises(ParameterValueError):
        _select_target_namespace(("cupy",), "cpu")
    with pytest.raises(ParameterValueError):
        _select_target_namespace(("numpy",), "cuda:0")
    with pytest.raises(ParameterValueError):
        _get_namespace_module("array_api")

    # _from_numpy rejects non-CPU target for numpy
    with pytest.raises(ParameterValueError):
        _from_numpy(np.zeros(2), "numpy", np, "cuda:0")

    # _is_contiguous on custom .flags and .is_contiguous objects
    class _FlagsObj:
        class _Flags:
            c_contiguous = True

        flags = _Flags()
        strides = (-4,)

    assert _is_contiguous(_FlagsObj()) is False

    class _MethodObj:
        def is_contiguous(self) -> bool:
            return False

    assert _is_contiguous(_MethodObj()) is False

    # Non-contiguous generic Array API array triggers xp.asarray(..., copy=True)
    fake_xp = _make_fake_array_api_module()
    raw = rng.standard_normal(6).astype(np.float32)

    class _NonContigFake(_FakeArray):
        def is_contiguous(self) -> bool:
            return False

    nc_fake = _NonContigFake(raw, device=_FAKE_CPU, namespace=fake_xp)
    coerced_nc = coerce_array(nc_fake, target_namespaces="array_api", target_device="cpu", requires_contiguous=True)
    assert isinstance(coerced_nc, _FakeArray)
    assert np.array_equal(_to_numpy(coerced_nc), raw)

    # _to_numpy on plain list, failing CPU __dlpack__ with __array__, and without __array__
    assert np.array_equal(_to_numpy([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))

    class _FailDlpackWithArray:
        def __dlpack__(self, **kwargs: Any) -> Any:
            raise BufferError("no dlpack")

        def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray[Any, Any]:
            return np.array([4.0, 5.0], dtype=dtype)

    assert np.array_equal(_to_numpy(_FailDlpackWithArray()), np.array([4.0, 5.0]))

    class _FailDlpackNoArray:
        def __dlpack__(self, **kwargs: Any) -> Any:
            raise BufferError("no dlpack")

    with pytest.raises(BufferError):
        _to_numpy(_FailDlpackNoArray())


def test_synthetic_cupy_and_jax_helper_paths(monkeypatch: pytest.MonkeyPatch):
    """Exercise CuPy and JAX internal helper branches deterministically without GPU/JAX installed."""
    # --- Synthetic CuPy ---
    fake_cupy = types.ModuleType("cupy")
    fake_cupy_cuda = types.ModuleType("cupy.cuda")
    fake_compat_cupy = types.ModuleType("array_api_compat.cupy")

    class _FakeCupyDevice:
        def __init__(self, dev_id: int) -> None:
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

    fake_cupy.from_dlpack = lambda x: _FakeCupyArray(np.asarray(x))  # type: ignore[attr-defined]
    fake_compat_cupy.ascontiguousarray = lambda x: _FakeCupyArray(np.ascontiguousarray(x._arr))  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "cupy", fake_cupy)
    monkeypatch.setitem(sys.modules, "cupy.cuda", fake_cupy_cuda)
    monkeypatch.setitem(sys.modules, "array_api_compat.cupy", fake_compat_cupy)

    orig_is_cupy_ns = array_api_compat.is_cupy_namespace
    orig_is_cupy_arr = array_api_compat.is_cupy_array
    monkeypatch.setattr(
        array_api_compat, "is_cupy_namespace", lambda xp: xp is fake_compat_cupy or orig_is_cupy_ns(xp)
    )
    monkeypatch.setattr(
        array_api_compat,
        "is_cupy_array",
        lambda x: isinstance(x, _FakeCupyArray) or orig_is_cupy_arr(x),
    )

    assert canonical_namespace(fake_compat_cupy) == "cupy"
    assert _get_namespace_module("cupy") is fake_compat_cupy
    assert _device_key(_FakeCupyDevice(2)) == ("cuda", 2)

    cp_dev = _FakeCupyDevice(1)
    assert _resolve_device_for_xp(fake_compat_cupy, cp_dev) is cp_dev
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
    assert _is_contiguous(cp_fixed) is True
    assert np.array_equal(_to_numpy(cp_fixed), arr.T)
    bridged_cp = _bridge_dlpack(arr, np, "cupy", fake_compat_cupy)
    assert isinstance(bridged_cp, _FakeCupyArray)

    # --- Synthetic JAX ---
    fake_jax = types.ModuleType("jax")
    fake_jnp = types.ModuleType("jax.numpy")
    fake_jax_dlpack = types.ModuleType("jax.dlpack")

    class _FakeJaxDevice:
        def __init__(self, platform: str, dev_id: int) -> None:
            self.platform = platform
            self.id = dev_id

    cpu_devs = [_FakeJaxDevice("cpu", 0)]
    gpu_devs = [_FakeJaxDevice("gpu", 0)]
    fake_jax.devices = lambda backend: cpu_devs if backend == "cpu" else gpu_devs  # type: ignore[attr-defined]
    fake_jax_dlpack.from_dlpack = lambda x: ("jax_dlpack", np.asarray(x))  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    monkeypatch.setitem(sys.modules, "jax.numpy", fake_jnp)
    monkeypatch.setitem(sys.modules, "jax.dlpack", fake_jax_dlpack)

    orig_is_jax_ns = array_api_compat.is_jax_namespace
    monkeypatch.setattr(array_api_compat, "is_jax_namespace", lambda xp: xp is fake_jnp or orig_is_jax_ns(xp))

    assert _get_namespace_module("jax") is fake_jnp
    assert _resolve_device_for_xp(fake_jnp, "cpu") is cpu_devs[0]
    assert _resolve_device_for_xp(fake_jnp, "cuda:0") is gpu_devs[0]
    with pytest.raises(ParameterValueError):
        _resolve_device_for_xp(fake_jnp, "cuda:5")

    # _bridge_dlpack to jax via jax.dlpack fallback and via target_xp.from_dlpack
    assert _bridge_dlpack(arr, np, "jax", fake_jnp)[0] == "jax_dlpack"
    fake_jnp.from_dlpack = lambda x: ("jnp_dlpack", np.asarray(x))  # type: ignore[attr-defined]
    assert _bridge_dlpack(arr, np, "jax", fake_jnp)[0] == "jnp_dlpack"


def test_review_regressions_device_selection_and_precast(monkeypatch: pytest.MonkeyPatch):
    """Cover active CUDA index matching, device-incompatible source routing, target_device=None, and bf16 fallback."""
    torch = pytest.importorskip("torch")

    # 1. Unindexed "cuda" resolves to torch.cuda.current_device(), not hardcoded 0
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    assert _devices_match(torch.device("cuda", 0), "cuda") is False
    assert _devices_match(torch.device("cuda", 1), "cuda") is True
    assert _devices_match(torch.device("cuda", 1), torch.device("cuda")) is True
    monkeypatch.undo()

    # 2. NumPy input with target_namespaces=("numpy", "torch") and target_device="cuda:0"
    # must route to "torch" (cross-framework bounce) instead of failing in NumPy same-namespace path
    arr = np.array([1.0, 2.0], dtype=np.float32)
    with config_context(strict_array_api=True), pytest.raises(LibrosaNotImplementedError, match="to 'torch'"):
        coerce_array(arr, target_namespaces=("numpy", "torch"), target_device="cuda:0")

    # 3. target_device=None preserves src_dev: rejects NumPy for non-CPU source, and passes src_dev on fallback
    fake_xp = _make_fake_array_api_module()
    dev1_arr = _FakeArray(arr, device=_FAKE_DEV1, namespace=fake_xp)
    with pytest.raises(ParameterValueError):
        coerce_array(dev1_arr, target_namespaces=("numpy",), target_device=None)

    class _FakeCudaDevice:
        type = "cuda"
        index = 1

    class _FakeCudaNoDlpack:
        dtype = np.dtype("float32")
        shape = (2,)
        device = _FakeCudaDevice()

        def __array_namespace__(self, api_version: str | None = None) -> types.ModuleType:
            return fake_xp

        def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray[Any, Any]:
            return np.asarray(arr, dtype=dtype)

    moved_devices: list[Any] = []

    def _record_to_device(x: Any, dev: Any) -> Any:
        moved_devices.append(dev)
        return x

    monkeypatch.setattr(librosa._array_api, "to_device", _record_to_device)
    with pytest.warns(ArrayAPIFallbackWarning):
        out_preserved = coerce_array(_FakeCudaNoDlpack(), target_namespaces=("torch",), target_device=None)
    assert isinstance(out_preserved, torch.Tensor)
    assert moved_devices == [torch.device("cuda", 1)]
    monkeypatch.undo()

    # 4. torch.bfloat16 -> NumPy when DLPack fails still succeeds via pre-cast before _to_numpy
    t_bf16 = torch.tensor([1.0, -2.5], dtype=torch.bfloat16)

    def _fail_dlpack(_x: Any) -> Any:
        raise BufferError("simulated dlpack failure")

    monkeypatch.setattr(np, "from_dlpack", _fail_dlpack)
    with pytest.warns(ArrayAPIFallbackWarning):
        out_np = coerce_array(t_bf16, target_namespaces=("numpy",), target_device="cpu", target_dtypes=(np.float32,))
    assert isinstance(out_np, np.ndarray)
    assert out_np.dtype == np.float32
    assert np.allclose(out_np, [1.0, -2.5])
    monkeypatch.undo()

    # 5. Mixed multi-backend target_dtypes=(torch.bfloat16, np.float32) filters to target-supported dtypes:
    # torch.bfloat16 -> ("numpy",) still pre-casts to np.float32 and succeeds zero-warning
    with config_context(strict_array_api=True):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out_filtered = coerce_array(
                t_bf16,
                target_namespaces=("numpy",),
                target_device="cpu",
                target_dtypes=(torch.bfloat16, np.float32),
            )
        assert not caught
    assert out_filtered.dtype == np.float32
    assert np.allclose(out_filtered, [1.0, -2.5])

    # Same-namespace path also filters multi-backend target_dtypes to supported entries
    np_int = np.array([1, 2], dtype=np.int32)
    out_np_filtered = coerce_array(
        np_int,
        target_namespaces=("numpy", "torch"),
        target_device="cpu",
        target_dtypes=(torch.bfloat16, np.float32),
    )
    assert out_np_filtered.dtype == np.float32
    assert np.array_equal(out_np_filtered, [1.0, 2.0])

    # 6. Generic "array_api" source checks __array_namespace_info__().devices() so an unsupported
    # device like "cuda:0" routes to "torch" instead of trapping in the same-namespace path
    with config_context(strict_array_api=True), pytest.raises(LibrosaNotImplementedError, match="to 'torch'"):
        coerce_array(dev1_arr, target_namespaces=("array_api", "torch"), target_device="cuda:0")

    # 7. ROCm JAX GPU device resolves to PyTorch "cuda" device type
    class _RocmJaxDev:
        platform = "gpu"
        device_kind = "AMD Instinct"
        id = 1

    torch_xp, _ = get_namespace(torch.zeros(2))
    assert _resolve_device_for_xp(torch_xp, _RocmJaxDev()) == torch.device("cuda", 1)

    # 8. Transposed NumPy float64 -> Torch float32 pre-casts contiguously in one pass
    arr_t = np.arange(6, dtype=np.float64).reshape(2, 3).T
    with config_context(strict_array_api=True):
        t_cast_contig = coerce_array(
            arr_t,
            target_namespaces=("torch",),
            target_device="cpu",
            target_dtypes=(np.float32,),
            requires_contiguous=True,
        )
    assert t_cast_contig.dtype == torch.float32
    assert t_cast_contig.is_contiguous()
    assert np.allclose(t_cast_contig.numpy(), arr_t)

    # 9. CuPy active device takes precedence over Torch active device when ns="cupy"
    fake_cupy = types.ModuleType("cupy")
    fake_cupy_cuda = types.ModuleType("cupy.cuda")

    class _ActiveCupyDev:
        def __init__(self, dev_id: int = 2) -> None:
            self.id = dev_id

    _ActiveCupyDev.__module__ = "cupy.cuda.device"
    fake_cupy_cuda.Device = _ActiveCupyDev  # type: ignore[attr-defined]
    fake_cupy.cuda = fake_cupy_cuda  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cupy", fake_cupy)
    monkeypatch.setitem(sys.modules, "cupy.cuda", fake_cupy_cuda)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert _devices_match(_ActiveCupyDev(2), "cuda", ns="cupy") is True
    assert _devices_match(_ActiveCupyDev(0), "cuda", ns="cupy") is False


def test_review_round2_regressions(monkeypatch: pytest.MonkeyPatch):
    """Cover scalar shape, negative-stride copy, positional fallback, truncation, and device/dtype routing."""
    torch = pytest.importorskip("torch")

    # 1. Length-1 reversed NumPy array gets positive stride after requires_contiguous=True
    a1_neg = np.arange(1, dtype=np.float32)[::-1]
    assert not _is_contiguous(a1_neg)
    a1_fixed = coerce_array(a1_neg, target_namespaces=("numpy",), target_device="cpu", requires_contiguous=True)
    assert _is_contiguous(a1_fixed)
    assert all(stride >= 0 for stride in a1_fixed.strides)
    assert np.array_equal(a1_fixed, a1_neg)

    # 2. 0-D NumPy scalar coerced to Torch with dtype cast preserves 0-D shape
    t_scalar_f64 = coerce_array(
        np.float32(2.5),
        target_namespaces=("torch",),
        target_device="cpu",
        target_dtypes=(np.float64,),
    )
    assert t_scalar_f64.shape == ()
    assert t_scalar_f64.dtype == torch.float64
    assert float(t_scalar_f64) == 2.5

    # 3. _fallback_to_numpy filters non-array positional arguments (strings, tuples)
    np_padded = _fallback_to_numpy(np.pad, np.array([1.0, 2.0]), (1, 1), "reflect")
    assert np.array_equal(np_padded, [2.0, 1.0, 2.0, 1.0])

    with pytest.warns(ArrayAPIFallbackWarning):
        t_padded = _fallback_to_numpy(np.pad, torch.tensor([1.0, 2.0]), (1, 1), "reflect")
    assert isinstance(t_padded, torch.Tensor)
    assert np.array_equal(t_padded.numpy(), [2.0, 1.0, 2.0, 1.0])

    # 4. Silent backend dtype truncation (e.g. JAX with x64 disabled) raises ParameterValueError
    trunc_xp = _make_fake_array_api_module()

    def _truncating_astype(x: _FakeArray, _dtype: Any, *, copy: bool = True) -> _FakeArray:
        return _FakeArray(x._data.astype(np.float32, copy=copy), device=x._device, namespace=trunc_xp)

    trunc_xp.astype = _truncating_astype  # type: ignore[attr-defined]
    trunc_arr = _FakeArray(np.array([1.0, 2.0], dtype=np.float32), device=_FAKE_CPU, namespace=trunc_xp)
    with pytest.raises(ParameterValueError, match="could not cast"):
        coerce_array(trunc_arr, target_namespaces=("array_api",), target_device="cpu", target_dtypes=(np.float64,))

    # 5. Namespace selection considers dtype feasibility (NumPy -> Torch for torch.bfloat16)
    np_f32 = np.array([1.0, 2.0], dtype=np.float32)
    with config_context(strict_array_api=True):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            routed_bf16 = coerce_array(
                np_f32,
                target_namespaces=("numpy", "torch"),
                target_device="cpu",
                target_dtypes=(torch.bfloat16,),
            )
        assert not caught
    assert isinstance(routed_bf16, torch.Tensor)
    assert routed_bf16.dtype == torch.bfloat16

    # 6. Torch ROCm string resolves to "cuda", and ROCm alias matches only on HIP PyTorch builds
    torch_xp, _ = get_namespace(torch.zeros(2))
    assert _resolve_device_for_xp(torch_xp, "rocm:0") == torch.device("cuda", 0)

    class _RocmDev:
        platform = "gpu"
        device_kind = "AMD Instinct"
        id = 0

    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    assert _devices_match(torch.device("cuda", 0), _RocmDev()) is False
    monkeypatch.setattr(torch.version, "hip", "6.2.0", raising=False)
    assert _devices_match(torch.device("cuda", 0), _RocmDev()) is True
    monkeypatch.undo()

    # 7. JAX _resolve_device_for_xp translates foreign device objects (e.g. torch.device)
    fake_jax = types.ModuleType("jax")
    fake_jnp = types.ModuleType("jax.numpy")

    class _JaxDev:
        def __init__(self, platform: str, dev_id: int) -> None:
            self.platform = platform
            self.id = dev_id

    jax_cpu = [_JaxDev("cpu", 0)]
    jax_gpu = [_JaxDev("gpu", 0)]
    fake_jax.devices = lambda backend: jax_cpu if backend == "cpu" else jax_gpu  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    monkeypatch.setitem(sys.modules, "jax.numpy", fake_jnp)
    orig_is_jax_ns = array_api_compat.is_jax_namespace
    monkeypatch.setattr(array_api_compat, "is_jax_namespace", lambda xp: xp is fake_jnp or orig_is_jax_ns(xp))

    assert _resolve_device_for_xp(fake_jnp, torch.device("cpu")) is jax_cpu[0]
    assert _resolve_device_for_xp(fake_jnp, torch.device("cuda", 0)) is jax_gpu[0]
    assert _resolve_device_for_xp(fake_jnp, jax_gpu[0]) is jax_gpu[0]

    # 8. Generic "array_api" CPU resolution picks an actual CPU device even if default_device() is non-CPU
    gpu_default_xp = _make_fake_array_api_module()

    class _GpuDefaultInfo:
        def default_device(self) -> _FakeDevice:
            return _FAKE_DEV1

        def devices(self) -> list[_FakeDevice]:
            return [_FAKE_DEV1, _FAKE_CPU]

    gpu_default_xp.__array_namespace_info__ = lambda: _GpuDefaultInfo()  # type: ignore[attr-defined]
    assert _resolve_device_for_xp(gpu_default_xp, "cpu") == _FAKE_CPU

    class _GpuOnlyInfo:
        def default_device(self) -> _FakeDevice:
            return _FAKE_DEV1

        def devices(self) -> list[_FakeDevice]:
            return [_FAKE_DEV1]

    gpu_default_xp.__array_namespace_info__ = lambda: _GpuOnlyInfo()  # type: ignore[attr-defined]
    with pytest.raises(ParameterValueError, match="does not expose a CPU device"):
        _resolve_device_for_xp(gpu_default_xp, "cpu")
