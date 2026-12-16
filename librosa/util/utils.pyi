from collections.abc import Callable, Sequence
from typing import Any, Literal, overload

import numpy as np
import scipy.sparse
from numpy.typing import DTypeLike, NDArray

from .._typing import (
    _Array1D,
    _Array2D,
    _Complex,
    _DType,
    _FloatLike_co,
    _InterpKind,
    _Number,
    _Real,
    _SequenceLike,
    _SparseArray,
    _SparseMatrix,
)

__all__ = [
    "MAX_MEM_BLOCK",
    "align_samples",
    "frame",
    "frame_inverse",
    "pad_center",
    "expand_to",
    "fix_length",
    "valid_audio",
    "valid_int",
    "is_positive_int",
    "valid_intervals",
    "fix_frames",
    "axis_sort",
    "localmax",
    "localmin",
    "normalize",
    "peak_pick",
    "sparsify_rows",
    "shear",
    "stack",
    "fill_off_diagonal",
    "index_to_slice",
    "sync",
    "softmask",
    "buf_to_float",
    "tiny",
    "cyclic_gradient",
    "dtype_r2c",
    "dtype_c2r",
    "count_unique",
    "is_unique",
    "abs2",
    "phasor",
    "interp_broadcast",
]

type _PeakPickMethod = Literal["greedy", "dp_count", "dp_value"]
MAX_MEM_BLOCK: int

def frame[ScalarT: np.generic](
    x: NDArray[ScalarT],
    *,
    frame_length: int,
    hop_length: int,
    axis: int = -1,
    writeable: bool = False,
    subok: bool = False,
) -> NDArray[ScalarT]: ...
def frame_inverse[ScalarT: np.generic](
    frames: NDArray[ScalarT],
    *,
    hop_length: int,
    window: NDArray[np.generic] | None = None,
    length: int | None = None,
    axis: int = -1,
) -> NDArray[np.floating[Any]]: ...
def valid_audio(y: np.ndarray) -> bool: ...
def valid_int(x: float, *, cast: Callable[[float], float] | None = None) -> int: ...
def is_positive_int(x: _FloatLike_co | None) -> bool: ...
@overload
def align_samples(
    n_samples: int,
    *,
    orig_sr: float,
    target_sr: float | None = ...,
    error: Literal[True],
) -> int: ...
@overload
def align_samples(
    n_samples: int,
    *,
    orig_sr: float,
    target_sr: float | None = ...,
    error: Literal[False] = ...,
) -> int | None: ...
@overload
def align_samples(
    n_samples: int,
    *,
    orig_sr: float,
    target_sr: float | None = ...,
    error: bool = ...,
) -> int | None: ...
def valid_intervals(intervals: np.ndarray) -> bool: ...
def pad_center[ScalarT: np.generic](
    data: NDArray[ScalarT], *, size: int, axis: int = -1, **kwargs: Any
) -> NDArray[ScalarT]: ...
def expand_to[ScalarT: np.generic](
    x: NDArray[ScalarT], *, ndim: int, axes: int | slice | Sequence[int] | Sequence[slice]
) -> NDArray[ScalarT]: ...
def fix_length[ScalarT: np.generic](
    data: NDArray[ScalarT], *, size: int, axis: int = -1, **kwargs: Any
) -> NDArray[ScalarT]: ...
def fix_frames(
    frames: _SequenceLike[int], *, x_min: int | None = 0, x_max: int | None = None, pad: bool = True
) -> _Array1D[np.int_]: ...
@overload
def axis_sort[ScalarT: np.generic](
    S: NDArray[ScalarT],
    *,
    axis: int = ...,
    index: Literal[False] = ...,
    value: Callable[..., Any] | None = ...,
) -> _Array2D[ScalarT]: ...
@overload
def axis_sort[ScalarT: np.generic](
    S: NDArray[ScalarT],
    *,
    axis: int = ...,
    index: Literal[True],
    value: Callable[..., Any] | None = ...,
) -> tuple[_Array2D[ScalarT], _Array1D[np.int_]]: ...
@overload
def axis_sort[ScalarT: np.generic](
    S: NDArray[ScalarT],
    *,
    axis: int = ...,
    index: bool = ...,
    value: Callable[..., Any] | None = ...,
) -> _Array2D[ScalarT] | tuple[_Array2D[ScalarT], _Array1D[np.int_]]: ...
def normalize[ScalarT: np.number](
    S: NDArray[ScalarT],
    *,
    norm: float | None = ...,
    axis: int | None = 0,
    threshold: _FloatLike_co | None = None,
    fill: bool | None = None,
) -> NDArray[ScalarT]: ...
def localmax(x: np.ndarray, *, axis: int = 0) -> NDArray[np.bool]: ...
def localmin(x: np.ndarray, *, axis: int = 0) -> NDArray[np.bool]: ...
@overload
def peak_pick(
    x: np.ndarray,
    *,
    pre_max: int,
    post_max: int,
    pre_avg: int,
    post_avg: int,
    delta: float,
    wait: int,
    sparse: Literal[False],
    method: _PeakPickMethod = "greedy",
    axis: int = -1,
) -> NDArray[np.bool]: ...
@overload
def peak_pick(
    x: np.ndarray,
    *,
    pre_max: int,
    post_max: int,
    pre_avg: int,
    post_avg: int,
    delta: float,
    wait: int,
    sparse: Literal[True] = True,
    method: _PeakPickMethod = "greedy",
    axis: int = -1,
) -> NDArray[np.int_]: ...
@overload  # this overload should not be needed, but mypy becomes confused without it
def peak_pick(
    x: np.ndarray,
    *,
    pre_max: int,
    post_max: int,
    pre_avg: int,
    post_avg: int,
    delta: float,
    wait: int,
    sparse: bool = True,
    method: _PeakPickMethod = "greedy",
    axis: int = -1,
) -> np.ndarray: ...
def sparsify_rows(
    x: np.ndarray, *, quantile: float = 0.01, dtype: DTypeLike | None = None
) -> scipy.sparse.csr_array: ...
@overload
def buf_to_float(x: np.ndarray, *, n_bytes: int = ..., dtype: _DType[np.float32] = ...) -> NDArray[np.float32]: ...
@overload
def buf_to_float[FloatT: np.floating](
    x: np.ndarray, *, n_bytes: int = ..., dtype: _DType[FloatT]
) -> NDArray[FloatT]: ...
@overload
def buf_to_float(x: np.ndarray, *, n_bytes: int = ..., dtype: DTypeLike) -> np.ndarray: ...
def index_to_slice(
    idx: _SequenceLike[int],
    *,
    idx_min: int | None = None,
    idx_max: int | None = None,
    step: int | None = None,
    pad: bool = True,
) -> list[slice]: ...
def sync[ScalarT: np.number](
    data: NDArray[ScalarT],
    idx: Sequence[int] | Sequence[slice],
    *,
    aggregate: Callable[..., Any] | None = None,
    pad: bool = True,
    axis: int = -1,
) -> NDArray[ScalarT]: ...
@overload
def softmask[FloatT: np.floating](
    X: NDArray[FloatT], X_ref: np.ndarray, *, power: int = ..., split_zeros: bool = ...
) -> NDArray[FloatT]: ...
@overload
def softmask(X: np.ndarray, X_ref: np.ndarray, *, power: float = ..., split_zeros: bool = ...) -> np.ndarray: ...
@overload
def tiny(  # type: ignore[overload-overlap]
    x: int
    | np.integer
    | np.float32
    | np.complex64
    | NDArray[np.integer]
    | NDArray[np.float32]
    | NDArray[np.complex64],
) -> np.float32: ...
@overload
def tiny(
    x: complex | np.float64 | np.complex128 | NDArray[np.float64] | NDArray[np.complex128],
) -> np.float64: ...
@overload
def tiny(x: complex | np.number | np.ndarray) -> np.floating: ...
def fill_off_diagonal(x: np.ndarray, *, radius: float, value: float = 0) -> None: ...
@overload
def cyclic_gradient[ScalarT: np.inexact](
    data: NDArray[ScalarT], *, edge_order: Literal[1, 2] = ..., axis: int = ...
) -> NDArray[ScalarT]: ...
@overload
def cyclic_gradient(
    data: NDArray[np.integer], *, edge_order: Literal[1, 2] = ..., axis: int = ...
) -> NDArray[np.float64]: ...
@overload
def cyclic_gradient(data: np.ndarray, *, edge_order: Literal[1, 2] = ..., axis: int = ...) -> np.ndarray: ...
@overload
def shear[ScalarT: np.generic](X: NDArray[ScalarT], *, factor: int = ..., axis: int = ...) -> NDArray[ScalarT]: ...
@overload
def shear(X: _SparseArray | _SparseMatrix, *, factor: int = ..., axis: int = ...) -> _SparseArray | _SparseMatrix: ...
@overload
def stack[ScalarT: np.generic](arrays: Sequence[NDArray[ScalarT]], *, axis: int = ...) -> NDArray[ScalarT]: ...
@overload
def stack(arrays: Sequence[np.ndarray], *, axis: int = ...) -> np.ndarray: ...
@overload
def dtype_r2c(  # type: ignore[overload-overlap]
    d: _DType[np.float32] | _DType[np.complex64],
    *,
    default: type[np.complexfloating] = ...,
) -> np.dtype[np.complex64]: ...
@overload
def dtype_r2c(
    d: _DType[np.float64] | _DType[np.complex128],
    *,
    default: type[np.complexfloating] = ...,
) -> np.dtype[np.complex128]: ...
@overload
def dtype_r2c(d: DTypeLike, *, default: type[np.complexfloating] = ...) -> np.dtype[np.complexfloating]: ...
@overload
def dtype_c2r(  # type: ignore[overload-overlap]
    d: _DType[np.complex64] | _DType[np.float32],
    *,
    default: type[np.floating] | None = ...,
) -> np.dtype[np.float32]: ...
@overload
def dtype_c2r(
    d: _DType[np.complex128] | _DType[np.float64],
    *,
    default: type[np.floating] | None = ...,
) -> np.dtype[np.float64]: ...
@overload
def dtype_c2r(d: DTypeLike, *, default: type[np.floating] | None = ...) -> np.dtype[np.floating]: ...
def count_unique(data: np.ndarray, *, axis: int = -1) -> NDArray[np.int_]: ...
def is_unique(data: np.ndarray, *, axis: int = -1) -> NDArray[np.bool]: ...
@overload
def abs2[ScalarT: np.number](x: np.ndarray, dtype: _DType[ScalarT]) -> NDArray[ScalarT]: ...
@overload
def abs2(x: NDArray[np.float32] | NDArray[np.complex64], dtype: None = ...) -> NDArray[np.float32]: ...  # type: ignore[overload-overlap]
@overload
def abs2(x: NDArray[np.float64] | NDArray[np.complex128], dtype: None = ...) -> NDArray[np.float64]: ...
@overload
def abs2[ScalarT: np.integer | np.floating](x: NDArray[ScalarT], dtype: None = ...) -> NDArray[ScalarT]: ...
@overload
def abs2(x: np.ndarray, dtype: DTypeLike | None = ...) -> np.ndarray: ...
@overload
def abs2(x: int, dtype: None = ...) -> np.int_: ...
@overload
def abs2(x: np.float32 | np.complex64, dtype: None = ...) -> np.float32: ...  # type: ignore[overload-overlap]
@overload
def abs2(x: complex | np.float64 | np.complex128, dtype: None = ...) -> np.float64: ...
@overload
def abs2[ScalarT: np.integer | np.floating](x: ScalarT, dtype: None = ...) -> ScalarT: ...
@overload
def abs2[ScalarT: np.number](x: complex | _Real | _Complex, dtype: _DType[ScalarT]) -> ScalarT: ...
@overload
def abs2(x: complex | _Real | _Complex, dtype: DTypeLike | None = ...) -> np.number: ...
@overload
def phasor(  # type: ignore[overload-overlap]
    angles: NDArray[np.float32] | NDArray[np.integer], *, mag: np.ndarray | _Number | None = None
) -> NDArray[np.complex64]: ...
@overload
def phasor(angles: NDArray[np.float64], *, mag: np.ndarray | _Number | None = None) -> NDArray[np.complex128]: ...
@overload
def phasor(angles: np.ndarray, *, mag: np.ndarray | _Number | None = None) -> np.ndarray: ...
@overload
def phasor(angles: int | np.integer | np.float32, *, mag: _Number | None = None) -> np.complex64: ...  # type: ignore[overload-overlap]
@overload
def phasor(angles: float | np.float64, *, mag: _Number | None = None) -> np.complex128: ...
@overload
def phasor(angles: _Real, *, mag: _Number | None = None) -> np.complexfloating: ...
@overload
def interp_broadcast(
    *,
    x1: np.ndarray,
    x1_pos: np.ndarray,
    x2: np.ndarray,
    x2_pos: np.ndarray,
    interp_pos: np.ndarray | None = None,
    op: None,
    kind: _InterpKind = "linear",
    fill_value: float = 0,
    axis: int = -2,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
@overload
def interp_broadcast(
    *,
    x1: np.ndarray,
    x1_pos: np.ndarray,
    x2: np.ndarray,
    x2_pos: np.ndarray,
    interp_pos: np.ndarray | None = None,
    op: Callable[[np.ndarray, np.ndarray], np.ndarray] = ...,
    kind: _InterpKind = "linear",
    fill_value: float = 0,
    axis: int = -2,
) -> NDArray[np.float64]: ...
def _ensure_hz(value: _FloatLike_co | str) -> float: ...
def _ensure_hz_optional(value: _FloatLike_co | str | None) -> float | None: ...
def _ensure_pitch_class(value: int | np.integer | str, *, name: str = "value") -> int: ...
