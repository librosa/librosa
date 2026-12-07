from collections.abc import Callable
from typing import Any, Literal, overload

import numpy as np
import scipy
import sklearn.cluster
from numpy.typing import NDArray

from ._typing import _Array1D, _Array2D, _FloatLike_co, _SparseArray, _WindowSpec
from .util.deprecation import Deprecated

__all__ = [
    "cross_similarity",
    "recurrence_matrix",
    "recurrence_to_lag",
    "lag_to_recurrence",
    "timelag_filter",
    "agglomerative",
    "subsegment",
    "path_enhance",
    "diagonal_convolve",
    "recurrence_novelty",
]

@overload
def cross_similarity(
    data: np.ndarray,
    data_ref: np.ndarray,
    *,
    k: int | tuple[int | None, int | None] | None = ...,
    metric: str = ...,
    mutual: bool = ...,
    sparse: Literal[True],
    mode: str = ...,
    bandwidth: np.ndarray | _FloatLike_co | str | None = ...,
    full: bool = ...,
) -> scipy.sparse.csc_array: ...
@overload
def cross_similarity(
    data: np.ndarray,
    data_ref: np.ndarray,
    *,
    k: int | tuple[int | None, int | None] | None = ...,
    metric: str = ...,
    mutual: bool = ...,
    sparse: Literal[False] = ...,
    mode: Literal["connectivity"] = ...,
    bandwidth: np.ndarray | _FloatLike_co | str | None = ...,
    full: bool = ...,
) -> _Array2D[np.bool]: ...
@overload
def cross_similarity(
    data: np.ndarray,
    data_ref: np.ndarray,
    *,
    k: int | tuple[int | None, int | None] | None = ...,
    metric: str = ...,
    mutual: bool = ...,
    sparse: Literal[False] = ...,
    mode: str = ...,
    bandwidth: np.ndarray | _FloatLike_co | str | None = ...,
    full: bool = ...,
) -> np.ndarray: ...
@overload
def cross_similarity(
    data: np.ndarray,
    data_ref: np.ndarray,
    *,
    k: int | tuple[int | None, int | None] | None = ...,
    metric: str = ...,
    mutual: bool = ...,
    sparse: bool = ...,
    mode: str = ...,
    bandwidth: np.ndarray | _FloatLike_co | str | None = ...,
    full: bool = ...,
) -> np.ndarray | scipy.sparse.csc_array: ...
@overload
def recurrence_matrix(
    data: np.ndarray,
    *,
    k: int | tuple[int | None, int | None] | None = ...,
    width: int = ...,
    metric: str = ...,
    mutual: bool = ...,
    sparse: Literal[True],
    mode: str = ...,
    bandwidth: np.ndarray | _FloatLike_co | str | None = ...,
    self: bool = ...,
    axis: int = ...,
    full: bool = ...,
    sym: bool | Deprecated = ...,
) -> scipy.sparse.csc_array: ...
@overload
def recurrence_matrix(
    data: np.ndarray,
    *,
    k: int | tuple[int | None, int | None] | None = ...,
    width: int = ...,
    metric: str = ...,
    mutual: bool = ...,
    sparse: Literal[False] = ...,
    mode: Literal["connectivity"] = ...,
    bandwidth: np.ndarray | _FloatLike_co | str | None = ...,
    self: bool = ...,
    axis: int = ...,
    full: bool = ...,
    sym: bool | Deprecated = ...,
) -> _Array2D[np.bool]: ...
@overload
def recurrence_matrix(
    data: np.ndarray,
    *,
    k: int | tuple[int | None, int | None] | None = ...,
    width: int = ...,
    metric: str = ...,
    mutual: bool = ...,
    sparse: Literal[False] = ...,
    mode: str = ...,
    bandwidth: np.ndarray | _FloatLike_co | str | None = ...,
    self: bool = ...,
    axis: int = ...,
    full: bool = ...,
    sym: bool | Deprecated = ...,
) -> np.ndarray: ...
@overload
def recurrence_matrix(
    data: np.ndarray,
    *,
    k: int | tuple[int | None, int | None] | None = ...,
    width: int = ...,
    metric: str = ...,
    mutual: bool = ...,
    sparse: bool = ...,
    mode: str = ...,
    bandwidth: np.ndarray | _FloatLike_co | str | None = ...,
    self: bool = ...,
    axis: int = ...,
    full: bool = ...,
    sym: bool | Deprecated = ...,
) -> np.ndarray | scipy.sparse.csc_array: ...
def recurrence_to_lag[ArrayOrSparseArray: np.ndarray | _SparseArray](
    rec: ArrayOrSparseArray, *, pad: bool = True, axis: int = -1
) -> ArrayOrSparseArray: ...
def lag_to_recurrence[ArrayOrSparseArray: np.ndarray | _SparseArray](
    lag: ArrayOrSparseArray, *, axis: int = -1
) -> ArrayOrSparseArray: ...
def timelag_filter[F: Callable[..., Any]](function: F, pad: bool = True, index: int = 0) -> F: ...
def subsegment(data: np.ndarray, frames: np.ndarray, *, n_segments: int = 4, axis: int = -1) -> _Array1D[np.int_]: ...
def agglomerative(
    data: np.ndarray,
    k: int | np.integer,
    *,
    clusterer: sklearn.cluster.AgglomerativeClustering | None = None,
    axis: int = -1,
) -> _Array1D[np.int_]: ...
def path_enhance[ScalarT: np.number](
    R: NDArray[ScalarT],
    n: int,
    *,
    window: _WindowSpec = "hann",
    max_ratio: float = 2.0,
    min_ratio: float | None = None,
    n_filters: int = 7,
    zero_mean: bool = False,
    clip: bool = True,
    **kwargs: Any,
) -> NDArray[ScalarT]: ...
@overload
def diagonal_convolve(  # type: ignore[overload-overlap]
    data: NDArray[np.float64] | NDArray[np.int32] | NDArray[np.int64],
    kernel: NDArray[np.float16]
    | NDArray[np.float32]
    | NDArray[np.float64]
    | tuple[
        NDArray[np.float16] | NDArray[np.float32] | NDArray[np.float64],
        NDArray[np.float16] | NDArray[np.float32] | NDArray[np.float64],
    ],
    *,
    k: int = ...,
    mode: Literal["full", "valid", "same"] = ...,
    boundary: str = ...,
    fillvalue: float = ...,
) -> NDArray[np.float64]: ...
@overload
def diagonal_convolve(
    data: NDArray[np.float16] | NDArray[np.bool] | NDArray[np.longdouble] | NDArray[np.complexfloating],
    kernel: np.ndarray | tuple[np.ndarray, np.ndarray],
    *,
    k: int = ...,
    mode: Literal["full", "valid", "same"] = ...,
    boundary: str = ...,
    fillvalue: float = ...,
) -> np.ndarray: ...
@overload
def diagonal_convolve(
    data: NDArray[np.float32],
    kernel: NDArray[np.float16]
    | NDArray[np.float32]
    | tuple[NDArray[np.float16] | NDArray[np.float32], NDArray[np.float16] | NDArray[np.float32]],
    *,
    k: int = ...,
    mode: Literal["full", "valid", "same"] = ...,
    boundary: str = ...,
    fillvalue: float = ...,
) -> NDArray[np.float32]: ...
@overload
def diagonal_convolve(
    data: np.ndarray,
    kernel: np.ndarray | tuple[np.ndarray, np.ndarray],
    *,
    k: int = ...,
    mode: Literal["full", "valid", "same"] = ...,
    boundary: str = ...,
    fillvalue: float = ...,
) -> np.ndarray: ...
@overload
def recurrence_novelty(  # type: ignore[overload-overlap]
    rec: NDArray[np.float16] | NDArray[np.float32] | NDArray[np.bool],
    *,
    n: int = ...,
    window: _WindowSpec | None = ...,
    var: float = ...,
    norm: bool | float | None = ...,
    kernel: None = ...,
    clip: bool = ...,
    exclude: bool = ...,
    mode: Literal["full", "valid", "same"] = ...,
    boundary: str = ...,
    fillvalue: float = ...,
) -> NDArray[np.float32]: ...
@overload
def recurrence_novelty(
    rec: NDArray[np.float64] | NDArray[np.integer],
    *,
    n: int = ...,
    window: _WindowSpec | None = ...,
    var: float = ...,
    norm: bool | float | None = ...,
    kernel: None = ...,
    clip: bool = ...,
    exclude: bool = ...,
    mode: Literal["full", "valid", "same"] = ...,
    boundary: str = ...,
    fillvalue: float = ...,
) -> NDArray[np.float64]: ...
@overload
def recurrence_novelty(
    rec: np.ndarray,
    *,
    n: int = ...,
    window: _WindowSpec | None = ...,
    var: float = ...,
    norm: bool | float | None = ...,
    kernel: np.ndarray | tuple[np.ndarray, np.ndarray] | None = ...,
    clip: bool = ...,
    exclude: bool = ...,
    mode: Literal["full", "valid", "same"] = ...,
    boundary: str = ...,
    fillvalue: float = ...,
) -> np.ndarray: ...
