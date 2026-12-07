from collections.abc import Callable, Collection, Sequence
from typing import Any, Literal, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._typing import _FloatLike_co, _IntLike_co, _SparseArray, _WindowSpec
from .filters import pitch_basis

__all__ = ["decompose", "hpss", "nn_filter", "pitch_basis", "pitch_nmf"]

@overload
def decompose(
    S: NDArray[np.float64] | NDArray[np.float16] | NDArray[np.longdouble] | NDArray[np.integer],
    *,
    n_components: int | None = ...,
    transformer: None = ...,
    sort: bool = ...,
    fit: bool = ...,
    components: np.ndarray | None = ...,
    activations: np.ndarray | None = ...,
    **kwargs: Any,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
@overload
def decompose(
    S: NDArray[np.float32],
    *,
    n_components: int | None = ...,
    transformer: None = ...,
    sort: bool = ...,
    fit: bool = ...,
    components: np.ndarray | None = ...,
    activations: np.ndarray | None = ...,
    **kwargs: Any,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]: ...
@overload
def decompose(
    S: np.ndarray,
    *,
    n_components: int | None = ...,
    transformer: object | None = ...,
    sort: bool = ...,
    fit: bool = ...,
    components: np.ndarray | None = ...,
    activations: np.ndarray | None = ...,
    **kwargs: Any,
) -> tuple[np.ndarray, np.ndarray]: ...
def pitch_nmf[FloatT: np.floating](
    S: NDArray[FloatT],
    *,
    sr: float = 22050,
    n_fft: int | None = None,
    freq_in: ArrayLike | None = None,
    n_pitches: int = 84,
    fmin: _FloatLike_co | str | None = None,
    intervals: str | Collection[float] = "equal",
    bins_per_octave: int = 12,
    tuning: float = 0.0,
    window: _WindowSpec = "triangle",
    harmonics: Sequence[float] | None = None,
    harmonic_weights: Sequence[float] | None = None,
    offset: float = 0.0001,
    n_residual: int = 5,
    residual: ArrayLike | None = None,
    norm: float | None = 2,
    fit: bool = True,
    solver: str = "mu",
    beta_loss: float | str = "frobenius",
    max_iter: int = 200,
    **kwargs: Any,
) -> tuple[NDArray[FloatT], NDArray[FloatT]]: ...
@overload
def hpss[ScalarT: np.inexact](
    S: NDArray[ScalarT],
    *,
    kernel_size: _IntLike_co | tuple[_IntLike_co, _IntLike_co] | list[_IntLike_co] = ...,
    power: float = ...,
    mask: Literal[False] = ...,
    margin: _FloatLike_co | tuple[_FloatLike_co, _FloatLike_co] | list[_FloatLike_co] = ...,
) -> tuple[NDArray[ScalarT], NDArray[ScalarT]]: ...
@overload
def hpss(  # type: ignore[overload-overlap]
    S: NDArray[np.float32] | NDArray[np.complex64],
    *,
    kernel_size: _IntLike_co | tuple[_IntLike_co, _IntLike_co] | list[_IntLike_co] = ...,
    power: int = ...,
    mask: Literal[True],
    margin: _FloatLike_co | tuple[_FloatLike_co, _FloatLike_co] | list[_FloatLike_co] = ...,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]: ...
@overload
def hpss(
    S: NDArray[np.float64] | NDArray[np.complex128],
    *,
    kernel_size: _IntLike_co | tuple[_IntLike_co, _IntLike_co] | list[_IntLike_co] = ...,
    power: int = ...,
    mask: Literal[True],
    margin: _FloatLike_co | tuple[_FloatLike_co, _FloatLike_co] | list[_FloatLike_co] = ...,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
@overload
def hpss(
    S: np.ndarray,
    *,
    kernel_size: _IntLike_co | tuple[_IntLike_co, _IntLike_co] | list[_IntLike_co] = ...,
    power: float = ...,
    mask: bool = ...,
    margin: _FloatLike_co | tuple[_FloatLike_co, _FloatLike_co] | list[_FloatLike_co] = ...,
) -> tuple[np.ndarray, np.ndarray]: ...
def nn_filter[ScalarT: np.number](
    S: NDArray[ScalarT],
    *,
    rec: np.ndarray | _SparseArray | None = None,
    aggregate: Callable | None = None,
    axis: int = -1,
    **kwargs: Any,
) -> NDArray[ScalarT]: ...
