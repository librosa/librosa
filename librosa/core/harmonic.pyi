from collections.abc import Callable, Sequence
from typing import overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._typing import _InterpKind

__all__ = ["salience", "interp_harmonics", "f0_harmonics"]

@overload
def salience[ScalarT: np.inexact](
    S: NDArray[ScalarT],
    *,
    freqs: np.ndarray,
    harmonics: Sequence[float] | np.ndarray,
    weights: ArrayLike | None = ...,
    aggregate: None = ...,
    filter_peaks: bool = ...,
    fill_value: float = ...,
    kind: _InterpKind = ...,
    axis: int = ...,
) -> NDArray[ScalarT]: ...
@overload
def salience(
    S: NDArray[np.integer],
    *,
    freqs: np.ndarray,
    harmonics: Sequence[float] | np.ndarray,
    weights: ArrayLike | None = ...,
    aggregate: None = ...,
    filter_peaks: bool = ...,
    fill_value: float = ...,
    kind: _InterpKind = ...,
    axis: int = ...,
) -> NDArray[np.float64]: ...
@overload
def salience(
    S: np.ndarray,
    *,
    freqs: np.ndarray,
    harmonics: Sequence[float] | np.ndarray,
    weights: ArrayLike | None = ...,
    aggregate: Callable | None = ...,
    filter_peaks: bool = ...,
    fill_value: float = ...,
    kind: _InterpKind = ...,
    axis: int = ...,
) -> np.ndarray: ...
@overload
def interp_harmonics[ScalarT: np.inexact](
    x: NDArray[ScalarT],
    *,
    freqs: np.ndarray,
    harmonics: ArrayLike,
    kind: _InterpKind = ...,
    fill_value: float = ...,
    axis: int = ...,
) -> NDArray[ScalarT]: ...
@overload
def interp_harmonics(
    x: NDArray[np.integer],
    *,
    freqs: np.ndarray,
    harmonics: ArrayLike,
    kind: _InterpKind = ...,
    fill_value: float = ...,
    axis: int = ...,
) -> NDArray[np.float64]: ...
@overload
def interp_harmonics(
    x: np.ndarray,
    *,
    freqs: np.ndarray,
    harmonics: ArrayLike,
    kind: _InterpKind = ...,
    fill_value: float = ...,
    axis: int = ...,
) -> np.ndarray: ...
@overload
def f0_harmonics[ScalarT: np.inexact](
    x: NDArray[ScalarT],
    *,
    f0: np.ndarray,
    freqs: np.ndarray,
    harmonics: ArrayLike,
    kind: _InterpKind = ...,
    fill_value: float = ...,
    axis: int = ...,
) -> NDArray[ScalarT]: ...
@overload
def f0_harmonics(
    x: NDArray[np.integer],
    *,
    f0: np.ndarray,
    freqs: np.ndarray,
    harmonics: ArrayLike,
    kind: _InterpKind = ...,
    fill_value: float = ...,
    axis: int = ...,
) -> NDArray[np.float64]: ...
@overload
def f0_harmonics(
    x: np.ndarray,
    *,
    f0: np.ndarray,
    freqs: np.ndarray,
    harmonics: ArrayLike,
    kind: _InterpKind = ...,
    fill_value: float = ...,
    axis: int = ...,
) -> np.ndarray: ...
