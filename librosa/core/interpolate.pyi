from typing import Literal, overload

import numpy as np
from numpy.typing import NDArray

from .._typing import _InterpKind

__all__ = ["interp_time", "interp_frequency"]

@overload
def interp_time[ScalarT: np.inexact](
    x: NDArray[ScalarT],
    *,
    target_times: np.ndarray,
    times: np.ndarray | None = ...,
    sr: float = ...,
    hop_length: int = ...,
    kind: _InterpKind = ...,
    fill_value: float | tuple[float, float] | Literal["extrapolate"] = ...,
    axis: int = ...,
    assume_sorted: bool = ...,
) -> NDArray[ScalarT]: ...
@overload
def interp_time(
    x: NDArray[np.integer],
    *,
    target_times: np.ndarray,
    times: np.ndarray | None = ...,
    sr: float = ...,
    hop_length: int = ...,
    kind: _InterpKind = ...,
    fill_value: float | tuple[float, float] | Literal["extrapolate"] = ...,
    axis: int = ...,
    assume_sorted: bool = ...,
) -> NDArray[np.float64]: ...
@overload
def interp_time(
    x: np.ndarray,
    *,
    target_times: np.ndarray,
    times: np.ndarray | None = ...,
    sr: float = ...,
    hop_length: int = ...,
    kind: _InterpKind = ...,
    fill_value: float | tuple[float, float] | Literal["extrapolate"] = ...,
    axis: int = ...,
    assume_sorted: bool = ...,
) -> np.ndarray: ...
@overload
def interp_frequency[ScalarT: np.inexact](
    x: NDArray[ScalarT],
    *,
    target_freqs: np.ndarray,
    freqs: np.ndarray,
    kind: _InterpKind = ...,
    fill_value: float | tuple[float, float] | Literal["extrapolate"] = ...,
    axis: int = ...,
    assume_sorted: bool = ...,
) -> NDArray[ScalarT]: ...
@overload
def interp_frequency(
    x: NDArray[np.integer],
    *,
    target_freqs: np.ndarray,
    freqs: np.ndarray,
    kind: _InterpKind = ...,
    fill_value: float | tuple[float, float] | Literal["extrapolate"] = ...,
    axis: int = ...,
    assume_sorted: bool = ...,
) -> NDArray[np.float64]: ...
@overload
def interp_frequency(
    x: np.ndarray,
    *,
    target_freqs: np.ndarray,
    freqs: np.ndarray,
    kind: _InterpKind = ...,
    fill_value: float | tuple[float, float] | Literal["extrapolate"] = ...,
    axis: int = ...,
    assume_sorted: bool = ...,
) -> np.ndarray: ...
