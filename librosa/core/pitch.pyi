from collections.abc import Callable
from typing import Any, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._typing import _FloatLike_co, _PadMode, _PadModeSTFT, _WindowSpec

__all__ = ["estimate_tuning", "pitch_tuning", "piptrack", "yin", "pyin"]

def estimate_tuning(
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    S: np.ndarray | None = None,
    n_fft: int | None = 2048,
    resolution: float = 0.01,
    bins_per_octave: int = 12,
    **kwargs: Any,
) -> float: ...
def pitch_tuning(frequencies: ArrayLike, *, resolution: float = 0.01, bins_per_octave: int = 12) -> float: ...
@overload
def piptrack(  # type: ignore[overload-overlap]
    *,
    y: np.ndarray | None = ...,
    sr: float = ...,
    S: NDArray[np.float32] | NDArray[np.complex64],
    n_fft: int | None = ...,
    hop_length: int | None = ...,
    fmin: _FloatLike_co | str = ...,
    fmax: _FloatLike_co | str = ...,
    threshold: float = ...,
    win_length: int | None = ...,
    window: _WindowSpec = ...,
    center: bool = ...,
    pad_mode: _PadModeSTFT = ...,
    ref: float | Callable | None = ...,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]: ...
@overload
def piptrack(
    *,
    y: np.ndarray | None = ...,
    sr: float = ...,
    S: NDArray[np.float64] | NDArray[np.complex128],
    n_fft: int | None = ...,
    hop_length: int | None = ...,
    fmin: _FloatLike_co | str = ...,
    fmax: _FloatLike_co | str = ...,
    threshold: float = ...,
    win_length: int | None = ...,
    window: _WindowSpec = ...,
    center: bool = ...,
    pad_mode: _PadModeSTFT = ...,
    ref: float | Callable | None = ...,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
@overload
def piptrack(  # type: ignore[overload-overlap]
    *,
    y: NDArray[np.float16] | NDArray[np.float32],
    sr: float = ...,
    S: None = ...,
    n_fft: int | None = ...,
    hop_length: int | None = ...,
    fmin: _FloatLike_co | str = ...,
    fmax: _FloatLike_co | str = ...,
    threshold: float = ...,
    win_length: int | None = ...,
    window: _WindowSpec = ...,
    center: bool = ...,
    pad_mode: _PadModeSTFT = ...,
    ref: float | Callable | None = ...,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]: ...
@overload
def piptrack(
    *,
    y: NDArray[np.float64],
    sr: float = ...,
    S: None = ...,
    n_fft: int | None = ...,
    hop_length: int | None = ...,
    fmin: _FloatLike_co | str = ...,
    fmax: _FloatLike_co | str = ...,
    threshold: float = ...,
    win_length: int | None = ...,
    window: _WindowSpec = ...,
    center: bool = ...,
    pad_mode: _PadModeSTFT = ...,
    ref: float | Callable | None = ...,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
@overload
def piptrack(
    *,
    y: np.ndarray | None = ...,
    sr: float = ...,
    S: np.ndarray | None = ...,
    n_fft: int | None = ...,
    hop_length: int | None = ...,
    fmin: _FloatLike_co | str = ...,
    fmax: _FloatLike_co | str = ...,
    threshold: float = ...,
    win_length: int | None = ...,
    window: _WindowSpec = ...,
    center: bool = ...,
    pad_mode: _PadModeSTFT = ...,
    ref: float | Callable | None = ...,
) -> tuple[np.ndarray, np.ndarray]: ...
def yin(
    y: np.ndarray,
    *,
    fmin: _FloatLike_co | str,
    fmax: _FloatLike_co | str,
    sr: float = 22050,
    frame_length: int = 2048,
    hop_length: int | None = None,
    trough_threshold: float = 0.1,
    center: bool = True,
    pad_mode: _PadMode = "constant",
) -> NDArray[np.float64]: ...
def pyin(
    y: np.ndarray,
    *,
    fmin: _FloatLike_co | str,
    fmax: _FloatLike_co | str,
    sr: float = 22050,
    frame_length: int = 2048,
    hop_length: int | None = None,
    n_thresholds: int = 100,
    beta_parameters: tuple[float, float] = (2, 18),
    boltzmann_parameter: float = 2,
    resolution: float = 0.1,
    max_transition_rate: float = 35.92,
    switch_prob: float = 0.01,
    no_trough_prob: float = 0.01,
    fill_na: float | None = ...,
    center: bool = True,
    pad_mode: _PadMode = "constant",
    transition_min_prob: float | None = 0.0001,
) -> tuple[NDArray[np.float64], NDArray[np.bool], NDArray[np.float64]]: ...
