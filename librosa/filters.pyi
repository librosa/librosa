from collections.abc import Callable, Collection, Sequence
from typing import Any, Literal, overload

import numpy as np
from numpy.typing import ArrayLike, DTypeLike, NDArray

from ._typing import _DType, _FloatLike_co, _WindowSpec

__all__ = [
    "mel",
    "chroma",
    "cq_to_chroma",
    "pitch_to_chroma",
    "frequency_filterbank",
    "logfrequency",
    "pitch_filterbank",
    "pitch_basis",
    "window_bandwidth",
    "get_window",
    "asym_hann",
    "gamma",
    "mr_frequencies",
    "semitone_filterbank",
    "window_sumsquare",
    "diagonal_filter",
    "checkerboard_kernel",
    "wavelet",
    "wavelet_lengths",
]

WINDOW_BANDWIDTHS: dict[Any, float]

@overload
def mel(
    *,
    sr: float,
    n_fft: int,
    n_mels: int = ...,
    fmin: _FloatLike_co | str = ...,
    fmax: _FloatLike_co | str | None = ...,
    htk: bool = ...,
    norm: Literal["slaney"] | float | None = ...,
    dtype: _DType[np.float32] = ...,
) -> NDArray[np.float32]: ...
@overload
def mel[FloatT: np.floating](
    *,
    sr: float,
    n_fft: int,
    n_mels: int = ...,
    fmin: _FloatLike_co | str = ...,
    fmax: _FloatLike_co | str | None = ...,
    htk: bool = ...,
    norm: Literal["slaney"] | float | None = ...,
    dtype: _DType[FloatT],
) -> NDArray[FloatT]: ...
@overload
def mel(
    *,
    sr: float,
    n_fft: int,
    n_mels: int = ...,
    fmin: _FloatLike_co | str = ...,
    fmax: _FloatLike_co | str | None = ...,
    htk: bool = ...,
    norm: Literal["slaney"] | float | None = ...,
    dtype: DTypeLike,
) -> np.ndarray: ...
@overload
def chroma(
    *,
    sr: float,
    n_fft: int,
    n_chroma: int = ...,
    tuning: float = ...,
    ctroct: float = ...,
    octwidth: float | None = ...,
    norm: float | None = ...,
    base_c: bool = ...,
    dtype: _DType[np.float32] = ...,
) -> NDArray[np.float32]: ...
@overload
def chroma[FloatT: np.floating](
    *,
    sr: float,
    n_fft: int,
    n_chroma: int = ...,
    tuning: float = ...,
    ctroct: float = ...,
    octwidth: float | None = ...,
    norm: float | None = ...,
    base_c: bool = ...,
    dtype: _DType[FloatT],
) -> NDArray[FloatT]: ...
@overload
def chroma(
    *,
    sr: float,
    n_fft: int,
    n_chroma: int = ...,
    tuning: float = ...,
    ctroct: float = ...,
    octwidth: float | None = ...,
    norm: float | None = ...,
    base_c: bool = ...,
    dtype: DTypeLike,
) -> np.ndarray: ...
@overload
def frequency_filterbank(
    freq_in: ArrayLike,
    freq_out: ArrayLike,
    *,
    bandwidths: float | ArrayLike | None = ...,
    window: _WindowSpec | Callable[[np.ndarray], np.ndarray] | None = ...,
    scale: Literal["linear", "log"] = ...,
    norm: Literal["slaney"] | float | None = ...,
    dtype: _DType[np.float32] = ...,
) -> NDArray[np.float32]: ...
@overload
def frequency_filterbank[FloatT: np.floating](
    freq_in: ArrayLike,
    freq_out: ArrayLike,
    *,
    bandwidths: float | ArrayLike | None = ...,
    window: _WindowSpec | Callable[[np.ndarray], np.ndarray] | None = ...,
    scale: Literal["linear", "log"] = ...,
    norm: Literal["slaney"] | float | None = ...,
    dtype: _DType[FloatT],
) -> NDArray[FloatT]: ...
@overload
def frequency_filterbank(
    freq_in: ArrayLike,
    freq_out: ArrayLike,
    *,
    bandwidths: float | ArrayLike | None = ...,
    window: _WindowSpec | Callable[[np.ndarray], np.ndarray] | None = ...,
    scale: Literal["linear", "log"] = ...,
    norm: Literal["slaney"] | float | None = ...,
    dtype: DTypeLike,
) -> np.ndarray: ...
@overload
def logfrequency(
    *,
    sr: float | None = ...,
    n_fft: int | None = ...,
    freq_in: ArrayLike | None = ...,
    n_bins: int | None = ...,
    bins_per_octave: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    tuning: float = ...,
    window: _WindowSpec = ...,
    norm: Literal["slaney"] | float | None = ...,
    dtype: _DType[np.float32] = ...,
) -> NDArray[np.float32]: ...
@overload
def logfrequency[FloatT: np.floating](
    *,
    sr: float | None = ...,
    n_fft: int | None = ...,
    freq_in: ArrayLike | None = ...,
    n_bins: int | None = ...,
    bins_per_octave: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    tuning: float = ...,
    window: _WindowSpec = ...,
    norm: Literal["slaney"] | float | None = ...,
    dtype: _DType[FloatT],
) -> NDArray[FloatT]: ...
@overload
def logfrequency(
    *,
    sr: float | None = ...,
    n_fft: int | None = ...,
    freq_in: ArrayLike | None = ...,
    n_bins: int | None = ...,
    bins_per_octave: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    tuning: float = ...,
    window: _WindowSpec = ...,
    norm: Literal["slaney"] | float | None = ...,
    dtype: DTypeLike,
) -> np.ndarray: ...
@overload
def pitch_filterbank(
    *,
    sr: float | None = ...,
    n_fft: int | None = ...,
    freq_in: ArrayLike | None = ...,
    n_pitches: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    intervals: str | Collection[float] = ...,
    bins_per_octave: int = ...,
    tuning: float = ...,
    window: _WindowSpec | None = ...,
    norm: Literal["slaney"] | float | None = ...,
    dtype: _DType[np.float32] = ...,
) -> NDArray[np.float32]: ...
@overload
def pitch_filterbank[FloatT: np.floating](
    *,
    sr: float | None = ...,
    n_fft: int | None = ...,
    freq_in: ArrayLike | None = ...,
    n_pitches: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    intervals: str | Collection[float] = ...,
    bins_per_octave: int = ...,
    tuning: float = ...,
    window: _WindowSpec | None = ...,
    norm: Literal["slaney"] | float | None = ...,
    dtype: _DType[FloatT],
) -> NDArray[FloatT]: ...
@overload
def pitch_filterbank(
    *,
    sr: float | None = ...,
    n_fft: int | None = ...,
    freq_in: ArrayLike | None = ...,
    n_pitches: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    intervals: str | Collection[float] = ...,
    bins_per_octave: int = ...,
    tuning: float = ...,
    window: _WindowSpec | None = ...,
    norm: Literal["slaney"] | float | None = ...,
    dtype: DTypeLike,
) -> np.ndarray: ...
@overload
def pitch_basis(
    *,
    sr: float | None = ...,
    n_fft: int | None = ...,
    freq_in: ArrayLike | None = ...,
    n_pitches: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    intervals: str | Collection[float] = ...,
    bins_per_octave: int = ...,
    tuning: float = ...,
    window: _WindowSpec | None = ...,
    harmonics: Sequence[float] | None = ...,
    harmonic_weights: Sequence[float] | None = ...,
    offset: float = ...,
    n_residual: int = ...,
    residual: ArrayLike | None = ...,
    norm: float | None = ...,
    dtype: _DType[np.float32] = ...,
) -> NDArray[np.float32]: ...
@overload
def pitch_basis[FloatT: np.floating](
    *,
    sr: float | None = ...,
    n_fft: int | None = ...,
    freq_in: ArrayLike | None = ...,
    n_pitches: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    intervals: str | Collection[float] = ...,
    bins_per_octave: int = ...,
    tuning: float = ...,
    window: _WindowSpec | None = ...,
    harmonics: Sequence[float] | None = ...,
    harmonic_weights: Sequence[float] | None = ...,
    offset: float = ...,
    n_residual: int = ...,
    residual: ArrayLike | None = ...,
    norm: float | None = ...,
    dtype: _DType[FloatT],
) -> NDArray[FloatT]: ...
@overload
def pitch_basis(
    *,
    sr: float | None = ...,
    n_fft: int | None = ...,
    freq_in: ArrayLike | None = ...,
    n_pitches: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    intervals: str | Collection[float] = ...,
    bins_per_octave: int = ...,
    tuning: float = ...,
    window: _WindowSpec | None = ...,
    harmonics: Sequence[float] | None = ...,
    harmonic_weights: Sequence[float] | None = ...,
    offset: float = ...,
    n_residual: int = ...,
    residual: ArrayLike | None = ...,
    norm: float | None = ...,
    dtype: DTypeLike,
) -> np.ndarray: ...
def wavelet_lengths(
    *,
    freqs: ArrayLike,
    sr: float = 22050,
    window: _WindowSpec = "hann",
    filter_scale: float = 1,
    gamma: float | None = 0,
    alpha: float | np.ndarray | None = None,
) -> tuple[NDArray[np.float64], float]: ...
@overload
def wavelet(
    *,
    freqs: np.ndarray,
    sr: float = ...,
    window: _WindowSpec = ...,
    filter_scale: float = ...,
    pad_fft: bool = ...,
    norm: float | None = ...,
    dtype: _DType[np.complex64] = ...,
    gamma: float = ...,
    alpha: float | None = ...,
    **kwargs: Any,
) -> tuple[NDArray[np.complex64], np.ndarray]: ...
@overload
def wavelet[ScalarT: np.inexact](
    *,
    freqs: np.ndarray,
    sr: float = ...,
    window: _WindowSpec = ...,
    filter_scale: float = ...,
    pad_fft: bool = ...,
    norm: float | None = ...,
    dtype: _DType[ScalarT],
    gamma: float = ...,
    alpha: float | None = ...,
    **kwargs: Any,
) -> tuple[NDArray[ScalarT], np.ndarray]: ...
@overload
def wavelet(
    *,
    freqs: np.ndarray,
    sr: float = ...,
    window: _WindowSpec = ...,
    filter_scale: float = ...,
    pad_fft: bool = ...,
    norm: float | None = ...,
    dtype: DTypeLike,
    gamma: float = ...,
    alpha: float | None = ...,
    **kwargs: Any,
) -> tuple[np.ndarray, np.ndarray]: ...
@overload
def pitch_to_chroma(
    n_input: int,
    *,
    bins_per_octave: int = ...,
    n_chroma: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    window: np.ndarray | None = ...,
    base: int | np.integer | str = ...,
    dtype: _DType[np.float32] = ...,
) -> NDArray[np.float32]: ...
@overload
def pitch_to_chroma[FloatT: np.floating](
    n_input: int,
    *,
    bins_per_octave: int = ...,
    n_chroma: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    window: np.ndarray | None = ...,
    base: int | np.integer | str = ...,
    dtype: _DType[FloatT],
) -> NDArray[FloatT]: ...
@overload
def pitch_to_chroma(
    n_input: int,
    *,
    bins_per_octave: int = ...,
    n_chroma: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    window: np.ndarray | None = ...,
    base: int | np.integer | str = ...,
    dtype: DTypeLike = ...,
) -> np.ndarray: ...
def cq_to_chroma(
    n_input: int,
    *,
    bins_per_octave: int = 12,
    n_chroma: int = 12,
    fmin: _FloatLike_co | str | None = None,
    window: np.ndarray | None = None,
    base_c: bool = True,
    dtype: DTypeLike = ...,
) -> np.ndarray: ...
def window_bandwidth(window: _WindowSpec, n: int = 1000) -> float: ...
def asym_hann(Nx: int, skew: float, *, power: float = 1.0, fftbins: bool = True) -> NDArray[np.float64]: ...
def gamma(
    Nx: int, order: float, decay: float, *, reverse: bool = False, fftbins: bool = True
) -> NDArray[np.float64]: ...
@overload
def get_window(window: str | tuple[Any, ...] | float, Nx: int, *, fftbins: bool = ...) -> NDArray[np.float64]: ...
@overload
def get_window[ScalarT: np.generic](window: NDArray[ScalarT], Nx: int, *, fftbins: bool = ...) -> NDArray[ScalarT]: ...
@overload
def get_window[ScalarT: np.generic](
    window: Callable[[int], NDArray[ScalarT]], Nx: int, *, fftbins: bool = ...
) -> NDArray[ScalarT]: ...
@overload
def get_window(window: _WindowSpec, Nx: int, *, fftbins: bool = ...) -> np.ndarray: ...
def mr_frequencies(tuning: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
@overload
def semitone_filterbank(
    *,
    center_freqs: np.ndarray | None = ...,
    tuning: float = ...,
    sample_rates: np.ndarray | None = ...,
    flayout: Literal["ba"] = ...,
    **kwargs: Any,
) -> tuple[list[tuple[NDArray[np.float64], NDArray[np.float64]]], np.ndarray]: ...
@overload
def semitone_filterbank(
    *,
    center_freqs: np.ndarray | None = ...,
    tuning: float = ...,
    sample_rates: np.ndarray | None = ...,
    flayout: Literal["sos"],
    **kwargs: Any,
) -> tuple[list[NDArray[np.float64]], np.ndarray]: ...
@overload
def semitone_filterbank(
    *,
    center_freqs: np.ndarray | None = ...,
    tuning: float = ...,
    sample_rates: np.ndarray | None = ...,
    flayout: Literal["ba", "sos"] = ...,
    **kwargs: Any,
) -> tuple[list[Any], np.ndarray]: ...
@overload
def window_sumsquare(
    *,
    window: _WindowSpec,
    n_frames: int,
    hop_length: int = ...,
    win_length: int | None = ...,
    n_fft: int = ...,
    dtype: _DType[np.float32] = ...,
    norm: float | None = ...,
) -> NDArray[np.float32]: ...
@overload
def window_sumsquare[FloatT: np.floating](
    *,
    window: _WindowSpec,
    n_frames: int,
    hop_length: int = ...,
    win_length: int | None = ...,
    n_fft: int = ...,
    dtype: _DType[FloatT],
    norm: float | None = ...,
) -> NDArray[FloatT]: ...
@overload
def window_sumsquare(
    *,
    window: _WindowSpec,
    n_frames: int,
    hop_length: int = ...,
    win_length: int | None = ...,
    n_fft: int = ...,
    dtype: DTypeLike,
    norm: float | None = ...,
) -> np.ndarray: ...
@overload
def diagonal_filter(
    window: str | tuple[Any, ...] | float,
    n: int,
    *,
    slope: float = ...,
    angle: float | None = ...,
    zero_mean: bool = ...,
) -> NDArray[np.float64]: ...
@overload
def diagonal_filter[FloatT: np.floating](
    window: NDArray[FloatT],
    n: int,
    *,
    slope: float = ...,
    angle: float | None = ...,
    zero_mean: bool = ...,
) -> NDArray[FloatT]: ...
@overload
def diagonal_filter(
    window: _WindowSpec,
    n: int,
    *,
    slope: float = ...,
    angle: float | None = ...,
    zero_mean: bool = ...,
) -> np.ndarray: ...
@overload
def checkerboard_kernel(
    n: int,
    *,
    window: _WindowSpec | None = ...,
    var: float = ...,
    norm: bool | float | None = ...,
    zero_mean: bool = ...,
    dtype: _DType[np.float32] = ...,
) -> NDArray[np.float32]: ...
@overload
def checkerboard_kernel[FloatT: np.floating](
    n: int,
    *,
    window: _WindowSpec | None = ...,
    var: float = ...,
    norm: bool | float | None = ...,
    zero_mean: bool = ...,
    dtype: _DType[FloatT],
) -> NDArray[FloatT]: ...
@overload
def checkerboard_kernel(
    n: int,
    *,
    window: _WindowSpec | None = ...,
    var: float = ...,
    norm: bool | float | None = ...,
    zero_mean: bool = ...,
    dtype: DTypeLike,
) -> np.ndarray: ...
def __float_window(window_spec): ...
def _reverse_periodic_window(win: np.ndarray) -> np.ndarray: ...
def _dct_residual_basis(
    n_features: int, n_residual: int = 5, *, norm: float | None = 2, dtype: DTypeLike = ...
) -> np.ndarray: ...
