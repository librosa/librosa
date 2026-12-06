from collections.abc import Callable, Sequence
from typing import Any, Literal, overload

import numpy as np
from numpy.typing import DTypeLike, NDArray

from .._typing import (
    RNGLike,
    SeedLike,
    _DType,
    _InterpKind,
    _Number,
    _PadMode,
    _PadModeSTFT,
    _SequenceLike,
    _WindowSpec,
)
from ..util.deprecation import Deprecated

__all__ = [
    "stft",
    "istft",
    "magphase",
    "iirt",
    "reassigned_spectrogram",
    "phase_vocoder",
    "perceptual_weighting",
    "power_to_db",
    "db_to_power",
    "amplitude_to_db",
    "db_to_amplitude",
    "fmt",
    "pcen",
    "griffinlim",
]

@overload
def stft[ScalarT: np.inexact](
    y: np.ndarray,
    *,
    n_fft: int = ...,
    hop_length: int | None = ...,
    win_length: int | None = ...,
    window: _WindowSpec = ...,
    center: bool = ...,
    dtype: DTypeLike | None = ...,
    pad_mode: _PadModeSTFT = ...,
    out: NDArray[ScalarT],
) -> NDArray[ScalarT]: ...
@overload
def stft[ScalarT: np.inexact](
    y: np.ndarray,
    *,
    n_fft: int = ...,
    hop_length: int | None = ...,
    win_length: int | None = ...,
    window: _WindowSpec = ...,
    center: bool = ...,
    dtype: _DType[ScalarT],
    pad_mode: _PadModeSTFT = ...,
    out: None = ...,
) -> NDArray[ScalarT]: ...
@overload
def stft(  # type: ignore[overload-overlap]
    y: NDArray[np.float16] | NDArray[np.float32],
    *,
    n_fft: int = ...,
    hop_length: int | None = ...,
    win_length: int | None = ...,
    window: _WindowSpec = ...,
    center: bool = ...,
    dtype: None = ...,
    pad_mode: _PadModeSTFT = ...,
    out: None = ...,
) -> NDArray[np.complex64]: ...
@overload
def stft(
    y: NDArray[np.float64],
    *,
    n_fft: int = ...,
    hop_length: int | None = ...,
    win_length: int | None = ...,
    window: _WindowSpec = ...,
    center: bool = ...,
    dtype: None = ...,
    pad_mode: _PadModeSTFT = ...,
    out: None = ...,
) -> NDArray[np.complex128]: ...
@overload
def stft(
    y: np.ndarray,
    *,
    n_fft: int = ...,
    hop_length: int | None = ...,
    win_length: int | None = ...,
    window: _WindowSpec = ...,
    center: bool = ...,
    dtype: DTypeLike | None = ...,
    pad_mode: _PadModeSTFT = ...,
    out: np.ndarray | None = ...,
) -> np.ndarray: ...
@overload
def istft[FloatT: np.floating](
    stft_matrix: np.ndarray,
    *,
    hop_length: int | None = ...,
    win_length: int | None = ...,
    n_fft: int | None = ...,
    window: _WindowSpec = ...,
    center: bool = ...,
    dtype: DTypeLike | None = ...,
    length: int | None = ...,
    out: NDArray[FloatT],
) -> NDArray[FloatT]: ...
@overload
def istft[FloatT: np.floating](
    stft_matrix: np.ndarray,
    *,
    hop_length: int | None = ...,
    win_length: int | None = ...,
    n_fft: int | None = ...,
    window: _WindowSpec = ...,
    center: bool = ...,
    dtype: _DType[FloatT],
    length: int | None = ...,
    out: None = ...,
) -> NDArray[FloatT]: ...
@overload
def istft(  # type: ignore[overload-overlap]
    stft_matrix: NDArray[np.complex64] | NDArray[np.float32],
    *,
    hop_length: int | None = ...,
    win_length: int | None = ...,
    n_fft: int | None = ...,
    window: _WindowSpec = ...,
    center: bool = ...,
    dtype: None = ...,
    length: int | None = ...,
    out: None = ...,
) -> NDArray[np.float32]: ...
@overload
def istft(
    stft_matrix: NDArray[np.complex128] | NDArray[np.float64],
    *,
    hop_length: int | None = ...,
    win_length: int | None = ...,
    n_fft: int | None = ...,
    window: _WindowSpec = ...,
    center: bool = ...,
    dtype: None = ...,
    length: int | None = ...,
    out: None = ...,
) -> NDArray[np.float64]: ...
@overload
def istft(
    stft_matrix: np.ndarray,
    *,
    hop_length: int | None = ...,
    win_length: int | None = ...,
    n_fft: int | None = ...,
    window: _WindowSpec = ...,
    center: bool = ...,
    dtype: DTypeLike | None = ...,
    length: int | None = ...,
    out: np.ndarray | None = ...,
) -> np.ndarray: ...
@overload
def reassigned_spectrogram(  # type: ignore[overload-overlap]
    y: np.ndarray,
    *,
    sr: float = ...,
    S: NDArray[np.complex64] | NDArray[np.float32],
    n_fft: int = ...,
    hop_length: int | None = ...,
    win_length: int | None = ...,
    window: _WindowSpec = ...,
    center: bool = ...,
    reassign_frequencies: bool = ...,
    reassign_times: bool = ...,
    ref_power: float | Callable = ...,
    fill_nan: bool = ...,
    clip: bool = ...,
    dtype: DTypeLike | None = ...,
    pad_mode: _PadModeSTFT = ...,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float32]]: ...
@overload
def reassigned_spectrogram(
    y: np.ndarray,
    *,
    sr: float = ...,
    S: NDArray[np.complex128] | NDArray[np.float64],
    n_fft: int = ...,
    hop_length: int | None = ...,
    win_length: int | None = ...,
    window: _WindowSpec = ...,
    center: bool = ...,
    reassign_frequencies: bool = ...,
    reassign_times: bool = ...,
    ref_power: float | Callable = ...,
    fill_nan: bool = ...,
    clip: bool = ...,
    dtype: DTypeLike | None = ...,
    pad_mode: _PadModeSTFT = ...,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...
@overload
def reassigned_spectrogram(  # type: ignore[overload-overlap]
    y: NDArray[np.float16] | NDArray[np.float32],
    *,
    sr: float = ...,
    S: None = ...,
    n_fft: int = ...,
    hop_length: int | None = ...,
    win_length: int | None = ...,
    window: _WindowSpec = ...,
    center: bool = ...,
    reassign_frequencies: bool = ...,
    reassign_times: bool = ...,
    ref_power: float | Callable = ...,
    fill_nan: bool = ...,
    clip: bool = ...,
    dtype: None = ...,
    pad_mode: _PadModeSTFT = ...,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float32]]: ...
@overload
def reassigned_spectrogram(
    y: NDArray[np.float64],
    *,
    sr: float = ...,
    S: None = ...,
    n_fft: int = ...,
    hop_length: int | None = ...,
    win_length: int | None = ...,
    window: _WindowSpec = ...,
    center: bool = ...,
    reassign_frequencies: bool = ...,
    reassign_times: bool = ...,
    ref_power: float | Callable = ...,
    fill_nan: bool = ...,
    clip: bool = ...,
    dtype: None = ...,
    pad_mode: _PadModeSTFT = ...,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...
@overload
def reassigned_spectrogram(
    y: np.ndarray,
    *,
    sr: float = ...,
    S: np.ndarray | None = ...,
    n_fft: int = ...,
    hop_length: int | None = ...,
    win_length: int | None = ...,
    window: _WindowSpec = ...,
    center: bool = ...,
    reassign_frequencies: bool = ...,
    reassign_times: bool = ...,
    ref_power: float | Callable = ...,
    fill_nan: bool = ...,
    clip: bool = ...,
    dtype: DTypeLike | None = ...,
    pad_mode: _PadModeSTFT = ...,
) -> tuple[NDArray[np.float64], NDArray[np.float64], np.ndarray]: ...
@overload
def magphase(  # type: ignore[overload-overlap]
    D: NDArray[np.float32] | NDArray[np.complex64], *, power: float = ...
) -> tuple[NDArray[np.float32], NDArray[np.complex64]]: ...
@overload
def magphase(
    D: NDArray[np.float64] | NDArray[np.complex128], *, power: float = ...
) -> tuple[NDArray[np.float64], NDArray[np.complex128]]: ...
@overload
def magphase(D: np.ndarray, *, power: float = ...) -> tuple[np.ndarray, np.ndarray]: ...
@overload
def phase_vocoder(  # type: ignore[overload-overlap]
    D: NDArray[np.complex64] | NDArray[np.float32],
    *,
    rate: float | None = ...,
    t_out: np.ndarray | None = ...,
    kind: _InterpKind = ...,
) -> NDArray[np.complex64]: ...
@overload
def phase_vocoder(
    D: NDArray[np.complex128] | NDArray[np.float64],
    *,
    rate: float | None = ...,
    t_out: np.ndarray | None = ...,
    kind: _InterpKind = ...,
) -> NDArray[np.complex128]: ...
@overload
def phase_vocoder(
    D: np.ndarray,
    *,
    rate: float | None = ...,
    t_out: np.ndarray | None = ...,
    kind: _InterpKind = ...,
) -> np.ndarray: ...
def iirt[FloatT: np.floating](
    y: NDArray[FloatT],
    *,
    sr: float = 22050,
    win_length: int = 2048,
    hop_length: int | None = None,
    center: bool = True,
    tuning: float = 0.0,
    pad_mode: _PadMode = "constant",
    flayout: Literal["ba", "sos"] = "sos",
    res_type: str = "soxr_hq",
    **kwargs: Any,
) -> NDArray[FloatT]: ...
@overload
def power_to_db(  # type: ignore[overload-overlap]
    S: np.float32 | np.complex64,
    *,
    ref: float | Callable = ...,
    amin: float = ...,
    top_db: float | None = ...,
    axes: Literal["auto"] | int | tuple[int, ...] | None = ...,
) -> np.float32: ...
@overload
def power_to_db(
    S: complex | np.float64 | np.complex128 | np.integer,
    *,
    ref: float | Callable = ...,
    amin: float = ...,
    top_db: float | None = ...,
    axes: Literal["auto"] | int | tuple[int, ...] | None = ...,
) -> np.float64: ...
@overload
def power_to_db(
    S: _Number,
    *,
    ref: float | Callable = ...,
    amin: float = ...,
    top_db: float | None = ...,
    axes: Literal["auto"] | int | tuple[int, ...] | None = ...,
) -> np.floating: ...
@overload
def power_to_db(  # type: ignore[overload-overlap]
    S: NDArray[np.float32] | NDArray[np.complex64],
    *,
    ref: float | Callable = ...,
    amin: float = ...,
    top_db: float | None = ...,
    axes: Literal["auto"] | int | tuple[int, ...] | None = ...,
) -> NDArray[np.float32]: ...
@overload
def power_to_db(
    S: NDArray[np.float64] | NDArray[np.complex128] | NDArray[np.integer] | Sequence[complex | np.integer],
    *,
    ref: float | Callable = ...,
    amin: float = ...,
    top_db: float | None = ...,
    axes: Literal["auto"] | int | tuple[int, ...] | None = ...,
) -> NDArray[np.float64]: ...
@overload
def power_to_db(
    S: _SequenceLike[_Number],
    *,
    ref: float | Callable = ...,
    amin: float = ...,
    top_db: float | None = ...,
    axes: Literal["auto"] | int | tuple[int, ...] | None = ...,
) -> np.ndarray: ...
@overload
def db_to_power[FloatT: np.floating](
    S_db: FloatT,
    *,
    ref: float = ...,
) -> FloatT: ...
@overload
def db_to_power(
    S_db: float | np.integer,
    *,
    ref: float = ...,
) -> np.float64: ...
@overload
def db_to_power[FloatT: np.floating](
    S_db: NDArray[FloatT],
    *,
    ref: float = ...,
) -> NDArray[FloatT]: ...
@overload
def db_to_power(
    S_db: NDArray[np.integer],
    *,
    ref: float = ...,
) -> NDArray[np.float64]: ...
@overload
def db_to_power(
    S_db: np.ndarray,
    *,
    ref: float = ...,
) -> np.ndarray: ...
@overload
def amplitude_to_db(  # type: ignore[overload-overlap]
    S: np.float32 | np.complex64,
    *,
    ref: float | Callable = ...,
    amin: float = ...,
    top_db: float | None = ...,
    axes: Literal["auto"] | int | tuple[int, ...] | None = ...,
) -> np.float32: ...
@overload
def amplitude_to_db(
    S: complex | np.float64 | np.complex128 | np.integer,
    *,
    ref: float | Callable = ...,
    amin: float = ...,
    top_db: float | None = ...,
    axes: Literal["auto"] | int | tuple[int, ...] | None = ...,
) -> np.float64: ...
@overload
def amplitude_to_db(
    S: _Number,
    *,
    ref: float | Callable = ...,
    amin: float = ...,
    top_db: float | None = ...,
    axes: Literal["auto"] | int | tuple[int, ...] | None = ...,
) -> np.floating: ...
@overload
def amplitude_to_db(  # type: ignore[overload-overlap]
    S: NDArray[np.float32] | NDArray[np.complex64],
    *,
    ref: float | Callable = ...,
    amin: float = ...,
    top_db: float | None = ...,
    axes: Literal["auto"] | int | tuple[int, ...] | None = ...,
) -> NDArray[np.float32]: ...
@overload
def amplitude_to_db(
    S: NDArray[np.float64] | NDArray[np.complex128] | NDArray[np.integer] | Sequence[complex | np.integer],
    *,
    ref: float | Callable = ...,
    amin: float = ...,
    top_db: float | None = ...,
    axes: Literal["auto"] | int | tuple[int, ...] | None = ...,
) -> NDArray[np.float64]: ...
@overload
def amplitude_to_db(
    S: _SequenceLike[_Number],
    *,
    ref: float | Callable = ...,
    amin: float = ...,
    top_db: float | None = ...,
    axes: Literal["auto"] | int | tuple[int, ...] | None = ...,
) -> np.ndarray: ...
@overload
def db_to_amplitude[FloatT: np.floating](
    S_db: FloatT,
    *,
    ref: float = ...,
) -> FloatT: ...
@overload
def db_to_amplitude(
    S_db: float | np.integer,
    *,
    ref: float = ...,
) -> np.float64: ...
@overload
def db_to_amplitude[FloatT: np.floating](
    S_db: NDArray[FloatT],
    *,
    ref: float = ...,
) -> NDArray[FloatT]: ...
@overload
def db_to_amplitude(
    S_db: NDArray[np.integer],
    *,
    ref: float = ...,
) -> NDArray[np.float64]: ...
@overload
def db_to_amplitude(
    S_db: np.ndarray,
    *,
    ref: float = ...,
) -> np.ndarray: ...
def perceptual_weighting(
    S: np.ndarray, frequencies: np.ndarray, *, kind: str = "A", **kwargs: Any
) -> NDArray[np.float64]: ...
def fmt(
    y: np.ndarray,
    *,
    t_min: float = 0.5,
    n_fmt: int | None = None,
    kind: _InterpKind = "cubic",
    beta: float = 0.5,
    over_sample: float = 1,
    axis: int = -1,
) -> NDArray[np.complex128]: ...
@overload
def pcen[FloatT: np.floating](
    S: NDArray[FloatT],
    *,
    sr: float = ...,
    hop_length: int = ...,
    gain: float = ...,
    bias: float = ...,
    power: float = ...,
    time_constant: float = ...,
    eps: float = ...,
    b: float | None = ...,
    max_size: int = ...,
    S_ref: NDArray[FloatT] | None = ...,
    axis: int = ...,
    max_axis: int | None = ...,
    zi: NDArray[FloatT] | None = ...,
    return_zf: Literal[False] = ...,
    ref: np.ndarray | Deprecated | None = ...,
) -> NDArray[FloatT]: ...
@overload
def pcen[FloatT: np.floating](
    S: NDArray[FloatT],
    *,
    sr: float = ...,
    hop_length: int = ...,
    gain: float = ...,
    bias: float = ...,
    power: float = ...,
    time_constant: float = ...,
    eps: float = ...,
    b: float | None = ...,
    max_size: int = ...,
    S_ref: NDArray[FloatT] | None = ...,
    axis: int = ...,
    max_axis: int | None = ...,
    zi: NDArray[FloatT] | None = ...,
    return_zf: Literal[True],
    ref: np.ndarray | Deprecated | None = ...,
) -> tuple[NDArray[FloatT], NDArray[FloatT]]: ...
@overload
def pcen[FloatT: np.floating](
    S: NDArray[FloatT],
    *,
    sr: float = ...,
    hop_length: int = ...,
    gain: float = ...,
    bias: float = ...,
    power: float = ...,
    time_constant: float = ...,
    eps: float = ...,
    b: float | None = ...,
    max_size: int = ...,
    S_ref: NDArray[FloatT] | None = ...,
    axis: int = ...,
    max_axis: int | None = ...,
    zi: NDArray[FloatT] | None = ...,
    return_zf: bool = ...,
    ref: np.ndarray | Deprecated | None = ...,
) -> NDArray[FloatT] | tuple[NDArray[FloatT], NDArray[FloatT]]: ...
@overload
def pcen(
    S: np.ndarray,
    *,
    sr: float = ...,
    hop_length: int = ...,
    gain: float = ...,
    bias: float = ...,
    power: float = ...,
    time_constant: float = ...,
    eps: float = ...,
    b: float | None = ...,
    max_size: int = ...,
    S_ref: np.ndarray | None = ...,
    axis: int = ...,
    max_axis: int | None = ...,
    zi: np.ndarray | None = ...,
    return_zf: Literal[False] = ...,
    ref: np.ndarray | Deprecated | None = ...,
) -> NDArray[np.floating]: ...
@overload
def pcen(
    S: np.ndarray,
    *,
    sr: float = ...,
    hop_length: int = ...,
    gain: float = ...,
    bias: float = ...,
    power: float = ...,
    time_constant: float = ...,
    eps: float = ...,
    b: float | None = ...,
    max_size: int = ...,
    S_ref: np.ndarray | None = ...,
    axis: int = ...,
    max_axis: int | None = ...,
    zi: np.ndarray | None = ...,
    return_zf: Literal[True],
    ref: np.ndarray | Deprecated | None = ...,
) -> tuple[NDArray[np.floating], NDArray[np.floating]]: ...
@overload
def pcen(
    S: np.ndarray,
    *,
    sr: float = ...,
    hop_length: int = ...,
    gain: float = ...,
    bias: float = ...,
    power: float = ...,
    time_constant: float = ...,
    eps: float = ...,
    b: float | None = ...,
    max_size: int = ...,
    S_ref: np.ndarray | None = ...,
    axis: int = ...,
    max_axis: int | None = ...,
    zi: np.ndarray | None = ...,
    return_zf: bool = ...,
    ref: np.ndarray | Deprecated | None = ...,
) -> NDArray[np.floating] | tuple[NDArray[np.floating], NDArray[np.floating]]: ...
@overload
def griffinlim[FloatT: np.floating](
    S: np.ndarray,
    *,
    n_iter: int = ...,
    hop_length: int | None = ...,
    win_length: int | None = ...,
    n_fft: int | None = ...,
    window: _WindowSpec = ...,
    center: bool = ...,
    dtype: _DType[FloatT],
    length: int | None = ...,
    pad_mode: _PadModeSTFT = ...,
    momentum: float = ...,
    init: str | None = ...,
    rng: RNGLike | SeedLike | None = ...,
    random_state: int | np.random.RandomState | np.random.Generator | Deprecated | None = ...,
) -> NDArray[FloatT]: ...
@overload
def griffinlim(  # type: ignore[overload-overlap]
    S: NDArray[np.float16] | NDArray[np.float32],
    *,
    n_iter: int = ...,
    hop_length: int | None = ...,
    win_length: int | None = ...,
    n_fft: int | None = ...,
    window: _WindowSpec = ...,
    center: bool = ...,
    dtype: None = ...,
    length: int | None = ...,
    pad_mode: _PadModeSTFT = ...,
    momentum: float = ...,
    init: str | None = ...,
    rng: RNGLike | SeedLike | None = ...,
    random_state: int | np.random.RandomState | np.random.Generator | Deprecated | None = ...,
) -> NDArray[np.float32]: ...
@overload
def griffinlim(
    S: NDArray[np.float64],
    *,
    n_iter: int = ...,
    hop_length: int | None = ...,
    win_length: int | None = ...,
    n_fft: int | None = ...,
    window: _WindowSpec = ...,
    center: bool = ...,
    dtype: None = ...,
    length: int | None = ...,
    pad_mode: _PadModeSTFT = ...,
    momentum: float = ...,
    init: str | None = ...,
    rng: RNGLike | SeedLike | None = ...,
    random_state: int | np.random.RandomState | np.random.Generator | Deprecated | None = ...,
) -> NDArray[np.float64]: ...
@overload
def griffinlim(
    S: np.ndarray,
    *,
    n_iter: int = ...,
    hop_length: int | None = ...,
    win_length: int | None = ...,
    n_fft: int | None = ...,
    window: _WindowSpec = ...,
    center: bool = ...,
    dtype: DTypeLike | None = ...,
    length: int | None = ...,
    pad_mode: _PadModeSTFT = ...,
    momentum: float = ...,
    init: str | None = ...,
    rng: RNGLike | SeedLike | None = ...,
    random_state: int | np.random.RandomState | np.random.Generator | Deprecated | None = ...,
) -> np.ndarray: ...
def __reassign_frequencies(
    y: np.ndarray,
    sr: float = 22050,
    S: np.ndarray | None = None,
    n_fft: int = 2048,
    hop_length: int | None = None,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    dtype: DTypeLike | None = None,
    pad_mode: _PadModeSTFT = "constant",
) -> tuple[np.ndarray, np.ndarray]: ...
def __reassign_times(
    y: np.ndarray,
    sr: float = 22050,
    S: np.ndarray | None = None,
    n_fft: int = 2048,
    hop_length: int | None = None,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    dtype: DTypeLike | None = None,
    pad_mode: _PadModeSTFT = "constant",
) -> tuple[np.ndarray, np.ndarray]: ...
def _spectrogram(
    *,
    y: np.ndarray | None = None,
    S: np.ndarray | None = None,
    n_fft: int | None = 2048,
    hop_length: int | None = 512,
    power: float = 1,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
) -> tuple[np.ndarray, int]: ...
