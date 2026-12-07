from collections.abc import Callable, Collection
from typing import Any, Literal, overload

import numpy as np
import numpy.typing as npt

from .._typing import _DCTNorm, _DCTType, _FloatLike_co, _PadMode, _PadModeSTFT, _WindowSpec

__all__ = [
    "spectral_centroid",
    "spectral_bandwidth",
    "spectral_contrast",
    "spectral_rolloff",
    "spectral_flatness",
    "poly_features",
    "rms",
    "zero_crossing_rate",
    "chroma_stft",
    "chroma_cqt",
    "chroma_cens",
    "chroma_vqt",
    "melspectrogram",
    "mfcc",
    "tonnetz",
    "logfrequency_spectrogram",
    "pitch_spectrogram",
]

# -- Spectral features -- #
@overload
def spectral_centroid(
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    S: np.ndarray | None = None,
    n_fft: int = 2048,
    hop_length: int = 512,
    freq: npt.NDArray[np.float64],
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
) -> npt.NDArray[np.float64]: ...
@overload
def spectral_centroid[FloatT: np.floating](
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    S: npt.NDArray[FloatT],
    n_fft: int = 2048,
    hop_length: int = 512,
    freq: None = None,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
) -> npt.NDArray[FloatT]: ...
@overload
def spectral_centroid[FloatT: np.floating](
    *,
    y: npt.NDArray[FloatT],
    sr: float = 22050,
    S: None = None,
    n_fft: int = 2048,
    hop_length: int = 512,
    freq: None = None,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
) -> npt.NDArray[FloatT]: ...
@overload
def spectral_centroid(
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    S: np.ndarray | None = None,
    n_fft: int = 2048,
    hop_length: int = 512,
    freq: np.ndarray | None = None,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
) -> np.ndarray: ...
@overload
def spectral_bandwidth(
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    S: np.ndarray | None = None,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
    freq: npt.NDArray[np.float64],
    centroid: np.ndarray | None = None,
    norm: bool = True,
    p: float = 2,
) -> npt.NDArray[np.float64]: ...
@overload
def spectral_bandwidth(
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    S: np.ndarray | None = None,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
    freq: np.ndarray | None = None,
    centroid: npt.NDArray[np.float64],
    norm: bool = True,
    p: float = 2,
) -> npt.NDArray[np.float64]: ...
@overload
def spectral_bandwidth[FloatT: np.floating](
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    S: npt.NDArray[FloatT],
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
    freq: None = None,
    centroid: None = None,
    norm: bool = True,
    p: float = 2,
) -> npt.NDArray[FloatT]: ...
@overload
def spectral_bandwidth[FloatT: np.floating](
    *,
    y: npt.NDArray[FloatT],
    sr: float = 22050,
    S: None = None,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
    freq: None = None,
    centroid: None = None,
    norm: bool = True,
    p: float = 2,
) -> npt.NDArray[FloatT]: ...
@overload
def spectral_bandwidth(
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    S: np.ndarray | None = None,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
    freq: np.ndarray | None = None,
    centroid: np.ndarray | None = None,
    norm: bool = True,
    p: float = 2,
) -> np.ndarray: ...
@overload
def spectral_contrast[FloatT: np.floating](
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    S: npt.NDArray[FloatT],
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
    freq: np.ndarray | None = None,
    fmin: _FloatLike_co | str = 200.0,
    n_bands: int = 6,
    quantile: float = 0.02,
    ref: float | Callable = 1.0,
    top_db: float | None = 80.0,
    linear: bool = False,
) -> npt.NDArray[FloatT]: ...
@overload
def spectral_contrast[FloatT: np.floating](
    *,
    y: npt.NDArray[FloatT],
    sr: float = 22050,
    S: None = None,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
    freq: np.ndarray | None = None,
    fmin: _FloatLike_co | str = 200.0,
    n_bands: int = 6,
    quantile: float = 0.02,
    ref: float | Callable = 1.0,
    top_db: float | None = 80.0,
    linear: bool = False,
) -> npt.NDArray[FloatT]: ...
@overload
def spectral_rolloff(
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    S: np.ndarray | None = None,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
    freq: npt.NDArray[np.float64],
    roll_percent: float = 0.85,
) -> npt.NDArray[np.float64]: ...
@overload
def spectral_rolloff[FloatT: np.floating](
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    S: npt.NDArray[FloatT],
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
    freq: None = None,
    roll_percent: float = 0.85,
) -> npt.NDArray[FloatT]: ...
@overload
def spectral_rolloff[FloatT: np.floating](
    *,
    y: npt.NDArray[FloatT],
    sr: float = 22050,
    S: None = None,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
    freq: None = None,
    roll_percent: float = 0.85,
) -> npt.NDArray[FloatT]: ...
@overload
def spectral_rolloff(
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    S: np.ndarray | None = None,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
    freq: np.ndarray | None = None,
    roll_percent: float = 0.85,
) -> np.ndarray: ...
@overload
def spectral_flatness[FloatT: np.floating](
    *,
    y: np.ndarray | None = None,
    S: npt.NDArray[FloatT],
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
    amin: float = 1e-10,
    power: float = 2.0,
) -> npt.NDArray[FloatT]: ...
@overload
def spectral_flatness[FloatT: np.floating](
    *,
    y: npt.NDArray[FloatT],
    S: None = None,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
    amin: float = 1e-10,
    power: float = 2.0,
) -> npt.NDArray[FloatT]: ...
@overload
def rms(
    *,
    y: np.ndarray | None = None,
    S: np.ndarray | None = None,
    frame_length: int = 2048,
    hop_length: int = 512,
    center: bool = True,
    pad_mode: _PadMode = "constant",
    dtype: type[np.float32] | np.dtype[np.float32] = ...,
) -> npt.NDArray[np.float32]: ...
@overload
def rms[FloatT: np.floating](
    *,
    y: np.ndarray | None = None,
    S: np.ndarray | None = None,
    frame_length: int = 2048,
    hop_length: int = 512,
    center: bool = True,
    pad_mode: _PadMode = "constant",
    dtype: type[FloatT] | np.dtype[FloatT],
) -> npt.NDArray[FloatT]: ...
@overload
def rms(
    *,
    y: np.ndarray | None = None,
    S: np.ndarray | None = None,
    frame_length: int = 2048,
    hop_length: int = 512,
    center: bool = True,
    pad_mode: _PadMode = "constant",
    dtype: npt.DTypeLike = ...,
) -> np.ndarray: ...
@overload
def poly_features[FloatT: np.floating](
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    S: npt.NDArray[FloatT],
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
    order: int = 1,
    freq: np.ndarray | None = None,
) -> npt.NDArray[FloatT]: ...
@overload
def poly_features[FloatT: np.floating](
    *,
    y: npt.NDArray[FloatT],
    sr: float = 22050,
    S: None = None,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
    order: int = 1,
    freq: np.ndarray | None = None,
) -> npt.NDArray[FloatT]: ...
@overload
def zero_crossing_rate[FloatT: np.floating](
    y: npt.NDArray[FloatT],
    *,
    frame_length: int = 2048,
    hop_length: int = 512,
    center: bool = True,
    **kwargs: Any,
) -> npt.NDArray[FloatT]: ...
@overload
def zero_crossing_rate(
    y: np.ndarray,
    *,
    frame_length: int = 2048,
    hop_length: int = 512,
    center: bool = True,
    **kwargs: Any,
) -> npt.NDArray[np.float64]: ...

# -- Chroma --#
@overload
def chroma_stft(
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    S: np.ndarray | None = None,
    norm: float | None = ...,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
    tuning: float | None = None,
    n_chroma: int = 12,
    dtype: type[np.float64] | np.dtype[np.float64],
    **kwargs: Any,
) -> npt.NDArray[np.float64]: ...
@overload
def chroma_stft[FloatT: np.floating](
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    S: npt.NDArray[FloatT],
    norm: float | None = ...,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
    tuning: float | None = None,
    n_chroma: int = 12,
    dtype: None = None,
    **kwargs: Any,
) -> npt.NDArray[FloatT]: ...
@overload
def chroma_stft[FloatT: np.floating](
    *,
    y: npt.NDArray[FloatT],
    sr: float = 22050,
    S: None = None,
    norm: float | None = ...,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
    tuning: float | None = None,
    n_chroma: int = 12,
    dtype: None = None,
    **kwargs: Any,
) -> npt.NDArray[FloatT]: ...
@overload
def chroma_stft(
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    S: np.ndarray | None = None,
    norm: float | None = ...,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
    tuning: float | None = None,
    n_chroma: int = 12,
    **kwargs: Any,
) -> np.ndarray: ...
@overload
def chroma_cqt[FloatT: np.floating](
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    C: npt.NDArray[FloatT],
    hop_length: int = 512,
    fmin: _FloatLike_co | str | None = None,
    norm: float | None = ...,
    threshold: float = 0.0,
    tuning: float | None = None,
    n_chroma: int = 12,
    n_octaves: int = 7,
    window: np.ndarray | None = None,
    bins_per_octave: int | None = 36,
    cqt_mode: str = "full",
) -> npt.NDArray[FloatT]: ...
@overload
def chroma_cqt[FloatT: np.floating](
    *,
    y: npt.NDArray[FloatT],
    sr: float = 22050,
    C: None = None,
    hop_length: int = 512,
    fmin: _FloatLike_co | str | None = None,
    norm: float | None = ...,
    threshold: float = 0.0,
    tuning: float | None = None,
    n_chroma: int = 12,
    n_octaves: int = 7,
    window: np.ndarray | None = None,
    bins_per_octave: int | None = 36,
    cqt_mode: str = "full",
) -> npt.NDArray[FloatT]: ...
@overload
def chroma_cens[FloatT: np.floating](
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    C: npt.NDArray[FloatT],
    hop_length: int = 512,
    fmin: _FloatLike_co | str | None = None,
    tuning: float | None = None,
    n_chroma: int = 12,
    n_octaves: int = 7,
    bins_per_octave: int = 36,
    cqt_mode: str = "full",
    window: np.ndarray | None = None,
    norm: float | None = 2,
    win_len_smooth: int | None = 41,
    smoothing_window: _WindowSpec = "hann",
) -> npt.NDArray[FloatT]: ...
@overload
def chroma_cens[FloatT: np.floating](
    *,
    y: npt.NDArray[FloatT],
    sr: float = 22050,
    C: None = None,
    hop_length: int = 512,
    fmin: _FloatLike_co | str | None = None,
    tuning: float | None = None,
    n_chroma: int = 12,
    n_octaves: int = 7,
    bins_per_octave: int = 36,
    cqt_mode: str = "full",
    window: np.ndarray | None = None,
    norm: float | None = 2,
    win_len_smooth: int | None = 41,
    smoothing_window: _WindowSpec = "hann",
) -> npt.NDArray[FloatT]: ...
@overload
def chroma_vqt[FloatT: np.floating](
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    V: npt.NDArray[FloatT],
    hop_length: int = 512,
    fmin: _FloatLike_co | str | None = None,
    intervals: str | Collection[float],
    norm: float | None = ...,
    threshold: float = 0.0,
    n_octaves: int = 7,
    bins_per_octave: int = 12,
    gamma: float = 0,
) -> npt.NDArray[FloatT]: ...
@overload
def chroma_vqt[FloatT: np.floating](
    *,
    y: npt.NDArray[FloatT],
    sr: float = 22050,
    V: None = None,
    hop_length: int = 512,
    fmin: _FloatLike_co | str | None = None,
    intervals: str | Collection[float],
    norm: float | None = ...,
    threshold: float = 0.0,
    n_octaves: int = 7,
    bins_per_octave: int = 12,
    gamma: float = 0,
) -> npt.NDArray[FloatT]: ...
@overload
def tonnetz[FloatT: np.floating](
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    chroma: npt.NDArray[FloatT],
    **kwargs: Any,
) -> npt.NDArray[FloatT]: ...
@overload
def tonnetz[FloatT: np.floating](
    *,
    y: npt.NDArray[FloatT],
    sr: float = 22050,
    chroma: None = None,
    **kwargs: Any,
) -> npt.NDArray[FloatT]: ...
@overload
def tonnetz(
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    chroma: np.ndarray | None = None,
    **kwargs: Any,
) -> npt.NDArray[np.float64]: ...

# -- Mel spectrogram and MFCCs -- #
@overload
def mfcc(
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    S: None = None,
    n_mfcc: int = 20,
    dct_type: _DCTType = 2,
    norm: _DCTNorm | None = "ortho",
    lifter: float = 0,
    mel_norm: Literal["slaney"] | float | None = "slaney",
    ref: float | Callable = 1.0,
    top_db: float | None = 80.0,
    dtype: type[np.float64] | np.dtype[np.float64],
    **kwargs: Any,
) -> npt.NDArray[np.float64]: ...
@overload
def mfcc[FloatT: np.floating](
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    S: npt.NDArray[FloatT],
    n_mfcc: int = 20,
    dct_type: _DCTType = 2,
    norm: _DCTNorm | None = "ortho",
    lifter: float = 0,
    mel_norm: Literal["slaney"] | float | None = "slaney",
    ref: float | Callable = 1.0,
    top_db: float | None = 80.0,
    dtype: None = None,
    **kwargs: Any,
) -> npt.NDArray[FloatT]: ...
@overload
def mfcc[FloatT: np.floating](
    *,
    y: npt.NDArray[FloatT],
    sr: float = 22050,
    S: None = None,
    n_mfcc: int = 20,
    dct_type: _DCTType = 2,
    norm: _DCTNorm | None = "ortho",
    lifter: float = 0,
    mel_norm: Literal["slaney"] | float | None = "slaney",
    ref: float | Callable = 1.0,
    top_db: float | None = 80.0,
    dtype: None = None,
    **kwargs: Any,
) -> npt.NDArray[FloatT]: ...
@overload
def mfcc(
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    S: np.ndarray | None = None,
    n_mfcc: int = 20,
    dct_type: _DCTType = 2,
    norm: _DCTNorm | None = "ortho",
    lifter: float = 0,
    mel_norm: Literal["slaney"] | float | None = "slaney",
    ref: float | Callable = 1.0,
    top_db: float | None = 80.0,
    **kwargs: Any,
) -> np.ndarray: ...
@overload
def melspectrogram(
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    S: np.ndarray | None = None,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
    power: float = 2.0,
    dtype: type[np.float64] | np.dtype[np.float64],
    **kwargs: Any,
) -> npt.NDArray[np.float64]: ...
@overload
def melspectrogram[FloatT: np.floating](
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    S: npt.NDArray[FloatT],
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
    power: float = 2.0,
    dtype: None = None,
    **kwargs: Any,
) -> npt.NDArray[FloatT]: ...
@overload
def melspectrogram[FloatT: np.floating](
    *,
    y: npt.NDArray[FloatT],
    sr: float = 22050,
    S: None = None,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
    power: float = 2.0,
    dtype: None = None,
    **kwargs: Any,
) -> npt.NDArray[FloatT]: ...
@overload
def melspectrogram(
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    S: np.ndarray | None = None,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
    power: float = 2.0,
    **kwargs: Any,
) -> np.ndarray: ...
@overload
def logfrequency_spectrogram[FloatT: np.floating](
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    S: npt.NDArray[FloatT],
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
    power: float = 2.0,
    n_bins: int | None = None,
    bins_per_octave: int = 12,
    fmin: _FloatLike_co | str | None = None,
    tuning: float | None = 0.0,
    filter_window: _WindowSpec = "triangle",
    norm: Literal["slaney"] | float | None = "slaney",
    **kwargs: Any,
) -> npt.NDArray[FloatT]: ...
@overload
def logfrequency_spectrogram[FloatT: np.floating](
    *,
    y: npt.NDArray[FloatT],
    sr: float = 22050,
    S: None = None,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
    power: float = 2.0,
    n_bins: int | None = None,
    bins_per_octave: int = 12,
    fmin: _FloatLike_co | str | None = None,
    tuning: float | None = 0.0,
    filter_window: _WindowSpec = "triangle",
    norm: Literal["slaney"] | float | None = "slaney",
    **kwargs: Any,
) -> npt.NDArray[FloatT]: ...
@overload
def pitch_spectrogram[FloatT: np.floating](
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    S: npt.NDArray[FloatT],
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
    power: float = 2.0,
    tuning: float | None = 0.0,
    n_pitches: int = 128,
    fmin: _FloatLike_co | str | None = None,
    intervals: str | Collection[float] = "equal",
    bins_per_octave: int = 12,
    filter_window: _WindowSpec | None = None,
    norm: Literal["slaney"] | float | None = None,
    **kwargs: Any,
) -> npt.NDArray[FloatT]: ...
@overload
def pitch_spectrogram[FloatT: np.floating](
    *,
    y: npt.NDArray[FloatT],
    sr: float = 22050,
    S: None = None,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
    power: float = 2.0,
    tuning: float | None = 0.0,
    n_pitches: int = 128,
    fmin: _FloatLike_co | str | None = None,
    intervals: str | Collection[float] = "equal",
    bins_per_octave: int = 12,
    filter_window: _WindowSpec | None = None,
    norm: Literal["slaney"] | float | None = None,
    **kwargs: Any,
) -> npt.NDArray[FloatT]: ...
