import os
from collections.abc import Callable, Collection
from typing import Any, BinaryIO, Literal, overload

import numpy as np
import soundfile as sf
from numpy.typing import DTypeLike, NDArray

from .._typing import _Array1D, _DType, _FloatLike_co, _IntLike_co, _SequenceLike

__all__ = [
    "load",
    "loadx",
    "to_mono",
    "to_stereo",
    "to_multi",
    "resample",
    "get_duration",
    "get_samplerate",
    "autocorrelate",
    "lpc",
    "zero_crossings",
    "envelope",
    "clicks",
    "tone",
    "chirp",
    "shepard_tone",
    "shepard_scale",
    "shepard_risset_glissando",
    "mu_compress",
    "mu_expand",
]

# -- CORE ROUTINES --#
# Load should never be cached, since we cannot verify that the contents of
# 'path' are unchanged across calls.
@overload
def load(
    path: str | int | os.PathLike[Any] | sf.SoundFile | BinaryIO,
    *,
    sr: float | None = ...,
    mono: bool = ...,
    offset: float = ...,
    duration: float | None = ...,
    dtype: _DType[np.float32] = ...,
    res_type: str = ...,
) -> tuple[NDArray[np.float32], int | float]: ...
@overload
def load[FloatT: np.floating](
    path: str | int | os.PathLike[Any] | sf.SoundFile | BinaryIO,
    *,
    sr: float | None = ...,
    mono: bool = ...,
    offset: float = ...,
    duration: float | None = ...,
    dtype: _DType[FloatT],
    res_type: str = ...,
) -> tuple[NDArray[FloatT], int | float]: ...
@overload
def load(
    path: str | int | os.PathLike[Any] | sf.SoundFile | BinaryIO,
    *,
    sr: float | None = ...,
    mono: bool = ...,
    offset: float = ...,
    duration: float | None = ...,
    dtype: DTypeLike,
    res_type: str = ...,
) -> tuple[np.ndarray, int | float]: ...
@overload
def loadx(
    key: str,
    *,
    hq: bool | None = ...,
    dtype: _DType[np.float32] = ...,
    **kwargs: Any,
) -> tuple[NDArray[np.float32], int | float]: ...
@overload
def loadx[FloatT: np.floating](
    key: str,
    *,
    hq: bool | None = ...,
    dtype: _DType[FloatT],
    **kwargs: Any,
) -> tuple[NDArray[FloatT], int | float]: ...
@overload
def loadx(
    key: str,
    *,
    hq: bool | None = ...,
    **kwargs: Any,
) -> tuple[np.ndarray, int | float]: ...
@overload
def to_mono[FloatT: np.floating](
    *signals: np.ndarray,
    pad: bool = ...,
    norm: bool = ...,
    out: NDArray[FloatT],
) -> NDArray[FloatT]: ...
@overload
def to_mono[FloatT: np.floating](
    signal: NDArray[FloatT],
    /,
    *,
    pad: bool = ...,
    norm: bool = ...,
    out: None = ...,
) -> NDArray[FloatT]: ...
@overload
def to_mono(
    *signals: np.ndarray,
    pad: bool = ...,
    norm: bool = ...,
    out: np.ndarray | None = ...,
) -> np.ndarray: ...
@overload
def to_stereo[FloatT: np.floating](
    *,
    left: np.ndarray | None,
    right: np.ndarray | None,
    downmix: bool = ...,
    pad: bool = ...,
    norm: bool = ...,
    out: NDArray[FloatT],
) -> NDArray[FloatT]: ...
@overload
def to_stereo(  # type: ignore[overload-overlap]
    *,
    left: NDArray[np.float32] | None,
    right: NDArray[np.float32] | None,
    downmix: bool = ...,
    pad: bool = ...,
    norm: bool = ...,
    out: None = ...,
) -> NDArray[np.float32]: ...
@overload
def to_stereo(
    *,
    left: NDArray[np.float64] | None,
    right: NDArray[np.float64] | None,
    downmix: bool = ...,
    pad: bool = ...,
    norm: bool = ...,
    out: None = ...,
) -> NDArray[np.float64]: ...
@overload
def to_stereo(
    *,
    left: np.ndarray | None,
    right: np.ndarray | None,
    downmix: bool = ...,
    pad: bool = ...,
    norm: bool = ...,
    out: np.ndarray | None = ...,
) -> np.ndarray: ...
@overload
def to_multi[FloatT: np.floating](
    *signals: np.ndarray,
    downmix: bool = ...,
    pad: bool = ...,
    norm: bool = ...,
    out: NDArray[FloatT],
) -> NDArray[FloatT]: ...
@overload
def to_multi[FloatT: np.floating](
    signal: NDArray[FloatT],
    /,
    *,
    downmix: bool = ...,
    pad: bool = ...,
    norm: bool = ...,
    out: None = ...,
) -> NDArray[FloatT]: ...
@overload
def to_multi(
    *signals: np.ndarray,
    downmix: bool = ...,
    pad: bool = ...,
    norm: bool = ...,
    out: np.ndarray | None = ...,
) -> np.ndarray: ...
def resample[FloatT: np.floating](
    y: NDArray[FloatT],
    *,
    orig_sr: float,
    target_sr: float,
    res_type: str = "soxr_hq",
    fix: bool = True,
    scale: bool = False,
    axis: int = -1,
    **kwargs: Any,
) -> NDArray[FloatT]: ...
def get_duration(
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    S: np.ndarray | None = None,
    n_fft: int = 2048,
    hop_length: int = 512,
    center: bool = True,
    path: str | os.PathLike[Any] | None = None,
) -> float: ...
def get_samplerate(path: str | int | sf.SoundFile | BinaryIO) -> float: ...
@overload
def autocorrelate(
    y: NDArray[np.float16] | NDArray[np.float32], *, max_size: int | None = ..., axis: int = ...
) -> NDArray[np.float32]: ...
@overload
def autocorrelate[ScalarT: np.inexact](
    y: NDArray[ScalarT], *, max_size: int | None = ..., axis: int = ...
) -> NDArray[ScalarT]: ...
@overload
def autocorrelate(y: NDArray[np.integer], *, max_size: int | None = ..., axis: int = ...) -> NDArray[np.float64]: ...
@overload
def autocorrelate(y: np.ndarray, *, max_size: int | None = ..., axis: int = ...) -> np.ndarray: ...
def lpc[FloatT: np.floating](y: NDArray[FloatT], *, order: int, axis: int = -1) -> NDArray[FloatT]: ...
def zero_crossings(
    y: np.ndarray,
    *,
    threshold: float = 1e-10,
    ref_magnitude: float | Callable | None = None,
    pad: bool = True,
    zero_pos: bool = True,
    axis: int = -1,
) -> NDArray[np.bool]: ...
def envelope[FloatT: np.floating](
    y: NDArray[FloatT],
    *,
    frame_length: int = 2048,
    hop_length: int = 512,
    kind: Literal["max", "min", "max_abs", "median", "percentile"] = "max",
    mode: Literal["reflect", "constant", "nearest", "mirror", "wrap"] = "reflect",
    center: bool = True,
    percentile: float = 100.0,
    axis: int = -1,
) -> NDArray[FloatT]: ...
def clicks(
    *,
    times: _SequenceLike[_FloatLike_co] | None = None,
    frames: _SequenceLike[_IntLike_co] | None = None,
    sr: float = 22050,
    hop_length: int = 512,
    click_freq: _FloatLike_co | str = 1000.0,
    click_duration: float = 0.1,
    click: np.ndarray | None = None,
    length: int | None = None,
) -> NDArray[np.float32]: ...
def tone(
    frequency: _FloatLike_co | str,
    *,
    sr: float = 22050,
    length: int | None = None,
    duration: float | None = None,
    phi: float | None = None,
    taper: bool = False,
) -> _Array1D[np.float64]: ...
def chirp(
    *,
    fmin: _FloatLike_co | str,
    fmax: _FloatLike_co | str,
    sr: float = 22050,
    length: int | None = None,
    duration: float | None = None,
    linear: bool = False,
    phi: float | None = None,
    weighting: str | None = None,
) -> _Array1D[np.float64]: ...
def shepard_tone(
    frequency: _FloatLike_co | str,
    *,
    sr: float = 22050,
    length: int | None = None,
    duration: float | None = None,
    weighting: str | None = "A",
    taper: bool = False,
) -> _Array1D[np.float64]: ...
def shepard_scale(
    frequency: _FloatLike_co | str,
    *,
    sr: float = 22050,
    length: int | None = None,
    duration: float | None = None,
    intervals: str | Collection[float] = "equal",
    n_steps: int = 12,
    bins_per_octave: int = 12,
    tuning: float = 0.0,
    weighting: str | None = "A",
) -> _Array1D[np.float64]: ...
def shepard_risset_glissando(
    frequency: _FloatLike_co | str,
    *,
    n_octaves: float = 1.0,
    sr: float = 22050,
    length: int | None = None,
    duration: float | None = None,
    weighting: str | None = "A",
) -> _Array1D[np.float64]: ...
@overload
def mu_compress(x: _FloatLike_co, *, mu: float = ..., quantize: Literal[True] = ...) -> np.int_: ...
@overload
def mu_compress(x: _FloatLike_co, *, mu: float = ..., quantize: Literal[False]) -> np.float64: ...
@overload
def mu_compress(x: _FloatLike_co, *, mu: float = ..., quantize: bool = ...) -> np.int_ | np.float64: ...
@overload
def mu_compress[FloatT: np.floating](
    x: NDArray[FloatT], *, mu: float = ..., quantize: Literal[True] = ...
) -> NDArray[np.int_]: ...
@overload
def mu_compress[FloatT: np.floating](
    x: NDArray[FloatT], *, mu: float = ..., quantize: Literal[False]
) -> NDArray[FloatT]: ...
@overload
def mu_compress[FloatT: np.floating](
    x: NDArray[FloatT], *, mu: float = ..., quantize: bool = ...
) -> NDArray[FloatT] | NDArray[np.int_]: ...
@overload
def mu_compress(x: np.ndarray, *, mu: float = ..., quantize: Literal[True] = ...) -> NDArray[np.int_]: ...
@overload
def mu_compress(x: np.ndarray, *, mu: float = ..., quantize: Literal[False]) -> NDArray[np.float64]: ...
@overload
def mu_compress(x: np.ndarray, *, mu: float = ..., quantize: bool = ...) -> np.ndarray: ...
@overload
def mu_expand[FloatT: np.floating](x: FloatT, *, mu: float = ..., quantize: bool = ...) -> FloatT: ...
@overload
def mu_expand(x: float | np.integer, *, mu: float = ..., quantize: bool = ...) -> np.float64: ...
@overload
def mu_expand[FloatT: np.floating](
    x: NDArray[FloatT], *, mu: float = ..., quantize: bool = ...
) -> NDArray[FloatT]: ...
@overload
def mu_expand(x: NDArray[np.integer], *, mu: float = ..., quantize: bool = ...) -> NDArray[np.float64]: ...
@overload
def mu_expand(x: np.ndarray, *, mu: float = ..., quantize: bool = ...) -> np.ndarray: ...
