from collections.abc import Callable, Iterable
from typing import Literal, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._typing import _Array1D, _Array2D, _FloatLike_co, _InterpKind, _IntLike_co, _PadModeSTFT, _WindowSpec

__all__ = [
    "hpss",
    "harmonic",
    "percussive",
    "time_stretch",
    "pitch_shift",
    "remix",
    "trim",
    "split",
    "preemphasis",
    "deemphasis",
    "vibrato",
    "tremolo",
]

def hpss[FloatT: np.floating](
    y: NDArray[FloatT],
    *,
    kernel_size: _IntLike_co | tuple[_IntLike_co, _IntLike_co] | list[_IntLike_co] = 31,
    power: float = 2.0,
    mask: bool = False,
    margin: _FloatLike_co | tuple[_FloatLike_co, _FloatLike_co] | list[_FloatLike_co] = 1.0,
    n_fft: int = 2048,
    hop_length: int | None = None,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
) -> tuple[NDArray[FloatT], NDArray[FloatT]]: ...
def harmonic[FloatT: np.floating](
    y: NDArray[FloatT],
    *,
    kernel_size: _IntLike_co | tuple[_IntLike_co, _IntLike_co] | list[_IntLike_co] = 31,
    power: float = 2.0,
    mask: bool = False,
    margin: _FloatLike_co | tuple[_FloatLike_co, _FloatLike_co] | list[_FloatLike_co] = 1.0,
    n_fft: int = 2048,
    hop_length: int | None = None,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
) -> NDArray[FloatT]: ...
def percussive[FloatT: np.floating](
    y: NDArray[FloatT],
    *,
    kernel_size: _IntLike_co | tuple[_IntLike_co, _IntLike_co] | list[_IntLike_co] = 31,
    power: float = 2.0,
    mask: bool = False,
    margin: _FloatLike_co | tuple[_FloatLike_co, _FloatLike_co] | list[_FloatLike_co] = 1.0,
    n_fft: int = 2048,
    hop_length: int | None = None,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
) -> NDArray[FloatT]: ...
def time_stretch[FloatT: np.floating](
    y: NDArray[FloatT],
    *,
    rate: float,
    n_fft: int = 2048,
    hop_length: int | None = None,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
) -> NDArray[FloatT]: ...
def pitch_shift[FloatT: np.floating](
    y: NDArray[FloatT],
    *,
    sr: float,
    n_steps: float,
    bins_per_octave: int = 12,
    res_type: str = "soxr_hq",
    scale: bool = False,
    n_fft: int = 2048,
    hop_length: int | None = None,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
) -> NDArray[FloatT]: ...
def remix[ScalarT: np.generic](
    y: NDArray[ScalarT], intervals: Iterable[tuple[int, int]], *, align_zeros: bool = True
) -> NDArray[ScalarT]: ...
def trim[FloatT: np.floating](
    y: NDArray[FloatT],
    *,
    top_db: float = 60,
    ref: float | Callable = ...,
    frame_length: int = 2048,
    hop_length: int = 512,
    aggregate: Callable = ...,
) -> tuple[NDArray[FloatT], _Array1D[np.int_]]: ...
def split(
    y: np.ndarray,
    *,
    top_db: float = 60,
    ref: float | Callable = ...,
    frame_length: int = 2048,
    hop_length: int = 512,
    aggregate: Callable = ...,
) -> _Array2D[np.int_]: ...
@overload
def preemphasis[ScalarT: np.inexact](
    y: NDArray[ScalarT],
    *,
    coef: float = ...,
    zi: ArrayLike | None = ...,
    return_zf: Literal[False] = ...,
) -> NDArray[ScalarT]: ...
@overload
def preemphasis[ScalarT: np.inexact](
    y: NDArray[ScalarT],
    *,
    coef: float = ...,
    zi: ArrayLike | None = ...,
    return_zf: Literal[True],
) -> tuple[NDArray[ScalarT], NDArray[ScalarT]]: ...
@overload
def preemphasis[ScalarT: np.inexact](
    y: NDArray[ScalarT],
    *,
    coef: float = ...,
    zi: ArrayLike | None = ...,
    return_zf: bool = ...,
) -> NDArray[ScalarT] | tuple[NDArray[ScalarT], NDArray[ScalarT]]: ...
@overload
def deemphasis[ScalarT: np.inexact](
    y: NDArray[ScalarT],
    *,
    coef: float = ...,
    zi: ArrayLike | None = ...,
    return_zf: Literal[False] = ...,
) -> NDArray[ScalarT]: ...
@overload
def deemphasis[ScalarT: np.inexact](
    y: NDArray[ScalarT],
    *,
    coef: float = ...,
    zi: ArrayLike | None = ...,
    return_zf: Literal[True],
) -> tuple[NDArray[ScalarT], NDArray[ScalarT]]: ...
@overload
def deemphasis[ScalarT: np.inexact](
    y: NDArray[ScalarT],
    *,
    coef: float = ...,
    zi: ArrayLike | None = ...,
    return_zf: bool = ...,
) -> NDArray[ScalarT] | tuple[NDArray[ScalarT], NDArray[ScalarT]]: ...
def tremolo[FloatT: np.floating](
    y: NDArray[FloatT],
    *,
    sr: float,
    rate: float = 5.0,
    depth: float = 0.5,
    mode: Literal["sine", "triangle", "square"] = "sine",
    phase: float = 0.0,
) -> NDArray[FloatT]: ...
def vibrato[FloatT: np.floating](
    y: NDArray[FloatT],
    *,
    sr: float,
    rate: float = 5.0,
    depth: float = 0.5,
    mode: Literal["sine", "triangle"] = "sine",
    phase: float = 0.0,
    kind: _InterpKind = "linear",
    n_fft: int = 2048,
    hop_length: int | None = None,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
) -> NDArray[FloatT]: ...
