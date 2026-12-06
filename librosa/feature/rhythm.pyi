from collections.abc import Callable
from typing import Any, Literal, overload

import numpy as np
import numpy.typing as npt
import scipy

from .._typing import _InterpKind, _WindowSpec

__all__ = ["tempogram", "fourier_tempogram", "tempo", "tempogram_ratio", "metrogram", "hybrid_tempogram"]

# -- Rhythmic features -- #
@overload
def tempogram[FloatT: np.floating](
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    onset_envelope: npt.NDArray[FloatT],
    hop_length: int = 512,
    win_length: int = 384,
    center: bool = True,
    window: _WindowSpec = "hann",
    norm: float | None = ...,
) -> npt.NDArray[FloatT]: ...
@overload
def tempogram[FloatT: np.floating](
    *,
    y: npt.NDArray[FloatT],
    sr: float = 22050,
    onset_envelope: None = None,
    hop_length: int = 512,
    win_length: int = 384,
    center: bool = True,
    window: _WindowSpec = "hann",
    norm: float | None = ...,
) -> npt.NDArray[FloatT]: ...
@overload
def tempogram(
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    onset_envelope: np.ndarray | None = None,
    hop_length: int = 512,
    win_length: int = 384,
    center: bool = True,
    window: _WindowSpec = "hann",
    norm: float | None = ...,
) -> npt.NDArray[np.float64]: ...
@overload
def fourier_tempogram(  # type: ignore[overload-overlap]
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    onset_envelope: npt.NDArray[np.float32],
    hop_length: int = 512,
    win_length: int = 384,
    center: bool = True,
    window: _WindowSpec = "hann",
) -> npt.NDArray[np.complex64]: ...
@overload
def fourier_tempogram(
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    onset_envelope: npt.NDArray[np.float64],
    hop_length: int = 512,
    win_length: int = 384,
    center: bool = True,
    window: _WindowSpec = "hann",
) -> npt.NDArray[np.complex128]: ...
@overload
def fourier_tempogram(  # type: ignore[overload-overlap]
    *,
    y: npt.NDArray[np.float32],
    sr: float = 22050,
    onset_envelope: None = None,
    hop_length: int = 512,
    win_length: int = 384,
    center: bool = True,
    window: _WindowSpec = "hann",
) -> npt.NDArray[np.complex64]: ...
@overload
def fourier_tempogram(
    *,
    y: npt.NDArray[np.float64],
    sr: float = 22050,
    onset_envelope: None = None,
    hop_length: int = 512,
    win_length: int = 384,
    center: bool = True,
    window: _WindowSpec = "hann",
) -> npt.NDArray[np.complex128]: ...
@overload
def fourier_tempogram(
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    onset_envelope: np.ndarray | None = None,
    hop_length: int = 512,
    win_length: int = 384,
    center: bool = True,
    window: _WindowSpec = "hann",
) -> np.ndarray: ...
def tempo(
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    onset_envelope: np.ndarray | None = None,
    tg: np.ndarray | None = None,
    hop_length: int = 512,
    start_bpm: float = 120,
    std_bpm: float = 1.0,
    ac_size: float = 8.0,
    max_tempo: float | None = 320.0,
    aggregate: Callable[..., Any] | None = ...,
    prior: scipy.stats.rv_continuous | None = None,
) -> npt.NDArray[np.float64]: ...
@overload
def tempogram_ratio[ScalarT: np.inexact](
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    onset_envelope: np.ndarray | None = None,
    tg: npt.NDArray[ScalarT],
    bpm: np.ndarray | None = None,
    hop_length: int = 512,
    win_length: int = 384,
    start_bpm: float = 120,
    std_bpm: float = 1.0,
    max_tempo: float | None = 320.0,
    freqs: np.ndarray | None = None,
    factors: np.ndarray | None = None,
    aggregate: None = None,
    prior: scipy.stats.rv_continuous | None = None,
    center: bool = True,
    window: _WindowSpec = "hann",
    kind: _InterpKind = "linear",
    fill_value: float = 0,
    norm: float | None = ...,
) -> npt.NDArray[ScalarT]: ...
@overload
def tempogram_ratio[FloatT: np.floating](
    *,
    y: npt.NDArray[FloatT],
    sr: float = 22050,
    onset_envelope: np.ndarray | None = None,
    tg: None = None,
    bpm: np.ndarray | None = None,
    hop_length: int = 512,
    win_length: int = 384,
    start_bpm: float = 120,
    std_bpm: float = 1.0,
    max_tempo: float | None = 320.0,
    freqs: np.ndarray | None = None,
    factors: np.ndarray | None = None,
    aggregate: None = None,
    prior: scipy.stats.rv_continuous | None = None,
    center: bool = True,
    window: _WindowSpec = "hann",
    kind: _InterpKind = "linear",
    fill_value: float = 0,
    norm: float | None = ...,
) -> npt.NDArray[FloatT]: ...
@overload
def tempogram_ratio[FloatT: np.floating](
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    onset_envelope: npt.NDArray[FloatT],
    tg: None = None,
    bpm: np.ndarray | None = None,
    hop_length: int = 512,
    win_length: int = 384,
    start_bpm: float = 120,
    std_bpm: float = 1.0,
    max_tempo: float | None = 320.0,
    freqs: np.ndarray | None = None,
    factors: np.ndarray | None = None,
    aggregate: None = None,
    prior: scipy.stats.rv_continuous | None = None,
    center: bool = True,
    window: _WindowSpec = "hann",
    kind: _InterpKind = "linear",
    fill_value: float = 0,
    norm: float | None = ...,
) -> npt.NDArray[FloatT]: ...
@overload
def tempogram_ratio(
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    onset_envelope: np.ndarray | None = None,
    tg: npt.NDArray[np.integer] | None = None,
    bpm: np.ndarray | None = None,
    hop_length: int = 512,
    win_length: int = 384,
    start_bpm: float = 120,
    std_bpm: float = 1.0,
    max_tempo: float | None = 320.0,
    freqs: np.ndarray | None = None,
    factors: np.ndarray | None = None,
    aggregate: None = None,
    prior: scipy.stats.rv_continuous | None = None,
    center: bool = True,
    window: _WindowSpec = "hann",
    kind: _InterpKind = "linear",
    fill_value: float = 0,
    norm: float | None = ...,
) -> npt.NDArray[np.float64]: ...
@overload
def tempogram_ratio(
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    onset_envelope: np.ndarray | None = None,
    tg: np.ndarray | None = None,
    bpm: np.ndarray | None = None,
    hop_length: int = 512,
    win_length: int = 384,
    start_bpm: float = 120,
    std_bpm: float = 1.0,
    max_tempo: float | None = 320.0,
    freqs: np.ndarray | None = None,
    factors: np.ndarray | None = None,
    aggregate: Callable[..., Any] | None = None,
    prior: scipy.stats.rv_continuous | None = None,
    center: bool = True,
    window: _WindowSpec = "hann",
    kind: _InterpKind = "linear",
    fill_value: float = 0,
    norm: float | None = ...,
) -> np.ndarray: ...
@overload
def hybrid_tempogram[FloatT: np.floating](
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    onset_envelope: npt.NDArray[FloatT],
    hop_length: int = 512,
    win_length: int = 384,
    center: bool = True,
    window: _WindowSpec = "hann",
    kind: _InterpKind = "linear",
    fill_value: float | tuple[float, float] | Literal["extrapolate"] = 0.0,
    **kwargs: Any,
) -> npt.NDArray[FloatT]: ...
@overload
def hybrid_tempogram[FloatT: np.floating](
    *,
    y: npt.NDArray[FloatT],
    sr: float = 22050,
    onset_envelope: None = None,
    hop_length: int = 512,
    win_length: int = 384,
    center: bool = True,
    window: _WindowSpec = "hann",
    kind: _InterpKind = "linear",
    fill_value: float | tuple[float, float] | Literal["extrapolate"] = 0.0,
    **kwargs: Any,
) -> npt.NDArray[FloatT]: ...
@overload
def hybrid_tempogram(
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    onset_envelope: np.ndarray | None = None,
    hop_length: int = 512,
    win_length: int = 384,
    center: bool = True,
    window: _WindowSpec = "hann",
    kind: _InterpKind = "linear",
    fill_value: float | tuple[float, float] | Literal["extrapolate"] = 0.0,
    **kwargs: Any,
) -> npt.NDArray[np.float64]: ...
@overload
def metrogram[ScalarT: np.inexact](
    *,
    tg: npt.NDArray[ScalarT],
    freqs: np.ndarray,
    factors: np.ndarray | None = None,
    aggregate: Callable[..., Any] | None = ...,
    kind: _InterpKind = "linear",
    fill_value: float = 0,
) -> npt.NDArray[ScalarT]: ...
@overload
def metrogram(
    *,
    tg: npt.NDArray[np.integer],
    freqs: np.ndarray,
    factors: np.ndarray | None = None,
    aggregate: Callable[..., Any] | None = ...,
    kind: _InterpKind = "linear",
    fill_value: float = 0,
) -> npt.NDArray[np.float64]: ...
@overload
def metrogram(
    *,
    tg: np.ndarray,
    freqs: np.ndarray,
    factors: np.ndarray | None = None,
    aggregate: Callable[..., Any] | None = ...,
    kind: _InterpKind = "linear",
    fill_value: float = 0,
) -> np.ndarray: ...
