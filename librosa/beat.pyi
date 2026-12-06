from typing import Literal, overload

import numpy as np
import numpy.typing as npt
import scipy.stats

__all__ = ["beat_track", "plp"]

type _BpmLike = float | np.floating | np.integer | npt.NDArray[np.floating]

@overload  # units="frames" | "samples", sparse=True (default)
def beat_track[BpmT: _BpmLike = float | npt.NDArray[np.float64]](
    *,
    y: npt.NDArray[np.floating] | None = None,
    sr: float = 22050,
    onset_envelope: npt.NDArray[np.floating] | None = None,
    hop_length: int = 512,
    start_bpm: float = 120.0,
    tightness: float = 100,
    trim: bool = True,
    bpm: BpmT | None = None,
    prior: scipy.stats.rv_continuous | None = None,
    units: Literal["frames", "samples"] = "frames",
    sparse: Literal[True] = True,
) -> tuple[BpmT, npt.NDArray[np.int_]]: ...
@overload  # units="time", sparse=True (default)
def beat_track[BpmT: _BpmLike = float | npt.NDArray[np.float64]](
    *,
    y: npt.NDArray[np.floating] | None = None,
    sr: float = 22050,
    onset_envelope: npt.NDArray[np.floating] | None = None,
    hop_length: int = 512,
    start_bpm: float = 120.0,
    tightness: float = 100,
    trim: bool = True,
    bpm: BpmT | None = None,
    prior: scipy.stats.rv_continuous | None = None,
    units: Literal["time"],
    sparse: Literal[True] = True,
) -> tuple[BpmT, npt.NDArray[np.float64]]: ...
@overload  # sparse=False
def beat_track[BpmT: _BpmLike = npt.NDArray[np.float64]](
    *,
    y: npt.NDArray[np.floating] | None = None,
    sr: float = 22050,
    onset_envelope: npt.NDArray[np.floating] | None = None,
    hop_length: int = 512,
    start_bpm: float = 120.0,
    tightness: float = 100,
    trim: bool = True,
    bpm: BpmT | None = None,
    prior: scipy.stats.rv_continuous | None = None,
    units: Literal["frames", "samples", "time"] = "frames",
    sparse: Literal[False],
) -> tuple[BpmT, npt.NDArray[np.bool]]: ...
@overload  # gradual fallback for dynamic sparse/units/bpm
def beat_track(
    *,
    y: npt.NDArray[np.floating] | None = None,
    sr: float = 22050,
    onset_envelope: npt.NDArray[np.floating] | None = None,
    hop_length: int = 512,
    start_bpm: float = 120.0,
    tightness: float = 100,
    trim: bool = True,
    bpm: _BpmLike | None = None,
    prior: scipy.stats.rv_continuous | None = None,
    units: str = "frames",
    sparse: bool = True,
) -> tuple[float | np.floating | np.integer | np.ndarray, np.ndarray]: ...
@overload
def plp[FloatT: np.floating](
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    onset_envelope: npt.NDArray[FloatT],
    hop_length: int = 512,
    win_length: int = 384,
    tempo_min: float | None = 30,
    tempo_max: float | None = 300,
    prior: scipy.stats.rv_continuous | None = None,
) -> npt.NDArray[FloatT]: ...
@overload
def plp[FloatT: np.floating](
    *,
    y: npt.NDArray[FloatT],
    sr: float = 22050,
    onset_envelope: None = None,
    hop_length: int = 512,
    win_length: int = 384,
    tempo_min: float | None = 30,
    tempo_max: float | None = 300,
    prior: scipy.stats.rv_continuous | None = None,
) -> npt.NDArray[FloatT]: ...
def __beat_tracker(
    onset_envelope: np.ndarray, bpm: np.ndarray, frame_rate: float, tightness: float, trim: bool
) -> npt.NDArray[np.bool]: ...
def __last_beat(cumscore): ...
