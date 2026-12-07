from collections.abc import Callable, Iterable, Sequence
from typing import Any, overload

import numpy as np
import numpy.typing as npt

from .._typing import (
    _Array1D,
    _DType,
    _FloatLike_co,
    _IntLike_co,
    _IterableLike,
    _Real,
    _ScalarOrSequence,
    _SequenceLike,
)

__all__ = [
    "frames_to_samples",
    "frames_to_time",
    "samples_to_frames",
    "samples_to_time",
    "time_to_samples",
    "time_to_frames",
    "blocks_to_samples",
    "blocks_to_frames",
    "blocks_to_time",
    "note_to_hz",
    "note_to_midi",
    "midi_to_hz",
    "midi_to_note",
    "hz_to_note",
    "hz_to_midi",
    "hz_to_mel",
    "hz_to_octs",
    "hz_to_fjs",
    "mel_to_hz",
    "octs_to_hz",
    "A4_to_tuning",
    "tuning_to_A4",
    "fft_frequencies",
    "cqt_frequencies",
    "mel_frequencies",
    "tempo_frequencies",
    "fourier_tempo_frequencies",
    "A_weighting",
    "B_weighting",
    "C_weighting",
    "D_weighting",
    "Z_weighting",
    "frequency_weighting",
    "multi_frequency_weighting",
    "samples_like",
    "times_like",
    "midi_to_svara_h",
    "midi_to_svara_c",
    "note_to_svara_h",
    "note_to_svara_c",
    "hz_to_svara_h",
    "hz_to_svara_c",
]

@overload
def frames_to_samples(frames: _IntLike_co, *, hop_length: int = 512, n_fft: int | None = None) -> np.int_: ...
@overload
def frames_to_samples(
    frames: _SequenceLike[_IntLike_co],
    *,
    hop_length: int = 512,
    n_fft: int | None = None,
) -> npt.NDArray[np.int_]: ...
@overload
def samples_to_frames(samples: _IntLike_co, *, hop_length: int = ..., n_fft: int | None = ...) -> np.int_: ...
@overload
def samples_to_frames(
    samples: _SequenceLike[_IntLike_co],
    *,
    hop_length: int = ...,
    n_fft: int | None = ...,
) -> npt.NDArray[np.int_]: ...
@overload
def frames_to_time(
    frames: _IntLike_co,
    *,
    sr: float = ...,
    hop_length: int = ...,
    n_fft: int | None = ...,
) -> np.float64: ...
@overload
def frames_to_time(
    frames: _SequenceLike[_IntLike_co],
    *,
    sr: float = ...,
    hop_length: int = ...,
    n_fft: int | None = ...,
) -> npt.NDArray[np.float64]: ...
@overload
def time_to_frames(
    times: _FloatLike_co,
    *,
    sr: float = ...,
    hop_length: int = ...,
    n_fft: int | None = ...,
) -> np.int_: ...
@overload
def time_to_frames(
    times: _SequenceLike[_FloatLike_co],
    *,
    sr: float = ...,
    hop_length: int = ...,
    n_fft: int | None = ...,
) -> npt.NDArray[np.int_]: ...
@overload
def time_to_samples(times: _FloatLike_co, *, sr: float = ...) -> np.int_: ...
@overload
def time_to_samples(times: _SequenceLike[_FloatLike_co], *, sr: float = ...) -> npt.NDArray[np.int_]: ...
@overload
def samples_to_time(samples: _IntLike_co, *, sr: float = ...) -> np.float64: ...
@overload
def samples_to_time(samples: _SequenceLike[_IntLike_co], *, sr: float = ...) -> npt.NDArray[np.float64]: ...
@overload
def blocks_to_frames[IntT: np.integer](blocks: IntT, *, block_length: int) -> IntT: ...
@overload
def blocks_to_frames(blocks: int, *, block_length: int) -> np.int_: ...
@overload
def blocks_to_frames[IntT: np.integer](
    blocks: npt.NDArray[IntT] | Sequence[IntT], *, block_length: int
) -> npt.NDArray[IntT]: ...
@overload
def blocks_to_frames(blocks: Sequence[int], *, block_length: int) -> npt.NDArray[np.int_]: ...
@overload
def blocks_to_frames(blocks: _SequenceLike[int | np.integer], *, block_length: int) -> np.ndarray: ...
@overload
def blocks_to_samples(blocks: int | np.integer, *, block_length: int, hop_length: int) -> np.int_: ...
@overload
def blocks_to_samples(
    blocks: _SequenceLike[int | np.integer], *, block_length: int, hop_length: int
) -> npt.NDArray[np.int_]: ...
@overload
def blocks_to_time(blocks: int | np.integer, *, block_length: int, hop_length: int, sr: float) -> np.float64: ...
@overload
def blocks_to_time(
    blocks: _SequenceLike[int | np.integer], *, block_length: int, hop_length: int, sr: float
) -> npt.NDArray[np.float64]: ...
@overload
def note_to_hz(note: str, *, round_midi: bool = ...) -> np.float64: ...
@overload
def note_to_hz(note: _IterableLike[str], *, round_midi: bool = ...) -> _Array1D[np.float64]: ...
@overload
def note_to_hz(note: Iterable[str], *, round_midi: bool = ...) -> np.float64 | _Array1D[np.float64]: ...
@overload
def note_to_midi(note: str, *, round_midi: bool = ...) -> float: ...
@overload
def note_to_midi(note: _IterableLike[str], *, round_midi: bool = ...) -> _Array1D[np.float64]: ...
@overload
def note_to_midi(note: Iterable[str], *, round_midi: bool = ...) -> float | _Array1D[np.float64]: ...
@overload
def midi_to_note(
    midi: _FloatLike_co,
    *,
    octave: bool = ...,
    cents: bool = ...,
    key: str = ...,
    unicode: bool = ...,
) -> str: ...
@overload
def midi_to_note(
    midi: _SequenceLike[_FloatLike_co],
    *,
    octave: bool = ...,
    cents: bool = ...,
    key: str = ...,
    unicode: bool = ...,
) -> npt.NDArray[np.str_]: ...
@overload
def midi_to_hz[FloatT: np.floating](notes: FloatT) -> FloatT: ...
@overload
def midi_to_hz(notes: float | np.integer) -> np.float64: ...
@overload
def midi_to_hz[FloatT: np.floating](notes: npt.NDArray[FloatT]) -> npt.NDArray[FloatT]: ...
@overload
def midi_to_hz(notes: Sequence[float | np.integer] | npt.NDArray[np.integer]) -> npt.NDArray[np.float64]: ...
@overload
def midi_to_hz(notes: _SequenceLike[_Real]) -> np.ndarray: ...
@overload
def hz_to_midi(frequencies: _FloatLike_co) -> np.float64: ...
@overload
def hz_to_midi(frequencies: _SequenceLike[_FloatLike_co]) -> npt.NDArray[np.float64]: ...
@overload
def hz_to_note(frequencies: _FloatLike_co, **kwargs: Any) -> str: ...
@overload
def hz_to_note(frequencies: _SequenceLike[_FloatLike_co], **kwargs: Any) -> npt.NDArray[np.str_]: ...
@overload
def hz_to_mel(frequencies: float | np.integer, *, htk: bool = ...) -> np.float64: ...
@overload
def hz_to_mel(frequencies: np.floating, *, htk: bool = ...) -> np.floating: ...
@overload
def hz_to_mel[FloatT: np.floating](frequencies: npt.NDArray[FloatT], *, htk: bool = ...) -> npt.NDArray[FloatT]: ...
@overload
def hz_to_mel(
    frequencies: Sequence[float | np.integer] | npt.NDArray[np.integer], *, htk: bool = ...
) -> npt.NDArray[np.float64]: ...
@overload
def hz_to_mel(frequencies: _SequenceLike[_Real], *, htk: bool = ...) -> np.ndarray: ...
@overload
def mel_to_hz(mels: float | np.integer, *, htk: bool = ...) -> np.float64: ...
@overload
def mel_to_hz(mels: np.floating, *, htk: bool = ...) -> np.floating: ...
@overload
def mel_to_hz[FloatT: np.floating](mels: npt.NDArray[FloatT], *, htk: bool = ...) -> npt.NDArray[FloatT]: ...
@overload
def mel_to_hz(
    mels: Sequence[float | np.integer] | npt.NDArray[np.integer], *, htk: bool = ...
) -> npt.NDArray[np.float64]: ...
@overload
def mel_to_hz(mels: _SequenceLike[_Real], *, htk: bool = ...) -> np.ndarray: ...
@overload
def hz_to_octs[FloatT: np.floating](
    frequencies: FloatT, *, tuning: float = ..., bins_per_octave: int = ...
) -> FloatT: ...
@overload
def hz_to_octs(frequencies: float | np.integer, *, tuning: float = ..., bins_per_octave: int = ...) -> np.float64: ...
@overload
def hz_to_octs[FloatT: np.floating](
    frequencies: npt.NDArray[FloatT],
    *,
    tuning: float = ...,
    bins_per_octave: int = ...,
) -> npt.NDArray[FloatT]: ...
@overload
def hz_to_octs(
    frequencies: Sequence[float | np.integer] | npt.NDArray[np.integer],
    *,
    tuning: float = ...,
    bins_per_octave: int = ...,
) -> npt.NDArray[np.float64]: ...
@overload
def hz_to_octs(
    frequencies: _SequenceLike[_Real],
    *,
    tuning: float = ...,
    bins_per_octave: int = ...,
) -> np.ndarray: ...
@overload
def octs_to_hz[FloatT: np.floating](octs: FloatT, *, tuning: float = ..., bins_per_octave: int = ...) -> FloatT: ...
@overload
def octs_to_hz(octs: float | np.integer, *, tuning: float = ..., bins_per_octave: int = ...) -> np.float64: ...
@overload
def octs_to_hz[FloatT: np.floating](
    octs: npt.NDArray[FloatT],
    *,
    tuning: float = ...,
    bins_per_octave: int = ...,
) -> npt.NDArray[FloatT]: ...
@overload
def octs_to_hz(
    octs: Sequence[float | np.integer] | npt.NDArray[np.integer],
    *,
    tuning: float = ...,
    bins_per_octave: int = ...,
) -> npt.NDArray[np.float64]: ...
@overload
def octs_to_hz(
    octs: _SequenceLike[_Real],
    *,
    tuning: float = ...,
    bins_per_octave: int = ...,
) -> np.ndarray: ...
@overload
def A4_to_tuning(A4: _FloatLike_co, *, bins_per_octave: int = ...) -> np.float64: ...
@overload
def A4_to_tuning(A4: _SequenceLike[_FloatLike_co], *, bins_per_octave: int = ...) -> npt.NDArray[np.float64]: ...
@overload
def tuning_to_A4[FloatT: np.floating](tuning: FloatT, *, bins_per_octave: int = ...) -> FloatT: ...
@overload
def tuning_to_A4(tuning: float | np.integer, *, bins_per_octave: int = ...) -> np.float64: ...
@overload
def tuning_to_A4[FloatT: np.floating](
    tuning: npt.NDArray[FloatT], *, bins_per_octave: int = ...
) -> npt.NDArray[FloatT]: ...
@overload
def tuning_to_A4(
    tuning: Sequence[float | np.integer] | npt.NDArray[np.integer], *, bins_per_octave: int = ...
) -> npt.NDArray[np.float64]: ...
@overload
def tuning_to_A4(tuning: _SequenceLike[_Real], *, bins_per_octave: int = ...) -> np.ndarray: ...
@overload
def fft_frequencies(
    *, sr: float = ..., n_fft: int = ..., dtype: _DType[np.float64] = ...
) -> npt.NDArray[np.float64]: ...
@overload
def fft_frequencies[FloatT: np.floating](
    *, sr: float = ..., n_fft: int = ..., dtype: _DType[FloatT]
) -> npt.NDArray[FloatT]: ...
@overload
def fft_frequencies(*, sr: float = ..., n_fft: int = ..., dtype: npt.DTypeLike) -> np.ndarray: ...
@overload
def cqt_frequencies(
    n_bins: int,
    *,
    fmin: _FloatLike_co | str,
    bins_per_octave: int = ...,
    tuning: float = ...,
    dtype: _DType[np.float64] = ...,
) -> npt.NDArray[np.float64]: ...
@overload
def cqt_frequencies[FloatT: np.floating](
    n_bins: int,
    *,
    fmin: _FloatLike_co | str,
    bins_per_octave: int = ...,
    tuning: float = ...,
    dtype: _DType[FloatT],
) -> npt.NDArray[FloatT]: ...
@overload
def cqt_frequencies(
    n_bins: int,
    *,
    fmin: _FloatLike_co | str,
    bins_per_octave: int = ...,
    tuning: float = ...,
    dtype: npt.DTypeLike,
) -> np.ndarray: ...
@overload
def mel_frequencies(
    n_mels: int = ...,
    *,
    fmin: _FloatLike_co | str = ...,
    fmax: _FloatLike_co | str = ...,
    htk: bool = ...,
    dtype: _DType[np.float64] = ...,
) -> npt.NDArray[np.float64]: ...
@overload
def mel_frequencies[FloatT: np.floating](
    n_mels: int = ...,
    *,
    fmin: _FloatLike_co | str = ...,
    fmax: _FloatLike_co | str = ...,
    htk: bool = ...,
    dtype: _DType[FloatT],
) -> npt.NDArray[FloatT]: ...
@overload
def mel_frequencies(
    n_mels: int = ...,
    *,
    fmin: _FloatLike_co | str = ...,
    fmax: _FloatLike_co | str = ...,
    htk: bool = ...,
    dtype: npt.DTypeLike,
) -> np.ndarray: ...
@overload
def tempo_frequencies(
    n_bins: int,
    *,
    hop_length: int = ...,
    sr: float = ...,
    dtype: _DType[np.float64] = ...,
) -> npt.NDArray[np.float64]: ...
@overload
def tempo_frequencies[FloatT: np.floating](
    n_bins: int,
    *,
    hop_length: int = ...,
    sr: float = ...,
    dtype: _DType[FloatT],
) -> npt.NDArray[FloatT]: ...
@overload
def tempo_frequencies(
    n_bins: int,
    *,
    hop_length: int = ...,
    sr: float = ...,
    dtype: npt.DTypeLike,
) -> np.ndarray: ...
@overload
def fourier_tempo_frequencies(
    *,
    sr: float = ...,
    win_length: int = ...,
    hop_length: int = ...,
    dtype: _DType[np.float64] = ...,
) -> npt.NDArray[np.float64]: ...
@overload
def fourier_tempo_frequencies[FloatT: np.floating](
    *,
    sr: float = ...,
    win_length: int = ...,
    hop_length: int = ...,
    dtype: _DType[FloatT],
) -> npt.NDArray[FloatT]: ...
@overload
def fourier_tempo_frequencies(
    *,
    sr: float = ...,
    win_length: int = ...,
    hop_length: int = ...,
    dtype: npt.DTypeLike,
) -> np.ndarray: ...
@overload
def A_weighting(frequencies: _FloatLike_co, *, min_db: float | None = ...) -> np.float64: ...
@overload
def A_weighting(
    frequencies: _SequenceLike[_FloatLike_co], *, min_db: float | None = ...
) -> npt.NDArray[np.float64]: ...
@overload
def B_weighting(frequencies: _FloatLike_co, *, min_db: float | None = ...) -> np.float64: ...
@overload
def B_weighting(
    frequencies: _SequenceLike[_FloatLike_co], *, min_db: float | None = ...
) -> npt.NDArray[np.float64]: ...
@overload
def C_weighting(frequencies: _FloatLike_co, *, min_db: float | None = ...) -> np.float64: ...
@overload
def C_weighting(
    frequencies: _SequenceLike[_FloatLike_co], *, min_db: float | None = ...
) -> npt.NDArray[np.float64]: ...
@overload
def D_weighting(frequencies: _FloatLike_co, *, min_db: float | None = ...) -> np.float64: ...
@overload
def D_weighting(
    frequencies: _SequenceLike[_FloatLike_co], *, min_db: float | None = ...
) -> npt.NDArray[np.float64]: ...
@overload
def Z_weighting(frequencies: _FloatLike_co, *, min_db: float | None = ...) -> np.float64: ...
@overload
def Z_weighting(
    frequencies: _SequenceLike[_FloatLike_co], *, min_db: float | None = ...
) -> npt.NDArray[np.float64]: ...
@overload
def frequency_weighting(frequencies: _FloatLike_co, *, kind: str = ..., **kwargs: Any) -> np.float64: ...
@overload
def frequency_weighting(
    frequencies: _SequenceLike[_FloatLike_co], *, kind: str = ..., **kwargs: Any
) -> npt.NDArray[np.float64]: ...
def multi_frequency_weighting(
    frequencies: _ScalarOrSequence[_FloatLike_co], *, kinds: Iterable[str] = "ZAC", **kwargs: Any
) -> npt.NDArray[np.float64]: ...
def times_like(
    X: np.ndarray | float, *, sr: float = 22050, hop_length: int = 512, n_fft: int | None = None, axis: int = -1
) -> npt.NDArray[np.float64]: ...
def samples_like(
    X: np.ndarray | float, *, hop_length: int = 512, n_fft: int | None = None, axis: int = -1
) -> npt.NDArray[np.int_]: ...
@overload
def midi_to_svara_h(
    midi: _FloatLike_co,
    *,
    Sa: _FloatLike_co,
    abbr: bool = ...,
    octave: bool = ...,
    unicode: bool = ...,
) -> str: ...
@overload
def midi_to_svara_h(
    midi: np.ndarray,
    *,
    Sa: _FloatLike_co,
    abbr: bool = ...,
    octave: bool = ...,
    unicode: bool = ...,
) -> npt.NDArray[np.str_]: ...
@overload
def hz_to_svara_h(
    frequencies: _FloatLike_co,
    *,
    Sa: _FloatLike_co,
    abbr: bool = ...,
    octave: bool = ...,
    unicode: bool = ...,
) -> str: ...
@overload
def hz_to_svara_h(
    frequencies: _SequenceLike[_FloatLike_co],
    *,
    Sa: _FloatLike_co,
    abbr: bool = ...,
    octave: bool = ...,
    unicode: bool = ...,
) -> npt.NDArray[np.str_]: ...
@overload
def note_to_svara_h(notes: str, *, Sa: str, abbr: bool = ..., octave: bool = ..., unicode: bool = ...) -> str: ...
@overload
def note_to_svara_h(
    notes: _IterableLike[str],
    *,
    Sa: str,
    abbr: bool = ...,
    octave: bool = ...,
    unicode: bool = ...,
) -> npt.NDArray[np.str_]: ...
@overload
def midi_to_svara_c(
    midi: _FloatLike_co,
    *,
    Sa: _FloatLike_co,
    mela: int | str,
    abbr: bool = ...,
    octave: bool = ...,
    unicode: bool = ...,
) -> str: ...
@overload
def midi_to_svara_c(
    midi: np.ndarray,
    *,
    Sa: _FloatLike_co,
    mela: int | str,
    abbr: bool = ...,
    octave: bool = ...,
    unicode: bool = ...,
) -> npt.NDArray[np.str_]: ...
@overload
def hz_to_svara_c(
    frequencies: float,
    *,
    Sa: float,
    mela: int | str,
    abbr: bool = ...,
    octave: bool = ...,
    unicode: bool = ...,
) -> str: ...
@overload
def hz_to_svara_c(
    frequencies: np.ndarray,
    *,
    Sa: float,
    mela: int | str,
    abbr: bool = ...,
    octave: bool = ...,
    unicode: bool = ...,
) -> npt.NDArray[np.str_]: ...
@overload
def note_to_svara_c(
    notes: str,
    *,
    Sa: str,
    mela: str | int,
    abbr: bool = ...,
    octave: bool = ...,
    unicode: bool = ...,
) -> str: ...
@overload
def note_to_svara_c(
    notes: _IterableLike[str],
    *,
    Sa: str,
    mela: str | int,
    abbr: bool = ...,
    octave: bool = ...,
    unicode: bool = ...,
) -> npt.NDArray[np.str_]: ...
@overload
def hz_to_fjs(
    frequencies: _FloatLike_co,
    *,
    fmin: _FloatLike_co | str | None = ...,
    unison: str | None = ...,
    unicode: bool = ...,
) -> str: ...
@overload
def hz_to_fjs(
    frequencies: _SequenceLike[_FloatLike_co],
    *,
    fmin: _FloatLike_co | str | None = ...,
    unison: str | None = ...,
    unicode: bool = ...,
) -> npt.NDArray[np.str_]: ...

WEIGHTING_FUNCTIONS: dict[str | None, Callable[..., np.floating | np.ndarray]]
