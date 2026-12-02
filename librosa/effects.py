#!/usr/bin/env python
"""
librosa.effects provides wrapper functions for time-series manipulation,
harmonic-percussive source separation, and standard audio effects.

It also provides some basic functions for trimming, splitting, or
splicing signals.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, overload

import numpy as np

from . import core, decompose, feature, util
from ._cache import cache
from .exceptions import (
    ParameterTypeError,
    ParameterValueError,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from typing import Literal

    from numpy.typing import ArrayLike, NDArray

    from ._typing import (
        _Array1D,
        _Array2D,
        _FloatLike_co,
        _InterpKind,
        _IntLike_co,
        _PadModeSTFT,
        _WindowSpec,
    )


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
) -> tuple[NDArray[FloatT], NDArray[FloatT]]:
    """Decompose an audio time series into harmonic and percussive components.

    This function automates the STFT->HPSS->ISTFT pipeline, and ensures that
    the output waveforms have equal length to the input waveform ``y``.

    Parameters
    ----------
    y : np.ndarray [shape=(..., n)]
        audio time series. Multi-channel is supported.

    kernel_size : int or tuple (kernel_harmonic, kernel_percussive)
        Kernel size(s) for the median filters.

        - If scalar, the same size is used for both harmonic and percussive.
        - If tuple, the first value specifies the width of the harmonic filter,
          and the second value specifies the width of the percussive filter.

    power : float > 0 [scalar]
        Exponent for the Wiener filter when constructing soft mask matrices.

    mask : bool
        Return the masking matrices instead of components.

    margin : float or tuple (margin_harmonic, margin_percussive)
        Margin size(s) for the masks.

        - If scalar, the same size is used for both harmonic and percussive.
        - If tuple, the first value specifies the margin of the harmonic mask,
          and the second value specifies the margin of the percussive mask.

    n_fft : int > 0 [scalar]
        Length of the windowed signal after padding with zeros.
        The number of rows in the STFT matrix is ``(1 + n_fft/2)``.

    hop_length : int or None
        Number of audio samples between adjacent STFT columns.
        If unspecified, defaults to ``win_length // 4``.

    win_length : int or None
        Each frame of audio is windowed by ``window`` of length ``win_length``
        and then padded with zeros to match ``n_fft``.
        If unspecified, defaults to ``win_length = n_fft``.

    window : str, tuple, number, function, or np.ndarray [shape=(n_fft,)]
        Window specification. See `scipy.signal.get_window` for supported values.

    center : bool
        If ``True``, the signal is padded so that frame ``t`` is centered
        at ``y[t * hop_length]``.

    pad_mode : str
        Padding mode used when ``center=True``.
        See `numpy.pad` for available modes.

    Returns
    -------
    y_harmonic : np.ndarray [shape=(..., n)]
        audio time series of the harmonic elements
    y_percussive : np.ndarray [shape=(..., n)]
        audio time series of the percussive elements

    See Also
    --------
    harmonic : Extract only the harmonic component
    percussive : Extract only the percussive component
    librosa.decompose.hpss : HPSS on spectrograms

    Examples
    --------
    >>> # Extract harmonic and percussive components
    >>> y, sr = librosa.loadx("choice")
    >>> y_harmonic, y_percussive = librosa.effects.hpss(y)

    >>> # Get a more isolated percussive component by widening its margin
    >>> y_harmonic, y_percussive = librosa.effects.hpss(y, margin=(1.0, 5.0))
    """
    # Compute the STFT matrix
    stft = core.stft(
        y,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=center,
        pad_mode=pad_mode,
    )

    # Decompose into harmonic and percussives
    stft_harm, stft_perc = decompose.hpss(stft, kernel_size=kernel_size, power=power, mask=mask, margin=margin)

    # Invert the STFTs.  Adjust length to match the input.
    y_harm = core.istft(
        stft_harm,
        dtype=y.dtype,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=center,
        length=y.shape[-1],
    )
    y_perc = core.istft(
        stft_perc,
        dtype=y.dtype,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=center,
        length=y.shape[-1],
    )

    return y_harm, y_perc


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
) -> NDArray[FloatT]:
    """Extract harmonic elements from an audio time-series.

    Parameters
    ----------
    y : np.ndarray [shape=(..., n)]
        audio time series. Multi-channel is supported.

    kernel_size : int or tuple (kernel_harmonic, kernel_percussive)
        Kernel size(s) for the median filters.

        - If scalar, the same size is used for both harmonic and percussive.
        - If tuple, the first value specifies the width of the harmonic filter,
          and the second value specifies the width of the percussive filter.

    power : float > 0 [scalar]
        Exponent for the Wiener filter when constructing soft mask matrices.

    mask : bool
        Return the masking matrices instead of components.

    margin : float or tuple (margin_harmonic, margin_percussive)
        Margin size(s) for the masks.

        - If scalar, the same size is used for both harmonic and percussive.
        - If tuple, the first value specifies the margin of the harmonic mask,
          and the second value specifies the margin of the percussive mask.

    n_fft : int > 0 [scalar]
        Length of the windowed signal after padding with zeros.
        The number of rows in the STFT matrix is ``(1 + n_fft/2)``.

    hop_length : int or None
        Number of audio samples between adjacent STFT columns.
        If unspecified, defaults to ``win_length // 4``.

    win_length : int or None
        Each frame of audio is windowed by ``window`` of length ``win_length``
        and then padded with zeros to match ``n_fft``.
        If unspecified, defaults to ``win_length = n_fft``.

    window : str, tuple, number, function, or np.ndarray [shape=(n_fft,)]
        Window specification. See `scipy.signal.get_window` for supported values.

    center : bool
        If ``True``, the signal is padded so that frame ``t`` is centered
        at ``y[t * hop_length]``.

    pad_mode : str
        Padding mode used when ``center=True``.
        See `numpy.pad` for available modes.

    Returns
    -------
    y_harmonic : np.ndarray [shape=(..., n)]
        audio time series of just the harmonic portion

    See Also
    --------
    hpss : Separate harmonic and percussive components
    percussive : Extract only the percussive component
    librosa.decompose.hpss : HPSS for spectrograms

    Examples
    --------
    >>> # Extract harmonic component
    >>> y, sr = librosa.loadx("choice")
    >>> y_harmonic = librosa.effects.harmonic(y)

    >>> # Use a margin > 1.0 for greater harmonic separation
    >>> y_harmonic = librosa.effects.harmonic(y, margin=3.0)
    """
    # Compute the STFT matrix
    stft = core.stft(
        y,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=center,
        pad_mode=pad_mode,
    )

    # Remove percussives
    stft_harm = decompose.hpss(stft, kernel_size=kernel_size, power=power, mask=mask, margin=margin)[0]

    # Invert the STFTs
    y_harm = core.istft(
        stft_harm,
        dtype=y.dtype,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=center,
        length=y.shape[-1],
    )

    return y_harm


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
) -> NDArray[FloatT]:
    """Extract percussive elements from an audio time-series.

    Parameters
    ----------
    y : np.ndarray [shape=(..., n)]
        audio time series. Multi-channel is supported.

    kernel_size : int or tuple (kernel_harmonic, kernel_percussive)
        Kernel size(s) for the median filters.

        - If scalar, the same size is used for both harmonic and percussive.
        - If tuple, the first value specifies the width of the harmonic filter,
          and the second value specifies the width of the percussive filter.

    power : float > 0 [scalar]
        Exponent for the Wiener filter when constructing soft mask matrices.

    mask : bool
        Return the masking matrices instead of components.

    margin : float or tuple (margin_harmonic, margin_percussive)
        Margin size(s) for the masks.

        - If scalar, the same size is used for both harmonic and percussive.
        - If tuple, the first value specifies the margin of the harmonic mask,
          and the second value specifies the margin of the percussive mask.

    n_fft : int > 0 [scalar]
        Length of the windowed signal after padding with zeros.
        The number of rows in the STFT matrix is ``(1 + n_fft/2)``.

    hop_length : int or None
        Number of audio samples between adjacent STFT columns.
        If unspecified, defaults to ``win_length // 4``.

    win_length : int or None
        Each frame of audio is windowed by ``window`` of length ``win_length``
        and then padded with zeros to match ``n_fft``.
        If unspecified, defaults to ``win_length = n_fft``.

    window : str, tuple, number, function, or np.ndarray [shape=(n_fft,)]
        Window specification. See `scipy.signal.get_window` for supported values.

    center : bool
        If ``True``, the signal is padded so that frame ``t`` is centered
        at ``y[t * hop_length]``.

    pad_mode : str
        Padding mode used when ``center=True``.
        See `numpy.pad` for available modes.

    Returns
    -------
    y_percussive : np.ndarray [shape=(..., n)]
        audio time series of just the percussive portion

    See Also
    --------
    hpss : Separate harmonic and percussive components
    harmonic : Extract only the harmonic component
    librosa.decompose.hpss : HPSS for spectrograms

    Examples
    --------
    >>> # Extract percussive component
    >>> y, sr = librosa.loadx("choice")
    >>> y_percussive = librosa.effects.percussive(y)

    >>> # Use a margin > 1.0 for greater percussive separation
    >>> y_percussive = librosa.effects.percussive(y, margin=3.0)
    """
    # Compute the STFT matrix
    stft = core.stft(
        y,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=center,
        pad_mode=pad_mode,
    )

    # Remove harmonics
    stft_perc = decompose.hpss(stft, kernel_size=kernel_size, power=power, mask=mask, margin=margin)[1]

    # Invert the STFT
    y_perc = core.istft(
        stft_perc,
        dtype=y.dtype,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=center,
        length=y.shape[-1],
    )

    return y_perc


@cache(level=30)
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
) -> NDArray[FloatT]:
    """Time-stretch an audio series by a fixed rate.

    Parameters
    ----------
    y : np.ndarray [shape=(..., n)]
        audio time series. Multi-channel is supported.
    rate : float > 0 [scalar]
        Stretch factor.  If ``rate > 1``, then the signal is sped up.
        If ``rate < 1``, then the signal is slowed down.

    n_fft : int > 0 [scalar]
        Length of the windowed signal after padding with zeros.
        The number of rows in the STFT matrix is ``(1 + n_fft/2)``.

    hop_length : int or None
        Number of audio samples between adjacent STFT columns.
        If unspecified, defaults to ``win_length // 4``.

    win_length : int or None
        Each frame of audio is windowed by ``window`` of length ``win_length``
        and then padded with zeros to match ``n_fft``.
        If unspecified, defaults to ``win_length = n_fft``.

    window : str, tuple, number, function, or np.ndarray [shape=(n_fft,)]
        Window specification. See `scipy.signal.get_window` for supported values.

    center : bool
        If ``True``, the signal is padded so that frame ``t`` is centered
        at ``y[t * hop_length]``.

    pad_mode : str
        Padding mode used when ``center=True``.
        See `numpy.pad` for available modes.

    Returns
    -------
    y_stretch : np.ndarray [shape=(..., round(n/rate))]
        audio time series stretched by the specified rate

    See Also
    --------
    pitch_shift :
        Pitch shifting
    librosa.phase_vocoder :
        Spectrogram phase vocoder
    pyrubberband.pyrb.time_stretch :
        High-quality time stretching using RubberBand

    Notes
    -----
    This function caches at level 30.

    Examples
    --------
    Compress to be twice as fast

    >>> y, sr = librosa.loadx("choice")
    >>> y_fast = librosa.effects.time_stretch(y, rate=2.0)

    Or half the original speed

    >>> y_slow = librosa.effects.time_stretch(y, rate=0.5)
    """
    if rate <= 0:
        raise ParameterValueError("rate must be a positive number")

    # Construct the short-term Fourier transform (STFT)
    stft = core.stft(
        y,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=center,
        pad_mode=pad_mode,
    )

    # Stretch by phase vocoding
    stft_stretch = core.phase_vocoder(stft, rate=rate)

    # Predict the length of y_stretch
    len_stretch = round(y.shape[-1] / rate)

    # Invert the STFT
    y_stretch = core.istft(
        stft_stretch,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=center,
        dtype=y.dtype,
        length=len_stretch,
    )

    return y_stretch


@cache(level=30)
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
) -> NDArray[FloatT]:
    """Shift the pitch of a waveform by ``n_steps`` steps.

    A step is equal to a semitone if ``bins_per_octave`` is set to 12.

    Parameters
    ----------
    y : np.ndarray [shape=(..., n)]
        audio time series. Multi-channel is supported.

    sr : number > 0 [scalar]
        audio sampling rate of ``y``

    n_steps : float [scalar]
        how many (fractional) steps to shift ``y``

    bins_per_octave : int > 0 [scalar]
        how many steps per octave

    res_type : str
        Resample type. By default, 'soxr_hq' is used.

        See `librosa.resample` for more information.

    scale : bool
        Scale the resampled signal so that ``y`` and ``y_hat`` have approximately
        equal total energy.

    n_fft : int > 0 [scalar]
        Length of the windowed signal after padding with zeros.
        The number of rows in the STFT matrix is ``(1 + n_fft/2)``.

    hop_length : int or None
        Number of audio samples between adjacent STFT columns.
        If unspecified, defaults to ``win_length // 4``.

    win_length : int or None
        Each frame of audio is windowed by ``window`` of length ``win_length``
        and then padded with zeros to match ``n_fft``.
        If unspecified, defaults to ``win_length = n_fft``.

    window : str, tuple, number, function, or np.ndarray [shape=(n_fft,)]
        Window specification. See `scipy.signal.get_window` for supported values.

    center : bool
        If ``True``, the signal is padded so that frame ``t`` is centered
        at ``y[t * hop_length]``.

    pad_mode : str
        Padding mode used when ``center=True``.
        See `numpy.pad` for available modes.

    Returns
    -------
    y_shift : np.ndarray [shape=(..., n)]
        The pitch-shifted audio time-series

    See Also
    --------
    time_stretch :
        Time stretching
    librosa.phase_vocoder :
        Spectrogram phase vocoder
    pyrubberband.pyrb.pitch_shift :
        High-quality pitch shifting using RubberBand

    Notes
    -----
    This function caches at level 30.

    Examples
    --------
    Shift up by a major third (four steps if ``bins_per_octave`` is 12)

    >>> y, sr = librosa.loadx("choice")
    >>> y_third = librosa.effects.pitch_shift(y, sr=sr, n_steps=4)

    Shift down by a tritone (six steps if ``bins_per_octave`` is 12)

    >>> y_tritone = librosa.effects.pitch_shift(y, sr=sr, n_steps=-6)

    Shift up by 3 quarter-tones

    >>> y_three_qt = librosa.effects.pitch_shift(
    ...     y, sr=sr, n_steps=3, bins_per_octave=24
    ... )
    """
    if not util.is_positive_int(bins_per_octave):
        raise ParameterValueError(f"bins_per_octave={bins_per_octave} must be a positive integer.")

    rate = 2.0 ** (-float(n_steps) / bins_per_octave)

    # Stretch in time, then resample
    y_shift = core.resample(
        time_stretch(
            y,
            rate=rate,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            center=center,
            pad_mode=pad_mode,
        ),
        orig_sr=float(sr) / rate,
        target_sr=sr,
        res_type=res_type,
        scale=scale,
    )

    # Crop to the same dimension as the input
    return util.fix_length(y_shift, size=y.shape[-1])


def remix[ScalarT: np.generic](
    y: NDArray[ScalarT], intervals: Iterable[tuple[int, int]], *, align_zeros: bool = True
) -> NDArray[ScalarT]:
    """Remix an audio signal by re-ordering time intervals.

    Parameters
    ----------
    y : np.ndarray [shape=(..., t)]
        Audio time series. Multi-channel is supported.
    intervals : iterable of tuples (start, end)
        An iterable (list-like or generator) where the ``i``th item
        ``intervals[i]`` indicates the start and end (in samples)
        of a slice of ``y``.
    align_zeros : bool
        If ``True``, interval boundaries are mapped to the closest
        zero-crossing in ``y``.  If ``y`` is stereo, zero-crossings
        are computed after converting to mono.

    Returns
    -------
    y_remix : np.ndarray [shape=(..., d)]
        ``y`` remixed in the order specified by ``intervals``

    Examples
    --------
    Load in the example track and reverse the beats

    >>> y, sr = librosa.loadx("choice")

    Compute beats

    >>> _, beat_frames = librosa.beat.beat_track(y=y, sr=sr, hop_length=512)

    Convert from frames to sample indices

    >>> beat_samples = librosa.frames_to_samples(beat_frames)

    Generate intervals from consecutive events

    >>> intervals = librosa.util.frame(beat_samples, frame_length=2, hop_length=1).T

    Reverse the beat intervals

    >>> y_out = librosa.effects.remix(y, intervals[::-1])
    """
    y_out = []

    if align_zeros:
        y_mono = core.to_mono(y)
        zeros = np.nonzero(core.zero_crossings(y_mono))[-1]
        # Force end-of-signal onto zeros
        zeros = np.append(zeros, [len(y_mono)])

    for interval in intervals:
        if align_zeros:
            interval = zeros[util.match_events(np.asarray(interval), zeros)]

        y_out.append(y[..., interval[0] : interval[1]])

    return np.concatenate(y_out, axis=-1)


def _signal_to_frame_nonsilent(
    y: np.ndarray,
    frame_length: int = 2048,
    hop_length: int = 512,
    top_db: float = 60,
    ref: Callable | float = np.max,
    aggregate: Callable = np.max,
) -> _Array1D[np.bool]:
    """Frame-wise non-silent indicator for audio input.

    This is a helper function for `trim` and `split`.

    Parameters
    ----------
    y : np.ndarray
        Audio signal, mono or stereo

    frame_length : int > 0
        The number of samples per frame

    hop_length : int > 0
        The number of samples between frames

    top_db : number
        The threshold (in decibels) below reference to consider as
        silence.
        You can also use a negative value for `top_db` to treat any value
        below `ref + |top_db|` as silent.  This will only make sense if
        `ref` is not `np.max`.

    ref : callable or float
        The reference amplitude

    aggregate : callable [default: np.max]
        Function to aggregate dB measurements across channels (if y.ndim > 1)

        Note: for multiple leading axes, this is performed using ``np.apply_over_axes``.

    Returns
    -------
    non_silent : np.ndarray, shape=(m,), dtype=bool
        Indicator of non-silent frames
    """
    # Compute the MSE for the signal
    mse = feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)

    # Convert to decibels and slice out the mse channel
    db: np.ndarray = core.amplitude_to_db(mse[..., 0, :], ref=ref, top_db=None)

    # Aggregate everything but the time dimension
    if db.ndim > 1:
        db = np.apply_over_axes(aggregate, db, range(db.ndim - 1))
        # Squeeze out leading singleton dimensions here
        # We always want to keep the trailing dimension though
        db = np.squeeze(db, axis=tuple(range(db.ndim - 1)))

    return db > -top_db


def trim[FloatT: np.floating](
    y: NDArray[FloatT],
    *,
    top_db: float = 60,
    ref: float | Callable = np.max,
    frame_length: int = 2048,
    hop_length: int = 512,
    aggregate: Callable = np.max,
) -> tuple[NDArray[FloatT], _Array1D[np.int_]]:
    """Trim leading and trailing silence from an audio signal.

    Silence is defined as segments of the audio signal that are `top_db`
    decibels (or more) quieter than a reference level, `ref`.
    By default, `ref` is set to the signal's maximum RMS value.
    It's important to note that if the entire signal maintains a uniform
    RMS value, there will be no segments considered quieter than the maximum,
    leading to no trimming.
    This implies that a completely silent signal will remain untrimmed with the default `ref` setting.
    In these situations, an explicit value for `ref` (in decibels) should be used instead.

    Parameters
    ----------
    y : np.ndarray, shape=(..., n)
        Audio signal. Multi-channel is supported.
    top_db : number
        The threshold (in decibels) below reference to consider as
        silence.
        You can also use a negative value for `top_db` to treat any value
        below `ref + |top_db|` as silent.  This will only make sense if
        `ref` is not `np.max`.
    ref : number or callable
        The reference amplitude.  By default, it uses `np.max` and compares
        to the peak amplitude in the signal.
    frame_length : int > 0
        The number of samples per analysis frame
    hop_length : int > 0
        The number of samples between analysis frames
    aggregate : callable [default: np.max]
        Function to aggregate across channels (if y.ndim > 1)

    Returns
    -------
    y_trimmed : np.ndarray, shape=(..., m)
        The trimmed signal
    index : np.ndarray, shape=(2,)
        the interval of ``y`` corresponding to the non-silent region:
        ``y_trimmed = y[index[0]:index[1]]`` (for mono) or
        ``y_trimmed = y[:, index[0]:index[1]]`` (for stereo).

    Examples
    --------
    >>> # Load some audio
    >>> y, sr = librosa.loadx("choice")
    >>> # Trim the beginning and ending silence
    >>> yt, index = librosa.effects.trim(y)
    >>> # Print the durations
    >>> print(librosa.get_duration(y, sr=sr), librosa.get_duration(yt, sr=sr))
    25.025986394557822 25.007891156462584
    """
    non_silent = _signal_to_frame_nonsilent(
        y,
        frame_length=frame_length,
        hop_length=hop_length,
        ref=ref,
        top_db=top_db,
        aggregate=aggregate,
    )

    nonzero = np.flatnonzero(non_silent)

    if nonzero.size > 0:
        # Compute the start and end positions
        # End position goes one frame past the last non-zero
        start = int(core.frames_to_samples(nonzero[0], hop_length=hop_length))
        end = min(
            y.shape[-1],
            int(core.frames_to_samples(nonzero[-1] + 1, hop_length=hop_length)),
        )
    else:
        # The entire signal is trimmed here: nothing is above the threshold
        start, end = 0, 0

    # Slice the buffer and return the corresponding interval
    return y[..., start:end], np.asarray([start, end])


def split(
    y: np.ndarray,
    *,
    top_db: float = 60,
    ref: float | Callable = np.max,
    frame_length: int = 2048,
    hop_length: int = 512,
    aggregate: Callable = np.max,
) -> _Array2D[np.int_]:
    """Split an audio signal into non-silent intervals.

    Parameters
    ----------
    y : np.ndarray, shape=(..., n)
        An audio signal. Multi-channel is supported.
    top_db : number > 0
        The threshold (in decibels) below reference to consider as
        silence
    ref : number or callable
        The reference amplitude.  By default, it uses `np.max` and compares
        to the peak amplitude in the signal.
    frame_length : int > 0
        The number of samples per analysis frame
    hop_length : int > 0
        The number of samples between analysis frames
    aggregate : callable [default: np.max]
        Function to aggregate across channels (if y.ndim > 1)

    Returns
    -------
    intervals : np.ndarray, shape=(m, 2)
        ``intervals[i] == (start_i, end_i)`` are the start and end time
        (in samples) of non-silent interval ``i``.
    """
    non_silent = _signal_to_frame_nonsilent(
        y,
        frame_length=frame_length,
        hop_length=hop_length,
        ref=ref,
        top_db=top_db,
        aggregate=aggregate,
    )

    # Interval slicing, adapted from
    # https://stackoverflow.com/questions/2619413/efficiently-finding-the-interval-with-non-zeros-in-scipy-numpy-in-python
    # Find points where the sign flips
    edges = np.flatnonzero(np.diff(non_silent.astype(int)))

    # Pad back the sample lost in the diff
    edges = [edges + 1]

    # If the first frame had high energy, count it
    if non_silent[0]:
        edges.insert(0, np.array([0]))

    # Likewise for the last frame
    if non_silent[-1]:
        edges.append(np.array([len(non_silent)]))

    # Convert from frames to samples
    edges = core.frames_to_samples(np.concatenate(edges), hop_length=hop_length)

    # Clip to the signal duration
    edges = np.minimum(edges, y.shape[-1], out=edges)

    # Stack the results back as an ndarray
    edge_out: np.ndarray = edges.reshape((-1, 2))
    return edge_out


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
def preemphasis(
    y: np.ndarray,
    *,
    coef: float = 0.97,
    zi: ArrayLike | None = None,
    return_zf: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Pre-emphasize an audio signal with a first-order differencing filter:

        y[n] -> y[n] - coef * y[n-1]

    Parameters
    ----------
    y : np.ndarray [shape=(..., n)]
        Audio signal. Multi-channel is supported.

    coef : positive number
        Pre-emphasis coefficient.  Typical values of ``coef`` are between 0 and 1.

        At the limit ``coef=0``, the signal is unchanged.

        At ``coef=1``, the result is the first-order difference of the signal.

        The default (0.97) matches the pre-emphasis filter used in the HTK
        implementation of MFCCs [#]_.

        .. [#] https://htk.eng.cam.ac.uk/

    zi : number or np.ndarray [shape=(..., 1)], optional
        Initial filter state.  When making successive calls to non-overlapping
        frames, this can be set to the ``zf`` returned from the previous call.
        (See example below.)
        If an array is provided, it must be broadcastable to ``(*y.shape[:-1], 1)``.

        By default ``zi`` is initialized as ``2*y[0] - y[1]``.

    return_zf : bool
        If ``True``, return the final filter state.
        If ``False``, only return the pre-emphasized signal.

    Returns
    -------
    y_out : np.ndarray
        pre-emphasized signal
    zf : np.ndarray [shape=(..., 1)]
        if ``return_zf=True``, the final filter state is also returned

    Raises
    ------
    ParameterTypeError
        if ``y`` does not have a floating-point or complex dtype.
    ParameterValueError
        if ``zi`` is ``None`` and ``y.shape[-1] < 2``.

    See Also
    --------
    deemphasis

    Examples
    --------
    Apply a standard pre-emphasis filter

    >>> import matplotlib.pyplot as plt
    >>> y, sr = librosa.loadx("trumpet")
    >>> y_filt = librosa.effects.preemphasis(y)
    >>> # and plot the results for comparison
    >>> S_orig = librosa.amplitude_to_db(
    ...     np.abs(librosa.stft(y)), ref=np.max, top_db=None
    ... )
    >>> S_preemph = librosa.amplitude_to_db(
    ...     np.abs(librosa.stft(y_filt)), ref=np.max, top_db=None
    ... )
    >>> fig, ax = plt.subplots(nrows=2, sharex=True, sharey=True)
    >>> librosa.display.specshow(S_orig, y_axis="log", x_axis="time", ax=ax[0])
    >>> ax[0].set(title="Original signal")
    >>> ax[0].label_outer()
    >>> img = librosa.display.specshow(S_preemph, y_axis="log", x_axis="time", ax=ax[1])
    >>> ax[1].set(title="Pre-emphasized signal")
    >>> librosa.display.colorbar_db(img, ax=ax)

    Apply pre-emphasis in pieces for block streaming.  Note that the second block
    initializes ``zi`` with the final state ``zf`` returned by the first call.

    >>> y_filt_1, zf = librosa.effects.preemphasis(y[:1000], return_zf=True)
    >>> y_filt_2, zf = librosa.effects.preemphasis(y[1000:], zi=zf, return_zf=True)
    >>> np.allclose(y_filt, np.concatenate([y_filt_1, y_filt_2]))
    True
    """
    if not np.issubdtype(y.dtype, np.inexact):
        raise ParameterTypeError(f"Audio data must be floating-point or complex, got dtype={y.dtype}")

    if zi is None:
        if y.shape[-1] < 2:
            raise ParameterValueError(
                f"Cannot extrapolate initial filter state zi from signal of length {y.shape[-1]}"
            )
        # Initialize the filter to implement linear extrapolation
        zi_arr = 2 * y[..., 0:1] - y[..., 1:2]
    else:
        zi_arr = np.asarray(zi, dtype=y.dtype)
        zi_arr = np.broadcast_to(zi_arr, (*y.shape[:-1], 1))

    coef_d = np.asarray(coef, dtype=y.dtype)

    y_out: np.ndarray
    z_f: np.ndarray
    if y.shape[-1] > 0:
        first = y[..., 0:1] + zi_arr
        if y.shape[-1] > 1:
            y_out = np.concat([first, y[..., 1:] - coef_d * y[..., :-1]], axis=-1)
        else:
            y_out = first
        z_f = -coef_d * y[..., -1:]
    else:
        y_out = np.zeros(y.shape, dtype=y.dtype)
        z_f = np.asarray(zi_arr, copy=True)

    if return_zf:
        return y_out, z_f

    return y_out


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
def deemphasis(
    y: np.ndarray,
    *,
    coef: float = 0.97,
    zi: ArrayLike | None = None,
    return_zf: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """De-emphasize an audio signal with the inverse operation of preemphasis():

    If y = preemphasis(x, coef=coef, zi=zi), the deemphasis is:

    >>> x[i] = y[i] + coef * x[i - 1]
    >>> x = deemphasis(y, coef=coef, zi=zi)

    Parameters
    ----------
    y : np.ndarray [shape=(..., n)]
        Audio signal. Multi-channel is supported.

    coef : positive number
        Pre-emphasis coefficient.  Typical values of ``coef`` are between 0 and 1.

        At the limit ``coef=0``, the signal is unchanged.

        At ``coef=1``, the result is the first-order difference of the signal.

        The default (0.97) matches the pre-emphasis filter used in the HTK
        implementation of MFCCs [#]_.

        .. [#] https://htk.eng.cam.ac.uk/

    zi : number
        Initial filter state. If inverting a previous preemphasis(), the same value should be used.

        By default ``zi`` is initialized as
        ``((2 - coef) * y[0] - y[1]) / (3 - coef)``. This
        value corresponds to the transformation of the default initialization of ``zi`` in ``preemphasis()``,
        ``2*x[0] - x[1]``.

    return_zf : bool
        If ``True``, return the final filter state.
        If ``False``, only return the pre-emphasized signal.

    Returns
    -------
    y_out : np.ndarray
        de-emphasized signal
    zf : number
        if ``return_zf=True``, the final filter state is also returned

    See Also
    --------
    preemphasis

    Examples
    --------
    Apply a standard pre-emphasis filter and invert it with de-emphasis

    >>> y, sr = librosa.loadx("trumpet")
    >>> y_filt = librosa.effects.preemphasis(y)
    >>> y_deemph = librosa.effects.deemphasis(y_filt)
    >>> np.allclose(y, y_deemph)
    True
    """
    b = np.array([1.0, -coef], dtype=y.dtype)
    a = np.array([1.0], dtype=y.dtype)

    y_out: np.ndarray
    zf: np.ndarray
    import scipy.signal

    if zi is None:
        # initialize with all zeros
        zi = np.zeros([*list(y.shape[:-1]), 1], dtype=y.dtype)
        y_out, zf = scipy.signal.lfilter(a, b, y, zi=zi)

        # factor in the linear extrapolation
        y_out -= ((2 - coef) * y[..., 0:1] - y[..., 1:2]) / (3 - coef) * (coef ** np.arange(y.shape[-1]))

    else:
        zi = np.atleast_1d(zi)
        y_out, zf = scipy.signal.lfilter(a, b, y, zi=zi.astype(y.dtype))

    if return_zf:
        return y_out, zf
    else:
        return y_out


def tremolo[FloatT: np.floating](
    y: NDArray[FloatT],
    *,
    sr: float,
    rate: float = 5.0,
    depth: float = 0.5,
    mode: Literal["sine", "triangle", "square"] = "sine",
    phase: float = 0.0,
) -> NDArray[FloatT]:
    """Apply tremolo (amplitude modulation) to an audio signal.

    Parameters
    ----------
    y : np.ndarray [shape=(..., n)]
        Audio time series. Multi-channel is supported.

    sr : number > 0 [scalar]
        Audio sampling rate of ``y``.

    rate : float > 0 [scalar]
        Modulation frequency in Hertz (Hz).
        Defaults to 5.0 Hz.

    depth : float in [0.0, 1.0]
        Modulation depth controlling the severity of amplitude variation.
        At 0.0, no modulation occurs. At 1.0, maximum amplitude drops to zero.

    mode : {'sine', 'triangle', 'square'}
        The LFO waveform type used for modulation:
        - 'sine' : Sinusoidal modulation
        - 'triangle' : Triangular modulation
        - 'square' : Square / pulse wave modulation

    phase : float
        Initial phase offset of the LFO in radians.

    Returns
    -------
    y_tremolo : np.ndarray [shape=(..., n)]
        The amplitude-modulated audio time series.

    See Also
    --------
    vibrato

    Examples
    --------
    Apply tremolo to a pure tone and plot the waveforms before and after.

    >>> import matplotlib.pyplot as plt
    >>> sr = 22050
    >>> y = librosa.tone(80, sr=sr, duration=0.25)
    >>> y_trem = librosa.effects.tremolo(y, sr=sr, rate=8.0, depth=0.7)
    >>> fig, ax = plt.subplots(nrows=2, sharex=True, sharey=True)
    >>> librosa.display.waveshow(y, sr=sr, ax=ax[0])
    >>> ax[0].set(title="Original tone")
    >>> librosa.display.waveshow(y_trem, sr=sr, ax=ax[1])
    >>> ax[1].set(title="Tremolo tone")
    """
    util.valid_audio(y)

    if sr <= 0:
        raise ParameterValueError("sr must be a positive number")
    if rate <= 0:
        raise ParameterValueError("rate must be a positive number")
    if not 0.0 <= depth <= 1.0:
        raise ParameterValueError("depth must be between 0.0 and 1.0")

    t = np.arange(y.shape[-1], dtype=np.float64) / float(sr)
    angle = 2.0 * np.pi * rate * t + phase

    lfo: np.ndarray
    if mode == "sine":
        lfo = 0.5 * (1.0 + np.sin(angle))
    elif mode == "triangle":
        import scipy.signal

        lfo = 0.5 * (1.0 + scipy.signal.sawtooth(angle, width=0.5))
    elif mode == "square":
        import scipy.signal

        lfo = 0.5 * (1.0 + scipy.signal.square(angle))
    else:
        raise ParameterValueError(f"Invalid mode='{mode}'. Must be 'sine', 'triangle', or 'square'.")

    modulation: np.ndarray = 1.0 - depth * (1.0 - lfo)
    y_out: np.ndarray = y * modulation
    return y_out.astype(y.dtype, copy=False)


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
) -> NDArray[FloatT]:
    """Apply vibrato (pitch modulation) to an audio signal.

    Parameters
    ----------
    y : np.ndarray [shape=(..., n)]
        Audio time series. Multi-channel is supported.

    sr : number > 0 [scalar]
        Audio sampling rate of ``y``.

    rate : float > 0 [scalar]
        Modulation frequency in Hertz (Hz).
        Defaults to 5.0 Hz.

    depth : float > 0 [scalar]
        Modulation depth in semitones (e.g. 0.5 corresponds to +-0.5 semitones deviation).

    mode : {'sine', 'triangle'}
        The LFO waveform shape used for frequency modulation:
        - 'sine' : Sinusoidal modulation
        - 'triangle' : Triangular modulation

    phase : float
        Initial phase offset of the LFO in radians.

    kind : str
        Specifies the type of interpolation used when re-aligning time warping.
        Passed to `scipy.interpolate.interp1d`. Defaults to "linear".

        .. deprecated:: 1.1.0
            ``kind='slinear'`` is deprecated and will be removed in version 2.0.0.
            Use ``kind='linear'`` instead.

    n_fft : int > 0 [scalar]
        Length of the windowed signal after padding with zeros.
        The number of rows in the STFT matrix is ``(1 + n_fft/2)``.

    hop_length : int or None
        Number of audio samples between adjacent STFT columns.
        If unspecified, defaults to ``win_length // 4``.

    win_length : int or None
        Each frame of audio is windowed by ``window`` of length ``win_length``
        and then padded with zeros to match ``n_fft``.
        If unspecified, defaults to ``win_length = n_fft``.

    window : str, tuple, number, function, or np.ndarray [shape=(n_fft,)]
        Window specification. See `scipy.signal.get_window` for supported values.

    center : bool
        If ``True``, the signal is padded so that frame ``t`` is centered
        at ``y[t * hop_length]``.

    pad_mode : str
        Padding mode used when ``center=True``.
        See `numpy.pad` for available modes.

    Returns
    -------
    y_vibrato : np.ndarray [shape=(..., n)]
        The pitch-modulated audio time series.

    See Also
    --------
    tremolo
    pitch_shift
    librosa.phase_vocoder

    Examples
    --------
    Apply vibrato to a pure tone and plot the spectrograms before and after.

    >>> import matplotlib.pyplot as plt
    >>> sr = 22050
    >>> y = librosa.tone(440, sr=sr, duration=2.0)
    >>> y_vib = librosa.effects.vibrato(y, sr=sr, rate=5.0, depth=1.0)
    >>> S_orig = librosa.stft(y)
    >>> S_vib = librosa.stft(y_vib)
    >>> fig, ax = plt.subplots(nrows=2, sharex=True, sharey=True)
    >>> librosa.display.specshow(
    ...     S_orig, sr=sr, vscale="dBFS", x_axis="time", y_axis="log", ax=ax[0]
    ... )
    >>> ax[0].set(title="Original tone spectrogram")
    >>> ax[0].label_outer()
    >>> librosa.display.specshow(
    ...     S_vib, sr=sr, vscale="dBFS", x_axis="time", y_axis="log", ax=ax[1]
    ... )
    >>> ax[1].set(title="Vibrato tone spectrogram")
    """
    util.valid_audio(y)

    if sr <= 0:
        raise ParameterValueError("sr must be a positive number")
    if rate <= 0:
        raise ParameterValueError("rate must be a positive number")
    if depth < 0:
        raise ParameterValueError("depth must be non-negative")
    if mode not in ("sine", "triangle"):
        raise ParameterValueError(f"Invalid mode='{mode}'. Must be 'sine' or 'triangle'.")

    if depth == 0.0:
        return y.copy()

    if win_length is None:
        win_length = n_fft

    if hop_length is None:
        hop_length = int(win_length // 4)

    # STFT frame-level modulation time-steps
    stft = core.stft(
        y,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=center,
        pad_mode=pad_mode,
    )
    n_frames = stft.shape[-1]
    if n_frames < 2:
        return y.copy()

    t_frames = np.arange(n_frames, dtype=np.float64) * hop_length / float(sr)
    angle = 2.0 * np.pi * rate * t_frames + phase

    if mode == "sine":
        lfo = np.sin(angle)
    else:  # mode == "triangle"
        import scipy.signal

        lfo = scipy.signal.sawtooth(angle, width=0.5)

    # Pitch factor alpha = 2^(semitones / 12)
    # Instantaneous time step size for phase vocoder is the pitch scaling factor
    time_steps = 2.0 ** (depth * lfo / 12.0)

    # Phase-vocoder stretch along the frame sequence
    time_steps_accumulated = np.cumsum(time_steps) - time_steps[0]
    t_out = time_steps_accumulated / time_steps_accumulated[-1] * (n_frames - 1)

    stft_vib = core.phase_vocoder(stft, t_out=t_out)

    y_vib = core.istft(
        stft_vib,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=center,
        dtype=y.dtype,
        length=y.shape[-1],
    )

    # Resample to compensate for the time-warping introduced by the phase vocoder
    # This restores the original timing while preserving the pitch modulation
    t_original = np.linspace(0, 1, y.shape[-1])
    t_warped = np.interp(t_original, np.linspace(0, 1, len(t_out)), t_out / (n_frames - 1))

    y_out = core.interp_time(
        y_vib,
        target_times=t_warped,
        times=t_original,
        kind=kind,
        fill_value="extrapolate",
    )

    return y_out.astype(y.dtype, copy=False)
