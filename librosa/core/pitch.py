#!/usr/bin/env python
"""Pitch-tracking and tuning estimation"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, overload

import numpy as np

from .. import sequence, util
from .._cache import cache
from ..exceptions import ParameterValueError
from . import audio, convert
from .spectrum import _spectrogram

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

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
) -> float:
    """Estimate the tuning of an audio time series or spectrogram input.

    Parameters
    ----------
    y : np.ndarray [shape=(..., n)] or None
        audio signal. Multi-channel is supported.
    sr : number > 0 [scalar]
        audio sampling rate of ``y``
    S : np.ndarray [shape=(..., d, t)] or None
        magnitude or power spectrogram
    n_fft : int > 0 [scalar] or None
        length of the FFT frame to use, if ``y`` is provided.
    resolution : float in `(0, 1)`
        Resolution of the tuning as a fraction of a bin.
        0.01 corresponds to measurements in cents.
    bins_per_octave : int > 0 [scalar]
        How many frequency bins per octave
    **kwargs : additional keyword arguments
        Additional arguments passed to `piptrack`

    Returns
    -------
    tuning: float in `[-0.5, 0.5)`
        estimated tuning deviation (fractions of a bin).

        Note that if multichannel input is provided, a single tuning estimate is provided spanning all
        channels.

    See Also
    --------
    piptrack : Pitch tracking by parabolic interpolation

    Examples
    --------
    With time-series input

    >>> y, sr = librosa.loadx("trumpet")
    >>> librosa.estimate_tuning(y=y, sr=sr)
    -0.08000000000000002

    In tenths of a cent

    >>> librosa.estimate_tuning(y=y, sr=sr, resolution=1e-3)
    -0.016000000000000014

    Using spectrogram input

    >>> S = np.abs(librosa.stft(y))
    >>> librosa.estimate_tuning(S=S, sr=sr)
    -0.08000000000000002

    Using pass-through arguments to `librosa.piptrack`

    >>> librosa.estimate_tuning(y=y, sr=sr, n_fft=8192, fmax="G#9")
    -0.08000000000000002
    """
    pitch, mag = piptrack(y=y, sr=sr, S=S, n_fft=n_fft, **kwargs)

    # Only count magnitude where frequency is > 0
    pitch_mask = pitch > 0

    if pitch_mask.any():
        threshold = np.median(mag[pitch_mask])
    else:
        threshold = 0.0

    return pitch_tuning(
        pitch[(mag >= threshold) & pitch_mask],
        resolution=resolution,
        bins_per_octave=bins_per_octave,
    )


def pitch_tuning(frequencies: ArrayLike, *, resolution: float = 0.01, bins_per_octave: int = 12) -> float:
    """Given a collection of pitches, estimate its tuning offset relative to A440=440.0Hz.

    Parameters
    ----------
    frequencies : array-like, float
        A collection of frequencies detected in the signal.
        See `piptrack`
    resolution : float in `(0, 1)`
        Resolution of the tuning as a fraction of a bin.
        0.01 corresponds to cents.
    bins_per_octave : int > 0 [scalar]
        How many frequency bins per octave

    Returns
    -------
    tuning: float in `[-0.5, 0.5)`
        estimated tuning deviation (fractions of a bin)

    See Also
    --------
    estimate_tuning : Estimating tuning from time-series or spectrogram input

    Examples
    --------
    >>> # Generate notes at +25 cents
    >>> freqs = librosa.cqt_frequencies(n_bins=24, fmin=55, tuning=0.25)
    >>> librosa.pitch_tuning(freqs)
    0.25

    >>> # Track frequencies from a real spectrogram
    >>> y, sr = librosa.loadx("trumpet")
    >>> freqs, times, mags = librosa.reassigned_spectrogram(y, sr=sr, fill_nan=True)
    >>> # Select out pitches with high energy
    >>> freqs = freqs[mags > np.median(mags)]
    >>> librosa.pitch_tuning(freqs)
    -0.07
    """
    frequencies = np.atleast_1d(frequencies)

    # Trim out any DC components
    frequencies = frequencies[frequencies > 0]

    if not np.any(frequencies):
        warnings.warn("Trying to estimate tuning from empty frequency set.", stacklevel=2)
        return 0.0

    # Compute the residual relative to the number of bins
    residual = np.mod(bins_per_octave * convert.hz_to_octs(frequencies), 1.0)

    # Are we on the wrong side of the semitone?
    # A residual of 0.95 is more likely to be a deviation of -0.05
    # from the next tone up.
    residual[residual >= 0.5] -= 1.0

    bins = np.linspace(-0.5, 0.5, int(np.ceil(1.0 / resolution)) + 1)

    counts, tuning = np.histogram(residual, bins)

    # return the histogram peak
    tuning_est: float = tuning[np.argmax(counts)]
    return tuning_est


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
@cache(level=30)
def piptrack(
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    S: np.ndarray | None = None,
    n_fft: int | None = 2048,
    hop_length: int | None = None,
    fmin: _FloatLike_co | str = 150.0,
    fmax: _FloatLike_co | str = 4000.0,
    threshold: float = 0.1,
    win_length: int | None = None,
    window: _WindowSpec = "hann",
    center: bool = True,
    pad_mode: _PadModeSTFT = "constant",
    ref: float | Callable | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pitch tracking on thresholded parabolically-interpolated STFT.

    This implementation uses the parabolic interpolation method described by [#]_.

    .. [#] https://ccrma.stanford.edu/~jos/sasp/Sinusoidal_Peak_Interpolation.html

    Parameters
    ----------
    y : np.ndarray [shape=(..., n)] or None
        audio signal. Multi-channel is supported..

    sr : number > 0 [scalar]
        audio sampling rate of ``y``

    S : np.ndarray [shape=(..., d, t)] or None
        magnitude or power spectrogram

    n_fft : int > 0 [scalar] or None
        length of the FFT frame to use, if ``y`` is provided.

    hop_length : int > 0 [scalar] or None
        number of samples to hop

    fmin : float > 0 [scalar] or str
        lower frequency cutoff (in Hz) or note name in SPN format (e.g., 'C2').

    fmax : float > 0 [scalar] or str
        upper frequency cutoff (in Hz) or note name in SPN format (e.g., 'C7').

    threshold : float in `(0, 1)`
        A bin in spectrum ``S`` is considered a pitch when it is greater than
        ``threshold * ref(S)``.

        By default, ``ref(S)`` is taken to be ``max(S, axis=0)`` (the maximum value in
        each column).

    win_length : int <= n_fft [scalar]
        Each frame of audio is windowed by ``window``.
        The window will be of length `win_length` and then padded
        with zeros to match ``n_fft``.

        If unspecified, defaults to ``win_length = n_fft``.

    window : str, tuple, number, function, or np.ndarray [shape=(n_fft,)]
        - a window specification (string, tuple, or number);
          see `scipy.signal.get_window`
        - a window function, such as `scipy.signal.windows.hann`
        - a vector or array of length ``n_fft``

        .. see also:: `filters.get_window`

    center : bool
        - If ``True``, the signal ``y`` is padded so that frame
          ``t`` is centered at ``y[t * hop_length]``.
        - If ``False``, then frame ``t`` begins at ``y[t * hop_length]``

    pad_mode : str
        If ``center=True``, the padding mode to use at the edges of the signal.
        By default, STFT uses zero-padding.

        See also: `np.pad`.

    ref : scalar or callable [default=np.max]
        If scalar, the reference value against which ``S`` is compared for determining
        pitches.

        If callable, the reference value is computed as ``ref(S, axis=0)``.

    Returns
    -------
    pitches, magnitudes : np.ndarray [shape=(..., d, t)]
        Where ``d`` is the subset of FFT bins within ``fmin`` and ``fmax``.

        ``pitches[..., f, t]`` contains instantaneous frequency at bin
        ``f``, time ``t``

        ``magnitudes[..., f, t]`` contains the corresponding magnitudes.

        Both ``pitches`` and ``magnitudes`` take value 0 at bins
        of non-maximal magnitude.

    Notes
    -----
    This function caches at level 30.

    One of ``S`` or ``y`` must be provided.
    If ``S`` is not given, it is computed from ``y`` using
    the default parameters of `librosa.stft`.

    Examples
    --------
    Computing pitches from a waveform input

    >>> y, sr = librosa.loadx("trumpet")
    >>> pitches, magnitudes = librosa.piptrack(y=y, sr=sr)

    Or from a spectrogram input

    >>> S = np.abs(librosa.stft(y))
    >>> pitches, magnitudes = librosa.piptrack(S=S, sr=sr)

    Or with an alternate reference value for pitch detection, where
    values above the mean spectral energy in each frame are counted as pitches

    >>> pitches, magnitudes = librosa.piptrack(S=S, sr=sr, threshold=1, ref=np.mean)
    """
    # Check that we received an audio time series or STFT
    S, n_fft = _spectrogram(
        y=y,
        S=S,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=center,
        pad_mode=pad_mode,
    )

    # Make sure we're dealing with magnitudes
    # ``np.abs(S)`` forces a full-size copy of ``S`` on every call.  For a
    # real, non-negative spectrogram (the common case, e.g. a magnitude or
    # power spectrogram) that copy is redundant, so only rectify when the
    # input is complex or actually contains negative values.
    if np.iscomplexobj(S) or S.min() < 0:
        S = np.abs(S)

    # Truncate to feasible region
    if fmin is None or fmax is None:
        raise ParameterValueError('both "fmin" and "fmax" must be provided')

    fmin = util._ensure_hz(fmin)
    fmax = util._ensure_hz(fmax)
    fmin = np.maximum(fmin, 0)
    fmax = np.minimum(fmax, float(sr) / 2)

    fft_freqs = convert.fft_frequencies(sr=sr, n_fft=n_fft)

    # Clip to the viable frequency range
    freq_mask = (fmin <= fft_freqs) & (fft_freqs < fmax)
    if not np.any(freq_mask):
        return np.zeros_like(S), np.zeros_like(S)

    freq_mask = util.expand_to(freq_mask, ndim=S.ndim, axes=-2)

    # Compute local maxima of S along the frequency axis
    peaks = util.localmax(S, axis=-2)
    peaks &= freq_mask
    idx_cand = np.nonzero(peaks)

    if len(idx_cand[0]) == 0:
        return np.zeros_like(S), np.zeros_like(S)

    # Compute the reference value for thresholding
    if ref is None:
        ref = np.max

    if callable(ref):
        ref_value = threshold * ref(S, axis=-2)
        # Reinsert the frequency axis here, in case the callable doesn't
        # support keepdims=True
        ref_value = np.expand_dims(ref_value, -2)
    else:
        ref_value = np.abs(ref)

    ref_bc = np.broadcast_to(ref_value, S.shape)
    keep = S[idx_cand] > ref_bc[idx_cand]
    if not np.any(keep):
        return np.zeros_like(S), np.zeros_like(S)

    idx = tuple(i[keep] for i in idx_cand)
    del peaks, idx_cand, ref_bc, keep

    # Parabolic interpolation evaluated only at peak locations
    k = idx[-2]
    idx_plus = list(idx)
    idx_plus[-2] = k + 1
    idx_plus = tuple(idx_plus)

    idx_minus = list(idx)
    idx_minus[-2] = k - 1
    idx_minus = tuple(idx_minus)

    val_center = S[idx]
    val_plus = S[idx_plus]
    val_minus = S[idx_minus]

    a = val_plus + val_minus - 2.0 * val_center
    b = 0.5 * (val_plus - val_minus)

    # Local parabolic shift: -b / a where |b| < |a|
    valid = np.abs(b) < np.abs(a)
    shift_peak = np.zeros_like(b)
    np.divide(-b, a, out=shift_peak, where=valid)

    dskew_peak = 0.5 * b * shift_peak

    # Pre-allocate output
    pitches = np.zeros_like(S)
    mags = np.zeros_like(S)

    # Store pitch and magnitude
    pitches[idx] = (k + shift_peak) * float(sr) / n_fft
    mags[idx] = val_center + dskew_peak

    return pitches, mags


def _cumulative_mean_normalized_difference(
    y_frames: np.ndarray,
    min_period: int,
    max_period: int,
) -> np.ndarray:
    """Cumulative mean normalized difference function (equation 8 in [#]_)

    .. [#] De Cheveigné, Alain, and Hideki Kawahara.
        "YIN, a fundamental frequency estimator for speech and music."
        The Journal of the Acoustical Society of America 111.4 (2002): 1917-1930.

    Parameters
    ----------
    y_frames : np.ndarray [shape=(frame_length, n_frames)]
        framed audio time series.
    min_period : int > 0 [scalar]
        minimum period.
    max_period : int > 0 [scalar]
        maximum period.

    Returns
    -------
    yin_frames : np.ndarray [shape=(max_period-min_period+1,n_frames)]
        Cumulative mean normalized difference function for each frame.
    """
    acf_frames = audio.autocorrelate(y_frames, max_size=max_period + 1, axis=-2)

    # Energy terms.
    yin_frames = np.square(y_frames)
    np.cumsum(yin_frames, out=yin_frames, axis=-2)

    # Difference function: d(k) = 2 * (ACF(0) - ACF(k)) - sum_{m=0}^{k-1} y(m)^2
    k = slice(1, max_period + 1)
    yin_frames[..., 0, :] = 0
    yin_frames[..., k, :] = 2 * (acf_frames[..., 0:1, :] - acf_frames[..., k, :]) - yin_frames[..., : k.stop - 1, :]

    # Cumulative mean normalized difference function.
    yin_numerator = yin_frames[..., min_period : max_period + 1, :]
    # broadcast this shape to have leading ones
    k_range = util.expand_to(np.r_[k], ndim=yin_frames.ndim, axes=-2)

    cumulative_mean = np.cumsum(yin_frames[..., k, :], axis=-2) / k_range
    yin_denominator = cumulative_mean[..., min_period - 1 : max_period, :]
    yin_frames = yin_numerator / (yin_denominator + util.tiny(yin_denominator))
    return np.asarray(yin_frames)


@cache(level=30)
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
) -> NDArray[np.float64]:
    """Fundamental frequency (F0) estimation using the YIN algorithm.

    YIN is an autocorrelation based method for fundamental frequency estimation [#]_.
    First, a normalized difference function is computed over short (overlapping) frames of audio.
    Next, the first minimum in the difference function below ``trough_threshold`` is selected as
    an estimate of the signal's period.
    Finally, the estimated period is refined using parabolic interpolation before converting
    into the corresponding frequency.

    .. [#] De Cheveigné, Alain, and Hideki Kawahara.
        "YIN, a fundamental frequency estimator for speech and music."
        The Journal of the Acoustical Society of America 111.4 (2002): 1917-1930.

    Parameters
    ----------
    y : np.ndarray [shape=(..., n)]
        audio time series. Multi-channel is supported..
    fmin : number > 0 [scalar] or str
        minimum frequency in Hertz, or note name in SPN format (e.g., 'C2').
        The recommended minimum is ``'C2'`` (~65 Hz)
        though lower values may be feasible.
    fmax : number > fmin, <= sr/2 [scalar] or str
        maximum frequency in Hertz, or note name in SPN format (e.g., 'C7').
        The recommended maximum is ``'C7'`` (~2093 Hz)
        though higher values may be feasible.
    sr : number > 0 [scalar]
        sampling rate of ``y`` in Hertz.
    frame_length : int > 0 [scalar]
        length of the frames in samples.
        By default, ``frame_length=2048`` corresponds to a time scale of about 93 ms at
        a sampling rate of 22050 Hz.
    hop_length : None or int > 0 [scalar]
        number of audio samples between adjacent YIN predictions.
        If ``None``, defaults to ``frame_length // 4``.
    trough_threshold : number > 0 [scalar]
        absolute threshold for peak estimation.
    center : bool
        If ``True``, the signal `y` is padded so that frame
        ``D[:, t]`` is centered at `y[t * hop_length]`.
        If ``False``, then ``D[:, t]`` begins at ``y[t * hop_length]``.
        Defaults to ``True``,  which simplifies the alignment of ``D`` onto a
        time grid by means of ``librosa.core.frames_to_samples``.
    pad_mode : str or function
        If ``center=True``, this argument is passed to ``np.pad`` for padding
        the edges of the signal ``y``. By default (``pad_mode="constant"``),
        ``y`` is padded on both sides with zeros.
        If ``center=False``,  this argument is ignored.
        .. see also:: `np.pad`

    Returns
    -------
    f0: np.ndarray [shape=(..., n_frames)]
        time series of fundamental frequencies in Hertz.

        If multi-channel input is provided, f0 curves are estimated separately for each channel.

    See Also
    --------
    librosa.pyin :
        Fundamental frequency (F0) estimation using probabilistic YIN (pYIN).

    Notes
    -----
    This function caches at level 30.

    Examples
    --------
    Computing a fundamental frequency (F0) curve from an audio input

    >>> y = librosa.chirp(fmin=440, fmax=880, duration=5.0, sr=22050)
    >>> librosa.yin(y, fmin=440, fmax=880, sr=22050)
    array([442.66354675, 441.95299983, 441.58010963, ...,
        871.161732  , 873.99001454, 877.04297681])
    """
    if fmin is None or fmax is None:
        raise ParameterValueError('both "fmin" and "fmax" must be provided')

    fmin = util._ensure_hz(fmin)
    fmax = util._ensure_hz(fmax)
    __check_yin_params(sr=sr, fmax=fmax, fmin=fmin, frame_length=frame_length)

    # Set the default hop if it is not already specified.
    if hop_length is None:
        hop_length = frame_length // 4

    # Check that audio is valid.
    util.valid_audio(y)

    # Pad the time series so that frames are centered
    if center:
        padding = [(0, 0)] * y.ndim
        padding[-1] = (frame_length // 2, frame_length // 2)
        y = np.pad(y, padding, mode=pad_mode)

    # Frame audio.
    y_frames = util.frame(y, frame_length=frame_length, hop_length=hop_length)

    # Calculate minimum and maximum periods
    min_period = int(np.floor(sr / fmax))
    max_period = min(int(np.ceil(sr / fmin)), frame_length - 1)

    # Calculate cumulative mean normalized difference function.
    yin_frames = _cumulative_mean_normalized_difference(y_frames, min_period, max_period)

    # Find local minima.
    is_trough = util.localmin(yin_frames, axis=-2)
    is_trough[..., 0, :] = yin_frames[..., 0, :] < yin_frames[..., 1, :]

    # Find minima below peak threshold.
    is_threshold_trough = np.logical_and(is_trough, yin_frames < trough_threshold)

    # Absolute threshold.
    # "The solution we propose is to set an absolute threshold and choose the
    # smallest value of tau that gives a minimum of d' deeper than
    # this threshold. If none is found, the global minimum is chosen instead."
    target_shape = list(yin_frames.shape)
    target_shape[-2] = 1

    global_min = np.argmin(yin_frames, axis=-2)
    yin_period = np.argmax(is_threshold_trough, axis=-2)

    global_min = global_min.reshape(target_shape)
    yin_period = yin_period.reshape(target_shape)

    no_trough_below_threshold = np.all(~is_threshold_trough, axis=-2, keepdims=True)
    yin_period[no_trough_below_threshold] = global_min[no_trough_below_threshold]

    # Refine peak by parabolic interpolation evaluated only at the chosen periods.
    n_periods = yin_frames.shape[-2]
    interior = (yin_period > 0) & (yin_period < n_periods - 1)
    p_safe = np.clip(yin_period, 1, n_periods - 2)

    v_center = np.take_along_axis(yin_frames, p_safe, axis=-2)
    v_plus = np.take_along_axis(yin_frames, p_safe + 1, axis=-2)
    v_minus = np.take_along_axis(yin_frames, p_safe - 1, axis=-2)

    a = v_plus + v_minus - 2.0 * v_center
    b = 0.5 * (v_plus - v_minus)

    valid = interior & (np.abs(b) < np.abs(a))
    shift = np.zeros_like(b)
    np.divide(-b, a, out=shift, where=valid)

    yin_period = (min_period + yin_period + shift)[..., 0, :]

    # Convert period to fundamental frequency.
    f0: np.ndarray = sr / yin_period
    return f0


@cache(level=30)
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
    fill_na: float | None = np.nan,
    center: bool = True,
    pad_mode: _PadMode = "constant",
    transition_min_prob: float | None = 1e-4,
) -> tuple[NDArray[np.float64], NDArray[np.bool], NDArray[np.float64]]:
    """Fundamental frequency (F0) estimation using probabilistic YIN (pYIN).

    pYIN [#]_ is a modificatin of the YIN algorithm [#]_ for fundamental frequency (F0) estimation.
    In the first step of pYIN, F0 candidates and their probabilities are computed using the YIN algorithm.
    In the second step, Viterbi decoding is used to estimate the most likely F0 sequence and voicing flags.

    .. [#] Mauch, Matthias, and Simon Dixon.
        "pYIN: A fundamental frequency estimator using probabilistic threshold distributions."
        2014 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP). IEEE, 2014.

    .. [#] De Cheveigné, Alain, and Hideki Kawahara.
        "YIN, a fundamental frequency estimator for speech and music."
        The Journal of the Acoustical Society of America 111.4 (2002): 1917-1930.

    Parameters
    ----------
    y : np.ndarray [shape=(..., n)]
        audio time series. Multi-channel is supported.
    fmin : number > 0 [scalar] or str
        minimum frequency in Hertz, or note name in SPN format (e.g., 'C2').
        The recommended minimum is ``'C2'`` (~65 Hz)
        though lower values may be feasible.
    fmax : number > fmin, <= sr/2 [scalar] or str
        maximum frequency in Hertz, or note name in SPN format (e.g., 'C7').
        The recommended maximum is ``'C7'`` (~2093 Hz)
        though higher values may be feasible.
    sr : number > 0 [scalar]
        sampling rate of ``y`` in Hertz.
    frame_length : int > 0 [scalar]
        length of the frames in samples.
        By default, ``frame_length=2048`` corresponds to a time scale of about 93 ms at
        a sampling rate of 22050 Hz.
    hop_length : None or int > 0 [scalar]
        number of audio samples between adjacent pYIN predictions.
        If ``None``, defaults to ``frame_length // 4``.
    n_thresholds : int > 0 [scalar]
        number of thresholds for peak estimation.
    beta_parameters : tuple
        shape parameters for the beta distribution prior over thresholds.
    boltzmann_parameter : number > 0 [scalar]
        shape parameter for the Boltzmann distribution prior over troughs.
        Larger values will assign more mass to smaller periods.
    resolution : float in `(0, 1)`
        Resolution of the pitch bins.
        0.01 corresponds to cents.
    max_transition_rate : float > 0
        maximum pitch transition rate in octaves per second.
    switch_prob : float in ``(0, 1)``
        probability of switching from voiced to unvoiced or vice versa.
    no_trough_prob : float in ``(0, 1)``
        maximum probability to add to global minimum if no trough is below threshold.
    fill_na : None, float, or ``np.nan``
        default value for unvoiced frames of ``f0``.
        If ``None``, the unvoiced frames will contain a best guess value.
    center : bool
        If ``True``, the signal ``y`` is padded so that frame
        ``D[:, t]`` is centered at ``y[t * hop_length]``.
        If ``False``, then ``D[:, t]`` begins at ``y[t * hop_length]``.
        Defaults to ``True``,  which simplifies the alignment of ``D`` onto a
        time grid by means of ``librosa.core.frames_to_samples``.
    pad_mode : str or function
        If ``center=True``, this argument is passed to ``np.pad`` for padding
        the edges of the signal ``y``. By default (``pad_mode="constant"``),
        ``y`` is padded on both sides with zeros.
        If ``center=False``,  this argument is ignored.
        .. see also:: `np.pad`
    transition_min_prob : None or float > 0
        If `None`, then Viterbi decoding considers all possible predecessor states
        for each time step, providing an exact inference.
        Otherwise, only transitions with probability at least `transition_min_prob`
        are considered.  This provides an approximate inference, but can
        significantly reduce computation time.

    Returns
    -------
    f0 : np.ndarray [shape=(..., n_frames)]
        time series of fundamental frequencies in Hertz.
    voiced_flag : np.ndarray [shape=(..., n_frames)]
        time series containing boolean flags indicating whether a frame is voiced or not.
    voiced_prob : np.ndarray [shape=(..., n_frames)]
        time series containing the probability that a frame is voiced.

        .. note:: If multi-channel input is provided, f0 and voicing are estimated
            separately for each channel.

    See Also
    --------
    librosa.yin :
        Fundamental frequency (F0) estimation using the YIN algorithm.

    Notes
    -----
    This function caches at level 30.

    Examples
    --------
    Computing a fundamental frequency (F0) curve from an audio input

    >>> y, sr = librosa.loadx("trumpet")
    >>> f0, voiced_flag, voiced_probs = librosa.pyin(y, sr=sr, fmin="C2", fmax="C7")
    >>> times = librosa.times_like(f0, sr=sr)

    Overlay F0 over a spectrogram

    >>> import matplotlib.pyplot as plt
    >>> D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
    >>> fig, ax = plt.subplots()
    >>> img = librosa.display.specshow(D, x_axis="time", y_axis="log", ax=ax)
    >>> ax.set(title="pYIN fundamental frequency estimation")
    >>> librosa.display.colorbar_db(img)
    >>> ax.plot(times, f0, label="f0", path_effects=librosa.display.highlight(ax=ax))
    >>> ax.legend(loc="upper right")
    """
    if fmin is None or fmax is None:
        raise ParameterValueError('both "fmin" and "fmax" must be provided')

    fmin = util._ensure_hz(fmin)
    fmax = util._ensure_hz(fmax)
    __check_yin_params(sr=sr, fmax=fmax, fmin=fmin, frame_length=frame_length)

    # Set the default hop if it is not already specified.
    if hop_length is None:
        hop_length = frame_length // 4

    # Check that audio is valid.
    util.valid_audio(y)

    # Pad the time series so that frames are centered
    if center:
        padding = [(0, 0) for _ in y.shape]
        padding[-1] = (frame_length // 2, frame_length // 2)
        y = np.pad(y, padding, mode=pad_mode)

    # Frame audio.
    y_frames = util.frame(y, frame_length=frame_length, hop_length=hop_length)

    # Calculate minimum and maximum periods
    min_period = int(np.floor(sr / fmax))
    max_period = min(int(np.ceil(sr / fmin)), frame_length - 1)

    # Calculate cumulative mean normalized difference function.
    yin_frames = _cumulative_mean_normalized_difference(y_frames, min_period, max_period)

    # Find Yin candidates and probabilities.
    # The implementation here follows the official pYIN software which
    # differs from the method described in the paper.
    # 1. Define the prior over the thresholds.
    import scipy.stats

    thresholds = np.linspace(0, 1, n_thresholds + 1)
    beta_cdf = scipy.stats.beta.cdf(thresholds, beta_parameters[0], beta_parameters[1])
    beta_probs = np.diff(beta_cdf)

    n_bins_per_semitone = int(np.ceil(1.0 / resolution))
    n_pitch_bins = int(np.floor(12 * n_bins_per_semitone * np.log2(fmax / fmin))) + 1

    def _helper(a):
        return __pyin_helper(
            a,
            sr,
            thresholds,
            boltzmann_parameter,
            beta_probs,
            no_trough_prob,
            min_period,
            fmin,
            n_pitch_bins,
            n_bins_per_semitone,
        )

    helper = np.vectorize(_helper, signature="(f,t)->(1,d,t),(j,t)")
    observation_probs, voiced_prob = helper(yin_frames)

    # Construct transition matrix.
    max_semitones_per_frame = round(max_transition_rate * 12 * hop_length / sr)
    transition_width = max_semitones_per_frame * n_bins_per_semitone + 1
    # Construct the within voicing transition probabilities
    transition = sequence.transition_local(n_pitch_bins, transition_width, window="triangle", wrap=False)

    # Include across voicing transition probabilities
    t_switch = sequence.transition_loop(2, 1 - switch_prob)
    transition = np.kron(t_switch, transition)

    p_init = np.ones(2 * n_pitch_bins) / (2 * n_pitch_bins)

    states = sequence.viterbi(observation_probs, transition, p_init=p_init, transition_min_prob=transition_min_prob)

    # Find f0 corresponding to each decoded pitch bin.
    freqs = fmin * 2 ** (np.arange(n_pitch_bins) / (12 * n_bins_per_semitone))
    f0 = freqs[states % n_pitch_bins]
    voiced_flag = states < n_pitch_bins

    if fill_na is not None:
        f0[~voiced_flag] = fill_na

    return f0[..., 0, :], voiced_flag[..., 0, :], voiced_prob[..., 0, :]


def __pyin_helper(
    yin_frames,
    sr,
    thresholds,
    boltzmann_parameter,
    beta_probs,
    no_trough_prob,
    min_period,
    fmin,
    n_pitch_bins,
    n_bins_per_semitone,
):
    yin_probs = np.zeros_like(yin_frames)

    for i, yin_frame in enumerate(yin_frames.T):
        # 2. For each frame find the troughs.
        is_trough = util.localmin(yin_frame)

        is_trough[0] = yin_frame[0] < yin_frame[1]
        (trough_index,) = np.nonzero(is_trough)

        if len(trough_index) == 0:
            continue

        # 3. Find the troughs below each threshold.
        # these are the local minima of the frame, could get them directly without the trough index
        trough_heights = yin_frame[trough_index]
        trough_thresholds = np.less.outer(trough_heights, thresholds[1:])

        # 4. Define the prior over the troughs.
        # Smaller periods are weighted more.
        trough_positions = np.cumsum(trough_thresholds, axis=0) - 1
        n_troughs = np.count_nonzero(trough_thresholds, axis=0)

        import scipy.stats

        trough_prior = scipy.stats.boltzmann.pmf(trough_positions, boltzmann_parameter, n_troughs)

        trough_prior[~trough_thresholds] = 0

        # 5. For each threshold add probability to global minimum if no trough is below threshold,
        # else add probability to each trough below threshold biased by prior.

        probs = trough_prior.dot(beta_probs)

        global_min = np.argmin(trough_heights)
        n_thresholds_below_min = np.count_nonzero(~trough_thresholds[global_min, :])
        probs[global_min] += no_trough_prob * np.sum(beta_probs[:n_thresholds_below_min])

        yin_probs[trough_index, i] = probs

    yin_period, frame_index = np.nonzero(yin_probs)

    # Refine peak by parabolic interpolation evaluated only at candidates.
    n_periods = yin_frames.shape[0]
    interior = (yin_period > 0) & (yin_period < n_periods - 1)
    p_safe = np.clip(yin_period, 1, n_periods - 2)

    v_center = yin_frames[p_safe, frame_index]
    v_plus = yin_frames[p_safe + 1, frame_index]
    v_minus = yin_frames[p_safe - 1, frame_index]

    a = v_plus + v_minus - 2.0 * v_center
    b = 0.5 * (v_plus - v_minus)

    valid = interior & (np.abs(b) < np.abs(a))
    shift = np.zeros_like(b)
    np.divide(-b, a, out=shift, where=valid)

    period_candidates = min_period + yin_period + shift
    f0_candidates = sr / period_candidates

    # Find pitch bin corresponding to each f0 candidate.
    bin_index = 12 * n_bins_per_semitone * np.log2(f0_candidates / fmin)
    bin_index = np.clip(np.round(bin_index), 0, n_pitch_bins).astype(int)

    # Observation probabilities.
    observation_probs = np.zeros((2 * n_pitch_bins, yin_frames.shape[1]))
    observation_probs[bin_index, frame_index] = yin_probs[yin_period, frame_index]

    voiced_prob = np.clip(np.sum(observation_probs[:n_pitch_bins, :], axis=0, keepdims=True), 0, 1)
    observation_probs[n_pitch_bins:, :] = (1 - voiced_prob) / n_pitch_bins

    return observation_probs[np.newaxis], voiced_prob


def __check_yin_params(*, sr: float, fmax: float, fmin: float, frame_length: int):
    """Check the feasibility of yin/pyin parameters against
    the following conditions:

    1. 0 < fmin < fmax <= sr/2
    2. sr / fmin < frame_length - 1: At least one period of fmin needs to fit into the frame.

    Give a warning if parameters violate:
    3. sr / fmin < frame_length / 2: Ideally, at least two periods of fmin should fit into the frame.
    """
    if fmax > sr / 2:
        raise ParameterValueError(f"fmax={fmax:.3f} cannot exceed Nyquist frequency {sr / 2}")
    if fmin >= fmax:
        raise ParameterValueError(f"fmin={fmin:.3f} must be less than fmax={fmax:.3f}")
    if fmin <= 0:
        raise ParameterValueError(f"fmin={fmin:.3f} must be strictly positive")

    if sr / fmin >= frame_length - 1:
        fmin_feasible = sr / (frame_length - 1)
        frame_length_feasible = int(np.ceil(sr / fmin) + 1)
        raise ParameterValueError(
            f"fmin={fmin:.3f} is too small for frame_length={frame_length} and sr={sr}. "
            f"Either increase to fmin={fmin_feasible:.3f} or frame_length={frame_length_feasible}"
        )

    if sr / fmin >= frame_length // 2:
        fmin_optimal = sr / (frame_length / 2)
        frame_length_optimal = int(np.ceil(sr / fmin) * 2 + 1)

        warnings.warn(
            f"With fmin={fmin:.3f}, sr={sr} and frame_length={frame_length}, less than two periods of fmin "
            f"fit into the frame, which can cause inaccurate pitch detection. "
            f"Consider increasing to fmin={fmin_optimal:.3f} or frame_length={frame_length_optimal}.",
            stacklevel=3,
        )
