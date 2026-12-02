#!/usr/bin/env python
"""Rhythmic feature extraction"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, overload

import numpy as np

from .. import util
from .._cache import cache
from ..core.audio import autocorrelate
from ..core.convert import fourier_tempo_frequencies, tempo_frequencies, time_to_frames
from ..core.harmonic import f0_harmonics, interp_harmonics
from ..core.spectrum import stft
from ..exceptions import (
    ParameterValueError,
)
from ..filters import get_window
from ..util._interp import _interp1d
from ..util.deprecation import _warn_interp_kind

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any, Literal

    import numpy.typing as npt
    import scipy

    from .._typing import _InterpKind, _WindowSpec


__all__ = [
    "tempogram",
    "fourier_tempogram",
    "tempo",
    "tempogram_ratio",
    "metrogram",
    "hybrid_tempogram",
]


# -- Rhythmic features -- #
@cache(level=30)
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
    norm: float | None = np.inf,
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
    norm: float | None = np.inf,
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
    norm: float | None = np.inf,
) -> npt.NDArray[np.float64]: ...
def tempogram(
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    onset_envelope: np.ndarray | None = None,
    hop_length: int = 512,
    win_length: int = 384,
    center: bool = True,
    window: _WindowSpec = "hann",
    norm: float | None = np.inf,
) -> np.ndarray:
    """Compute the tempogram: local autocorrelation of the onset strength envelope. [#]_

    .. [#] Grosche, Peter, Meinard Müller, and Frank Kurth.
        "Cyclic tempogram - A mid-level tempo representation for music signals."
        ICASSP, 2010.

    Parameters
    ----------
    y : np.ndarray [shape=(..., n)] or None
        Audio time series.  Multi-channel is supported.

    sr : number > 0 [scalar]
        sampling rate of ``y``

    onset_envelope : np.ndarray [shape=(..., n) or (..., m, n)] or None
        Optional pre-computed onset strength envelope as provided by
        `librosa.onset.onset_strength`.

        If multi-dimensional, tempograms are computed independently for each
        band (first dimension).

    hop_length : int > 0
        number of audio samples between successive onset measurements

    win_length : int > 0
        length of the onset autocorrelation window (in frames/onset measurements)
        The default settings (384) corresponds to ``384 * hop_length / sr ~= 8.9s``.

    center : bool
        If `True`, onset autocorrelation windows are centered.
        If `False`, windows are left-aligned.

    window : str, function, number, tuple, or np.ndarray [shape=(win_length,)]
        A window specification as in `stft`.

    norm : {np.inf, -np.inf, 0, float > 0, None}
        Normalization mode.  Set to `None` to disable normalization.

    Returns
    -------
    tempogram : np.ndarray [shape=(..., win_length, n)]
        Localized autocorrelation of the onset strength envelope.

        If given multi-band input (``onset_envelope.shape==(m,n)``) then
        ``tempogram[i]`` is the tempogram of ``onset_envelope[i]``.

    Raises
    ------
    ParameterError
        if neither ``y`` nor ``onset_envelope`` are provided

        if ``win_length < 1``

    See Also
    --------
    fourier_tempogram
    librosa.onset.onset_strength
    librosa.util.normalize
    librosa.stft

    Notes
    -----
    This function caches at level 30.

    Examples
    --------
    >>> # Compute local onset autocorrelation
    >>> y, sr = librosa.loadx("nutcracker", duration=30)
    >>> hop_length = 512
    >>> oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    >>> tempogram = librosa.feature.tempogram(
    ...     onset_envelope=oenv, sr=sr, hop_length=hop_length
    ... )
    >>> # Compute global onset autocorrelation
    >>> ac_global = librosa.autocorrelate(oenv, max_size=tempogram.shape[0])
    >>> ac_global = librosa.util.normalize(ac_global)
    >>> # Estimate the global tempo for display purposes
    >>> tempo = librosa.feature.tempo(
    ...     onset_envelope=oenv, sr=sr, hop_length=hop_length
    ... )[0]

    >>> import matplotlib.pyplot as plt
    >>> fig, ax = plt.subplots(nrows=4, figsize=(10, 10))
    >>> times = librosa.times_like(oenv, sr=sr, hop_length=hop_length)
    >>> ax[0].plot(times, oenv, label="Onset strength")
    >>> ax[0].label_outer()
    >>> ax[0].legend(frameon=True)
    >>> librosa.display.specshow(
    ...     tempogram,
    ...     sr=sr,
    ...     hop_length=hop_length,
    ...     x_axis="time",
    ...     y_axis="tempo",
    ...     cmap="magma",
    ...     ax=ax[1],
    ... )
    >>> hl = librosa.display.highlight(ax=ax[1], linewidth=4, color="w", alpha=0.75)
    >>> ax[1].axhline(
    ...     tempo,
    ...     path_effects=hl,
    ...     linewidth=2,
    ...     color="k",
    ...     linestyle="--",
    ...     label="Estimated tempo={:g}".format(tempo),
    ... )
    >>> ax[1].legend(loc="upper right")
    >>> ax[1].set(title="Tempogram")
    >>> x = np.linspace(
    ...     0, tempogram.shape[0] * float(hop_length) / sr, num=tempogram.shape[0]
    ... )
    >>> ax[2].plot(x, np.mean(tempogram, axis=1), label="Mean local autocorrelation")
    >>> ax[2].plot(x, ac_global, "--", alpha=0.75, label="Global autocorrelation")
    >>> ax[2].set(xlabel="Lag (seconds)")
    >>> ax[2].legend(frameon=True)
    >>> freqs = librosa.tempo_frequencies(
    ...     tempogram.shape[0], hop_length=hop_length, sr=sr
    ... )
    >>> ax[3].semilogx(
    ...     freqs[1:],
    ...     np.mean(tempogram[1:], axis=1),
    ...     label="Mean local autocorrelation",
    ...     base=2,
    ... )
    >>> ax[3].semilogx(
    ...     freqs[1:],
    ...     ac_global[1:],
    ...     "--",
    ...     alpha=0.75,
    ...     label="Global autocorrelation",
    ...     base=2,
    ... )
    >>> ax[3].axvline(
    ...     tempo,
    ...     color="black",
    ...     linestyle="--",
    ...     alpha=0.8,
    ...     label="Estimated tempo={:g}".format(tempo),
    ... )
    >>> ax[3].legend(frameon=True)
    >>> ax[3].set(xlabel="BPM")
    >>> ax[3].grid(True)
    """
    from ..onset import onset_strength

    if win_length < 1:
        raise ParameterValueError("win_length must be a positive integer")

    ac_window = get_window(window, win_length, fftbins=True)

    if onset_envelope is None:
        if y is None:
            raise ParameterValueError("Either y or onset_envelope must be provided")

        onset_envelope = onset_strength(y=y, sr=sr, hop_length=hop_length)

    # Center the autocorrelation windows
    n = onset_envelope.shape[-1]

    if center:
        padding = [(0, 0) for _ in onset_envelope.shape]
        padding[-1] = (int(win_length // 2),) * 2
        onset_envelope = np.pad(onset_envelope, padding, mode="linear_ramp", end_values=[0, 0])

    # Carve onset envelope into frames
    odf_frame = util.frame(onset_envelope, frame_length=win_length, hop_length=1)

    # Truncate to the length of the original signal
    if center:
        odf_frame = odf_frame[..., :n]

    # explicit broadcast of ac_window
    ac_window = util.expand_to(ac_window, ndim=odf_frame.ndim, axes=-2)
    # the analysis window is constructed in float64; match the onset envelope
    ac_window = ac_window.astype(odf_frame.dtype, copy=False)

    # Window, autocorrelate, and normalize
    return util.normalize(autocorrelate(odf_frame * ac_window, axis=-2), norm=norm, axis=-2)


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
@cache(level=30)
def fourier_tempogram(
    *,
    y: np.ndarray | None = None,
    sr: float = 22050,
    onset_envelope: np.ndarray | None = None,
    hop_length: int = 512,
    win_length: int = 384,
    center: bool = True,
    window: _WindowSpec = "hann",
) -> np.ndarray:
    """Compute the Fourier tempogram: the short-time Fourier transform of the onset strength envelope. [#]_

    .. [#] Grosche, Peter, Meinard Müller, and Frank Kurth.
        "Cyclic tempogram - A mid-level tempo representation for music signals."
        ICASSP, 2010.

    Parameters
    ----------
    y : np.ndarray [shape=(..., n)] or None
        Audio time series.  Multi-channel is supported.
    sr : number > 0 [scalar]
        sampling rate of ``y``
    onset_envelope : np.ndarray [shape=(..., n)] or None
        Optional pre-computed onset strength envelope as provided by
        ``librosa.onset.onset_strength``.
        Multi-channel is supported.
    hop_length : int > 0
        number of audio samples between successive onset measurements
    win_length : int > 0
        length of the onset window (in frames/onset measurements)
        The default settings (384) corresponds to ``384 * hop_length / sr ~= 8.9s``.
    center : bool
        If `True`, onset windows are centered.
        If `False`, windows are left-aligned.
    window : str, function, number, tuple, or np.ndarray [shape=(win_length,)]
        A window specification as in `stft`.

    Returns
    -------
    tempogram : np.ndarray [shape=(..., win_length // 2 + 1, n)]
        Complex short-time Fourier transform of the onset envelope.

    Raises
    ------
    ParameterError
        if neither ``y`` nor ``onset_envelope`` are provided

        if ``win_length < 1``

    See Also
    --------
    tempogram
    librosa.onset.onset_strength
    librosa.util.normalize
    librosa.stft

    Notes
    -----
    This function caches at level 30.

    Examples
    --------
    >>> # Compute local onset autocorrelation
    >>> y, sr = librosa.loadx("nutcracker")
    >>> hop_length = 512
    >>> oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    >>> tempogram = librosa.feature.fourier_tempogram(
    ...     onset_envelope=oenv, sr=sr, hop_length=hop_length
    ... )
    >>> # Compute the auto-correlation tempogram, unnormalized to make comparison easier
    >>> ac_tempogram = librosa.feature.tempogram(
    ...     onset_envelope=oenv, sr=sr, hop_length=hop_length, norm=None
    ... )

    >>> import matplotlib.pyplot as plt
    >>> fig, ax = plt.subplots(nrows=3, sharex=True)
    >>> ax[0].plot(librosa.times_like(oenv), oenv, label="Onset strength")
    >>> ax[0].legend(frameon=True)
    >>> ax[0].label_outer()
    >>> librosa.display.specshow(np.abs(tempogram), sr=sr, hop_length=hop_length,
    >>>                          x_axis='time', y_axis='fourier_tempo', cmap='magma',
    ...                          ax=ax[1])
    >>> ax[1].set(title="Fourier tempogram")
    >>> ax[1].label_outer()
    >>> librosa.display.specshow(ac_tempogram, sr=sr, hop_length=hop_length,
    >>>                          x_axis='time', y_axis='tempo', cmap='magma',
    ...                          ax=ax[2])
    >>> ax[2].set(title="Autocorrelation tempogram")
    """
    from ..onset import onset_strength

    if win_length < 1:
        raise ParameterValueError("win_length must be a positive integer")

    if onset_envelope is None:
        if y is None:
            raise ParameterValueError("Either y or onset_envelope must be provided")

        onset_envelope = onset_strength(y=y, sr=sr, hop_length=hop_length)

    # Generate the short-time Fourier transform
    return stft(onset_envelope, n_fft=win_length, hop_length=1, center=center, window=window)


@cache(level=30)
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
    aggregate: Callable[..., Any] | None = np.mean,
    prior: scipy.stats.rv_continuous | None = None,
) -> npt.NDArray[np.float64]:
    """Estimate the tempo (beats per minute)

    Parameters
    ----------
    y : np.ndarray [shape=(..., n)] or None
        audio time series. Multi-channel is supported.
    sr : number > 0 [scalar]
        sampling rate of the time series
    onset_envelope : np.ndarray [shape=(..., n)]
        pre-computed onset strength envelope
    tg : np.ndarray
        pre-computed tempogram.  If provided, then `y` and
        `onset_envelope` are ignored, and `win_length` is
        inferred from the shape of the tempogram.
    hop_length : int > 0 [scalar]
        hop length of the time series
    start_bpm : float [scalar]
        initial guess of the BPM
    std_bpm : float > 0 [scalar]
        standard deviation of tempo distribution
    ac_size : float > 0 [scalar]
        length (in seconds) of the auto-correlation window
    max_tempo : float > 0 [scalar, optional]
        If provided, only estimate tempo below this threshold
    aggregate : callable [optional]
        Aggregation function for estimating global tempo.
        If `None`, then tempo is estimated independently for each frame.
    prior : scipy.stats.rv_continuous [optional]
        A prior distribution over tempo (in beats per minute).
        By default, a pseudo-log-normal prior is used.
        If given, ``start_bpm`` and ``std_bpm`` will be ignored.

    Returns
    -------
    tempo : np.ndarray
        estimated tempo (beats per minute).
        If input is multi-channel, one tempo estimate per channel is provided.

    See Also
    --------
    librosa.onset.onset_strength
    librosa.feature.tempogram

    Notes
    -----
    This function caches at level 30.

    Examples
    --------
    >>> # Estimate a static tempo
    >>> y, sr = librosa.loadx("nutcracker", duration=30)
    >>> onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    >>> tempo = librosa.feature.tempo(onset_envelope=onset_env, sr=sr)
    >>> tempo
    array([143.555])

    >>> # Or a static tempo with a uniform prior instead
    >>> import scipy.stats
    >>> prior = scipy.stats.uniform(30, 300)  # uniform over 30-300 BPM
    >>> utempo = librosa.feature.tempo(onset_envelope=onset_env, sr=sr, prior=prior)
    >>> utempo
    array([161.499])

    >>> # Or a dynamic tempo
    >>> dtempo = librosa.feature.tempo(onset_envelope=onset_env, sr=sr, aggregate=None)
    >>> dtempo
    array([ 89.103,  89.103,  89.103, ..., 123.047, 123.047, 123.047])

    >>> # Dynamic tempo with a proper log-normal prior
    >>> prior_lognorm = scipy.stats.lognorm(loc=np.log(120), scale=120, s=1)
    >>> dtempo_lognorm = librosa.feature.tempo(
    ...     onset_envelope=onset_env, sr=sr, aggregate=None, prior=prior_lognorm
    ... )
    >>> dtempo_lognorm
    array([ 89.103,  89.103,  89.103, ..., 123.047, 123.047, 123.047])

    Plot the estimated tempo against the onset autocorrelation

    >>> import matplotlib.pyplot as plt
    >>> # Convert to scalar
    >>> tempo = tempo.item()
    >>> utempo = utempo.item()
    >>> # Compute 2-second windowed autocorrelation
    >>> hop_length = 512
    >>> ac = librosa.autocorrelate(onset_env, max_size=2 * sr // hop_length)
    >>> freqs = librosa.tempo_frequencies(len(ac), sr=sr, hop_length=hop_length)
    >>> # Plot on a BPM axis.  We skip the first (0-lag) bin.
    >>> fig, ax = plt.subplots()
    >>> ax.semilogx(
    ...     freqs[1:],
    ...     librosa.util.normalize(ac)[1:],
    ...     label="Onset autocorrelation",
    ...     base=2,
    ... )
    >>> ax.axvline(
    ...     tempo,
    ...     0,
    ...     1,
    ...     alpha=0.75,
    ...     linestyle="--",
    ...     color="r",
    ...     label="Tempo (default prior): {:.2f} BPM".format(tempo),
    ... )
    >>> ax.axvline(
    ...     utempo,
    ...     0,
    ...     1,
    ...     alpha=0.75,
    ...     linestyle=":",
    ...     color="g",
    ...     label="Tempo (uniform prior): {:.2f} BPM".format(utempo),
    ... )
    >>> ax.set(xlabel="Tempo (BPM)", title="Static tempo estimation")
    >>> ax.grid(True)
    >>> ax.legend()
    >>> plt.show()

    Plot dynamic tempo estimates over a tempogram

    >>> fig, ax = plt.subplots()
    >>> tg = librosa.feature.tempogram(
    ...     onset_envelope=onset_env, sr=sr, hop_length=hop_length
    ... )
    >>> librosa.display.specshow(tg, x_axis="time", y_axis="tempo", cmap="magma", ax=ax)
    >>> hl = librosa.display.highlight(ax=ax, alpha=0.85, linewidth=3, color="k")
    >>> ax.plot(
    ...     librosa.times_like(dtempo),
    ...     dtempo,
    ...     linewidth=2,
    ...     path_effects=hl,
    ...     label="Tempo estimate (default prior)",
    ... )
    >>> ax.plot(
    ...     librosa.times_like(dtempo_lognorm),
    ...     dtempo_lognorm,
    ...     color="C0",
    ...     linestyle="--",
    ...     linewidth=2,
    ...     path_effects=hl,
    ...     label="Tempo estimate (lognorm prior)",
    ... )
    >>> ax.set(title="Dynamic tempo estimation")
    >>> ax.legend()
    >>> plt.show()
    """
    if start_bpm <= 0:
        raise ParameterValueError("start_bpm must be strictly positive")

    if tg is None:
        win_length = time_to_frames(ac_size, sr=sr, hop_length=hop_length).item()

        tg = tempogram(
            y=y,
            sr=sr,
            onset_envelope=onset_envelope,
            hop_length=hop_length,
            win_length=win_length,
        )
    else:
        # Override window length by what's actually given
        win_length = tg.shape[-2]

    # Eventually, we want this to work for time-varying tempo
    if aggregate is not None:
        tg = aggregate(tg, axis=-1, keepdims=True)

    assert tg is not None

    # Get the BPM values for each bin, skipping the 0-lag bin
    bpms = tempo_frequencies(win_length, hop_length=hop_length, sr=sr)

    # Weight the autocorrelation by a log-normal distribution
    if prior is None:
        logprior = -0.5 * ((np.log2(bpms) - np.log2(start_bpm)) / std_bpm) ** 2
    else:
        logprior = prior.logpdf(bpms)

    # Kill everything above the max tempo
    if max_tempo is not None:
        max_idx = int(np.argmax(bpms < max_tempo))
        logprior[:max_idx] = -np.inf
    # explicit axis expansion
    logprior = util.expand_to(logprior, ndim=tg.ndim, axes=-2)

    # Get the maximum, weighted by the prior
    # Using log1p here for numerical stability
    best_period = np.argmax(np.log1p(1e6 * tg) + logprior, axis=-2)

    tempo_est: npt.NDArray[np.float64] = np.take(bpms, best_period)
    return tempo_est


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
    norm: float | None = np.inf,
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
    norm: float | None = np.inf,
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
    norm: float | None = np.inf,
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
    norm: float | None = np.inf,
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
    norm: float | None = np.inf,
) -> np.ndarray: ...
@cache(level=40)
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
    norm: float | None = np.inf,
) -> np.ndarray:
    """Tempogram ratio features, also known as spectral rhythm patterns. [1]_

    This function summarizes the energy at metrically important multiples
    of the tempo.  For example, if the tempo corresponds to the quarter-note
    period, the tempogram ratio will measure the energy at the eighth note,
    sixteenth note, half note, whole note, etc. periods, as well as dotted
    and triplet ratios.

    By default, the multiplicative factors used here are as specified by
    [2]_.  If the estimated tempo corresponds to a quarter note, these factors
    will measure relative energy at the following metrical subdivisions:

    +-------+--------+------------------+
    | Index | Factor | Description      |
    +=======+========+==================+
    |     0 |    4   | Sixteenth note   |
    +-------+--------+------------------+
    |     1 |    8/3 | Dotted sixteenth |
    +-------+--------+------------------+
    |     2 |    3   | Eighth triplet   |
    +-------+--------+------------------+
    |     3 |    2   | Eighth note      |
    +-------+--------+------------------+
    |     4 |    4/3 | Dotted eighth    |
    +-------+--------+------------------+
    |     5 |    3/2 | Quarter triplet  |
    +-------+--------+------------------+
    |     6 |    1   | Quarter note     |
    +-------+--------+------------------+
    |     7 |    2/3 | Dotted quarter   |
    +-------+--------+------------------+
    |     8 |    3/4 | Half triplet     |
    +-------+--------+------------------+
    |     9 |    1/2 | Half note        |
    +-------+--------+------------------+
    |    10 |    1/3 | Dotted half note |
    +-------+--------+------------------+
    |    11 |    3/8 | Whole triplet    |
    +-------+--------+------------------+
    |    12 |    1/4 | Whole note       |
    +-------+--------+------------------+

    .. [1] Peeters, Geoffroy.
        "Rhythm Classification Using Spectral Rhythm Patterns."
        In ISMIR, pp. 644-647. 2005.

    .. [2] Prockup, Matthew, Andreas F. Ehmann, Fabien Gouyon, Erik M. Schmidt, and Youngmoo E. Kim.
        "Modeling musical rhythm at scale with the music genome project."
        In 2015 IEEE workshop on applications of signal processing to audio
        and acoustics (WASPAA), pp. 1-5. IEEE, 2015.

    Parameters
    ----------
    y : np.ndarray [shape=(..., n)] or None
        audio time series
    sr : number > 0 [scalar]
        sampling rate of the time series
    onset_envelope : np.ndarray [shape=(..., n)]
        pre-computed onset strength envelope
    tg : np.ndarray
        pre-computed tempogram.  If provided, then `y` and
        `onset_envelope` are ignored, and `win_length` is
        inferred from the shape of the tempogram.
    bpm : np.ndarray
        pre-computed tempo estimate.  This must be a per-frame
        estimate, and have dimension compatible with `tg`.
    hop_length : int > 0 [scalar]
        hop length of the time series
    win_length : int > 0 [scalar]
        window length of the autocorrelation window for tempogram
        calculation
    start_bpm : float [scalar]
        initial guess of the BPM if `bpm` is not provided
    std_bpm : float > 0 [scalar]
        standard deviation of tempo distribution
    max_tempo : float > 0 [scalar, optional]
        If provided, only estimate tempo below this threshold
    freqs : np.ndarray
        Frequencies (in BPM) of the tempogram axis.
    factors : np.ndarray
        Multiples of the fundamental tempo (bpm) to estimate.
        If not provided, the factors are as specified above.
    aggregate : callable [optional]
        Aggregation function for estimating global tempogram ratio.
        If `None`, then ratios are estimated independently for each frame.
    prior : scipy.stats.rv_continuous [optional]
        A prior distribution over tempo (in beats per minute).
        By default, a pseudo-log-normal prior is used.
        If given, ``start_bpm`` and ``std_bpm`` will be ignored.
    center : bool
        If `True`, onset windows are centered.
        If `False`, windows are left-aligned.
    window : str, function, number, tuple, or np.ndarray [shape=(win_length,)]
        A window specification as in `stft`.
    kind : str
        Interpolation mode for measuring tempogram ratios

        .. deprecated:: 1.1.0
            ``kind='slinear'`` is deprecated and will be removed in version 2.0.0.
            Use ``kind='linear'`` instead.
    fill_value : float
        The value to fill when extrapolating beyond the observed
        frequency range.
    norm : {np.inf, -np.inf, 0, float > 0, None}
        Normalization mode.  Set to `None` to disable normalization.

    Returns
    -------
    tgr : np.ndarray
        The tempogram ratio for the specified factors.
        If `aggregate` is provided, the trailing time axis
        will be removed.
        If `aggregate` is not provided (default), ratios
        will be estimated for each frame.

    See Also
    --------
    tempogram
    tempo
    librosa.f0_harmonics
    librosa.tempo_frequencies

    Notes
    -----
    This function caches at level 40.

    Examples
    --------
    Compute tempogram ratio features using the default factors
    for a waltz (3/4 time)

    >>> import matplotlib.pyplot as plt
    >>> y, sr = librosa.loadx("sweetwaltz")
    >>> tempogram = librosa.feature.tempogram(y=y, sr=sr)
    >>> tgr = librosa.feature.tempogram_ratio(tg=tempogram, sr=sr)
    >>> fig, ax = plt.subplots(nrows=2, sharex=True)
    >>> librosa.display.specshow(tempogram, x_axis="time", y_axis="tempo", ax=ax[0])
    >>> librosa.display.specshow(tgr, x_axis="time", ax=ax[1])
    >>> ax[0].label_outer()
    >>> ax[0].set(title="Tempogram")
    >>> ax[1].set(title="Tempogram ratio")
    """
    # Get a tempogram and time-varying tempo estimate
    if tg is None:
        tg = tempogram(
            y=y,
            sr=sr,
            onset_envelope=onset_envelope,
            hop_length=hop_length,
            win_length=win_length,
            center=center,
            window=window,
            norm=norm,
        )

    if freqs is None:
        freqs = tempo_frequencies(sr=sr, n_bins=len(tg), hop_length=hop_length)

    # Estimate tempo per-frame, no aggregation yet
    if bpm is None:
        bpm = tempo(
            sr=sr,
            tg=tg,
            hop_length=hop_length,
            start_bpm=start_bpm,
            std_bpm=std_bpm,
            max_tempo=max_tempo,
            aggregate=None,
            prior=prior,
        )

    if factors is None:
        # metric multiples from Prockup'15
        factors = np.array([4, 8 / 3, 3, 2, 4 / 3, 3 / 2, 1, 2 / 3, 3 / 4, 1 / 2, 1 / 3, 3 / 8, 1 / 4])

    tgr = f0_harmonics(tg, freqs=freqs, f0=bpm, harmonics=factors, kind=kind, fill_value=fill_value)

    if aggregate is not None:
        return aggregate(tgr, axis=-1)  # type: ignore[no-any-return]

    return tgr


@cache(level=30)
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
) -> np.ndarray:
    """Compute a hybrid tempogram.

    This function computes a hybrid representation by combining the
    Fourier tempogram and autocorrelation tempogram. The tempograms are
    aligned onto a common frequency grid and merged using the geometric mean [1]_.

    .. [1] Peeters, Geoffroy. "Rhythm Classification Using Periodicities and the
           Beat-Histogram." Proceedings of the 6th International Conference on Music
           Information Retrieval (ISMIR). 2005.

    Parameters
    ----------
    y : np.ndarray [shape=(..., n)] or None
        Audio time series. Multi-channel is supported.
    sr : float > 0
        Sampling rate
    onset_envelope : np.ndarray [shape=(..., n)] or None
        Optional pre-computed onset strength envelope
    hop_length : int > 0
        Number of samples between frames
    win_length : int > 0
        Window length for analysis
    center : bool
        Whether to center the frames
    window : str, tuple, number, function, or np.ndarray [shape=(win_length,)]
        A window specification as supported by `scipy.signal.get_window`
        and `librosa.filters.get_window`.
    kind : str
        Interpolation mode for aligning autocorrelation lags to Fourier tempo
        frequencies. See `scipy.interpolate.interp1d`.

        .. deprecated:: 1.1.0
            ``kind='slinear'`` is deprecated and will be removed in version 2.0.0.
            Use ``kind='linear'`` instead.
    fill_value : float, tuple of float, or 'extrapolate'
        Fill value for out-of-bounds evaluation during interpolation.
    **kwargs : additional keyword arguments
        Additional keyword arguments passed to `scipy.interpolate.interp1d`.

        .. deprecated:: 1.1.0
            Passing arbitrary keyword arguments via ``**kwargs`` is deprecated
            and will be removed in version 2.0.0. Use the explicit ``kind`` and
            ``fill_value`` parameters instead.

    Returns
    -------
    hybrid : np.ndarray
        The hybrid tempogram combining both representations

    See Also
    --------
    tempogram
    fourier_tempogram

    Notes
    -----
    This function caches at level 30.

    Examples
    --------
    Compute local onset autocorrelation

    >>> y, sr = librosa.loadx("nutcracker")
    >>> hop_length = 512
    >>> oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)

    Compute the autocorrelation, Fourier, and hybrid tempograms

    >>> tempogram = librosa.feature.tempogram(
    ...     onset_envelope=oenv, sr=sr, hop_length=hop_length
    ... )
    >>> fourier_tempogram = librosa.feature.fourier_tempogram(
    ...     onset_envelope=oenv, sr=sr, hop_length=hop_length
    ... )
    >>> hybrid_tempogram = librosa.feature.hybrid_tempogram(
    ...     onset_envelope=oenv, sr=sr, hop_length=hop_length
    ... )

    Plot the results

    >>> import matplotlib.pyplot as plt
    >>> fig, ax = plt.subplots(nrows=3, sharex=True)
    >>> librosa.display.specshow(
    ...     tempogram, x_axis="time", y_axis="tempo", hop_length=hop_length, ax=ax[0]
    ... )
    >>> ax[0].set(title="Autocorrelation Tempogram")
    >>> ax[0].label_outer()
    >>> librosa.display.specshow(
    ...     np.abs(fourier_tempogram),
    ...     x_axis="time",
    ...     y_axis="fourier_tempo",
    ...     hop_length=hop_length,
    ...     ax=ax[1],
    ... )
    >>> ax[1].set(title="Fourier Tempogram")
    >>> ax[1].label_outer()
    >>> img = librosa.display.specshow(
    ...     hybrid_tempogram,
    ...     x_axis="time",
    ...     y_axis="fourier_tempo",
    ...     hop_length=hop_length,
    ...     ax=ax[2],
    ... )
    >>> ax[2].set(title="Hybrid Tempogram")
    >>> fig.colorbar(img, ax=ax)
    """
    _warn_interp_kind(kind, stacklevel=3)
    if kwargs:
        warnings.warn(
            "Passing arbitrary keyword arguments to scipy.interpolate.interp1d via "
            "hybrid_tempogram(**kwargs) is deprecated as of librosa version 1.1.0 and "
            "will be removed in version 2.0.0. Use the explicit 'kind' and 'fill_value' "
            "parameters instead.",
            category=FutureWarning,
            stacklevel=2,
        )

    # DEPRECATED: simplify to explicit kind/fill_value kwargs once hybrid_tempogram(**kwargs) is removed in 2.0.0.
    interp_kwargs_dict: dict[str, Any] = dict(kwargs)
    interp_kwargs_dict["kind"] = kind
    interp_kwargs_dict["fill_value"] = fill_value
    interp_kwargs_dict.setdefault("bounds_error", False)
    interp_kwargs_dict.setdefault("copy", False)
    interp_kwargs_dict.setdefault("axis", -2)

    # Calculate onset envelope once to avoid redundant STFT computations
    if onset_envelope is None:
        if y is None:
            raise ParameterValueError("Either y or onset_envelope must be provided")
        from ..onset import onset_strength

        onset_envelope = onset_strength(y=y, sr=sr, hop_length=hop_length)

    # 1. Compute Fourier tempogram
    tg_f = fourier_tempogram(
        y=y,
        sr=sr,
        onset_envelope=onset_envelope,
        hop_length=hop_length,
        win_length=win_length,
        center=center,
        window=window,
    )

    # Get Fourier tempogram frequencies
    freqs = fourier_tempo_frequencies(sr=sr, hop_length=hop_length, win_length=win_length, dtype=tg_f.real.dtype)

    # 2. Compute Autocorrelation tempogram
    tg_a = tempogram(
        y=y,
        sr=sr,
        onset_envelope=onset_envelope,
        hop_length=hop_length,
        win_length=win_length,
        center=center,
        window=window,
    )

    # Get autocorrelation tempogram frequencies (lags)
    lags = tempo_frequencies(tg_a.shape[-2], sr=sr, hop_length=hop_length, dtype=tg_a.real.dtype)

    # 3. Restrict to finite frequencies (drop 0-lag / infinite BPM)
    tg_a_finite = tg_a[..., 1:, :]
    lags_finite = lags[1:]

    # 4. Hybrid Interpolation
    tg_a_resampled = _interp1d(lags_finite, tg_a_finite, freqs, **interp_kwargs_dict)

    # 5. Shape Matching - align time frames
    n_frames_min = min(tg_f.shape[-1], tg_a_resampled.shape[-1])

    # 6. Merging (Geometric Mean)
    product = np.abs(tg_f[..., :n_frames_min]) * np.abs(tg_a_resampled[..., :n_frames_min])
    hybrid = np.sqrt(np.maximum(0, product))

    return np.asarray(hybrid)


@overload
def metrogram[ScalarT: np.inexact](
    *,
    tg: npt.NDArray[ScalarT],
    freqs: np.ndarray,
    factors: np.ndarray | None = None,
    aggregate: Callable[..., Any] | None = np.sum,
    kind: _InterpKind = "linear",
    fill_value: float = 0,
) -> npt.NDArray[ScalarT]: ...
@overload
def metrogram(
    *,
    tg: npt.NDArray[np.integer],
    freqs: np.ndarray,
    factors: np.ndarray | None = None,
    aggregate: Callable[..., Any] | None = np.sum,
    kind: _InterpKind = "linear",
    fill_value: float = 0,
) -> npt.NDArray[np.float64]: ...
@overload
def metrogram(
    *,
    tg: np.ndarray,
    freqs: np.ndarray,
    factors: np.ndarray | None = None,
    aggregate: Callable[..., Any] | None = np.sum,
    kind: _InterpKind = "linear",
    fill_value: float = 0,
) -> np.ndarray: ...
@cache(level=40)
def metrogram(
    *,
    tg: np.ndarray,
    freqs: np.ndarray,
    factors: np.ndarray | None = None,
    aggregate: Callable[..., Any] | None = np.sum,
    kind: _InterpKind = "linear",
    fill_value: float = 0,
) -> np.ndarray:
    """Metrogram Transform. [1]_

    This function summarizes the presence of rhythmic ratios in a tempogram. For example, a tempogram with two
    simultaneous energy peaks at 90BPM and 30BPM would have a strong presence of the 1/3 ratio. This makes it possible
    to perform meter estimation by finding the ratio between the beat's and downbeat's frequency.

    By default, the factors used here are as specified by [2]_.

    +-------+--------+----------------+
    | Index | Factor | Time Signature |
    +=======+========+================+
    |     0 |   1/3  | 3/4            |
    +-------+--------+----------------+
    |     1 |   1/4  | 4/4            |
    +-------+--------+----------------+
    |     2 |   1/5  | 5/4            |
    +-------+--------+----------------+
    |     3 |   1/7  | 7/4            |
    +-------+--------+----------------+

    .. [1] Cozens, James, and Simon Godsill.
       "Dynamic Time Signature Recognition, Tempo Inference, and Beat Tracking Through the Metrogram Transform."
       In IEEE Open Journal of Signal Processing, pp. 1--9, 2023.

    .. [2] Abimbola, Jeremiah, Daniel Kostrzewa, and Paweł Kasprowski.
       "METER2800: A novel dataset for music time signature detection."
       In Data in Brief, vol. 51, 109736, 2023.

    Parameters
    ----------
    tg : np.ndarray
        Pre-computed tempogram.
    freqs : np.ndarray
        Frequencies (in BPM) of the tempogram axis.
    factors : np.ndarray
        Metric ratios to estimate.
        If not provided, the default factors are 1/3, 1/4, 1/5, and 1/7.
    aggregate : callable [optional]
        Aggregation function to collapse the tempo axis for each ratio
        at each point in time. Defaults to ``np.sum``.
    kind : str
        Interpolation method used on the tempo axis.

        .. deprecated:: 1.1.0
            ``kind='slinear'`` is deprecated and will be removed in version 2.0.0.
            Use ``kind='linear'`` instead.
    fill_value : float
        The value to fill when extrapolating beyond the observed
        tempo range.

    Returns
    -------
    metrogram : np.ndarray
        The metrogram transform for the specified factors.
        If ``aggregate`` is set to ``None``, the ratios for all individual tempo bins are returned.

    See Also
    --------
    tempogram
    tempogram_ratio

    Notes
    -----
    This function caches at level 40.

    Examples
    --------
    >>> import numpy as np
    >>> import matplotlib.pyplot as plt
    >>> import librosa
    >>> y, sr = librosa.loadx("sweetwaltz")
    >>> # extend the window, to capture the slower downbeat pulses
    >>> win_length = 384 * 4
    >>> fourier_tempogram = librosa.feature.fourier_tempogram(
    ...     y=y, win_length=win_length
    ... )
    >>> fourier_freqs = librosa.fourier_tempo_frequencies(win_length=win_length)
    >>> ac_tempogram = librosa.feature.tempogram(y=y, win_length=win_length)
    >>> ac_freqs = librosa.tempo_frequencies(ac_tempogram.shape[-2])
    >>> # combine Fourier and AC tempo grid (alternatively, you may use either one)
    >>> # we remove np.inf from ac_freqs to avoid nan results
    >>> funt_freqs = np.union1d(fourier_freqs, ac_freqs[1:])
    >>> fundamental_tempogram = librosa.util.interp_broadcast(
    ...     x1=ac_tempogram,
    ...     x1_pos=ac_freqs,
    ...     x2=fourier_tempogram[
    ...         ..., :-1
    ...     ],  # both tempograms must be of equal length along time
    ...     x2_pos=fourier_freqs,
    ...     interp_pos=funt_freqs,
    ... )
    >>> metrogram = librosa.feature.metrogram(
    ...     tg=fundamental_tempogram, freqs=funt_freqs
    ... )
    >>> fig, ax = plt.subplots()
    >>> librosa.display.specshow(np.abs(metrogram), x_axis="time", ax=ax)
    >>> ax.set(title="Metrogram")
    """
    if factors is None:
        factors = np.asarray([1 / 3, 1 / 4, 1 / 5, 1 / 7], dtype=np.result_type(tg.real.dtype, np.float32))

    tg_interp = interp_harmonics(tg, freqs=freqs, harmonics=factors, kind=kind, fill_value=fill_value, axis=-2)

    product: np.ndarray = tg_interp * np.expand_dims(tg, axis=-3)

    if aggregate is not None:
        product_agg: np.ndarray = aggregate(product, axis=-2)
        return product_agg

    return product
