#!/usr/bin/env python
"""
librosa.filters provides functionality for filter bank construction, window
function processing, and related utilities.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, cast

import numpy as np
from numba import jit

from . import util
from ._cache import cache
from .core.convert import (
    fft_frequencies,
    hz_to_midi,
    hz_to_octs,
    mel_frequencies,
    midi_to_hz,
    note_to_hz,
)
from .core.intervals import interval_frequencies
from .exceptions import (
    ParameterShapeError,
    ParameterTypeError,
    ParameterValueError,
)
from .util.decorators import deprecated, future_default

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence
    from typing import Any, Literal

    from numpy.typing import ArrayLike, DTypeLike, NDArray

    from ._typing import _FloatLike_co, _WindowSpec


__all__ = [
    "mel",
    "chroma",
    "cq_to_chroma",
    "pitch_to_chroma",
    "frequency_filterbank",
    "logfrequency",
    "pitch_filterbank",
    "pitch_basis",
    "window_bandwidth",
    "get_window",
    "asym_hann",
    "gamma",
    "mr_frequencies",
    "semitone_filterbank",
    "window_sumsquare",
    "diagonal_filter",
    "checkerboard_kernel",
    "wavelet",
    "wavelet_lengths",
]

# Dictionary of window function bandwidths

WINDOW_BANDWIDTHS: dict[Any, float] = {
    "bart": 1.3334961334912805,
    "barthann": 1.4560255965133932,
    "bartlett": 1.3334961334912805,
    "bkh": 2.0045975283585014,
    "black": 1.7269681554262326,
    "blackharr": 2.0045975283585014,
    "blackman": 1.7269681554262326,
    "blackmanharris": 2.0045975283585014,
    "blk": 1.7269681554262326,
    "bman": 1.7859588613860062,
    "bmn": 1.7859588613860062,
    "bohman": 1.7859588613860062,
    "box": 1.0,
    "boxcar": 1.0,
    "brt": 1.3334961334912805,
    "brthan": 1.4560255965133932,
    "bth": 1.4560255965133932,
    "cosine": 1.2337005350199792,
    "flat": 2.7762255046484143,
    "flattop": 2.7762255046484143,
    "flt": 2.7762255046484143,
    "halfcosine": 1.2337005350199792,
    "ham": 1.3629455320350348,
    "hamm": 1.3629455320350348,
    "hamming": 1.3629455320350348,
    "han": 1.50018310546875,
    "hann": 1.50018310546875,
    "nut": 1.9763500280946082,
    "nutl": 1.9763500280946082,
    "nuttall": 1.9763500280946082,
    "ones": 1.0,
    "par": 1.9174603174603191,
    "parz": 1.9174603174603191,
    "parzen": 1.9174603174603191,
    "rect": 1.0,
    "rectangular": 1.0,
    "tri": 1.3331706523555851,
    "triang": 1.3331706523555851,
    "triangle": 1.3331706523555851,
}


@cache(level=10)
def mel(
    *,
    sr: float,
    n_fft: int,
    n_mels: int = 128,
    fmin: _FloatLike_co | str = 0.0,
    fmax: _FloatLike_co | str | None = None,
    htk: bool = False,
    norm: Literal["slaney"] | float | None = "slaney",
    dtype: DTypeLike = np.float32,
) -> np.ndarray:
    """Create a Mel filter-bank.

    This produces a linear transformation matrix to project
    FFT bins onto Mel-frequency bins.

    Parameters
    ----------
    sr : number > 0 [scalar]
        sampling rate of the incoming signal

    n_fft : int > 0 [scalar]
        length of the FFT frame; the filter bank has ``1 + n_fft // 2`` frequency bins

    n_mels : int > 0 [scalar]
        number of Mel bands to generate

    fmin : float >= 0 or str [scalar]
        lowest frequency (in Hz) or note name (e.g., 'C1')

    fmax : float >= 0 or str [scalar]
        highest frequency (in Hz) or note name (e.g., 'C7').
        If `None`, use ``fmax = sr / 2.0``

    htk : bool [scalar]
        use HTK formula instead of Slaney

    norm : {None, 'slaney', or number} [scalar]
        If 'slaney', divide the triangular mel weights by the width of the mel band
        (area normalization).

        If numeric, use `librosa.util.normalize` to normalize each filter by to unit l_p norm.
        See `librosa.util.normalize` for a full description of supported norm values
        (including `+-np.inf`).

        Otherwise, leave all the triangles aiming for a peak value of 1.0

    dtype : np.dtype
        The data type of the output basis.
        By default, uses 32-bit (single-precision) floating point.

    Returns
    -------
    M : np.ndarray [shape=(n_mels, 1 + n_fft/2)]
        Mel transform matrix

    See Also
    --------
    librosa.util.normalize

    Notes
    -----
    This function caches at level 10.

    Examples
    --------
    >>> melfb = librosa.filters.mel(sr=22050, n_fft=2048)
    >>> melfb
    array([[ 0.   ,  0.016, ...,  0.   ,  0.   ],
           [ 0.   ,  0.   , ...,  0.   ,  0.   ],
           ...,
           [ 0.   ,  0.   , ...,  0.   ,  0.   ],
           [ 0.   ,  0.   , ...,  0.   ,  0.   ]])

    Clip the maximum frequency to 8KHz

    >>> librosa.filters.mel(sr=22050, n_fft=2048, fmax=8000)
    array([[ 0.  ,  0.02, ...,  0.  ,  0.  ],
           [ 0.  ,  0.  , ...,  0.  ,  0.  ],
           ...,
           [ 0.  ,  0.  , ...,  0.  ,  0.  ],
           [ 0.  ,  0.  , ...,  0.  ,  0.  ]])

    >>> import matplotlib.pyplot as plt
    >>> fig, ax = plt.subplots()
    >>> img = librosa.display.specshow(melfb, x_axis="linear", ax=ax)
    >>> ax.set(ylabel="Mel filter", title="Mel filter bank")
    >>> fig.colorbar(img, ax=ax)
    """
    fmin = util._ensure_hz(fmin)

    if fmax is None:
        fmax = float(sr) / 2
    else:
        fmax = util._ensure_hz(fmax)

    # Initialize the weights
    n_mels = int(n_mels)

    # Center freqs of each FFT bin
    fftfreqs = fft_frequencies(sr=sr, n_fft=n_fft)

    # 'Center freqs' of mel bands - uniformly spaced between limits
    mel_f = mel_frequencies(n_mels + 2, fmin=fmin, fmax=fmax, htk=htk)

    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fftfreqs)

    # Vectorized lower and upper slopes for all bins
    lower = -ramps[:n_mels] / fdiff[:n_mels, np.newaxis]
    upper = ramps[2 : n_mels + 2] / fdiff[1 : n_mels + 1, np.newaxis]
    weights = np.maximum(0, np.minimum(lower, upper)).astype(dtype)

    if isinstance(norm, str):
        if norm == "slaney":
            # Slaney-style mel is scaled to be approx constant energy per channel
            enorm = 2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels])
            weights *= enorm[:, np.newaxis]
        else:
            raise ParameterValueError(f"Unsupported norm={norm}")
    else:
        weights = util.normalize(weights, norm=norm, axis=-1)

    # Only check weights if f_mel[0] is positive
    if not np.all((mel_f[:-2] == 0) | (weights.max(axis=1) > 0)):
        # This means we have an empty channel somewhere
        warnings.warn(
            "Empty filters detected in mel frequency basis. "
            "Some channels will produce empty responses. "
            "Try increasing your sampling rate (and fmax) or "
            "reducing n_mels.",
            stacklevel=2,
        )

    return weights


@cache(level=10)
def chroma(
    *,
    sr: float,
    n_fft: int,
    n_chroma: int = 12,
    tuning: float = 0.0,
    ctroct: float = 5.0,
    octwidth: float | None = 2,
    norm: float | None = 2,
    base_c: bool = True,
    dtype: DTypeLike = np.float32,
) -> np.ndarray:
    """Create a chroma filter bank.

    This creates a linear transformation matrix to project
    FFT bins onto chroma bins (i.e. pitch classes).

    Parameters
    ----------
    sr : number > 0 [scalar]
        audio sampling rate

    n_fft : int > 0 [scalar]
        length of the FFT frame; the filter bank has ``1 + n_fft // 2`` frequency bins

    n_chroma : int > 0 [scalar]
        number of chroma bins

    tuning : float
        Tuning deviation from A440 in fractions of a chroma bin.

    ctroct : float > 0 [scalar]
        Center of the octave dominance window (in octaves, A0 = 27.5 Hz).

    octwidth : float > 0 or None [scalar]
        ``ctroct`` and ``octwidth`` specify a dominance window:
        a Gaussian weighting centered on ``ctroct`` (in octs, A0 = 27.5Hz)
        and with a gaussian half-width of ``octwidth``.

        Set ``octwidth`` to `None` to use a flat weighting.

    norm : float > 0 or np.inf
        Normalization factor for each filter

    base_c : bool
        If True, the filter bank will start at 'C'.
        If False, the filter bank will start at 'A'.

    dtype : np.dtype
        The data type of the output basis.
        By default, uses 32-bit (single-precision) floating point.

    Returns
    -------
    wts : ndarray [shape=(n_chroma, 1 + n_fft / 2)]
        Chroma filter matrix

    See Also
    --------
    librosa.util.normalize
    librosa.feature.chroma_stft

    Notes
    -----
    This function caches at level 10.

    Examples
    --------
    Build a simple chroma filter bank

    >>> chromafb = librosa.filters.chroma(sr=22050, n_fft=4096)
    array([[  1.689e-05,   3.024e-04, ...,   4.639e-17,   5.327e-17],
           [  1.716e-05,   2.652e-04, ...,   2.674e-25,   3.176e-25],
    ...,
           [  1.578e-05,   3.619e-04, ...,   8.577e-06,   9.205e-06],
           [  1.643e-05,   3.355e-04, ...,   1.474e-10,   1.636e-10]])

    Use quarter-tones instead of semitones

    >>> librosa.filters.chroma(sr=22050, n_fft=4096, n_chroma=24)
    array([[  1.194e-05,   2.138e-04, ...,   6.297e-64,   1.115e-63],
           [  1.206e-05,   2.009e-04, ...,   1.546e-79,   2.929e-79],
    ...,
           [  1.162e-05,   2.372e-04, ...,   6.417e-38,   9.923e-38],
           [  1.180e-05,   2.260e-04, ...,   4.697e-50,   7.772e-50]])

    Equally weight all octaves

    >>> librosa.filters.chroma(sr=22050, n_fft=4096, octwidth=None)
    array([[  3.036e-01,   2.604e-01, ...,   2.445e-16,   2.809e-16],
           [  3.084e-01,   2.283e-01, ...,   1.409e-24,   1.675e-24],
    ...,
           [  2.836e-01,   3.116e-01, ...,   4.520e-05,   4.854e-05],
           [  2.953e-01,   2.888e-01, ...,   7.768e-10,   8.629e-10]])

    >>> import matplotlib.pyplot as plt
    >>> fig, ax = plt.subplots()
    >>> img = librosa.display.specshow(chromafb, x_axis="linear", ax=ax)
    >>> ax.set(ylabel="Chroma filter", title="Chroma filter bank")
    >>> fig.colorbar(img, ax=ax)
    """
    wts = np.zeros((n_chroma, n_fft))

    # Get the FFT bins, not counting the DC component
    frequencies = np.linspace(0, sr, n_fft, endpoint=False)[1:]

    frqbins = n_chroma * np.asarray(hz_to_octs(frequencies, tuning=tuning, bins_per_octave=n_chroma))

    # make up a value for the 0 Hz bin = 1.5 octaves below bin 1
    # (so chroma is 50% rotated from bin 1, and bin width is broad)
    frqbins = np.concatenate(([frqbins[0] - 1.5 * n_chroma], frqbins))

    binwidthbins = np.concatenate((np.maximum(frqbins[1:] - frqbins[:-1], 1.0), [1]))

    D = np.subtract.outer(frqbins, np.arange(0, n_chroma, dtype="d")).T

    n_chroma2 = np.round(float(n_chroma) / 2)

    # Project into range -n_chroma/2 .. n_chroma/2
    # add on fixed offset of 10*n_chroma to ensure all values passed to
    # rem are positive
    D = np.remainder(D + n_chroma2 + 10 * n_chroma, n_chroma) - n_chroma2

    # Gaussian bumps - 2*D to make them narrower
    wts = np.exp(-0.5 * (2 * D / np.tile(binwidthbins, (n_chroma, 1))) ** 2)

    # normalize each column
    wts = util.normalize(wts, norm=norm, axis=0)

    # Maybe apply scaling for fft bins
    if octwidth is not None:
        wts *= np.exp(-0.5 * (((frqbins / n_chroma - ctroct) / octwidth) ** 2))[np.newaxis, :]

    if base_c:
        wts = np.roll(wts, -3 * (n_chroma // 12), axis=0)

    # remove aliasing columns, copy to ensure row-contiguity
    return np.ascontiguousarray(wts[:, : int(1 + n_fft / 2)], dtype=dtype)


@cache(level=10)
def frequency_filterbank(
    freq_in: ArrayLike,
    freq_out: ArrayLike,
    *,
    bandwidths: float | ArrayLike | None = None,
    window: _WindowSpec | Callable[[np.ndarray], np.ndarray] | None = "triangle",
    scale: Literal["linear", "log"] = "linear",
    norm: Literal["slaney"] | float | None = None,
    dtype: DTypeLike = np.float32,
) -> np.ndarray:
    r"""Construct a linear filterbank matrix over arbitrary input and output frequency coordinates.

    Parameters
    ----------
    freq_in : np.ndarray [shape=(n_in,)]
        Coordinates of input frequency bins (e.g. from `fft_frequencies`, `cqt_frequencies`).
        Must be a 1-dimensional array and monotonically non-decreasing.
    freq_out : np.ndarray [shape=(n_out,)]
        Center coordinates of target filter bands.
        Must be a 1-dimensional non-empty array and strictly increasing.
    bandwidths : float or np.ndarray [shape=(n_out,)], optional
        Bandwidth of each filter.
        If None, bandwidths and filter boundaries are automatically derived from
        adjacent centers in ``freq_out``.
    window : str or callable, default="triangle"
        Filter window shape:

        - `'triangle'` or `'triang'`: Piecewise linear ramp from the lower boundary
          to the center and down to the upper boundary.
        - `'boxcar'` or `'rect'` or `'rectangular'`: Rectangular indicator window
          between adjacent midpoints.
        - `'hann'` or `'cosine'`: Raised-cosine bell.
        - `'gaussian'`: Gaussian bell centered at each band center.
        - Callable: Any window function :math:`w(x)` mapping normalized coordinates
          :math:`x \in [-1, 1]` to filter weights.
    scale : {'linear', 'log'}, default='linear'
        Domain in which bandwidths and filter supports are evaluated:

        - `'linear'`: Distances and bandwidths are measured in linear Hz.
        - `'log'`: Distances and bandwidths are measured in logarithmic units (octaves).
          Geometric midpoints are used for filter boundaries, preserving constant-Q
          relationships.
    norm : {None, 'slaney', or number}, default=None
        Normalization applied to each filter row:

        - `None`: Unnormalized peak height (1.0).
        - `'slaney'`: Continuous area normalization (energy density per Hz),
          scaling each filter by :math:`2 / \text{width}` (or :math:`1 / \text{width}` for boxcar).
        - Numeric: Use `librosa.util.normalize` to normalize each filter to unit :math:`L_p` norm.
    dtype : np.dtype, default=np.float32
        Data type of the output basis matrix.

    Returns
    -------
    filterbank : np.ndarray [shape=(n_out, n_in)]
        Transformation matrix: ``Y = filterbank.dot(X)``

    Raises
    ------
    ParameterError
        If ``freq_in`` is not 1D or not monotonically non-decreasing.
        If ``freq_out`` is not 1D, is empty, or not strictly increasing.
        If ``scale`` is not `'linear'` or `'log'`.
        If ``scale='log'`` and any frequency in ``freq_out`` is non-positive.
        If ``bandwidths`` is negative or improperly shaped.
        If ``window`` or ``norm`` is unsupported.

    See Also
    --------
    logfrequency
    pitch
    mel
    chroma
    pitch_to_chroma

    Notes
    -----
    This function caches at level 10.

    Examples
    --------
    Construct a triangular filterbank mapping FFT bins onto linearly spaced bands:

    >>> sr, n_fft = 22050, 2048
    >>> f_in = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    >>> f_out = np.linspace(200, 4000, 32)
    >>> fb = librosa.filters.frequency_filterbank(f_in, f_out, window="triangle")
    >>> fb.shape
    (32, 1025)

    Construct a logarithmic boxcar filterbank (exact energy pooling):

    >>> f_pitches = librosa.midi_to_hz(np.arange(21, 109))
    >>> fb_pitch = librosa.filters.frequency_filterbank(
    ...     f_in, f_pitches, window="boxcar", scale="log"
    ... )
    >>> fb_pitch.shape
    (88, 1025)

    >>> import matplotlib.pyplot as plt
    >>> fig, ax = plt.subplots(nrows=2, sharex=True)
    >>> ax[0].plot(f_in, fb.T)
    >>> ax[0].set(xlim=[0, 4500], ylabel="Weight", title="Filter responses")
    >>> img = librosa.display.specshow(fb, x_coords=f_in, x_axis="linear", ax=ax[1])
    >>> ax[1].set(ylabel="Filter band", title="Filterbank matrix")
    >>> fig.colorbar(img, ax=ax[1])
    """
    f_in = np.asarray(freq_in, dtype=float)
    f_out = np.asarray(freq_out, dtype=float)

    if f_in.ndim != 1:
        raise ParameterShapeError(f"freq_in must be 1D, shape given: {f_in.shape}")
    if f_out.ndim != 1 or len(f_out) == 0:
        raise ParameterShapeError(f"freq_out must be a non-empty 1D array, shape given: {f_out.shape}")
    if len(f_in) > 1 and np.any(np.diff(f_in) < 0):
        raise ParameterValueError("freq_in must be monotonically non-decreasing")
    if len(f_out) > 1 and np.any(np.diff(f_out) <= 0):
        raise ParameterValueError("freq_out must be strictly increasing")
    if scale not in ("linear", "log"):
        raise ParameterValueError(f"scale must be 'linear' or 'log', given: {scale}")

    if scale == "log":
        if np.any(f_out <= 0):
            raise ParameterValueError("freq_out must be strictly positive when scale='log'")
        u_out = np.log2(f_out)
        u_in = np.where(f_in > 0, np.log2(np.maximum(f_in, np.finfo(float).tiny)), -np.inf)
    else:
        u_out = f_out
        u_in = f_in

    n_out = len(u_out)
    if bandwidths is None:
        if n_out == 1:
            raise ParameterValueError("bandwidths must be specified when len(freq_out) == 1")
        c_prev = u_out[0] - (u_out[1] - u_out[0])
        c_next = u_out[-1] + (u_out[-1] - u_out[-2])
        c_ext = np.concatenate(([c_prev], u_out, [c_next]))

        left_overlapping = c_ext[:-2]
        right_overlapping = c_ext[2:]

        left_midpoints = (c_ext[:-2] + c_ext[1:-1]) / 2.0
        right_midpoints = (c_ext[1:-1] + c_ext[2:]) / 2.0
    else:
        b = np.broadcast_to(np.asarray(bandwidths, dtype=float), (n_out,))
        if np.any(b <= 0):
            raise ParameterValueError("bandwidths must be strictly positive")
        h = b / 2.0
        left_overlapping = u_out - h
        right_overlapping = u_out + h
        left_midpoints = left_overlapping
        right_midpoints = right_overlapping
        c_ext = None

    if window in ("triangle", "triang"):
        if bandwidths is None and c_ext is not None:
            fdiff = np.diff(c_ext)
            ramps = np.subtract.outer(c_ext, u_in)
            lower = -ramps[:n_out] / fdiff[:n_out, np.newaxis]
            upper = ramps[2 : n_out + 2] / fdiff[1 : n_out + 1, np.newaxis]
            weights = np.maximum(0.0, np.minimum(lower, upper)).astype(dtype)
        else:
            diff = np.abs(u_in - u_out[:, np.newaxis])
            weights = np.maximum(0.0, 1.0 - diff / h[:, np.newaxis]).astype(dtype)
    elif window is None or (isinstance(window, str) and window in ("boxcar", "ones", "rect", "rectangular")):
        in_band = (u_in >= left_midpoints[:, np.newaxis]) & (u_in < right_midpoints[:, np.newaxis])
        in_band[-1] |= u_in == right_midpoints[-1]
        weights = in_band.astype(dtype)
    elif window in ("hann", "hanning"):
        l_edge = left_overlapping[:, np.newaxis]
        r_edge = right_overlapping[:, np.newaxis]
        c_pt = u_out[:, np.newaxis]
        weights = np.zeros((n_out, len(u_in)), dtype=dtype)
        left_mask = (u_in >= l_edge) & (u_in <= c_pt)
        right_mask = (u_in > c_pt) & (u_in <= r_edge)
        d_left = (u_in - l_edge) / (c_pt - l_edge)
        d_right = (u_in - c_pt) / (r_edge - c_pt)
        weights[left_mask] = np.sin(0.5 * np.pi * d_left[left_mask]) ** 2
        weights[right_mask] = np.cos(0.5 * np.pi * d_right[right_mask]) ** 2
    elif window in ("cosine", "cos", "sine"):
        l_edge = left_overlapping[:, np.newaxis]
        r_edge = right_overlapping[:, np.newaxis]
        weights = np.zeros((n_out, len(u_in)), dtype=dtype)
        in_band = (u_in >= l_edge) & (u_in <= r_edge)
        norm_coord = (u_in - l_edge) / (r_edge - l_edge)
        weights[in_band] = np.sin(np.pi * norm_coord[in_band])
    elif window == "gaussian":
        sigma = (right_overlapping - left_overlapping) / (2.0 * np.sqrt(2.0 * np.log(2.0)))
        diff = (u_in - u_out[:, np.newaxis]) / sigma[:, np.newaxis]
        weights = np.exp(-0.5 * (diff**2)).astype(dtype)
    elif callable(window):
        l_edge = left_overlapping[:, np.newaxis]
        r_edge = right_overlapping[:, np.newaxis]
        c_pt = u_out[:, np.newaxis]
        norm_coord = 2.0 * (u_in - c_pt) / (r_edge - l_edge)
        in_band = (norm_coord >= -1.0) & (norm_coord <= 1.0)
        weights = np.zeros((n_out, len(u_in)), dtype=dtype)
        win_fn = cast("Callable[[Any], Any]", window)
        weights[in_band] = win_fn(norm_coord[in_band])
    else:
        raise ParameterValueError(f"Unsupported window={window}")

    if norm == "slaney":
        if scale == "log":
            width_hz = 2.0**right_overlapping - 2.0**left_overlapping
        else:
            width_hz = right_overlapping - left_overlapping
        scale_factor = (
            1.0
            if window is None or (isinstance(window, str) and window in ("boxcar", "ones", "rect", "rectangular"))
            else 2.0
        )
        enorm = scale_factor / width_hz
        weights *= enorm[:, np.newaxis]
    elif norm is not None:
        weights = util.normalize(weights, norm=norm, axis=-1)

    return weights


@cache(level=10)
def logfrequency(
    *,
    sr: float | None = None,
    n_fft: int | None = None,
    freq_in: ArrayLike | None = None,
    n_bins: int | None = None,
    bins_per_octave: int = 12,
    fmin: _FloatLike_co | str | None = None,
    tuning: float = 0.0,
    window: _WindowSpec = "triangle",
    norm: Literal["slaney"] | float | None = "slaney",
    dtype: DTypeLike = np.float32,
) -> np.ndarray:
    """Create a logarithmic frequency filterbank.

    Produces a linear transformation matrix to project frequency bins
    onto geometrically spaced logarithmic frequency bands.

    Parameters
    ----------
    sr : number > 0 [scalar, optional]
        Audio sampling rate. Required if ``freq_in`` is not specified.
    n_fft : int > 0 [scalar, optional]
        Length of the FFT frame. Required if ``freq_in`` is not specified.
    freq_in : np.ndarray [shape=(n_in,)], optional
        Coordinates of input frequency bins. If not provided, computed
        as ``fft_frequencies(sr=sr, n_fft=n_fft)``.
    n_bins : int > 0 [scalar, optional]
        Number of logarithmic frequency bands to generate.
        If None, automatically spans up to the Nyquist frequency (or ``freq_in[-1]``).
    bins_per_octave : int > 0 [scalar], default=12
        Number of filter bands per octave. Common values:

        - 12: Semitone resolution.
        - 24: Quarter-tone resolution (as used in SuperFlux and madmom).
    fmin : float > 0, str, or None, optional
        Lowest frequency (in Hz) or note name in SPN format (e.g. `'C1'`).
        Defaults to `note_to_hz('C1')` (~32.7 Hz).
    tuning : float, default=0.0
        Tuning deviation from A440 in fractional bins.
    window : str, default='triangle'
        Filter shape for each band. Choices include `'triangle'`, `'boxcar'`,
        `'hann'`, `'gaussian'`.
    norm : {None, 'slaney', or number}, default='slaney'
        Normalization applied to each filter row.
    dtype : np.dtype, default=np.float32
        Data type of the output basis matrix.

    Returns
    -------
    filterbank : np.ndarray [shape=(n_bins, n_in)]
        Log-frequency filter matrix: ``Y = filterbank.dot(X)``

    See Also
    --------
    frequency_filterbank
    pitch
    mel
    librosa.feature.logfrequency_spectrogram

    Notes
    -----
    This function caches at level 10.

    Examples
    --------
    Construct a semitone logarithmic filterbank covering 7 octaves (84 bins):

    >>> fb = librosa.filters.logfrequency(
    ...     sr=22050, n_fft=2048, n_bins=84, bins_per_octave=12, fmin="C1"
    ... )
    >>> fb.shape
    (84, 1025)

    Construct a quarter-tone filterbank (24 bins/octave) extending to Nyquist:

    >>> fb_nyq = librosa.filters.logfrequency(
    ...     sr=22050, n_fft=2048, bins_per_octave=24, fmin=30.0
    ... )
    >>> fb_nyq.shape
    (205, 1025)

    >>> import matplotlib.pyplot as plt
    >>> fig, ax = plt.subplots()
    >>> img = librosa.display.specshow(
    ...     fb,
    ...     x_axis="log",
    ...     y_axis="logfreq_hz",
    ...     fmin=30.0,
    ...     bins_per_octave=24,
    ...     sr=22050,
    ...     n_fft=2048,
    ...     ax=ax,
    ...     vscale="dB",
    ... )
    >>> ax.set(ylabel="Log-frequency filter", title="Log-frequency filter bank")
    >>> fig.colorbar(img, ax=ax)
    """
    if freq_in is None:
        if sr is None or n_fft is None:
            raise ParameterValueError("Either freq_in or both sr and n_fft must be provided")
        f_in = fft_frequencies(sr=sr, n_fft=n_fft)
    else:
        f_in = np.asarray(freq_in, dtype=float)

    if fmin is None:
        f_min = float(note_to_hz("C1"))
    else:
        f_min = util._ensure_hz(fmin)

    if f_min <= 0:
        raise ParameterValueError(f"fmin={fmin} must be strictly positive")

    if tuning != 0.0:
        f_min = f_min * (2.0 ** (tuning / float(bins_per_octave)))

    f_top = float(sr / 2.0) if sr is not None else float(f_in[-1])
    if f_min >= f_top:
        raise ParameterValueError(f"fmin={f_min} must be less than maximum frequency {f_top}")

    if n_bins is None:
        n_octaves = np.log2(f_top / f_min)
        n_bins = int(np.floor(n_octaves * bins_per_octave)) + 1
        f_out = f_min * (2.0 ** (np.arange(n_bins) / float(bins_per_octave)))
        f_out = f_out[f_out <= f_top]
    else:
        if n_bins <= 0:
            raise ParameterValueError(f"n_bins={n_bins} must be strictly positive")
        f_out = f_min * (2.0 ** (np.arange(n_bins) / float(bins_per_octave)))

    return frequency_filterbank(
        freq_in=f_in,
        freq_out=f_out,
        window=window,
        scale="log",
        norm=norm,
        dtype=dtype,
    )


@cache(level=10)
def pitch_filterbank(
    *,
    sr: float | None = None,
    n_fft: int | None = None,
    freq_in: ArrayLike | None = None,
    n_pitches: int = 128,
    fmin: _FloatLike_co | str | None = None,
    intervals: str | Collection[float] = "equal",
    bins_per_octave: int = 12,
    tuning: float = 0.0,
    window: _WindowSpec | None = None,
    norm: Literal["slaney"] | float | None = None,
    dtype: DTypeLike = np.float32,
) -> np.ndarray:
    """Create a musical pitch-anchored filterbank.

    Produces a linear transformation matrix mapping input frequency bins
    to discrete musical pitch bands under specified intonation assumptions.

    Parameters
    ----------
    sr : number > 0 [scalar, optional]
        Audio sampling rate. Required if ``freq_in`` is not specified.
    n_fft : int > 0 [scalar, optional]
        Length of the FFT frame. Required if ``freq_in`` is not specified.
    freq_in : np.ndarray [shape=(n_in,)], optional
        Coordinates of input frequency bins. If not provided, computed
        as ``fft_frequencies(sr=sr, n_fft=n_fft)``.
    n_pitches : int > 0 [scalar], default=128
        Number of pitch bands to generate. Default 128 covers MIDI notes 0 to 127.
    fmin : float > 0, str, or None, optional
        Minimum pitch center frequency (or note name in SPN format, e.g. `'C1'`).
        If None, defaults to MIDI 0 (~8.18 Hz) when ``n_pitches=128``, or `'C1'` (~32.7 Hz).
    intervals : str or collection of float, default='equal'
        Tuning / interval system to use:

        - `'equal'`: Equal temperament.
        - `'pythagorean'`: Pythagorean intervals.
        - `'ji3'`, `'ji5'`, `'ji7'`: 3-limit, 5-limit, or 7-limit Just Intonation.
        - Collection of floats in [1, 2): Custom interval set.
    bins_per_octave : int > 0 [scalar], default=12
        Number of bins per octave in the interval system.
    tuning : float [scalar], default=0.0
        Tuning deviation from A440 in fractions of a bin.
    window : str, callable, or None, default=None
        Filter shape for each pitch band:

        - None (or `'ones'`, `'boxcar'`): Rectangular indicator window :math:`[f(p - 0.5), f(p + 0.5))`.
          With ``norm=None``, this identically reproduces `libfmp.pool_pitch` energy pooling.
        - `'triangle'`: Triangular center-weighted filter.
        - `'hann'`: Raised-cosine bell.
        - `'gaussian'`: Gaussian bump.
    norm : {None, 'slaney', or number}, default=None
        Normalization applied to each filter row. Default None performs unnormalized
        energy summation.
    dtype : np.dtype, default=np.float32
        Data type of the output basis matrix.

    Returns
    -------
    filterbank : np.ndarray [shape=(n_pitches, n_in)]
        Pitch filter matrix: ``Y = filterbank.dot(X)``

    See Also
    --------
    frequency_filterbank
    logfrequency
    pitch_to_chroma
    librosa.feature.pitch_spectrogram

    Notes
    -----
    This function caches at level 10.

    Examples
    --------
    Construct a 128-pitch boxcar filterbank (libfmp pool_pitch equivalent):

    >>> fb = librosa.filters.pitch_filterbank(sr=22050, n_fft=2048)
    >>> fb.shape
    (128, 1025)

    Construct a Just Intonation pitch filterbank:

    >>> fb_ji = librosa.filters.pitch_filterbank(
    ...     sr=22050, n_fft=2048, intervals="ji5", fmin="C1", n_pitches=84
    ... )
    >>> fb_ji.shape
    (84, 1025)

    >>> import matplotlib.pyplot as plt
    >>> fig, ax = plt.subplots()
    >>> img = librosa.display.specshow(
    ...     fb,
    ...     x_axis="linear",
    ...     y_axis="pitch_note",
    ...     intervals="ji5",
    ...     fmin=librosa.note_to_hz("C1"),
    ...     sr=22050,
    ...     n_fft=2048,
    ...     ax=ax,
    ... )
    >>> ax.set(ylabel="Pitch filter", title="Pitch filter bank")
    >>> fig.colorbar(img, ax=ax)
    """
    if freq_in is None:
        if sr is None or n_fft is None:
            raise ParameterValueError("Either freq_in or both sr and n_fft must be provided")
        f_in = fft_frequencies(sr=sr, n_fft=n_fft)
    else:
        f_in = np.asarray(freq_in, dtype=float)

    if fmin is None:
        if intervals == "equal" and n_pitches == 128 and bins_per_octave == 12:
            fmin_ = float(midi_to_hz(0))
        else:
            fmin_ = float(note_to_hz("C1"))
    else:
        fmin_ = util._ensure_hz(fmin)

    f_out = interval_frequencies(
        n_bins=n_pitches,
        fmin=fmin_,
        intervals=intervals,
        bins_per_octave=bins_per_octave,
        tuning=tuning,
    )

    return frequency_filterbank(
        freq_in=f_in,
        freq_out=f_out,
        window=window,
        scale="log",
        norm=norm,
        dtype=dtype,
    )


def _dct_residual_basis(
    n_features: int,
    n_residual: int = 5,
    *,
    norm: float | None = 2,
    dtype: DTypeLike = np.float32,
) -> np.ndarray:
    """Construct non-negative residual spectral basis templates using the DCT.

    Generates smooth, deterministic basis functions:
    - 1st component (k=0): Constant flat broadband template.
    - 2nd & 3rd components (k=1): Low-shelf and high-shelf complementary pair.
    - 4th & 5th components (k=2): Mid-scoop and mid-hump complementary pair.

    Parameters
    ----------
    n_features : int > 0
        Number of input frequency bins (height of the spectrogram).
    n_residual : int >= 0, default=5
        Number of residual templates to construct. Recommended to be odd
        (1, 3, 5, ...) to preserve symmetric shelf/hump pairs.
    norm : {None, number}, default=2
        Column normalization order.
    dtype : np.dtype, default=np.float32
        Output array data type.

    Returns
    -------
    residual_basis : np.ndarray [shape=(n_features, n_residual)]
        Non-negative residual basis matrix.
    """
    if n_residual <= 0:
        return np.empty((n_features, 0), dtype=dtype)

    res = np.empty((n_features, n_residual), dtype=dtype)
    res[:, 0] = 1.0
    col = 1
    n = np.arange(n_features) + 0.5
    for k in range(1, (n_residual + 1) // 2 + 1):
        if col >= n_residual:
            break
        basis = np.cos(n * (k * np.pi / n_features))
        res[:, col] = basis - basis.min()
        col += 1
        if col < n_residual:
            res[:, col] = basis.max() - basis
            col += 1

    if norm is not None:
        res = util.normalize(res, norm=norm, axis=0)

    return res


@cache(level=10)
def pitch_basis(
    *,
    sr: float | None = None,
    n_fft: int | None = None,
    freq_in: ArrayLike | None = None,
    n_pitches: int = 84,
    fmin: _FloatLike_co | str | None = None,
    intervals: str | Collection[float] = "equal",
    bins_per_octave: int = 12,
    tuning: float = 0.0,
    window: _WindowSpec | None = "triangle",
    harmonics: Sequence[float] | None = None,
    harmonic_weights: Sequence[float] | None = None,
    offset: float = 1e-4,
    n_residual: int = 5,
    residual: ArrayLike | None = None,
    norm: float | None = 2,
    dtype: DTypeLike = np.float32,
) -> np.ndarray:
    """Construct a pitch template basis matrix for decomposition.

    Produces a non-negative spectral basis matrix suitable for initializing
    or constraining non-negative matrix factorization (NMF) or other dictionary-based
    decompositions.

    By default, pitch templates model a harmonic comb decaying as :math:`1/m`,
    supplemented by 5 non-negative Discrete Cosine Transform (DCT) residual templates
    (broadband, low shelf, high shelf, mid-scoop, and mid-hump) to capture transients
    and unpitched noise.

    Parameters
    ----------
    sr : number > 0 [scalar, optional]
        Audio sampling rate. Required if ``freq_in`` is not specified.
    n_fft : int > 0 [scalar, optional]
        Length of the FFT frame. Required if ``freq_in`` is not specified.
    freq_in : np.ndarray [shape=(n_in,)], optional
        Coordinates of input frequency bins. If not provided, computed
        as ``fft_frequencies(sr=sr, n_fft=n_fft)``.
    n_pitches : int > 0 [scalar], default=84
        Number of pitch bands to generate. Default 84 covers 7 octaves.
    fmin : float > 0, str, or None, optional
        Minimum pitch center frequency (or note name in SPN format, e.g. `'C1'`).
        If None, defaults to `'C1'` (~32.7 Hz).
    intervals : str or collection of float, default='equal'
        Tuning / interval system to use:

        - `'equal'`: Equal temperament.
        - `'pythagorean'`: Pythagorean intervals.
        - `'ji3'`, `'ji5'`, `'ji7'`: 3-limit, 5-limit, or 7-limit Just Intonation.
        - Collection of floats in [1, 2): Custom interval set.
    bins_per_octave : int > 0 [scalar], default=12
        Number of bins per octave in the interval system.
    tuning : float [scalar], default=0.0
        Tuning deviation from A440 in fractions of a bin.
    window : str or callable, default='triangle'
        Filter shape for each pitch / harmonic peak:
        `'triangle'`, `'boxcar'`, `'hann'`, or `'gaussian'`.
    harmonics : sequence of float, optional
        Harmonics to include in each pitch template.
        If None, includes all harmonics up to Nyquist with :math:`1/m` decay.
        Pass ``harmonics=[1]`` for fundamental-only templates (transposed pitch filter).
    harmonic_weights : sequence of float, optional
        Weights applied to each harmonic. If None, defaults to :math:`1.0 / m`.
    offset : float >= 0, default=1e-4
        Small additive offset applied to all template entries to ensure strictly positive
        values, preventing multiplicative updates from freezing zero bins.
    n_residual : int >= 0, default=5
        Number of DCT-based residual templates to append for broadband transients/noise.
        Odd numbers (e.g., 1, 3, 5) produce symmetric shelf/hump pairs.
    residual : np.ndarray [shape=(n_in, n_residual)], optional
        Pre-defined residual templates to append instead of the DCT basis.
    norm : {None, number}, default=2
        Column normalization applied to each basis template.
    dtype : np.dtype, default=np.float32
        Data type of the output basis matrix.

    Returns
    -------
    basis : np.ndarray [shape=(n_in, n_components)]
        Non-negative basis matrix with ``n_components = n_pitches + n_residual``.
        Columns 0 to ``n_pitches - 1`` are the pitch templates.
        Columns ``n_pitches`` to ``n_components - 1`` are the residual templates.

    See Also
    --------
    pitch_filterbank
    frequency_filterbank
    librosa.decompose.decompose
    librosa.decompose.pitch_nmf

    Notes
    -----
    This function caches at level 10.

    Examples
    --------
    Construct a pitch template basis covering 7 octaves with 5 residual templates:

    >>> basis = librosa.filters.pitch_basis(sr=22050, n_fft=2048)
    >>> basis.shape
    (1025, 89)

    Construct fundamental-only pitch templates without residual components:

    >>> basis_fund = librosa.filters.pitch_basis(
    ...     sr=22050, n_fft=2048, harmonics=[1], n_residual=0
    ... )
    >>> basis_fund.shape
    (1025, 84)

    Plot the basis templates:

    >>> import matplotlib.pyplot as plt
    >>> fig, ax = plt.subplots()
    >>> img = librosa.display.specshow(
    ...     librosa.amplitude_to_db(basis, ref=np.max),
    ...     sr=22050,
    ...     n_fft=2048,
    ...     y_axis="log",
    ...     ax=ax,
    ... )
    >>> ax.set(
    ...     xlabel="Component", ylabel="Frequency (Hz)", title="Pitch template basis"
    ... )
    >>> fig.colorbar(img, ax=ax, format="%+2.0f dB")
    """
    if freq_in is None:
        if sr is None or n_fft is None:
            raise ParameterValueError("Either freq_in or both sr and n_fft must be provided")
        f_in = fft_frequencies(sr=sr, n_fft=n_fft)
    else:
        f_in = np.asarray(freq_in, dtype=float)

    if f_in.ndim != 1 or len(f_in) == 0:
        raise ParameterShapeError("freq_in must be a non-empty 1D array")
    if len(f_in) > 1 and np.any(np.diff(f_in) < 0):
        raise ParameterValueError("freq_in must be monotonically non-decreasing")

    if fmin is None:
        if intervals == "equal" and n_pitches == 128 and bins_per_octave == 12:
            fmin_ = float(midi_to_hz(0))
        else:
            fmin_ = float(note_to_hz("C1"))
    else:
        fmin_ = util._ensure_hz(fmin)

    f_out = interval_frequencies(
        n_bins=n_pitches,
        fmin=fmin_,
        intervals=intervals,
        bins_per_octave=bins_per_octave,
        tuning=tuning,
    )

    bpo = bins_per_octave
    tol = 2.0 ** (1.0 / (2.0 * bpo)) - 1.0
    K = len(f_in)
    P = len(f_out)
    W_pitch = np.zeros((K, P), dtype=dtype)

    for j, f0 in enumerate(f_out):
        if harmonics is None:
            max_h = max(1, int(np.floor(f_in[-1] / ((1.0 - tol) * f0))))
            h_list = np.arange(1, max_h + 1, dtype=float)
            w_list = 1.0 / h_list
        else:
            h_list = np.asarray(harmonics, dtype=float)
            if harmonic_weights is None:
                w_list = 1.0 / h_list
            else:
                w_list = np.asarray(harmonic_weights, dtype=float)
                if len(w_list) != len(h_list):
                    raise ParameterShapeError(
                        f"harmonic_weights length ({len(w_list)}) must match harmonics length ({len(h_list)})"
                    )

        for m, w in zip(h_list, w_list, strict=True):
            fm = m * f0
            if fm > f_in[-1] + 1e-6:
                continue
            bw = fm * tol
            d = np.abs(f_in - fm)
            in_band = d < bw
            if not np.any(in_band):
                closest = int(np.argmin(d))
                W_pitch[closest, j] += w
                continue

            if window is None or (isinstance(window, str) and window in ("boxcar", "ones", "rect", "rectangular")):
                W_pitch[in_band, j] += w
            elif window in ("triangle", "triang"):
                W_pitch[in_band, j] += w * (1.0 - d[in_band] / bw)
            elif window in ("hann", "hanning"):
                W_pitch[in_band, j] += w * (0.5 + 0.5 * np.cos(np.pi * d[in_band] / bw))
            elif window in ("cosine", "cos"):
                W_pitch[in_band, j] += w * np.cos(0.5 * np.pi * d[in_band] / bw)
            elif window == "gaussian":
                W_pitch[in_band, j] += w * np.exp(-0.5 * (d[in_band] / (bw / 2.0)) ** 2)
            elif callable(window):
                W_pitch[in_band, j] += w * window(d[in_band] / bw)
            else:
                raise ParameterValueError(f"Unsupported window: {window}")

    if residual is not None:
        W_res = np.asarray(residual, dtype=dtype)
        if W_res.ndim == 1:
            W_res = W_res[:, np.newaxis]
        if W_res.shape[0] != K:
            raise ParameterShapeError(f"residual shape {W_res.shape} must have {K} rows to match freq_in")
    else:
        W_res = _dct_residual_basis(K, n_residual=n_residual, norm=norm, dtype=dtype)

    if W_res.shape[1] > 0:
        W = np.hstack([W_pitch, W_res])
    else:
        W = W_pitch

    if offset < 0:
        raise ParameterValueError(f"offset must be non-negative, given: {offset}")
    if offset > 0:
        W = W + offset

    if norm is not None:
        W = util.normalize(W, norm=norm, axis=0)

    return W.astype(dtype)


def __float_window(window_spec):
    """Decorate a window function to support fractional input lengths.

    This function guarantees that for fractional ``x``, the following hold:

    1. ``__float_window(window_function)(x)`` has length ``np.ceil(x)``
    2. all values from ``np.floor(x)`` are set to 0.

    For integer-valued ``x``, there should be no change in behavior.
    """

    def _wrap(n, **kwargs):
        """Wrap the window"""
        n_min, n_max = int(np.floor(n)), int(np.ceil(n))

        window = get_window(window_spec, n_min, **kwargs)

        if len(window) < n_max:
            window = np.pad(window, [(0, n_max - len(window))], mode="constant")
            window[n_min:] = 0.0

        return window

    return _wrap


def _reverse_periodic_window(win: np.ndarray) -> np.ndarray:
    """Reverse a periodic (fftbins=True) window around its center, keeping index 0 fixed."""
    if len(win) <= 1 or np.allclose(win[1:], win[:0:-1], rtol=1e-13, atol=1e-14):
        return win
    out = np.empty_like(win)
    out[0] = win[0]
    out[1:] = win[:0:-1]
    return out


@cache(level=10)
def wavelet_lengths(
    *,
    freqs: ArrayLike,
    sr: float = 22050,
    window: _WindowSpec = "hann",
    filter_scale: float = 1,
    gamma: float | None = 0,
    alpha: float | np.ndarray | None = None,
) -> tuple[NDArray[np.float64], float]:
    """Return length of each filter in a wavelet basis.

    Parameters
    ----------
    freqs : np.ndarray (positive)
        Center frequencies of the filters (in Hz).
        Must be in ascending order.

    sr : number > 0 [scalar]
        Audio sampling rate

    window : str or callable
        Window function to use on filters

    filter_scale : float > 0 [scalar]
        Resolution of filter windows. Larger values use longer windows.

    gamma : number >= 0 [scalar, optional]
        Bandwidth offset for determining filter lengths, as used in
        Variable-Q transforms.

        Bandwidth for the k'th filter is determined by::

            B[k] = alpha[k] * freqs[k] + gamma

        The physical equivalent noise bandwidth (ENBW) of the k'th filter is
        ``(window_bandwidth(window) / filter_scale) * B[k]``.

        ``alpha[k]`` is twice the relative difference between ``freqs[k+1]`` and ``freqs[k-1]``::

            alpha[k] = (freqs[k + 1] - freqs[k - 1]) / (freqs[k + 1] + freqs[k - 1])

        If ``freqs`` follows a geometric progression (as in CQT and VQT), the vector
        ``alpha`` is constant and such that::

            (1 + alpha) * freqs[k-1] = (1 - alpha) * freqs[k+1]

        Furthermore, if ``gamma=0`` (default), ``alpha`` is such that even-``k`` and
        odd-``k`` filters are interleaved::

            freqs[k-1] + B[k-1] = freqs[k+1] - B[k+1]

        If ``gamma=None`` is specified, then ``gamma`` is computed such
        that each filter has bandwidth proportional to the equivalent
        rectangular bandwidth (ERB) at frequency ``freqs[k]``::

            gamma[k] = 24.7 * alpha[k] / 0.108

        as derived by [#]_.

        .. [#] Glasberg, Brian R., and Brian CJ Moore.
            "Derivation of auditory filter shapes from notched-noise data."
            Hearing research 47.1-2 (1990): 103-138.

    alpha : number > 0 [optional]
        Optional pre-computed relative bandwidth parameter.
        Note that this must be provided if ``len(freqs)==1`` because bandwidth cannot be
        inferred from a single frequency.
        Otherwise, if left unspecified, it will be automatically derived by the rules
        specified above.

    Returns
    -------
    lengths : np.ndarray
        The length of each filter.
    f_cutoff : float
        The maximum upper half-ENBW cutoff frequency across all filters,
        computed via `window_bandwidth` as
        ``max(freqs + 0.5 * window_bandwidth(window) * sr / lengths)``.

        This second output serves in cqt and vqt to ensure that all wavelet
        bands remain below the Nyquist frequency.

    Raises
    ------
    ParameterError
        - If ``filter_scale`` is not strictly positive

        - If ``gamma`` is a negative number

        - If any frequencies are <= 0

        - If the frequency array is not sorted in ascending order

    Notes
    -----
    This function caches at level 10.
    """
    freqs = np.asarray(freqs)
    if filter_scale <= 0:
        raise ParameterValueError(f"filter_scale={filter_scale} must be positive")

    if gamma is not None and gamma < 0:
        raise ParameterValueError(f"gamma={gamma} must be non-negative")

    if np.any(freqs <= 0):
        raise ParameterValueError("frequencies must be strictly positive")

    if len(freqs) > 1 and np.any(freqs[:-1] > freqs[1:]):
        raise ParameterValueError(f"Frequency array={freqs} must be in strictly ascending order")

    if alpha is None:
        alpha = _relative_bandwidth(freqs=freqs)
    else:
        alpha = np.asarray(alpha)

    gamma_: _FloatLike_co | np.ndarray
    if gamma is None:
        gamma_ = alpha * 24.7 / 0.108
    else:
        gamma_ = gamma
    # Q should be capitalized here, so we suppress the name warning
    # pylint: disable=invalid-name
    Q = float(filter_scale) / alpha

    # How far up does our highest frequency reach?
    bw = window_bandwidth(window)
    f_cutoff = max(freqs * (1 + 0.5 * bw / Q) + 0.5 * bw * gamma_ / float(filter_scale))

    # Convert frequencies to filter lengths
    lengths = Q * sr / (freqs + gamma_ / alpha)

    return lengths, f_cutoff


def _relative_bandwidth(*, freqs: np.ndarray) -> np.ndarray:
    """Compute the relative bandwidth for each of a set of specified frequencies.

    This function is used as a helper in wavelet basis construction.

    Parameters
    ----------
    freqs : np.ndarray
        The array of frequencies

    Returns
    -------
    alpha : np.ndarray
        Relative bandwidth
    """
    if len(freqs) <= 1:
        raise ParameterShapeError(f"2 or more frequencies are required to compute bandwidths. Given freqs={freqs}")

    # Approximate the local octave resolution around each frequency
    bpo = np.empty_like(freqs)
    logf = np.log2(freqs)
    # Reflect at the lowest and highest frequencies
    bpo[0] = 1 / (logf[1] - logf[0])
    bpo[-1] = 1 / (logf[-1] - logf[-2])

    # For everything else, do a centered difference
    bpo[1:-1] = 2 / (logf[2:] - logf[:-2])

    # Compute relative bandwidths
    alpha: np.ndarray = (2.0 ** (2 / bpo) - 1) / (2.0 ** (2 / bpo) + 1)
    return alpha


@cache(level=10)
def wavelet(
    *,
    freqs: np.ndarray,
    sr: float = 22050,
    window: _WindowSpec = "hann",
    filter_scale: float = 1,
    pad_fft: bool = True,
    norm: float | None = 1,
    dtype: DTypeLike = np.complex64,
    gamma: float = 0,
    alpha: float | None = None,
    **kwargs: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct a wavelet basis using windowed complex sinusoids.

    This function constructs a wavelet filterbank at a specified set of center
    frequencies.

    Parameters
    ----------
    freqs : np.ndarray (positive)
        Center frequencies of the filters (in Hz).
        Must be in ascending order.

    sr : number > 0 [scalar]
        Audio sampling rate

    window : str, tuple, number, or function
        Windowing function to apply to filters.

    filter_scale : float > 0 [scalar]
        Scale of filter windows.
        Small values (<1) use shorter windows for higher temporal resolution.

    pad_fft : bool
        Center-pad all filters up to the nearest integral power of 2.

        By default, padding is done with zeros, but this can be overridden
        by setting the ``mode=`` field in *kwargs*.

    norm : {inf, -inf, 0, float > 0}
        Type of norm to use for basis function normalization.
        See librosa.util.normalize

    dtype : np.dtype
        The data type of the output basis.
        By default, uses 64-bit (single precision) complex floating point.

    gamma : number >= 0
        Bandwidth offset for variable-Q transforms.

    alpha : number > 0 [optional]
        Optional pre-computed relative bandwidth parameter.
        Note that this must be provided if ``len(freqs)==1`` because bandwidth cannot be
        inferred from a single frequency.
        Otherwise, if left unspecified, it will be automatically derived by the rules
        specified above.

    **kwargs : additional keyword arguments
        Arguments to `np.pad()` when ``pad==True``.

    Returns
    -------
    filters : np.ndarray, ``len(filters) == n_bins``
        each ``filters[i]`` is a (complex) time-domain filter
    lengths : np.ndarray, ``len(lengths) == n_bins``
        The (fractional) length of each filter in samples

    See Also
    --------
    wavelet_lengths
    librosa.cqt
    librosa.vqt
    librosa.util.normalize

    Notes
    -----
    This function caches at level 10.

    Examples
    --------
    Create a constant-Q basis

    >>> freqs = librosa.cqt_frequencies(n_bins=84, fmin="C1")
    >>> basis, lengths = librosa.filters.wavelet(freqs=freqs, sr=22050)

    Plot one octave of filters in time and frequency

    >>> import matplotlib.pyplot as plt
    >>> basis, lengths = librosa.filters.wavelet(freqs=freqs, sr=22050)
    >>> fig, ax = plt.subplots(nrows=2, figsize=(10, 6))
    >>> notes = librosa.midi_to_note(np.arange(24, 24 + len(basis)))
    >>> for i, (f, n) in enumerate(zip(basis, notes[:12])):
    ...     f_scale = librosa.util.normalize(f) / 2
    ...     ax[0].plot(i + f_scale.real)
    ...     ax[0].plot(i + f_scale.imag, linestyle=":")
    >>> ax[0].set(
    ...     yticks=np.arange(len(notes[:12])),
    ...     yticklabels=notes[:12],
    ...     ylabel="CQ filters",
    ...     title="CQ filters (one octave, time domain)",
    ...     xlabel="Time (samples at 22050 Hz)",
    ... )
    >>> ax[0].legend(["Real", "Imaginary"])
    >>> F = np.abs(np.fft.fftn(basis, axes=[-1]))
    >>> # Keep only the positive frequencies
    >>> F = F[:, : (1 + F.shape[1] // 2)]
    >>> librosa.display.specshow(F, x_axis="linear", y_axis="cqt_note", ax=ax[1])
    >>> ax[1].set(ylabel="CQ filters", title="CQ filter magnitudes (frequency domain)")
    """
    # Pass-through parameters to get the filter lengths
    lengths, _ = wavelet_lengths(
        freqs=freqs,
        sr=sr,
        window=window,
        filter_scale=filter_scale,
        gamma=gamma,
        alpha=alpha,
    )

    # Build the filters
    filters = []
    for ilen, freq in zip(lengths, freqs, strict=True):
        # Build the filter: note, length will be ceil(ilen)
        sig = np.asarray(util.phasor(np.arange(-ilen // 2, ilen // 2, dtype=float) * 2 * np.pi * freq / sr))

        # Apply the windowing function (reversed around the periodic center so
        # lag-0 circular convolution in vqt matches stft's direct frame orientation)
        sig *= _reverse_periodic_window(__float_window(window)(len(sig)))

        # Normalize
        sig = util.normalize(sig, norm=norm)

        filters.append(sig)

    # Pad and stack
    max_len = max(lengths)
    if pad_fft:
        max_len = int(2.0 ** (np.ceil(np.log2(max_len))))
    else:
        max_len = int(np.ceil(max_len))

    filters = np.asarray([util.pad_center(filt, size=max_len, **kwargs) for filt in filters], dtype=dtype)

    return filters, lengths


@cache(level=10)
def pitch_to_chroma(
    n_input: int,
    *,
    bins_per_octave: int = 12,
    n_chroma: int = 12,
    fmin: _FloatLike_co | str | None = None,
    window: np.ndarray | None = None,
    base: int | np.integer | str = "C",
    dtype: DTypeLike = np.float32,
) -> np.ndarray:
    """Construct a linear transformation matrix to map pitch/Constant-Q bins onto chroma bins.

    Parameters
    ----------
    n_input : int > 0 [scalar]
        Number of input components (pitch or CQT bins)
    bins_per_octave : int > 0 [scalar], default=12
        How many bins per octave in the input representation.
    n_chroma : int > 0 [scalar], default=12
        Number of output bins (per octave) in the chroma.
    fmin : None, float > 0, or str, optional
        Center frequency of the first constant-Q / pitch channel (in Hz) or note name in SPN format (e.g. `'C1'`).
        Default: `note_to_hz('C1')` (~32.7 Hz).
    window : None or np.ndarray, optional
        If provided, the filter bank will be convolved with ``window``.
    base : str or int, default='C'
        The base note name (e.g. `'C'`, `'A'`, `'F#'`) or integer pitch class (0 to 11)
        for the first chroma bin.
    dtype : np.dtype, default=np.float32
        The data type of the output basis matrix.

    Returns
    -------
    pitch_to_chroma : np.ndarray [shape=(n_chroma, n_input)]
        Transformation matrix: ``Chroma = pitch_to_chroma.dot(X)``

    Raises
    ------
    ParameterError
        If ``n_input`` is not an integer multiple of ``n_chroma``.
        If ``base`` is invalid.

    See Also
    --------
    pitch
    logfrequency
    chroma
    cq_to_chroma

    Notes
    -----
    This function caches at level 10.

    Examples
    --------
    Get a CQT, and wrap bins to chroma

    >>> y, sr = librosa.loadx("trumpet")
    >>> CQT = np.abs(librosa.cqt(y, sr=sr))
    >>> chroma_map = librosa.filters.pitch_to_chroma(CQT.shape[0])
    >>> chromagram = chroma_map.dot(CQT)
    >>> chromagram = librosa.util.normalize(chromagram, axis=0)

    >>> import matplotlib.pyplot as plt
    >>> fig, ax = plt.subplots()
    >>> img = librosa.display.specshow(chroma_map, x_axis="cqt_note", ax=ax)
    >>> ax.set(ylabel="Chroma", title="Pitch-to-chroma mapping")
    >>> fig.colorbar(img, ax=ax)
    """
    n_merge = float(bins_per_octave) / n_chroma

    fmin_: _FloatLike_co
    if fmin is None:
        fmin_ = float(note_to_hz("C1"))
    else:
        fmin_ = util._ensure_hz(fmin)

    if np.mod(n_merge, 1) != 0:
        raise ParameterValueError("Incompatible CQ merge: input bins must be an integer multiple of output bins.")

    # Tile the identity to merge fractional bins
    cq_to_ch = np.repeat(np.eye(n_chroma), int(n_merge), axis=1)

    # Roll it left to center on the target bin
    cq_to_ch = np.roll(cq_to_ch, -int(n_merge // 2), axis=1)

    # How many octaves are we repeating?
    n_octaves = np.ceil(float(n_input) / bins_per_octave)

    # Repeat and trim
    cq_to_ch = np.tile(cq_to_ch, int(n_octaves))[:, :n_input]

    # What's the note number of the first bin?
    midi_0 = np.mod(hz_to_midi(fmin_), 12)

    base_midi = util._ensure_pitch_class(base, name="base")

    roll = int(np.round((midi_0 - base_midi) * (n_chroma / 12.0)))

    # Apply the roll
    cq_to_ch = np.roll(cq_to_ch, roll, axis=0)

    if window is not None:
        import scipy.signal

        cq_to_ch = scipy.signal.convolve(cq_to_ch, np.atleast_2d(window), mode="same")

    return cq_to_ch.astype(dtype, copy=False)


@deprecated(version="1.1.0", version_removed="2.0.0")
@cache(level=10)
def cq_to_chroma(
    n_input: int,
    *,
    bins_per_octave: int = 12,
    n_chroma: int = 12,
    fmin: _FloatLike_co | str | None = None,
    window: np.ndarray | None = None,
    base_c: bool = True,
    dtype: DTypeLike = np.float32,
) -> np.ndarray:
    """Construct a linear transformation matrix to map Constant-Q bins onto chroma bins.

    .. deprecated:: 1.1.0
        This function is deprecated and will be removed in version 2.0.0.
        Use `librosa.filters.pitch_to_chroma` instead.

    Parameters
    ----------
    n_input : int > 0 [scalar]
        Number of input components (CQT bins)
    bins_per_octave : int > 0 [scalar]
        How many bins per octave in the CQT
    n_chroma : int > 0 [scalar]
        Number of output bins (per octave) in the chroma
    fmin : None, float > 0, or str
        Center frequency of the first constant-Q channel.
        Default: 'C1' ~= 32.7 Hz
    window : None or np.ndarray
        If provided, the cq_to_chroma filter bank will be
        convolved with ``window``.
    base_c : bool
        If True, the first chroma bin will start at 'C'
        If False, the first chroma bin will start at 'A'
    dtype : np.dtype
        The data type of the output basis.
        By default, uses 32-bit (single-precision) floating point.

    Returns
    -------
    cq_to_chroma : np.ndarray [shape=(n_chroma, n_input)]
        Transformation matrix: ``Chroma = np.dot(cq_to_chroma, CQT)``

    Raises
    ------
    ParameterError
        If ``n_input`` is not an integer multiple of ``n_chroma``

    See Also
    --------
    pitch_to_chroma

    Notes
    -----
    This function caches at level 10.

    Examples
    --------
    Get a CQT, and wrap bins to chroma

    >>> y, sr = librosa.loadx("trumpet")
    >>> CQT = np.abs(librosa.cqt(y, sr=sr))
    >>> chroma_map = librosa.filters.cq_to_chroma(CQT.shape[0])
    >>> chromagram = chroma_map.dot(CQT)
    >>> # Max-normalize each time step
    >>> chromagram = librosa.util.normalize(chromagram, axis=0)
    """
    base = "C" if base_c else "A"
    return pitch_to_chroma(
        n_input,
        bins_per_octave=bins_per_octave,
        n_chroma=n_chroma,
        fmin=fmin,
        window=window,
        base=base,
        dtype=dtype,
    )


@cache(level=10)
def window_bandwidth(window: _WindowSpec, n: int = 1000) -> float:
    """Get the equivalent noise bandwidth (ENBW) of a window function.

    The ENBW of a window is defined by [#]_ (equation 11) as the normalized
    ratio of the sum of squares to the square of sums::

        enbw = n * sum(window**2) / sum(window) ** 2

    .. [#] Harris, F. J.
        "On the use of windows for harmonic analysis with the discrete Fourier transform."
        Proceedings of the IEEE, 66(1), 51-83.  1978.

    Parameters
    ----------
    window : str, tuple, number, callable, or list-like
        A window specification as supported by `get_window`,
        e.g., ``'boxcar'``, ``('asym_hann', 0.25)``, or `scipy.signal.windows.hann`
    n : int > 0
        The number of coefficients to use in estimating the
        window bandwidth

    Returns
    -------
    bandwidth : float
        The equivalent noise bandwidth (in FFT bins) of the
        given window function

    See Also
    --------
    get_window

    Notes
    -----
    This function caches at level 10.
    """
    if callable(window):
        # Only reuse pre-populated WINDOW_BANDWIDTHS entries for known
        # scipy.signal.windows functions at the default n=1000; arbitrary
        # callables (lambdas, closures) may share __name__ and must not
        # collide in the cache.
        mod = getattr(window, "__module__", "")
        name = getattr(window, "__name__", None)
        if n == 1000 and isinstance(mod, str) and mod.startswith("scipy.signal.windows") and name in WINDOW_BANDWIDTHS:
            return WINDOW_BANDWIDTHS[name]
    elif n == 1000 and (isinstance(window, (str, tuple)) or np.isscalar(window)):
        try:
            cached = WINDOW_BANDWIDTHS.get(window)
        except TypeError:
            cached = None
        else:
            if cached is None:
                win = get_window(window, n)
                cached = float(n * np.sum(win**2) / (np.sum(win) ** 2 + util.tiny(win)))
                WINDOW_BANDWIDTHS[window] = cached
            return cached

    win = get_window(window, n)
    return float(n * np.sum(win**2) / (np.sum(win) ** 2 + util.tiny(win)))


def _validate_window_args(Nx: int, *, fftbins: bool) -> int:
    """Validate ``Nx`` and ``fftbins`` to match ``scipy.signal.get_window``."""
    if isinstance(Nx, (bool, np.bool_)) or not util.is_positive_int(Nx):
        raise ParameterValueError(f"Parameter Nx={Nx} is not a positive integer")
    if not isinstance(fftbins, (bool, np.bool_)):
        raise ParameterTypeError(f"Parameter fftbins={fftbins!r} must be a boolean")
    return int(Nx)


def _check_real_scalar(value: Any, name: str) -> float:
    """Validate that a window parameter is a finite real scalar."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ParameterTypeError(f"{name}={value!r} must be a real number")
    val = float(value)
    if not np.isfinite(val):
        raise ParameterValueError(f"{name}={value} must be finite")
    return val


@cache(level=10)
def asym_hann(
    Nx: int,
    skew: float,
    *,
    power: float = 1.0,
    fftbins: bool = True,
) -> NDArray[np.float64]:
    """Construct a peak-centered asymmetric Hann (raised-cosine power) window.

    The window peak is normalized to ``1.0`` at the center coordinate
    ``c = Nx / 2`` (when ``fftbins=True``) or ``c = (Nx - 1) / 2``
    (when ``fftbins=False``). The wider half spans full half-width ``c``,
    and the narrower half is scaled proportionally so that
    ``left_width / (left_width + right_width) == skew``::

        if skew <= 0.5:
            left_width = c * skew / (1.0 - skew)
            right_width = c
        else:
            left_width = c
            right_width = c * (1.0 - skew) / skew

    Within each side's support, the window is evaluated as::

        np.cos(0.5 * np.pi * (n - c) / width) ** (2.0 * power)

    and is zero outside. Limiting cases include the standard symmetric Hann
    window (``skew=0.5, power=1.0``), the square-root Hann window
    (``skew=0.5, power=0.5``), and one-sided half-Hann lobes (``skew=0.0``
    or ``skew=1.0``). Asymmetric raised-cosine windows are used in low-delay
    STFT analysis-synthesis and to trade pre-echo against spectral selectivity
    [#]_ [#]_.

    Parameters
    ----------
    Nx : int > 0
        Length of the window in samples.
    skew : float in [0.0, 1.0]
        Relative left-lobe width controlling asymmetry.
        ``0.5`` produces a symmetric window; values below ``0.5`` have a
        shorter left lobe and longer right lobe; values above ``0.5`` mirror
        this shape.
    power : float > 0.0, default=1.0
        Exponent applied to the raised-cosine lobe.
        ``1.0`` yields an asymmetric Hann window; ``0.5`` yields an
        asymmetric square-root Hann window.
    fftbins : bool, default=True
        If ``True``, create a periodic window for FFT / STFT / VQT analysis
        (evaluated on length ``Nx + 1`` and truncated to ``Nx``).
        If ``False``, create a symmetric-endpoint window of length ``Nx`` for
        filter design.

    Returns
    -------
    window : np.ndarray [shape=(Nx,), dtype=np.float64]
        Peak-centered asymmetric raised-cosine window.

    Raises
    ------
    ParameterError
        If ``Nx`` is not a positive integer, ``skew`` is outside
        ``[0.0, 1.0]``, ``power <= 0.0``, or ``fftbins`` is not boolean.

    See Also
    --------
    get_window
    gamma
    window_bandwidth
    window_sumsquare
    scipy.signal.windows.hann

    Notes
    -----
    For strongly skewed or one-sided settings (``skew`` near ``0.0`` or
    ``1.0``), the effective time-domain support shrinks by up to 2x relative
    to a symmetric Hann window of the same length ``Nx``. This increases the
    equivalent noise bandwidth (ENBW) and may require a larger
    ``filter_scale`` or smaller ``hop_length`` in `librosa.vqt` /
    `librosa.ivqt` to preserve frequency resolution and well-conditioned
    canonical Gabor dual synthesis windows.

    When using `librosa.vqt` with ``gamma=None`` on geometric frequencies,
    setting ``filter_scale = (alpha / 0.108) * window_bandwidth(window)``
    (where ``alpha`` is the constant relative bandwidth) calibrates every
    filter's physical ENBW to ``1.0 * ERB(f) = 0.108 * f + 24.7``.

    Note also that `librosa.pseudo_cqt` discards filter phase (and thus
    time-domain window asymmetry).

    This function caches at level 10.

    References
    ----------
    .. [#] Mauler, Dirk, and Rainer Martin.
        "A low delay, variable resolution, perfect reconstruction spectral
        analysis-synthesis system for speech enhancement."
        In 15th European Signal Processing Conference (EUSIPCO),
        pp. 222-226, 2007.
    .. [#] Wang, Zhong-Qiu, Gordon Wichern, Shinji Watanabe, and Jonathan Le Roux.
        "STFT-Domain Neural Speech Enhancement with Very Low Algorithmic Latency."
        IEEE/ACM Transactions on Audio, Speech, and Language Processing,
        vol. 31, pp. 397-410, 2023.

    Examples
    --------
    Compare ``asym_hann`` across skew values and powers against a symmetric
    Hann window:

    >>> import matplotlib.pyplot as plt
    >>> Nx = 256
    >>> n = np.arange(Nx)
    >>> w_hann = librosa.filters.get_window("hann", Nx)
    >>> w_skew20 = librosa.filters.asym_hann(Nx, skew=0.2)
    >>> w_skew80 = librosa.filters.asym_hann(Nx, skew=0.8)
    >>> w_sqrt_hann = librosa.filters.asym_hann(Nx, skew=0.5, power=0.5)
    >>> w_sqrt_20 = librosa.filters.asym_hann(Nx, skew=0.2, power=0.5)
    >>> fig, ax = plt.subplots(nrows=2, sharex=True, sharey=True, figsize=(8, 5))
    >>> ax[0].plot(n, w_hann, "--", color="k", label="hann")
    >>> ax[0].plot(n, w_skew20, label="skew=0.2")
    >>> ax[0].plot(n, w_skew80, label="skew=0.8")
    >>> ax[0].set(title="Effect of skew (power=1.0)", ylabel="Amplitude")
    >>> ax[0].legend(loc="upper right")
    >>> ax[1].plot(n, w_sqrt_hann, "--", color="k", label="sqrt(hann)")
    >>> ax[1].plot(n, w_skew20, label="skew=0.2, power=1.0")
    >>> ax[1].plot(n, w_sqrt_20, label="skew=0.2, power=0.5")
    >>> ax[1].set(title="Effect of power", xlabel="Sample", ylabel="Amplitude")
    >>> ax[1].legend(loc="upper right")
    >>> fig.tight_layout()
    """
    skew_f = _check_real_scalar(skew, "skew")
    if skew_f < 0.0 or skew_f > 1.0:
        raise ParameterValueError(f"skew={skew} must be in [0.0, 1.0]")

    power_f = _check_real_scalar(power, "power")
    if power_f <= 0.0:
        raise ParameterValueError(f"power={power} must be strictly positive")

    nx = _validate_window_args(Nx, fftbins=fftbins)
    if nx == 1:
        return np.ones(1, dtype=np.float64)

    m = nx + 1 if fftbins else nx
    c = (m - 1) / 2.0
    n = np.arange(nx, dtype=np.float64)
    w = np.zeros(nx, dtype=np.float64)

    if skew_f <= 0.5:
        left_width = c * skew_f / (1.0 - skew_f)
        right_width = c
    else:
        left_width = c
        right_width = c * (1.0 - skew_f) / skew_f

    if left_width > 0.0:
        left_mask = (n > c - left_width) & (n <= c)
        w[left_mask] = np.clip(np.cos(0.5 * np.pi * (n[left_mask] - c) / left_width), 0.0, None) ** (2.0 * power_f)

    if right_width > 0.0:
        right_mask = (n >= c) & (n < c + right_width)
        w[right_mask] = np.clip(np.cos(0.5 * np.pi * (n[right_mask] - c) / right_width), 0.0, None) ** (2.0 * power_f)

    w[n == c] = 1.0
    return w


@cache(level=10)
def gamma(
    Nx: int,
    order: float,
    decay: float,
    *,
    reverse: bool = False,
    fftbins: bool = True,
) -> NDArray[np.float64]:
    """Construct a peak-centered gamma / gammatone envelope window.

    Gammatone envelopes model the impulse response of auditory filters
    [#]_ [#]_ and are used for complex-valued auditory frequency analysis and
    synthesis [#]_. Because the gamma function has infinite exponential support,
    the dimensionless ``decay`` parameter fixes the time constant
    ``tau = c / decay`` relative to the half-width ``c`` (``c = Nx / 2`` for
    ``fftbins=True``, ``c = (Nx - 1) / 2`` for ``fftbins=False``), ensuring
    scale-invariant shape and edge attenuation across variable-length
    CQT/VQT filter banks.

    With mode offset ``u0 = (order - 1) * tau`` and relative coordinate
    ``t = n - c`` (or ``t = c - n`` when ``reverse=True``), the window is
    normalized to peak height ``1.0`` at ``t == 0``::

        # order == 1.0 (t >= 0)
        w = np.exp(-t / tau)

        # order > 1.0 (u = t + u0 > 0)
        r = u / u0
        w = (r ** (order - 1)) * np.exp(-(order - 1) * (r - 1))

    and is zero outside the positive support (evaluated in log-space for
    numerical stability at large ``order``).

    Parameters
    ----------
    Nx : int > 0
        Length of the window in samples.
    order : float >= 1.0
        Gamma / gammatone filter order. ``order=4.0`` is the classic auditory
        gammatone envelope; ``order=1.0`` yields a one-sided exponential decay.
    decay : float > order - 1.0
        Dimensionless decay rate ``c / tau`` controlling the number of time
        constants spanning the half-width ``c``. Requiring
        ``decay > order - 1.0`` guarantees the pre-peak rise fits within
        ``[0, c)`` without left-edge truncation. Larger ``decay`` lowers
        right-edge truncation leakage at the cost of shorter effective support
        (higher ENBW).
    reverse : bool, default=False
        If ``False`` (default), the window has a sharp left onset and a
        decaying right tail (a forward-skewed analysis window matched to
        decaying envelopes, which exhibits pre-echo before impulses in
        `librosa.stft` and `librosa.vqt`).
        If ``True``, mirror the envelope around the center ``c`` (putting the
        exponential tail on the left and the sharp onset on the right); in
        `librosa.vqt`, this produces a peak-aligned causal gammatone impulse
        response with minimal pre-echo and exponential ringing after impulses.
    fftbins : bool, default=True
        If ``True``, create a periodic window for FFT / STFT / VQT analysis
        (evaluated on length ``Nx + 1`` and truncated to ``Nx``).
        If ``False``, create a symmetric-endpoint window of length ``Nx`` for
        filter design.

    Returns
    -------
    window : np.ndarray [shape=(Nx,), dtype=np.float64]
        Peak-centered gamma / gammatone envelope window.

    Raises
    ------
    ParameterError
        If ``Nx`` is not a positive integer, ``order < 1.0``,
        ``decay <= order - 1.0``, or ``reverse`` / ``fftbins`` is not boolean.

    See Also
    --------
    get_window
    asym_hann
    window_bandwidth
    wavelet

    Notes
    -----
    Because the gamma envelope is strongly skewed (and strictly zero on most
    of one side of the center), its effective support is shorter than that of
    a symmetric Hann window of the same length ``Nx``. This increases the
    equivalent noise bandwidth (ENBW) and may require a larger
    ``filter_scale`` or smaller ``hop_length`` in `librosa.vqt` /
    `librosa.ivqt` to preserve frequency resolution and well-conditioned
    canonical Gabor dual synthesis windows.

    When using `librosa.vqt` with ``gamma=None`` on geometric frequencies,
    setting ``filter_scale = (alpha / 0.108) * window_bandwidth(window)``
    (where ``alpha`` is the constant relative bandwidth) calibrates every
    filter's physical ENBW to ``1.0 * ERB(f) = 0.108 * f + 24.7``.

    Note also that `librosa.pseudo_cqt` discards filter phase (and thus
    time-domain window asymmetry).

    This function caches at level 10.

    References
    ----------
    .. [#] Aertsen, Ad M. H. J., and Peter I. M. Johannesma.
        "Spectro-temporal receptive fields of auditory neurons in the
        grassfrog. I. Characterization of tonal and natural stimuli."
        Biological Cybernetics, vol. 38, no. 4, pp. 223-234, 1980.
    .. [#] Patterson, Roy D., Ken Robinson, John Holdsworth, David McKeown,
        C. Zhang, and Michael Allerhand.
        "Complex sounds and auditory images."
        In Auditory Physiology and Perception, pp. 429-446. Pergamon, 1992.
    .. [#] Hohmann, Volker.
        "Frequency analysis and synthesis using a gammatone filterbank."
        Acta Acustica united with Acustica, vol. 88, no. 3, pp. 433-442, 2002.

    Examples
    --------
    Compare gammatone envelopes across orders, reversal, ``asym_hann``, and
    a symmetric Hann window:

    >>> import matplotlib.pyplot as plt
    >>> Nx = 256
    >>> n = np.arange(Nx)
    >>> w_hann = librosa.filters.get_window("hann", Nx)
    >>> w_g1 = librosa.filters.gamma(Nx, order=1.0, decay=10.0)
    >>> w_g4 = librosa.filters.gamma(Nx, order=4.0, decay=20.0)
    >>> w_g8 = librosa.filters.gamma(Nx, order=8.0, decay=30.0)
    >>> w_g4_rev = librosa.filters.gamma(Nx, order=4.0, decay=20.0, reverse=True)
    >>> w_ah = librosa.filters.asym_hann(Nx, skew=0.2)
    >>> fig, ax = plt.subplots(nrows=2, sharex=True, sharey=True, figsize=(8, 5))
    >>> ax[0].plot(n, w_hann, "--", color="k", label="hann")
    >>> ax[0].plot(n, w_g1, label="order=1, decay=10")
    >>> ax[0].plot(n, w_g4, label="order=4, decay=20")
    >>> ax[0].plot(n, w_g8, label="order=8, decay=30")
    >>> ax[0].set(title="Gammatone envelopes across orders", ylabel="Amplitude")
    >>> ax[0].legend(loc="upper right")
    >>> ax[1].plot(n, w_ah, "--", color="k", label="asym_hann(skew=0.2)")
    >>> ax[1].plot(n, w_g4, label="order=4, decay=20")
    >>> ax[1].plot(n, w_g4_rev, label="order=4, decay=20, reverse=True")
    >>> ax[1].set(
    ...     title="Reversal and comparison to asym_hann",
    ...     xlabel="Sample",
    ...     ylabel="Amplitude",
    ... )
    >>> ax[1].legend(loc="upper right")
    >>> fig.tight_layout()
    """
    order_f = _check_real_scalar(order, "order")
    if order_f < 1.0:
        raise ParameterValueError(f"order={order} must be >= 1.0")

    decay_f = _check_real_scalar(decay, "decay")
    if decay_f <= order_f - 1.0:
        raise ParameterValueError(f"decay={decay} must be strictly greater than order - 1 ({order_f - 1.0})")

    if not isinstance(reverse, (bool, np.bool_)):
        raise ParameterTypeError(f"reverse={reverse!r} must be a boolean")

    nx = _validate_window_args(Nx, fftbins=fftbins)
    if nx == 1:
        return np.ones(1, dtype=np.float64)

    m = nx + 1 if fftbins else nx
    c = (m - 1) / 2.0
    n = np.arange(nx, dtype=np.float64)
    tau = c / decay_f
    t = (c - n) if reverse else (n - c)
    w = np.zeros(nx, dtype=np.float64)

    if order_f == 1.0:
        mask = t >= 0.0
        w[mask] = np.exp(-t[mask] / tau)
    else:
        u0 = (order_f - 1.0) * tau
        u = t + u0
        mask = u > 0.0
        r = u[mask] / u0
        w[mask] = np.exp((order_f - 1.0) * (np.log(r) - (r - 1.0)))

    return w


@cache(level=10)
def get_window(window: _WindowSpec, Nx: int, *, fftbins: bool = True) -> np.ndarray:
    """Compute a window function.

    This is a wrapper for `scipy.signal.get_window` that additionally
    supports peak-centered asymmetric windows (`asym_hann`, `gamma`),
    callable windows, and pre-computed window arrays.

    Parameters
    ----------
    window : str, tuple, number, callable, or list-like
        The window specification:

        - If string, it's the name of the window function (e.g., ``'hann'``).
        - If tuple, it's the name of the window function and any parameters
          (e.g., ``('kaiser', 4.0)``). In addition to all `scipy.signal.get_window`
          tuples, librosa supports:

          - ``('asym_hann', skew)`` or ``('asym_hann', skew, power)``:
            Peak-centered asymmetric Hann window; see `asym_hann` for details.
          - ``('gamma', order, decay)`` or ``('gamma', order, decay, reverse)``:
            Peak-centered gamma / gammatone envelope (use ``reverse=True`` for
            a causal gammatone impulse response in `librosa.vqt`); see `gamma`
            for details.

        - If numeric, it is treated as the beta parameter of the ``'kaiser'``
          window, as in `scipy.signal.get_window`.
        - If callable, it's a function that accepts one integer argument
          (the window length).
        - If list-like, it's a pre-computed window of the correct length ``Nx``.

    Nx : int > 0
        The length of the window

    fftbins : bool, optional
        If True (default), create a periodic window for use with FFT
        If False, create a symmetric window for filter design applications.

    Returns
    -------
    get_window : np.ndarray
        A window of length ``Nx`` and type ``window``

    Raises
    ------
    ParameterError
        If ``window`` is supplied as a vector of length != ``Nx``,
        if asymmetric window parameters are out of range, or if ``window``
        is otherwise mis-specified.

    See Also
    --------
    scipy.signal.get_window
    asym_hann
    gamma
    window_bandwidth

    Notes
    -----
    This function caches at level 10.

    Examples
    --------
    Construct a standard periodic Hann window:

    >>> w = librosa.filters.get_window("hann", 8)
    >>> w
    array([0.   , 0.146, 0.5  , 0.854, 1.   , 0.854, 0.5  , 0.146])

    Construct a peak-centered asymmetric Hann window and a gamma envelope:

    >>> w_asym = librosa.filters.get_window(("asym_hann", 0.25), 8)
    >>> w_gamma = librosa.filters.get_window(("gamma", 4.0, 20.0), 8)
    >>> int(np.argmax(w_asym)), int(np.argmax(w_gamma))
    (4, 4)
    """
    if callable(window):
        return window(Nx)

    elif (
        isinstance(window, tuple)
        and len(window) > 0
        and isinstance(window[0], str)
        and window[0] in ("asym_hann", "gamma")
    ):
        if window[0] == "asym_hann":
            if len(window) == 2:
                return asym_hann(Nx, window[1], fftbins=fftbins)
            if len(window) == 3:
                return asym_hann(Nx, window[1], power=window[2], fftbins=fftbins)
            raise ParameterValueError(
                f"'asym_hann' window expects ('asym_hann', skew) or ('asym_hann', skew, power), got {window!r}"
            )
        if len(window) == 3:
            return gamma(Nx, window[1], window[2], fftbins=fftbins)
        if len(window) == 4:
            return gamma(Nx, window[1], window[2], reverse=window[3], fftbins=fftbins)
        raise ParameterValueError(
            f"'gamma' window expects ('gamma', order, decay) or ('gamma', order, decay, reverse), got {window!r}"
        )

    elif isinstance(window, str) and window in ("asym_hann", "gamma"):
        raise ParameterValueError(f"Window {window!r} requires parameters as a tuple")

    elif isinstance(window, (str, tuple)) or np.isscalar(window):
        import scipy.signal

        win: np.ndarray = scipy.signal.get_window(window, Nx, fftbins=fftbins)  # type: ignore
        return win

    elif isinstance(window, (np.ndarray, list)):
        if len(window) == Nx:
            return np.asarray(window)

        raise ParameterShapeError(f"Window size mismatch: {len(window):d} != {Nx:d}")
    else:
        raise ParameterTypeError(f"Invalid window specification: {window!r}")


@cache(level=10)
def _multirate_fb(
    center_freqs: np.ndarray | None = None,
    sample_rates: np.ndarray | None = None,
    Q: float = 25.0,
    passband_ripple: float = 1,
    stopband_attenuation: float = 50,
    ftype: Literal["butter", "cheby1", "cheby2", "ellip"] = "ellip",
    flayout: Literal["ba", "sos", "zpk"] = "sos",
) -> tuple[list[Any], np.ndarray]:
    r"""Construct a multirate filterbank.

     A filter bank consists of multiple band-pass filters which divide the input signal
     into subbands. In the case of a multirate filter bank, the band-pass filters
     operate with resampled versions of the input signal, e.g. to keep the length
     of a filter constant while shifting its center frequency.

     This implementation uses `scipy.signal.iirdesign` to design the filters.

    Parameters
    ----------
    center_freqs : np.ndarray [shape=(n,), dtype=float]
        Center frequencies of the filter kernels.
        Also defines the number of filters in the filterbank.

    sample_rates : np.ndarray [shape=(n,), dtype=float]
        Samplerate for each filter (used for multirate filterbank).

    Q : float
        Q factor (influences the filter bandwidth).

    passband_ripple : float
        The maximum loss in the passband (dB)
        See `scipy.signal.iirdesign` for details.

    stopband_attenuation : float
        The minimum attenuation in the stopband (dB)
        See `scipy.signal.iirdesign` for details.

    ftype : str
        The type of IIR filter to design
        See `scipy.signal.iirdesign` for details.

    flayout : str
        Valid `output` argument for `scipy.signal.iirdesign`.

        - If `ba`, returns numerators/denominators of the transfer functions,
          used for filtering with `scipy.signal.filtfilt`.
          Can be unstable for high-order filters.

        - If `sos`, returns a series of second-order filters,
          used for filtering with `scipy.signal.sosfiltfilt`.
          Minimizes numerical precision errors for high-order filters, but is slower.

        - If `zpk`, returns zeros, poles, and system gains of the transfer functions.

    Returns
    -------
    filterbank : list [shape=(n,), dtype=float]
        Each list entry comprises the filter coefficients for a single filter.
    sample_rates : np.ndarray [shape=(n,), dtype=float]
        Samplerate for each filter.

    Raises
    ------
    ParameterError
        If ``center_freqs`` is ``None``.
        If ``sample_rates`` is ``None``.
        If ``center_freqs.shape`` does not match ``sample_rates.shape``.

    See Also
    --------
    scipy.signal.iirdesign

    Notes
    -----
    This function caches at level 10.
    """
    if center_freqs is None:
        raise ParameterValueError("center_freqs must be provided.")

    if sample_rates is None:
        raise ParameterValueError("sample_rates must be provided.")

    if center_freqs.shape != sample_rates.shape:
        raise ParameterShapeError("Number of provided center_freqs and sample_rates must be equal.")

    nyquist = 0.5 * sample_rates
    filter_bandwidths = center_freqs / float(Q)

    filterbank = []

    for cur_center_freq, cur_nyquist, cur_bw in zip(center_freqs, nyquist, filter_bandwidths, strict=True):
        passband_freqs = [
            cur_center_freq - 0.5 * cur_bw,
            cur_center_freq + 0.5 * cur_bw,
        ] / cur_nyquist
        stopband_freqs = [
            cur_center_freq - cur_bw,
            cur_center_freq + cur_bw,
        ] / cur_nyquist

        import scipy.signal

        cur_filter = scipy.signal.iirdesign(
            passband_freqs,
            stopband_freqs,
            passband_ripple,
            stopband_attenuation,
            analog=False,
            ftype=ftype,
            output=flayout,
        )

        filterbank.append(cur_filter)

    return filterbank, sample_rates


@cache(level=10)
def mr_frequencies(tuning: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""Generate center frequencies and sample rate pairs.

    This function will return center frequency and corresponding sample rates
    to obtain similar pitch filterbank settings as described in [#]_.
    Instead of starting with MIDI pitch `A0`, we start with `C0`.

    .. [#] Müller, Meinard.
           "Information Retrieval for Music and Motion."
           Springer Verlag. 2007.

    Parameters
    ----------
    tuning : float [scalar]
        Tuning deviation from A440, measure as a fraction of the equally
        tempered semitone (1/12 of an octave).

    Returns
    -------
    center_freqs : np.ndarray [shape=(n,), dtype=float]
        Center frequencies of the filter kernels.
        Also defines the number of filters in the filterbank.
    sample_rates : np.ndarray [shape=(n,), dtype=float]
        Sample rate for each filter, used for multirate filterbank.

    See Also
    --------
    librosa.filters.semitone_filterbank

    Notes
    -----
    This function caches at level 10.
    """
    center_freqs = np.asarray(midi_to_hz(np.arange(24 + tuning, 109 + tuning)))

    sample_rates = np.asarray(
        len(np.arange(0, 36))
        * [
            882.0,
        ]
        + len(np.arange(36, 70))
        * [
            4410.0,
        ]
        + len(np.arange(70, 85))
        * [
            22050.0,
        ]
    )

    return center_freqs, sample_rates


# Private helper to let librosa.iirt avoid emitting a duplicate flayout='ba'
# deprecation warning; fold back into semitone_filterbank once flayout='ba'
# is removed in 2.0.0.
def _semitone_filterbank(
    *,
    center_freqs: np.ndarray | None = None,
    tuning: float = 0.0,
    sample_rates: np.ndarray | None = None,
    flayout: Literal["ba", "sos"] = "ba",
    **kwargs: Any,
) -> tuple[list[Any], np.ndarray]:
    if (center_freqs is None) and (sample_rates is None):
        center_freqs, sample_rates = mr_frequencies(tuning)

    filterbank, fb_sample_rates = _multirate_fb(
        center_freqs=center_freqs, sample_rates=sample_rates, flayout=flayout, **kwargs
    )

    return filterbank, fb_sample_rates


@future_default(param_name="flayout", old_default="ba", new_default="sos", version="2.0.0")
@cache(level=10)
def semitone_filterbank(
    *,
    center_freqs: np.ndarray | None = None,
    tuning: float = 0.0,
    sample_rates: np.ndarray | None = None,
    flayout: Literal["ba", "sos"] = "ba",
    **kwargs: Any,
) -> tuple[list[Any], np.ndarray]:
    r"""Construct a multi-rate IIR band-pass filter bank at specified center frequencies and sample rates.

    By default, these center frequencies are set equal to the 88 fundamental
    frequencies of the grand piano keyboard, according to a pitch tuning standard
    of A440, that is, note A above middle C set to 440 Hz. The center frequencies
    are tuned to the twelve-tone equal temperament, which means that they grow
    exponentially at a rate of 2**(1/12), that is, twelve notes per octave.

    The A440 tuning can be changed by the user while keeping twelve-tone equal
    temperament. While A440 is currently the international standard in the music
    industry (ISO 16), some orchestras tune to A441-A445, whereas baroque musicians
    tune to A415.

    See [#]_ for details.

    .. [#] Müller, Meinard.
           "Information Retrieval for Music and Motion."
           Springer Verlag. 2007.

    Parameters
    ----------
    center_freqs : np.ndarray [shape=(n,), dtype=float]
        Center frequencies of the filter kernels.
        Also defines the number of filters in the filterbank.
    tuning : float [scalar]
        Tuning deviation from A440 as a fraction of a semitone (1/12 of an octave
        in equal temperament).
    sample_rates : np.ndarray [shape=(n,), dtype=float]
        Sample rates of each filter in the multirate filterbank.
    flayout : str
        - If `ba`, the standard difference equation is used for filtering with `scipy.signal.filtfilt`.
          Can be unstable for high-order filters.
        - If `sos`, a series of second-order filters is used for filtering with `scipy.signal.sosfiltfilt`.
          Minimizes numerical precision errors for high-order filters, but is slower.

        .. deprecated:: 1.1.0
            ``flayout='ba'`` is deprecated and will be removed in version 2.0.0.
            Use ``flayout='sos'`` instead. The default value will change from
            ``'ba'`` to ``'sos'`` in version 2.0.0.
    **kwargs : additional keyword arguments
        Additional arguments to the private function `_multirate_fb()`.

    Returns
    -------
    filterbank : list [shape=(n,), dtype=float]
        Each list entry contains the filter coefficients for a single filter.
    fb_sample_rates : np.ndarray [shape=(n,), dtype=float]
        Sample rate for each filter.

    See Also
    --------
    librosa.cqt
    librosa.iirt
    librosa.filters.mr_frequencies
    scipy.signal.iirdesign

    Notes
    -----
    This function caches at level 10.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import scipy.signal
    >>> semitone_filterbank, sample_rates = librosa.filters.semitone_filterbank(
    ...     center_freqs=librosa.midi_to_hz(np.arange(60, 72)),
    ...     sample_rates=np.repeat(4410.0, 12),
    ...     flayout="sos",
    ... )
    >>> magnitudes = []
    >>> for cur_sr, cur_filter in zip(sample_rates, semitone_filterbank):
    ...     w, h = scipy.signal.freqz_sos(cur_filter, fs=cur_sr, worN=1025)
    ...     magnitudes.append(20 * np.log10(np.abs(h)))
    >>> fig, ax = plt.subplots(figsize=(12, 6))
    >>> img = librosa.display.specshow(
    ...     np.array(magnitudes),
    ...     x_axis="hz",
    ...     sr=4410,
    ...     y_coords=librosa.midi_to_hz(np.arange(60, 72)),
    ...     vmin=-60,
    ...     vmax=3,
    ...     ax=ax,
    ... )
    >>> librosa.display.colorbar_db(img)
    >>> ax.set(
    ...     xlim=[200, 600],
    ...     yticks=librosa.midi_to_hz(np.arange(60, 72)),
    ...     title="Magnitude Responses of the Pitch Filterbank",
    ...     xlabel="Frequency (Hz)",
    ...     ylabel="Semitone filter center frequency (Hz)",
    ... )
    """
    if flayout == "ba":
        warnings.warn(
            "flayout='ba' is deprecated as of librosa version 1.1.0 and will be removed "
            "in version 2.0.0. Use flayout='sos' instead.",
            category=FutureWarning,
            stacklevel=3,
        )

    return _semitone_filterbank(
        center_freqs=center_freqs,
        tuning=tuning,
        sample_rates=sample_rates,
        flayout=flayout,
        **kwargs,
    )


@jit(nopython=True, cache=True)
def __window_ss_fill(x, win_sq, n_frames, hop_length):  # pragma: no cover
    """Compute the sum-square envelope of a window."""
    n = len(x)
    n_fft = len(win_sq)
    for i in range(n_frames):
        sample = i * hop_length
        x[sample : min(n, sample + n_fft)] += win_sq[: max(0, min(n_fft, n - sample))]


def window_sumsquare(
    *,
    window: _WindowSpec,
    n_frames: int,
    hop_length: int = 512,
    win_length: int | None = None,
    n_fft: int = 2048,
    dtype: DTypeLike = np.float32,
    norm: float | None = None,
) -> np.ndarray:
    """Compute the sum-square envelope of a window function at a given hop length.

    This is used to estimate modulation effects induced by windowing observations
    in short-time Fourier transforms.

    Parameters
    ----------
    window : str, tuple, number, callable, or list-like
        Window specification, as in `get_window`
    n_frames : int > 0
        The number of analysis frames
    hop_length : int > 0
        The number of samples to advance between frames
    win_length : [optional]
        The length of the window function.  By default, this matches ``n_fft``.
    n_fft : int > 0
        The length of each analysis frame.
    dtype : np.dtype
        The data type of the output
    norm : {np.inf, -np.inf, 0, float > 0, None}
        Normalization mode used in window construction.
        Note that this does not affect the squaring operation.

    Returns
    -------
    wss : np.ndarray, shape=``(n_fft + hop_length * (n_frames - 1))``
        The sum-squared envelope of the window function

    Examples
    --------
    For a fixed frame length (2048), compare modulation effects for a Hann window
    at different hop lengths:

    >>> n_frames = 50
    >>> wss_256 = librosa.filters.window_sumsquare(
    ...     window="hann", n_frames=n_frames, hop_length=256
    ... )
    >>> wss_512 = librosa.filters.window_sumsquare(
    ...     window="hann", n_frames=n_frames, hop_length=512
    ... )
    >>> wss_1024 = librosa.filters.window_sumsquare(
    ...     window="hann", n_frames=n_frames, hop_length=1024
    ... )

    >>> import matplotlib.pyplot as plt
    >>> fig, ax = plt.subplots(nrows=3, sharey=True)
    >>> ax[0].plot(wss_256)
    >>> ax[0].set(title="hop_length=256")
    >>> ax[1].plot(wss_512)
    >>> ax[1].set(title="hop_length=512")
    >>> ax[2].plot(wss_1024)
    >>> ax[2].set(title="hop_length=1024")
    """
    if win_length is None:
        win_length = n_fft

    n = n_fft + hop_length * (n_frames - 1)
    x = np.zeros(n, dtype=dtype)

    # Compute the squared window at the desired length
    win_sq = get_window(window, win_length)
    win_sq = util.normalize(win_sq, norm=norm) ** 2
    win_sq = util.pad_center(win_sq, size=n_fft)

    # Fill the envelope
    __window_ss_fill(x, win_sq, n_frames, hop_length)

    return x


@cache(level=10)
def diagonal_filter(
    window: _WindowSpec,
    n: int,
    *,
    slope: float = 1.0,
    angle: float | None = None,
    zero_mean: bool = False,
) -> np.ndarray:
    """Build a two-dimensional diagonal filter.

    This is primarily used for smoothing recurrence or self-similarity matrices.

    Parameters
    ----------
    window : str, tuple, number, callable, or list-like
        The window function to use for the filter.

        See `get_window` for details.

        Note that the window used here should be non-negative.

    n : int > 0
        the length of the filter

    slope : float
        The slope of the diagonal filter to produce

    angle : float or None
        If given, the slope parameter is ignored,
        and angle directly sets the orientation of the filter (in radians).
        Otherwise, angle is inferred as `arctan(slope)`.

    zero_mean : bool
        If True, a zero-mean filter is used.
        Otherwise, a non-negative averaging filter is used.

        This should be enabled if you want to enhance paths and suppress
        blocks.

    Returns
    -------
    kernel : np.ndarray, shape=[(m, m)]
        The 2-dimensional filter kernel

    Notes
    -----
    This function caches at level 10.
    """
    if angle is None:
        angle = np.arctan(slope)

    win: np.ndarray = np.diag(get_window(window, n, fftbins=False))

    if not np.isclose(angle, np.pi / 4):
        import scipy.ndimage

        win = scipy.ndimage.rotate(win, 45 - angle * 180 / np.pi, order=5, prefilter=False)

    np.clip(win, 0, None, out=win)
    win /= win.sum()

    if zero_mean:
        win -= win.mean()

    return win


@cache(level=10)
def checkerboard_kernel(
    n: int,
    *,
    window: _WindowSpec | None = None,
    var: float = 0.5,
    norm: bool | float | None = 1,
    zero_mean: bool = False,
    dtype: DTypeLike = np.float32,
) -> np.ndarray:
    """Build a 2-dimensional checkerboard filter kernel for novelty detection.

    This kernel is primarily used for detecting structural transitions along the
    main diagonal of self-similarity and recurrence matrices (Foote's method) [#]_.

    A checkerboard kernel has positive values on the main diagonal quadrants
    (representing coherent self-similarity within homogeneous sections) and
    negative values on the off-diagonal quadrants (representing anti-coherence
    or cross-similarity across section boundaries).

    .. [#] Foote, Jonathan.
        "Automatic audio segmentation using a measure of audio novelty."
        In 2000 IEEE International Conference on Multimedia and Expo (ICME),
        vol. 1, pp. 452-455. IEEE, 2000.

    Parameters
    ----------
    n : int > 0
        The length of the kernel along each dimension (produces an ``(n, n)`` matrix).
    window : str, tuple, number, callable, list-like, or None, default=None
        Window function for tapering the kernel:

        - ``None`` (default) or ``"ones"`` or ``"boxcar"``: classic box checkerboard without tapering.
        - ``"gaussian"``: Gaussian tapering with standard deviation
          ``var * (n - 1) / 2``, matching `libfmp` [#]_.
        - Any other window specification supported by `get_window` (e.g. ``"hann"``,
          ``("kaiser", 4.0)``).

    var : float > 0, default=0.5
        Variance parameter when ``window="gaussian"``. Ignored for other windows.
    norm : bool, float, or None, default=1
        Normalization applied to the kernel:

        - 1 or True: :math:`L_1`-normalization (sum of absolute values equals 1).
        - float: :math:`L_p`-normalization via `librosa.util.normalize`.
        - None or False: unnormalized.

    zero_mean : bool, default=False
        If True, subtract the mean so the kernel strictly sums to zero.
        (Note: symmetric checkerboard kernels with symmetric windows are already zero-mean).
    dtype : np.dtype, default=np.float32
        Data type of the output kernel.

    Returns
    -------
    kernel : np.ndarray, shape=(n, n)
        The 2D checkerboard filter kernel.

    See Also
    --------
    diagonal_filter
    librosa.segment.diagonal_convolve
    librosa.segment.recurrence_novelty

    Notes
    -----
    This function caches at level 10.

    References
    ----------
    .. [#] Müller, Meinard.
        "Fundamentals of music processing: Audio, analysis, algorithms, applications."
        Springer, 2015.

    Examples
    --------
    Construct a boxcar checkerboard kernel (unwindowed):

    >>> K_box = librosa.filters.checkerboard_kernel(33)

    Construct a Gaussian-tapered checkerboard kernel:

    >>> K_gauss = librosa.filters.checkerboard_kernel(33, window="gaussian", var=0.5)

    Plot both kernels:

    >>> import matplotlib.pyplot as plt
    >>> fig, ax = plt.subplots(ncols=2, figsize=(8, 4), sharey=True)
    >>> img0 = librosa.display.specshow(K_box, cmap="coolwarm", ax=ax[0])
    >>> ax[0].set(title="Boxcar Checkerboard")
    >>> fig.colorbar(img0, ax=ax[0], orientation="horizontal")
    >>> img1 = librosa.display.specshow(K_gauss, cmap="coolwarm", ax=ax[1])
    >>> ax[1].set(title="Gaussian Checkerboard (var=0.5)")
    >>> fig.colorbar(img1, ax=ax[1], orientation="horizontal")
    """
    if n <= 0:
        raise ParameterValueError(f"n={n} must be strictly positive")

    coord = np.arange(n) - (n - 1) / 2.0
    s = np.sign(coord)

    w: np.ndarray
    if window is None or (isinstance(window, str) and window in ("boxcar", "ones", "rect", "rectangular")):
        w = np.ones(n, dtype=dtype)
    elif isinstance(window, str) and window == "gaussian":
        if var <= 0:
            raise ParameterValueError(f"var={var} must be strictly positive")
        std = var * (n - 1) / 2.0
        w = get_window(("gaussian", std), n, fftbins=False).astype(dtype)
    else:
        w = get_window(window, n, fftbins=False).astype(dtype)

    v = s * w
    kernel: np.ndarray = np.outer(v, v).astype(dtype)

    if norm is True or norm == 1:
        total_abs = np.sum(np.abs(kernel))
        if total_abs > 0:
            kernel /= total_abs
    elif norm is not None and norm is not False:
        kernel = util.normalize(kernel, norm=norm, axis=None)

    if zero_mean:
        kernel -= kernel.mean()

    return kernel
