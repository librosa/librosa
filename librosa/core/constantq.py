#!/usr/bin/env python
"""Constant-Q transforms"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, cast

import numpy as np
import scipy

from .. import filters, util
from .._cache import cache
from ..exceptions import (
    ParameterShapeError,
    ParameterValueError,
)
from ..util.decorators import deprecated, future_default
from . import audio
from .convert import cqt_frequencies, note_to_hz
from .intervals import interval_frequencies
from .pitch import estimate_tuning
from .spectrum import istft, stft

if TYPE_CHECKING:
    from collections.abc import Collection

    from numpy.typing import DTypeLike, NDArray
    from scipy.sparse import csr_array

    from .._typing import (
        RNGLike,
        SeedLike,
        _FloatLike_co,
        _PadMode,
        _WindowSpec,
    )

__all__ = [
    "cqt",
    "hybrid_cqt",
    "pseudo_cqt",
    "icqt",
    "griffinlim_cqt",
    "vqt",
    "ivqt",
    "griffinlim_vqt",
]


@future_default(param_name="res_type", old_default="soxr_hq", new_default="kaiser2x", version="2.0.0")
@cache(level=20)
def cqt(
    y: np.ndarray,
    *,
    sr: float = 22050,
    hop_length: int = 512,
    fmin: _FloatLike_co | str | None = None,
    n_bins: int | None = 84,
    bins_per_octave: int = 12,
    tuning: float | None = 0.0,
    filter_scale: float = 1,
    norm: float | None = 1,
    sparsity: float = 0.01,
    window: _WindowSpec = "hann",
    scale: bool = True,
    pad_mode: _PadMode = "constant",
    res_type: str = "soxr_hq",
    dtype: DTypeLike | None = None,
) -> np.ndarray:
    """Compute the constant-Q transform of an audio signal.

    This implementation is based on the recursive sub-sampling method
    described by [#]_.

    .. [#] Schoerkhuber, Christian, and Anssi Klapuri.
        "Constant-Q transform toolbox for music processing."
        7th Sound and Music Computing Conference, Barcelona, Spain. 2010.

    Parameters
    ----------
    y : np.ndarray [shape=(..., n)]
        audio time series. Multi-channel is supported.

    sr : number > 0 [scalar]
        sampling rate of ``y``

    hop_length : int > 0 [scalar]
        number of samples between successive CQT columns.

    fmin : float > 0 [scalar], str, or None
        Minimum frequency (in Hz) or note name in SPN format (e.g., 'C1').
        Defaults to `C1 ~= 32.70 Hz`.

    n_bins : int > 0 or None [scalar]
        Number of frequency bins, starting at ``fmin``.
        If `None`, the number of bins will be inferred as the maximum that will
        fit below `sr/2`.

    bins_per_octave : int > 0 [scalar]
        Number of bins per octave

    tuning : None or float
        Tuning offset in fractions of a bin.

        If ``None``, tuning will be automatically estimated from the signal.

        The minimum frequency of the resulting CQT will be modified to
        ``fmin * 2**(tuning / bins_per_octave)``.

    filter_scale : float > 0
        Filter scale factor. Small values (<1) use shorter windows
        for improved time resolution.

    norm : {inf, -inf, 0, float > 0}
        Type of norm to use for basis function normalization.
        See `librosa.util.normalize`.

    sparsity : float in [0, 1)
        Sparsify the CQT basis by discarding up to ``sparsity``
        fraction of the energy in each basis.

        Set ``sparsity=0`` to disable sparsification.

    window : str, tuple, number, or function
        Window specification for the basis filters.
        See `filters.get_window` for details.

    scale : bool
        If ``True``, scale the CQT response by square-root the length of
        each channel's filter.  This is analogous to ``norm='ortho'`` in FFT.

        If ``False``, do not scale the CQT. This is analogous to
        ``norm=None`` in FFT.

    pad_mode : str
        Padding mode for centered frame analysis.

        See also: `librosa.stft` and `numpy.pad`.

    res_type : str
        The resampling mode for recursive downsampling.

        .. deprecated:: 1.2.0
            The default value of ``res_type`` will change from ``'soxr_hq'``
            to ``'kaiser2x'`` in librosa version 2.0.0.

    dtype : np.dtype
        The (complex) data type of the output array.  By default, this is inferred to match
        the numerical precision of the input signal.

    Returns
    -------
    CQT : np.ndarray [shape=(..., n_bins, t)]
        Constant-Q value each frequency at each time.

    See Also
    --------
    vqt
    librosa.resample
    librosa.util.normalize

    Notes
    -----
    This function caches at level 20.

    Examples
    --------
    Generate and plot a constant-Q power spectrum

    >>> import matplotlib.pyplot as plt
    >>> y, sr = librosa.loadx("trumpet")
    >>> C = np.abs(librosa.cqt(y, sr=sr))
    >>> fig, ax = plt.subplots()
    >>> img = librosa.display.specshow(
    ...     C, vscale="dBFS", sr=sr, x_axis="time", y_axis="cqt_note", ax=ax
    ... )
    >>> ax.set_title("Constant-Q power spectrum")
    >>> librosa.display.colorbar_db(img)

    Limit the frequency range

    >>> C = np.abs(librosa.cqt(y, sr=sr, fmin="C2", n_bins=60))
    >>> C
    array([[6.830e-04, 6.361e-04, ..., 7.362e-09, 9.102e-09],
           [5.366e-04, 4.818e-04, ..., 8.953e-09, 1.067e-08],
           ...,
           [4.288e-02, 4.580e-01, ..., 1.529e-05, 5.572e-06],
           [2.965e-03, 1.508e-01, ..., 8.965e-06, 1.455e-05]])

    Using a higher frequency resolution

    >>> C = np.abs(
    ...     librosa.cqt(y, sr=sr, fmin="C2", n_bins=60 * 2, bins_per_octave=12 * 2)
    ... )
    >>> C
    array([[5.468e-04, 5.382e-04, ..., 5.911e-09, 6.105e-09],
           [4.118e-04, 4.014e-04, ..., 7.788e-09, 8.160e-09],
           ...,
           [2.780e-03, 1.424e-01, ..., 4.225e-06, 2.388e-05],
           [5.147e-02, 6.959e-02, ..., 1.694e-05, 5.811e-06]])
    """
    # CQT is the special case of VQT with gamma=0
    if fmin is not None:
        fmin = util._ensure_hz(fmin)
    return vqt(
        y=y,
        sr=sr,
        hop_length=hop_length,
        fmin=fmin,
        n_bins=n_bins,
        intervals="equal",
        gamma=0,
        bins_per_octave=bins_per_octave,
        tuning=tuning,
        filter_scale=filter_scale,
        norm=norm,
        sparsity=sparsity,
        window=window,
        scale=scale,
        pad_mode=pad_mode,
        res_type=res_type,
        dtype=dtype,
    )


@deprecated(version="1.1.0", version_removed="2.0.0")
@cache(level=20)
def hybrid_cqt(
    y: np.ndarray,
    *,
    sr: float = 22050,
    hop_length: int = 512,
    fmin: _FloatLike_co | str | None = None,
    n_bins: int | None = 84,
    bins_per_octave: int = 12,
    tuning: float | None = 0.0,
    filter_scale: float = 1,
    norm: float | None = 1,
    sparsity: float = 0.01,
    window: _WindowSpec = "hann",
    scale: bool = True,
    pad_mode: _PadMode = "constant",
    res_type: str = "soxr_hq",
    dtype: DTypeLike | None = None,
) -> np.ndarray:
    """Compute the hybrid constant-Q transform of an audio signal.

    .. deprecated:: 1.1.0
        This function is deprecated and will be removed in version 2.0.0.
        Use `librosa.cqt` instead.

    Here, the hybrid CQT uses the pseudo CQT for higher frequencies where
    the hop_length is longer than half the filter length and the full CQT
    for lower frequencies.

    Parameters
    ----------
    y : np.ndarray [shape=(..., n)]
        audio time series. Multi-channel is supported.

    sr : number > 0 [scalar]
        sampling rate of ``y``

    hop_length : int > 0 [scalar]
        number of samples between successive CQT columns.

    fmin : float > 0 [scalar], str, or None
        Minimum frequency (in Hz) or note name in SPN format (e.g., 'C1').
        Defaults to `C1 ~= 32.70 Hz`.

    n_bins : int > 0 or None [scalar]
        Number of frequency bins, starting at ``fmin``
        If `None` the number of bins will be inferred as the maximum that will
        fit below `sr/2`.

    bins_per_octave : int > 0 [scalar]
        Number of bins per octave

    tuning : None or float
        Tuning offset in fractions of a bin.

        If ``None``, tuning will be automatically estimated from the signal.

        The minimum frequency of the resulting CQT will be modified to
        ``fmin * 2**(tuning / bins_per_octave)``.

    filter_scale : float > 0
        Filter filter_scale factor. Larger values use longer windows.

    norm : {inf, -inf, 0, float > 0}
        Type of norm to use for basis function normalization.
        See `librosa.util.normalize`.

    sparsity : float in [0, 1)
        Sparsify the CQT basis by discarding up to ``sparsity``
        fraction of the energy in each basis.

        Set ``sparsity=0`` to disable sparsification.

    window : str, tuple, number, or function
        Window specification for the basis filters.
        See `filters.get_window` for details.

    scale : bool
        If ``True``, scale the CQT response by square-root the length of
        each channel's filter.  This is analogous to ``norm='ortho'`` in FFT.

        If ``False``, do not scale the CQT. This is analogous to
        ``norm=None`` in FFT.

    pad_mode : str
        Padding mode for centered frame analysis.

        See also: `librosa.stft` and `numpy.pad`.

    res_type : str
        Resampling mode.  See `librosa.cqt` for details.

    dtype : np.dtype, optional
        The complex dtype to use for computing the CQT.
        By default, this is inferred to match the precision of
        the input signal.

    Returns
    -------
    CQT : np.ndarray [shape=(..., n_bins, t), dtype=np.float]
        Constant-Q energy for each frequency at each time.

    See Also
    --------
    cqt
    pseudo_cqt

    Notes
    -----
    This function caches at level 20.
    """
    if fmin is None:
        # C1 by default
        fmin = float(note_to_hz("C1"))
    else:
        fmin = util._ensure_hz(fmin)

    if tuning is None:
        tuning = estimate_tuning(y=y, sr=sr, bins_per_octave=bins_per_octave)

    # Apply tuning correction
    fmin = fmin * 2.0 ** (tuning / bins_per_octave)

    if fmin >= sr / 2:
        raise ParameterValueError(f"fmin={fmin} must be less than sr/2={sr / 2}")

    if n_bins is None:
        n_bins = int(np.ceil(bins_per_octave * (np.log2(sr) - np.log2(fmin))))
        auto_n_bins = True
    else:
        auto_n_bins = False

    # Get all CQT frequencies
    freqs = cqt_frequencies(n_bins, fmin=fmin, bins_per_octave=bins_per_octave)

    if auto_n_bins:
        # Calling with gamma=0 here since this is CQT
        freqs = __clip_freqs(freqs, window, filter_scale, 0, sr)
        n_bins = len(freqs)

    # Pre-compute alpha
    if n_bins == 1:
        alpha = __et_relative_bw(bins_per_octave)
    else:
        alpha = filters._relative_bandwidth(freqs=freqs)

    # Compute the length of each constant-Q basis function
    lengths, filter_cutoff = filters.wavelet_lengths(
        freqs=freqs, sr=sr, filter_scale=filter_scale, window=window, alpha=alpha
    )

    if filter_cutoff > sr / 2:
        raise ParameterValueError(
            f"Filter cutoff frequency {filter_cutoff} exceeds Nyquist frequency {sr / 2}. "
            "Try reducing the number of frequency bins."
        )

    # Determine which filters to use with Pseudo CQT
    # These are the ones that fit within 2 hop lengths after padding
    pseudo_filters = 2.0 ** np.ceil(np.log2(lengths)) < 2 * hop_length

    n_bins_pseudo = int(np.sum(pseudo_filters))

    n_bins_full = n_bins - n_bins_pseudo
    cqt_resp = []

    if n_bins_pseudo > 0:
        fmin_pseudo = np.min(freqs[pseudo_filters])

        cqt_resp.append(
            pseudo_cqt(
                y,
                sr=sr,
                hop_length=hop_length,
                fmin=fmin_pseudo,
                n_bins=n_bins_pseudo,
                bins_per_octave=bins_per_octave,
                filter_scale=filter_scale,
                norm=norm,
                sparsity=sparsity,
                window=window,
                scale=scale,
                pad_mode=pad_mode,
                dtype=dtype,
            )
        )

    if n_bins_full > 0:
        cqt_resp.append(
            np.abs(
                cqt(
                    y,
                    sr=sr,
                    hop_length=hop_length,
                    fmin=fmin,
                    n_bins=n_bins_full,
                    bins_per_octave=bins_per_octave,
                    filter_scale=filter_scale,
                    norm=norm,
                    sparsity=sparsity,
                    window=window,
                    scale=scale,
                    pad_mode=pad_mode,
                    res_type=res_type,
                    dtype=dtype,
                )
            )
        )

    # Propagate dtype from the last component
    return __trim_stack(cqt_resp, n_bins, cqt_resp[-1].dtype)


@deprecated(version="1.1.0", version_removed="2.0.0")
@cache(level=20)
def pseudo_cqt(
    y: np.ndarray,
    *,
    sr: float = 22050,
    hop_length: int = 512,
    fmin: _FloatLike_co | str | None = None,
    n_bins: int | None = 84,
    bins_per_octave: int = 12,
    tuning: float | None = 0.0,
    filter_scale: float = 1,
    norm: float | None = 1,
    sparsity: float = 0.01,
    window: _WindowSpec = "hann",
    scale: bool = True,
    pad_mode: _PadMode = "constant",
    dtype: DTypeLike | None = None,
) -> np.ndarray:
    """Compute the pseudo constant-Q transform of an audio signal.

    .. deprecated:: 1.1.0
        This function is deprecated and will be removed in version 2.0.0.
        Use `librosa.cqt` instead.

    This uses a single fft size that is the smallest power of 2 that is greater
    than or equal to the max of:

        1. The longest CQT filter
        2. 2x the hop_length

    Parameters
    ----------
    y : np.ndarray [shape=(..., n)]
        audio time series. Multi-channel is supported.

    sr : number > 0 [scalar]
        sampling rate of ``y``

    hop_length : int > 0 [scalar]
        number of samples between successive CQT columns.

    fmin : float > 0 [scalar], str, or None
        Minimum frequency (in Hz) or note name in SPN format (e.g., 'C1').
        Defaults to `C1 ~= 32.70 Hz`.

    n_bins : int > 0 or None [scalar]
        Number of frequency bins, starting at ``fmin``
        If `None` the number of bins will be inferred as the maximum that will
        fit below `sr/2`.

    bins_per_octave : int > 0 [scalar]
        Number of bins per octave

    tuning : None or float
        Tuning offset in fractions of a bin.

        If ``None``, tuning will be automatically estimated from the signal.

        The minimum frequency of the resulting CQT will be modified to
        ``fmin * 2**(tuning / bins_per_octave)``.

    filter_scale : float > 0
        Filter filter_scale factor. Larger values use longer windows.

    norm : {inf, -inf, 0, float > 0}
        Type of norm to use for basis function normalization.
        See `librosa.util.normalize`.

    sparsity : float in [0, 1)
        Sparsify the CQT basis by discarding up to ``sparsity``
        fraction of the energy in each basis.

        Set ``sparsity=0`` to disable sparsification.

    window : str, tuple, number, or function
        Window specification for the basis filters.
        See `filters.get_window` for details.

    scale : bool
        If ``True``, scale the CQT response by square-root the length of
        each channel's filter.  This is analogous to ``norm='ortho'`` in FFT.

        If ``False``, do not scale the CQT. This is analogous to
        ``norm=None`` in FFT.

    pad_mode : str
        Padding mode for centered frame analysis.

        See also: `librosa.stft` and `numpy.pad`.

    dtype : np.dtype, optional
        The complex data type for CQT calculations.
        By default, this is inferred to match the precision of the input signal.

    Returns
    -------
    CQT : np.ndarray [shape=(..., n_bins, t), dtype=np.float]
        Pseudo Constant-Q energy for each frequency at each time.

    Notes
    -----
    This function caches at level 20.
    """
    if fmin is None:
        # C1 by default
        fmin = float(note_to_hz("C1"))
    else:
        fmin = util._ensure_hz(fmin)

    if tuning is None:
        tuning = estimate_tuning(y=y, sr=sr, bins_per_octave=bins_per_octave)

    if dtype is None:
        dtype = util.dtype_r2c(y.dtype)

    # Apply tuning correction
    fmin = fmin * 2.0 ** (tuning / bins_per_octave)

    if fmin >= sr / 2:
        raise ParameterValueError(f"fmin={fmin} must be less than sr/2={sr / 2}")

    if n_bins is None:
        n_bins = int(np.ceil(bins_per_octave * (np.log2(sr) - np.log2(fmin))))
        auto_n_bins = True
    else:
        auto_n_bins = False

    freqs = cqt_frequencies(fmin=fmin, n_bins=n_bins, bins_per_octave=bins_per_octave)

    if auto_n_bins:
        # Calling with gamma=0 here since this is CQT
        freqs = __clip_freqs(freqs, window, filter_scale, 0, sr)
        n_bins = len(freqs)

    if n_bins == 1:
        alpha = __et_relative_bw(bins_per_octave)
    else:
        alpha = filters._relative_bandwidth(freqs=freqs)

    lengths, filter_cutoff = filters.wavelet_lengths(
        freqs=freqs, sr=sr, window=window, filter_scale=filter_scale, alpha=alpha
    )

    if filter_cutoff > sr / 2:
        raise ParameterValueError(
            f"Filter cutoff frequency {filter_cutoff} exceeds Nyquist frequency {sr / 2}. "
            "Try reducing the number of frequency bins."
        )

    fft_basis, n_fft, _ = __vqt_filter_fft(
        sr,
        freqs,
        filter_scale,
        norm,
        sparsity,
        hop_length=hop_length,
        window=window,
        dtype=dtype,
        alpha=alpha,
    )

    fft_basis = np.abs(fft_basis)

    # Compute the magnitude-only CQT response
    C: np.ndarray = __cqt_response(
        y,
        n_fft,
        hop_length,
        fft_basis,
        pad_mode,
        window="hann",
        dtype=dtype,
        phase=False,
    )

    if scale:
        C /= np.sqrt(n_fft)
    else:
        # reshape lengths to match dimension properly
        lengths = util.expand_to(lengths, ndim=C.ndim, axes=-2)

        C *= np.sqrt(lengths / n_fft)

    return C


@future_default(param_name="res_type", old_default="soxr_hq", new_default="kaiser2x", version="2.0.0")
@cache(level=20)
def icqt(
    C: np.ndarray,
    *,
    sr: float = 22050,
    hop_length: int = 512,
    fmin: _FloatLike_co | str | None = None,
    bins_per_octave: int = 12,
    tuning: float = 0.0,
    filter_scale: float = 1,
    norm: float | None = 1,
    sparsity: float = 0.01,
    window: _WindowSpec = "hann",
    scale: bool = True,
    length: int | None = None,
    res_type: str = "soxr_hq",
    dtype: DTypeLike | None = None,
) -> np.ndarray:
    """Compute the inverse constant-Q transform.

    Given a constant-Q transform representation ``C`` of an audio signal ``y``,
    this function produces an approximation ``y_hat``.

    Parameters
    ----------
    C : np.ndarray, [shape=(..., n_bins, n_frames)]
        Constant-Q representation as produced by `cqt`

    sr : number > 0 [scalar]
        sampling rate of the signal

    hop_length : int > 0 [scalar]
        number of samples between successive frames

    fmin : float > 0 [scalar], str, or None
        Minimum frequency (in Hz) or note name in SPN format (e.g., 'C1').
        Defaults to `C1 ~= 32.70 Hz`.

    bins_per_octave : int > 0 [scalar]
        Number of bins per octave

    tuning : float [scalar]
        Tuning offset in fractions of a bin.

        The minimum frequency of the CQT will be modified to
        ``fmin * 2**(tuning / bins_per_octave)``.

    filter_scale : float > 0 [scalar]
        Filter scale factor. Small values (<1) use shorter windows
        for improved time resolution.

    norm : {inf, -inf, 0, float > 0}
        Type of norm to use for basis function normalization.
        See `librosa.util.normalize`.

    sparsity : float in [0, 1)
        Sparsify the CQT basis by discarding up to ``sparsity``
        fraction of the energy in each basis.

        Set ``sparsity=0`` to disable sparsification.

    window : str, tuple, number, or function
        Window specification for the basis filters.
        See `filters.get_window` for details.

    scale : bool
        If ``True``, scale the CQT response by square-root the length
        of each channel's filter. This is analogous to ``norm='ortho'`` in FFT.

        If ``False``, do not scale the CQT. This is analogous to ``norm=None``
        in FFT.

    length : int > 0, optional
        If provided, the output ``y`` is zero-padded or clipped to exactly
        ``length`` samples.

    res_type : str
        Resampling mode.
        See `librosa.resample` for supported modes.

        .. deprecated:: 1.2.0
            The default value of ``res_type`` will change from ``'soxr_hq'``
            to ``'kaiser2x'`` in librosa version 2.0.0.

    dtype : numeric type
        Real numeric type for ``y``. Default is inferred to match the numerical
        precision of the input CQT.

    Returns
    -------
    y : np.ndarray, [shape=(..., n_samples), dtype=np.floating]
        Audio time-series reconstructed from the CQT representation.

    See Also
    --------
    cqt
    ivqt
    griffinlim_cqt
    librosa.resample

    Notes
    -----
    This function is a special case of `ivqt` with ``gamma=0`` and
    ``intervals='equal'``.

    This function caches at level 20.

    Examples
    --------
    Using default parameters

    >>> y, sr = librosa.loadx("trumpet")
    >>> C = librosa.cqt(y=y, sr=sr)
    >>> y_hat = librosa.icqt(C=C, sr=sr)

    Or with a different hop length and frequency resolution:

    >>> hop_length = 256
    >>> bins_per_octave = 12 * 3
    >>> C = librosa.cqt(
    ...     y=y,
    ...     sr=sr,
    ...     hop_length=256,
    ...     n_bins=7 * bins_per_octave,
    ...     bins_per_octave=bins_per_octave,
    ... )
    >>> y_hat = librosa.icqt(
    ...     C=C, sr=sr, hop_length=hop_length, bins_per_octave=bins_per_octave
    ... )
    """
    if fmin is not None:
        fmin = util._ensure_hz(fmin)
    return ivqt(
        V=C,
        sr=sr,
        hop_length=hop_length,
        fmin=fmin,
        intervals="equal",
        gamma=0,
        bins_per_octave=bins_per_octave,
        tuning=tuning,
        filter_scale=filter_scale,
        norm=norm,
        sparsity=sparsity,
        window=window,
        scale=scale,
        length=length,
        res_type=res_type,
        dtype=dtype,
    )


@future_default(param_name="res_type", old_default="soxr_hq", new_default="kaiser2x", version="2.0.0")
@cache(level=20)
def vqt(
    y: np.ndarray,
    *,
    sr: float = 22050,
    hop_length: int = 512,
    fmin: _FloatLike_co | str | None = None,
    n_bins: int | None = 84,
    intervals: str | Collection[float] = "equal",
    gamma: float | None = None,
    bins_per_octave: int = 12,
    tuning: float | None = 0.0,
    filter_scale: float = 1,
    norm: float | None = 1,
    sparsity: float = 0.01,
    window: _WindowSpec = "hann",
    scale: bool = True,
    pad_mode: _PadMode = "constant",
    res_type: str = "soxr_hq",
    dtype: DTypeLike | None = None,
) -> np.ndarray:
    """Compute the variable-Q transform of an audio signal.

    This implementation is based on the recursive sub-sampling method
    described by [#]_.

    .. [#] Schörkhuber, Christian, Anssi Klapuri, Nicki Holighaus, and Monika Dörfler.
        "A Matlab toolbox for efficient perfect reconstruction time-frequency
        transforms with log-frequency resolution."
        In Audio Engineering Society Conference: 53rd International Conference: Semantic Audio.
        Audio Engineering Society, 2014.

    Parameters
    ----------
    y : np.ndarray [shape=(..., n)]
        audio time series. Multi-channel is supported.

    sr : number > 0 [scalar]
        sampling rate of ``y``

    hop_length : int > 0 [scalar]
        number of samples between successive VQT columns.

    fmin : float > 0 [scalar], str, or None
        Minimum frequency (in Hz) or note name in SPN format (e.g., 'C1').
        Defaults to `C1 ~= 32.70 Hz`.

    n_bins : int > 0 or None [scalar]
        Number of frequency bins, starting at ``fmin``
        If `None`, the number of bins will be inferred as the maximum that will
        fit below `sr/2`.

    intervals : str or array of floats in [1, 2)
        Either a string specification for an interval set, e.g.,
        `'equal'`, `'pythagorean'`, `'ji3'`, etc. or an array of
        intervals expressed as numbers between 1 and 2.
        .. see also:: librosa.interval_frequencies

    gamma : number > 0 [scalar]
        Bandwidth offset for determining filter lengths.

        If ``gamma=0``, produces the constant-Q transform.

        If 'gamma=None', gamma will be calculated such that filter bandwidths are equal to a
        constant fraction of the equivalent rectangular bandwidths (ERB). This is accomplished
        by solving for the gamma which gives::

            B_k = alpha * f_k + gamma = C * ERB(f_k),

        where ``B_k`` is the bandwidth of filter ``k`` with center frequency ``f_k``, alpha
        is the inverse of what would be the constant Q-factor, and ``C = alpha / 0.108`` is the
        constant fraction across all filters.

        Here we use ``ERB(f_k) = 24.7 + 0.108 * f_k``, the best-fit curve derived
        from experimental data in [#]_.

        .. [#] Glasberg, Brian R., and Brian CJ Moore.
            "Derivation of auditory filter shapes from notched-noise data."
            Hearing research 47.1-2 (1990): 103-138.

    bins_per_octave : int > 0 [scalar]
        Number of bins per octave

    tuning : None or float
        Tuning offset in fractions of a bin.

        If ``None``, tuning will be automatically estimated from the signal.

        The minimum frequency of the resulting VQT will be modified to
        ``fmin * 2**(tuning / bins_per_octave)``.

    filter_scale : float > 0
        Filter scale factor. Small values (<1) use shorter windows
        for improved time resolution.

    norm : {inf, -inf, 0, float > 0}
        Type of norm to use for basis function normalization.
        See `librosa.util.normalize`.

    sparsity : float in [0, 1)
        Sparsify the VQT basis by discarding up to ``sparsity``
        fraction of the energy in each basis.

        Set ``sparsity=0`` to disable sparsification.

    window : str, tuple, number, or function
        Window specification for the basis filters.
        See `filters.get_window` for details.

    scale : bool
        If ``True``, scale the VQT response by square-root the length of
        each channel's filter.  This is analogous to ``norm='ortho'`` in FFT.

        If ``False``, do not scale the VQT. This is analogous to
        ``norm=None`` in FFT.

    pad_mode : str
        Padding mode for centered frame analysis.

        See also: `librosa.stft` and `numpy.pad`.

    res_type : str
        The resampling mode for recursive downsampling.

        .. deprecated:: 1.2.0
            The default value of ``res_type`` will change from ``'soxr_hq'``
            to ``'kaiser2x'`` in librosa version 2.0.0.

    dtype : np.dtype
        The dtype of the output array.  By default, this is inferred to match the
        numerical precision of the input signal.

    Returns
    -------
    VQT : np.ndarray [shape=(..., n_bins, t), dtype=np.complex]
        Variable-Q value each frequency at each time.

    See Also
    --------
    cqt
    ivqt
    griffinlim_vqt

    Notes
    -----
    This function caches at level 20.

    Examples
    --------
    Generate and plot a variable-Q power spectrum

    >>> import matplotlib.pyplot as plt
    >>> y, sr = librosa.loadx("choice", duration=5)
    >>> C = np.abs(librosa.cqt(y, sr=sr))
    >>> V = np.abs(librosa.vqt(y, sr=sr))
    >>> fig, ax = plt.subplots(nrows=2, sharex=True, sharey=True)
    >>> librosa.display.specshow(
    ...     C, vscale="dBFS", sr=sr, x_axis="time", y_axis="cqt_note", ax=ax[0]
    ... )
    >>> ax[0].set(title="Constant-Q power spectrum", xlabel=None)
    >>> ax[0].label_outer()
    >>> img = librosa.display.specshow(
    ...     V, vscale="dBFS", sr=sr, x_axis="time", y_axis="cqt_note", ax=ax[1]
    ... )
    >>> ax[1].set_title("Variable-Q power spectrum")
    >>> librosa.display.colorbar_db(img, ax=ax)
    """
    if sr <= 0:
        raise ParameterValueError(f"sr={sr} must be positive")

    if not util.is_positive_int(hop_length):
        raise ParameterValueError(f"hop_length={hop_length} must be a positive integer")

    # If intervals are provided as an array, override BPO
    if not isinstance(intervals, str):
        bins_per_octave = len(intervals)

    if bins_per_octave <= 0:
        raise ParameterValueError(f"bins_per_octave={bins_per_octave} must be positive")

    if n_bins is not None and n_bins < 1:
        raise ParameterValueError(f"n_bins={n_bins} must be positive")

    if fmin is None:
        # C1 by default
        fmin = float(note_to_hz("C1"))
    else:
        fmin = util._ensure_hz(fmin)

    if tuning is None:
        tuning = estimate_tuning(y=y, sr=sr, bins_per_octave=bins_per_octave)

    if dtype is None:
        dtype = util.dtype_r2c(y.dtype)

    # Apply tuning correction
    fmin = fmin * 2.0 ** (tuning / bins_per_octave)

    if fmin >= sr / 2:
        raise ParameterValueError(f"fmin={fmin} must be less than sr/2={sr / 2}")
    if n_bins is None:
        # If n_bins is None, we need to compute the number of bins to reach sr/2
        # Over-allocating by one octave buys us enough buffer to be safe.
        # We'll clip back down later as needed.
        n_bins = int(np.ceil(bins_per_octave * (np.log2(sr) - np.log2(fmin))))
        # Equivalently: bins_per_octave * (1 + log2(sr/2 / fmin))
        auto_n_bins = True
    else:
        auto_n_bins = False

    freqs = interval_frequencies(
        n_bins=n_bins,
        fmin=fmin,
        intervals=intervals,
        bins_per_octave=bins_per_octave,
        sort=True,
    )

    if auto_n_bins:
        freqs = __clip_freqs(freqs, window, filter_scale, gamma, sr)
        n_bins = len(freqs)

    if n_bins == 1:
        alpha = __et_relative_bw(bins_per_octave)
    else:
        alpha = filters._relative_bandwidth(freqs=freqs)

    lengths, filter_cutoff = filters.wavelet_lengths(
        freqs=freqs,
        sr=sr,
        window=window,
        filter_scale=filter_scale,
        gamma=gamma,
        alpha=alpha,
    )

    # Determine required resampling quality
    nyquist = sr / 2.0

    if filter_cutoff > nyquist:
        freqs_top = freqs[-bins_per_octave:]
        fmax_t: float = np.max(freqs_top)
        raise ParameterValueError(
            f"Wavelet basis with max frequency={fmax_t} would exceed the Nyquist frequency={nyquist}. "
            "Try reducing the number of frequency bins."
        )

    octaves = __vqt_octave_schedule(
        sr=sr,
        freqs=freqs,
        alpha=alpha,
        hop_length=hop_length,
        bins_per_octave=bins_per_octave,
        window=window,
        filter_scale=filter_scale,
        gamma=gamma,
        filter_cutoff=filter_cutoff,
    )

    fwd_bases = [
        __vqt_filter_fft(
            my_sr,
            freqs[sl],
            filter_scale,
            norm,
            sparsity,
            window=window,
            gamma=gamma,
            dtype=dtype,
            alpha=alpha[sl],
        )
        for sl, my_sr, _, _ in octaves
    ]

    return __vqt_from_bases(
        y=y,
        sr=sr,
        hop_length=hop_length,
        n_bins=n_bins,
        lengths=lengths,
        filter_cutoff=filter_cutoff,
        octaves=octaves,
        fwd_bases=fwd_bases,
        scale=scale,
        pad_mode=pad_mode,
        res_type=res_type,
        dtype=dtype,
    )


@future_default(param_name="res_type", old_default="soxr_hq", new_default="kaiser2x", version="2.0.0")
@cache(level=20)
def ivqt(
    V: np.ndarray,
    *,
    sr: float = 22050,
    hop_length: int = 512,
    fmin: _FloatLike_co | str | None = None,
    intervals: str | Collection[float] = "equal",
    gamma: float | None = None,
    bins_per_octave: int = 12,
    tuning: float = 0.0,
    filter_scale: float = 1,
    norm: float | None = 1,
    sparsity: float = 0.01,
    window: _WindowSpec = "hann",
    scale: bool = True,
    length: int | None = None,
    res_type: str = "soxr_hq",
    dtype: DTypeLike | None = None,
) -> np.ndarray:
    """Compute the inverse variable-Q transform.

    Given a variable-Q transform representation ``V`` of an audio signal ``y``,
    this function produces an approximation ``y_hat``.

    Parameters
    ----------
    V : np.ndarray, [shape=(..., n_bins, n_frames)]
        Variable-Q representation as produced by `vqt`.

    sr : number > 0 [scalar]
        Sampling rate of the signal.

    hop_length : int > 0 [scalar]
        Number of samples between successive frames.

    fmin : float > 0 [scalar], str, or None
        Minimum frequency (in Hz) or note name in SPN format (e.g., ``'C1'``).
        Defaults to ``C1 ~= 32.70 Hz``.

    intervals : str or array of floats in [1, 2)
        Either a string specification for an interval set, e.g.,
        ``'equal'``, ``'pythagorean'``, ``'ji3'``, etc. or an array of
        intervals expressed as numbers between 1 and 2.
        See `librosa.interval_frequencies`.

    gamma : number >= 0 or None [scalar]
        Bandwidth offset for determining filter lengths.

        If ``gamma=0``, reconstructs from a constant-Q transform (equivalent to `icqt`).

        If ``gamma=None`` (default), ``gamma`` is calculated from the equivalent
        rectangular bandwidth (ERB) matching `vqt`.

    bins_per_octave : int > 0 [scalar]
        Number of bins per octave. Ignored if ``intervals`` is provided as an array.

    tuning : float [scalar]
        Tuning offset in fractions of a bin.

        The minimum frequency of the VQT will be modified to
        ``fmin * 2**(tuning / bins_per_octave)``.

    filter_scale : float > 0 [scalar]
        Filter scale factor. Small values (<1) use shorter windows
        for improved time resolution.

    norm : {inf, -inf, 0, float > 0, None}
        Type of norm to use for basis function normalization.
        See `librosa.util.normalize`.

    sparsity : float in [0, 1)
        Sparsify the VQT synthesis basis by discarding up to ``sparsity``
        fraction of the energy in each basis.

        Set ``sparsity=0`` to disable sparsification.

    window : str, tuple, number, or function
        Window specification for the basis filters.
        See `filters.get_window` for details.

    scale : bool
        If ``True``, undo the square-root filter-length scaling applied in `vqt`.
        This is analogous to ``norm='ortho'`` in FFT.

        If ``False``, do not rescale the VQT. This is analogous to ``norm=None``
        in FFT.

    length : int > 0, optional
        If provided, the output ``y`` is zero-padded or clipped to exactly
        ``length`` samples.

    res_type : str
        Resampling mode.
        See `librosa.resample` for supported modes.

        .. deprecated:: 1.2.0
            The default value of ``res_type`` will change from ``'soxr_hq'``
            to ``'kaiser2x'`` in librosa version 2.0.0.

    dtype : numeric type
        Real numeric type for ``y``. Default is inferred to match the numerical
        precision of the input VQT.

    Returns
    -------
    y : np.ndarray, [shape=(..., n_samples), dtype=np.floating]
        Audio time-series reconstructed from the VQT representation.

    See Also
    --------
    vqt
    icqt
    griffinlim_vqt
    librosa.resample

    Notes
    -----
    Reconstruction uses a regularized canonical Gabor dual synthesis window per
    frequency bin together with local frequency-spacing normalization so that
    variable-Q bandwidths (``gamma > 0``), arbitrary ``filter_scale``, and
    non-equal ``intervals`` maintain flat passband gain and constant overlap-add
    (COLA) behavior whenever filter lengths exceed ``hop_length``.

    For accurate reconstruction at high frequencies, choose ``hop_length`` and
    ``bins_per_octave`` such that the shortest filter lengths are larger than
    ``hop_length`` (e.g., ``hop_length=256`` with ``bins_per_octave=36``).

    This function caches at level 20.

    Examples
    --------
    Using default parameters

    >>> y, sr = librosa.loadx("trumpet")
    >>> V = librosa.vqt(y=y, sr=sr)
    >>> y_hat = librosa.ivqt(V=V, sr=sr)

    With higher frequency resolution and smaller hop length for high-accuracy
    reconstruction:

    >>> hop_length = 256
    >>> bins_per_octave = 12 * 3
    >>> V = librosa.vqt(
    ...     y=y,
    ...     sr=sr,
    ...     hop_length=hop_length,
    ...     n_bins=7 * bins_per_octave,
    ...     bins_per_octave=bins_per_octave,
    ... )
    >>> y_hat = librosa.ivqt(
    ...     V=V,
    ...     sr=sr,
    ...     hop_length=hop_length,
    ...     bins_per_octave=bins_per_octave,
    ...     length=len(y),
    ... )
    """
    if sr <= 0:
        raise ParameterValueError(f"sr={sr} must be positive")

    if not util.is_positive_int(hop_length):
        raise ParameterValueError(f"hop_length={hop_length} must be a positive integer")

    if length is not None and length < 0:
        raise ParameterValueError(f"length={length} must be non-negative")

    if V.ndim < 2:
        raise ParameterShapeError(f"Input VQT must have at least 2 dimensions; got V.ndim={V.ndim}")

    # If intervals are provided as an array, override BPO
    if not isinstance(intervals, str):
        bins_per_octave = len(intervals)

    if bins_per_octave <= 0:
        raise ParameterValueError(f"bins_per_octave={bins_per_octave} must be positive")

    if fmin is None:
        fmin = float(note_to_hz("C1"))
    else:
        fmin = util._ensure_hz(fmin)

    if dtype is None:
        dtype = util.dtype_c2r(V.dtype)

    # Apply tuning correction
    fmin = fmin * 2.0 ** (tuning / bins_per_octave)

    if fmin >= sr / 2:
        raise ParameterValueError(f"fmin={fmin} must be less than sr/2={sr / 2}")

    n_bins = V.shape[-2]
    if n_bins < 1:
        raise ParameterShapeError(f"Input VQT must have at least 1 frequency bin; got n_bins={n_bins}")

    freqs = interval_frequencies(
        n_bins=n_bins,
        fmin=fmin,
        intervals=intervals,
        bins_per_octave=bins_per_octave,
        sort=True,
    )
    if n_bins == 1:
        alpha = __et_relative_bw(bins_per_octave)
        delta_f = alpha * freqs
    else:
        alpha = filters._relative_bandwidth(freqs=freqs)
        delta_f = np.gradient(freqs)

    lengths, filter_cutoff = filters.wavelet_lengths(
        freqs=freqs,
        sr=sr,
        window=window,
        filter_scale=filter_scale,
        gamma=gamma,
        alpha=alpha,
    )

    nyquist = sr / 2.0
    if filter_cutoff > nyquist:
        fmax_t = float(np.max(freqs[-bins_per_octave:]))
        raise ParameterValueError(
            f"Wavelet basis with max frequency={fmax_t} would exceed the Nyquist frequency={nyquist}. "
            "Try reducing the number of frequency bins."
        )

    if length == 0 or V.shape[-1] == 0:
        out_len = 0 if length is None else length
        return np.zeros((*V.shape[:-2], out_len), dtype=dtype)

    basis_dtype = util.dtype_r2c(dtype)

    octaves = __vqt_octave_schedule(
        sr=sr,
        freqs=freqs,
        alpha=alpha,
        hop_length=hop_length,
        bins_per_octave=bins_per_octave,
        window=window,
        filter_scale=filter_scale,
        gamma=gamma,
        filter_cutoff=filter_cutoff,
    )

    inv_bases = [
        __vqt_inv_filter_fft(
            my_sr,
            freqs[sl],
            my_hop,
            filter_scale,
            norm,
            sparsity,
            window=window,
            gamma=gamma,
            dtype=basis_dtype,
            alpha=alpha[sl],
        )
        for sl, my_sr, my_hop, _ in octaves
    ]

    return __ivqt_from_bases(
        V=V,
        sr=sr,
        hop_length=hop_length,
        delta_f=delta_f,
        lengths=lengths,
        octaves=octaves,
        inv_bases=inv_bases,
        scale=scale,
        length=length,
        res_type=res_type,
        dtype=dtype,
    )


def __vqt_octave_schedule(
    sr: float,
    freqs: np.ndarray,
    alpha: np.ndarray,
    hop_length: int,
    bins_per_octave: int,
    window: _WindowSpec,
    filter_scale: float,
    gamma: float | None,
    filter_cutoff: float,
) -> list[tuple[slice, float, int, int]]:
    """Compute the Nyquist-safe per-octave (slice, sr, hop_length, ds_factor) schedule.

    Shared by `vqt`, `ivqt`, and `griffinlim_vqt` so forward and inverse transforms
    always use identical octave boundaries and downsampling factors.
    """
    n_bins = len(freqs)
    n_octaves = int(np.ceil(float(n_bins) / bins_per_octave))
    nyquist = sr / 2.0

    early_ds = __early_downsample_count(nyquist, filter_cutoff, hop_length, n_octaves)
    ds_factor = 2**early_ds
    my_sr = float(sr) / ds_factor
    my_hop = int(hop_length) // ds_factor

    n_filters_top = min(bins_per_octave, n_bins)
    octaves: list[tuple[slice, float, int, int]] = []

    for i in range(n_octaves):
        start = max(0, n_bins - n_filters_top * (i + 1))
        stop = n_bins - n_filters_top * i
        sl = slice(start, stop)

        octaves.append((sl, my_sr, my_hop, ds_factor))

        # Downsample if hop_length is even, the next octave's peak frequency is below
        # 80% of the target Nyquist (my_sr / 5), and its filter cutoff (accounting for
        # gamma and filter_scale) fits within the target Nyquist (my_sr / 4).
        if i < n_octaves - 1 and my_hop % 2 == 0:
            f_max_next = freqs[sl.start - 1]
            if f_max_next <= my_sr / 5:
                _, fc_next = filters.wavelet_lengths(
                    freqs=freqs[: sl.start],
                    sr=my_sr * 0.5,
                    window=window,
                    filter_scale=filter_scale,
                    gamma=gamma,
                    alpha=alpha[: sl.start],
                )
                if fc_next <= my_sr / 4:
                    my_hop //= 2
                    my_sr *= 0.5
                    ds_factor *= 2

    return octaves


def __vqt_from_bases(
    y: np.ndarray,
    sr: float,
    hop_length: int,
    n_bins: int,
    lengths: np.ndarray,
    filter_cutoff: float,
    octaves: list[tuple[slice, float, int, int]],
    fwd_bases: list[tuple[csr_array, int, np.ndarray]],
    scale: bool,
    pad_mode: _PadMode,
    res_type: str,
    dtype: DTypeLike,
) -> np.ndarray:
    """Evaluate forward VQT using precomputed octave schedule and filter bases."""
    n_octaves = len(octaves)
    nyquist = sr / 2.0

    my_y, _, _ = __early_downsample(y, sr, hop_length, res_type, n_octaves, nyquist, filter_cutoff, scale)
    base_ds = octaves[0][3]
    cur_ds = base_ds

    vqt_resp: list[np.ndarray] = []

    for (_, _, my_hop, oct_ds), (fft_basis, n_fft, _) in zip(octaves, fwd_bases, strict=True):
        while cur_ds < oct_ds:
            my_y = audio.resample(my_y, orig_sr=2, target_sr=1, res_type=res_type, scale=True)
            cur_ds *= 2

        resp = __cqt_response(my_y, n_fft, my_hop, fft_basis, pad_mode, dtype=dtype)
        # Re-scale the filter response to compensate for recursive downsampling
        # without mutating the cached fft_basis matrix.
        if oct_ds != base_ds:
            resp *= float(np.sqrt(oct_ds / base_ds))
        vqt_resp.append(resp)

    V = __trim_stack(vqt_resp, n_bins, dtype)

    if scale:
        # Wavelet lengths scale linearly with sampling rate after early downsampling.
        lengths_scaled = lengths / float(base_ds)
        V /= np.sqrt(util.expand_to(lengths_scaled, ndim=V.ndim, axes=-2))

    return V


def __ivqt_from_bases(
    V: np.ndarray,
    sr: float,
    hop_length: int,
    delta_f: np.ndarray,
    lengths: np.ndarray,
    octaves: list[tuple[slice, float, int, int]],
    inv_bases: list[tuple[csr_array, int, np.ndarray]],
    scale: bool,
    length: int | None,
    res_type: str,
    dtype: DTypeLike,
) -> np.ndarray:
    """Evaluate inverse VQT using precomputed octave schedule and sparse dual bases."""
    # Trim the VQT to only what's necessary for reconstruction
    if length is not None:
        n_frames = int(np.ceil((length + max(lengths)) / hop_length))
        V = V[..., :n_frames]

    V_scale = np.sqrt(lengths) if scale else None
    basis_dtype = util.dtype_r2c(dtype)

    y: np.ndarray | None = None
    cur_ds = 1

    for (sl, _, my_hop, oct_ds), (inv_basis, win_length, cross_ip) in reversed(
        list(zip(octaves, inv_bases, strict=True))
    ):
        # Normalize by local frequency spacing and analysis-synthesis inner product.
        # istft(..., window="ones", win_length=win_length) divides by the exact constant
        # win_length / my_hop, so scaling by win_length matches the overlap-add factor.
        freq_power = (win_length * delta_f[sl] / sr) / cross_ip
        if V_scale is not None:
            freq_power = freq_power * V_scale[sl]
        freq_power = freq_power.astype(dtype, copy=False)

        # Inverse-project the sparse synthesis basis across any leading channel dimensions
        V_oct = V[..., sl, :] * util.expand_to(freq_power, ndim=V.ndim, axes=-2)
        V_flat = V_oct.reshape((-1, V_oct.shape[-2], V_oct.shape[-1]))
        D_flat = np.empty((V_flat.shape[0], inv_basis.shape[0], V_flat.shape[-1]), dtype=basis_dtype)
        for ch in range(V_flat.shape[0]):
            D_flat[ch] = inv_basis.dot(V_flat[ch])
        D_oct = D_flat.reshape((*V.shape[:-2], inv_basis.shape[0], V.shape[-1]))

        oct_length = int(np.ceil(length / oct_ds)) if length is not None else None
        y_oct = istft(
            D_oct,
            window="ones",
            win_length=win_length,
            hop_length=my_hop,
            length=oct_length,
            dtype=dtype,
        )

        if y is None:
            # Copy to avoid writing into a read-only memmapped cache array
            y = y_oct.copy()
            cur_ds = oct_ds
        else:
            # Recursively upsample the lower-octave accumulator by 2x per step,
            # mirroring vqt's recursive 2x decimation tree.
            while cur_ds > oct_ds:
                if y.shape[-1] > 0:
                    y = audio.resample(
                        y,
                        orig_sr=1,
                        target_sr=2,
                        res_type=res_type,
                        scale=False,
                        fix=True,
                    )
                cur_ds //= 2

            if oct_length is not None and y.shape[-1] > oct_length:
                y = y[..., :oct_length]

            n_min = min(y.shape[-1], y_oct.shape[-1])
            y[..., :n_min] += y_oct[..., :n_min]

    # octaves has length >= 1, so the loop above always assigns y
    y = cast("np.ndarray", y)

    while cur_ds > 1:
        if y.shape[-1] > 0:
            y = audio.resample(
                y,
                orig_sr=1,
                target_sr=2,
                res_type=res_type,
                scale=False,
                fix=True,
            )
        cur_ds //= 2

    if length is not None:
        y = util.fix_length(y, size=length)

    return y


@cache(level=10)
def __vqt_filter_fft(
    sr,
    freqs,
    filter_scale,
    norm,
    sparsity,
    hop_length=None,
    window="hann",
    gamma=0.0,
    dtype=np.complex64,
    alpha=None,
):
    """Generate the frequency domain variable-Q filter basis.

    Notes
    -----
    This function caches at level 10.
    """
    basis, lengths = filters.wavelet(
        freqs=freqs,
        sr=sr,
        filter_scale=filter_scale,
        norm=norm,
        pad_fft=True,
        window=window,
        gamma=gamma,
        alpha=alpha,
        dtype=util.dtype_r2c(dtype),
    )

    # Filters are padded up to the nearest integral power of 2
    n_fft = basis.shape[1]

    if hop_length is not None and n_fft < 2.0 ** (1 + np.ceil(np.log2(hop_length))):
        n_fft = int(2.0 ** (1 + np.ceil(np.log2(hop_length))))
        basis = util.pad_center(basis, size=n_fft, axis=-1)

    # re-normalize bases with respect to the FFT window length
    basis *= lengths[:, np.newaxis] / float(n_fft)

    # FFT and retain only the non-negative frequencies
    # Note: in principle we could use an rfft here, but scipy.fft only allows
    # real inputs, so we'd have to call twice.  That negates the speed advantage
    # of using rfft in the first place.
    fft_basis = scipy.fft.fft(basis, n=n_fft, axis=1)[:, : (n_fft // 2) + 1]

    # sparsify the basis
    fft_basis = util.sparsify_rows(fft_basis, quantile=sparsity, dtype=dtype)

    return fft_basis, n_fft, lengths


@cache(level=10)
def __vqt_inv_filter_fft(
    sr,
    freqs,
    hop_length,
    filter_scale,
    norm,
    sparsity,
    window="hann",
    gamma=0.0,
    dtype=np.complex64,
    alpha=None,
    reg=0.05,
):
    """Generate the frequency-domain dual synthesis filter basis for ivqt/icqt.

    Notes
    -----
    This function caches at level 10.
    """
    lengths, _ = filters.wavelet_lengths(
        freqs=freqs,
        sr=sr,
        window=window,
        filter_scale=filter_scale,
        gamma=gamma,
        alpha=alpha,
    )

    # Choose win_length as an integer multiple of hop_length covering all filters
    # (including reflected synthesis support under irfft) so
    # istft(..., window="ones", win_length=win_length, hop_length=hop_length)
    # has an exactly constant window_sumsquare == win_length / hop_length for any
    # hop_length (including non-powers-of-2 like 384, 500, or odd hops).
    max_filter_len = int(np.ceil(float(np.max(lengths)))) + 3
    win_length = max(1, int(np.ceil(max_filter_len / hop_length))) * int(hop_length)
    n_fft = int(2.0 ** np.ceil(np.log2(max(win_length, 2))))

    fwd_filters = []
    syn_filters = []
    for ilen, freq in zip(lengths, freqs, strict=True):
        t = np.arange(-ilen // 2, ilen // 2, dtype=float)
        n_sig = len(t)
        phasor = np.asarray(util.phasor(t * 2 * np.pi * freq / sr))

        win = np.asarray(filters.get_window(window, n_sig), dtype=np.float64)
        w_norm = util.normalize(win, norm=norm)

        # Canonical Gabor time-dual window with smooth quadrature regularization:
        # w_syn[n] = w[n] / hypot(sum_r w[n - r * hop]^2, reg * avg_energy)
        n_blocks = int(np.ceil(n_sig / hop_length))
        padded_sq = np.zeros(n_blocks * hop_length, dtype=np.float64)
        padded_sq[:n_sig] = w_norm**2
        period_sum = padded_sq.reshape(n_blocks, hop_length).sum(axis=0)
        denom = np.tile(period_sum, n_blocks)[:n_sig]
        avg_energy = float(np.sum(w_norm**2)) / hop_length
        w_syn = w_norm / (np.hypot(denom, reg * avg_energy) + util.tiny(denom))

        fwd_filters.append(util.pad_center(phasor * w_norm, size=n_fft))
        syn_filters.append(util.pad_center(phasor * w_syn, size=n_fft))

    scale_fft = lengths[:, np.newaxis] / float(n_fft)
    fwd_basis = np.asarray(fwd_filters, dtype=np.complex128) * scale_fft
    syn_basis = np.asarray(syn_filters, dtype=np.complex128) * scale_fft

    fwd_fft = scipy.fft.fft(fwd_basis, n=n_fft, axis=1)[:, : (n_fft // 2) + 1]
    syn_fft = scipy.fft.fft(syn_basis, n=n_fft, axis=1)[:, : (n_fft // 2) + 1]

    syn_fft_sparse = util.sparsify_rows(syn_fft, quantile=sparsity, dtype=dtype)

    cross_ip = np.real(np.asarray(syn_fft_sparse.conj().multiply(fwd_fft).sum(axis=1, dtype=np.complex128)).ravel())
    cross_ip = np.maximum(cross_ip, util.tiny(cross_ip))
    inv_basis = syn_fft_sparse.conj().T.tocsr()

    return inv_basis, win_length, cross_ip


def __trim_stack(cqt_resp: list[np.ndarray], n_bins: int, dtype: DTypeLike) -> np.ndarray:
    """Trim and stack a collection of CQT responses"""
    max_col = min(c_i.shape[-1] for c_i in cqt_resp)
    # Grab any leading dimensions
    shape = list(cqt_resp[0].shape)
    shape[-2] = n_bins
    shape[-1] = max_col
    cqt_out = np.empty(shape, dtype=dtype, order="F")

    # Copy per-octave data into output array
    end = n_bins
    for c_i in cqt_resp:
        n_oct = c_i.shape[-2]
        cqt_out[..., end - n_oct : end, :] = c_i[..., :max_col]
        end -= n_oct

    return cqt_out


def __cqt_response(y, n_fft, hop_length, fft_basis, mode, window="ones", phase=True, dtype=None):
    """Compute the filter response with a target STFT hop."""
    # Compute the STFT matrix
    D = stft(y, n_fft=n_fft, hop_length=hop_length, window=window, pad_mode=mode, dtype=dtype)

    if not phase:
        D = np.abs(D)

    # Reshape D to Dr
    Dr = D.reshape((-1, D.shape[-2], D.shape[-1]))
    output_flat = np.empty((Dr.shape[0], fft_basis.shape[0], Dr.shape[-1]), dtype=D.dtype)

    # iterate over channels
    #   project fft_basis.dot(Dr[i])
    for i in range(Dr.shape[0]):
        output_flat[i] = fft_basis.dot(Dr[i])

    # reshape Dr to match D's leading dimensions again
    shape = list(D.shape)
    shape[-2] = fft_basis.shape[0]
    return output_flat.reshape(shape)


def __early_downsample_count(nyquist, filter_cutoff, hop_length, n_octaves):
    """Compute the number of early downsampling operations"""
    downsample_count1 = max(0, int(np.ceil(np.log2(nyquist / filter_cutoff)) - 1) - 1)

    num_twos = __num_two_factors(hop_length)
    downsample_count2 = max(0, num_twos - n_octaves + 1)
    return min(downsample_count1, downsample_count2)


def __early_downsample(y, sr, hop_length, res_type, n_octaves, nyquist, filter_cutoff, scale):
    """Perform early downsampling on an audio signal, if it applies."""
    downsample_count = __early_downsample_count(nyquist, filter_cutoff, hop_length, n_octaves)

    if downsample_count > 0:
        downsample_factor = 2 ** (downsample_count)

        hop_length //= downsample_factor

        if y.shape[-1] < downsample_factor:
            raise ParameterShapeError(f"Input signal length={y.shape[-1]:d} is too short for {n_octaves:d}-octave CQT")

        new_sr = sr / float(downsample_factor)
        y = audio.resample(y, orig_sr=downsample_factor, target_sr=1, res_type=res_type, scale=True)

        # If we're not going to length-scale after CQT, we
        # need to compensate for the downsampling factor here
        if not scale:
            y *= np.sqrt(downsample_factor)

        sr = new_sr

    return y, sr, hop_length


def __num_two_factors(x: int) -> int:
    """Return how many times integer x can be evenly divided by 2.

    Returns 0 for non-positive integers.
    """
    x_int = int(x)
    if x_int <= 0:
        return 0
    return (x_int & -x_int).bit_length() - 1


@future_default(param_name="res_type", old_default="soxr_hq", new_default="kaiser2x", version="2.0.0")
def griffinlim_cqt(
    C: np.ndarray,
    *,
    n_iter: int = 32,
    sr: float = 22050,
    hop_length: int = 512,
    fmin: _FloatLike_co | str | None = None,
    bins_per_octave: int = 12,
    tuning: float = 0.0,
    filter_scale: float = 1,
    norm: float | None = 1,
    sparsity: float = 0.01,
    window: _WindowSpec = "hann",
    scale: bool = True,
    pad_mode: _PadMode = "constant",
    res_type: str = "soxr_hq",
    dtype: DTypeLike | None = None,
    length: int | None = None,
    momentum: float = 0.99,
    init: str | None = "random",
    rng: RNGLike | SeedLike | None = None,
) -> np.ndarray:
    """Approximate constant-Q magnitude spectrogram inversion using the "fast" Griffin-Lim algorithm.

    Given the magnitude of a constant-Q spectrogram (``C``), the algorithm randomly initializes
    phase estimates, and then alternates forward- and inverse-CQT operations. [#]_

    This implementation is based on the (fast) Griffin-Lim method for Short-time Fourier Transforms, [#]_
    but adapted for use with constant-Q spectrograms.

    .. [#] D. W. Griffin and J. S. Lim,
        "Signal estimation from modified short-time Fourier transform,"
        IEEE Trans. ASSP, vol.32, no.2, pp.236--243, Apr. 1984.

    .. [#] Perraudin, N., Balazs, P., & Søndergaard, P. L.
        "A fast Griffin-Lim algorithm,"
        IEEE Workshop on Applications of Signal Processing to Audio and Acoustics (pp. 1--4),
        Oct. 2013.

    Parameters
    ----------
    C : np.ndarray [shape=(..., n_bins, n_frames)]
        The constant-Q magnitude spectrogram

    n_iter : int >= 0
        The number of iterations to run

    sr : number > 0
        Audio sampling rate

    hop_length : int > 0
        The hop length of the CQT

    fmin : number > 0, str, or None
        Minimum frequency for the CQT (in Hz) or note name in SPN format (e.g., 'C1').
        If not provided, it defaults to `C1 ~= 32.70 Hz`.

    bins_per_octave : int > 0
        Number of bins per octave

    tuning : float
        Tuning deviation from A440, in fractions of a bin

    filter_scale : float > 0
        Filter scale factor. Small values (<1) use shorter windows
        for improved time resolution.

    norm : {inf, -inf, 0, float > 0}
        Type of norm to use for basis function normalization.
        See `librosa.util.normalize`.

    sparsity : float in [0, 1)
        Sparsify the CQT basis by discarding up to ``sparsity``
        fraction of the energy in each basis.

        Set ``sparsity=0`` to disable sparsification.

    window : str, tuple, or function
        Window specification for the basis filters.
        See `filters.get_window` for details.

    scale : bool
        If ``True``, scale the CQT response by square-root the length
        of each channel's filter.  This is analogous to ``norm='ortho'``
        in FFT.

        If ``False``, do not scale the CQT. This is analogous to ``norm=None``
        in FFT.

    pad_mode : str
        Padding mode for centered frame analysis.

        See also: `librosa.stft` and `numpy.pad`.

    res_type : str
        The resampling mode for recursive downsampling.

        See ``librosa.resample`` for a list of available options.

        .. deprecated:: 1.2.0
            The default value of ``res_type`` will change from ``'soxr_hq'``
            to ``'kaiser2x'`` in librosa version 2.0.0.

    dtype : numeric type
        Real numeric type for ``y``.  Default is inferred to match the precision
        of the input CQT.

    length : int > 0, optional
        If provided, the output ``y`` is zero-padded or clipped to exactly
        ``length`` samples.

    momentum : float >= 0
        The momentum parameter for fast Griffin-Lim.
        Setting this to 0 recovers the original Griffin-Lim method.
        Values near 1 can lead to faster convergence, but above 1 may not converge.

    init : None or 'random' [default]
        If 'random' (the default), then phase values are initialized randomly
        according to ``rng``.  This is recommended when the input ``C`` is
        a magnitude spectrogram with no initial phase estimates.

        If ``None``, then the phase is initialized from ``C``.  This is useful when
        an initial guess for phase can be provided, or when you want to resume
        Griffin-Lim from a previous output.

    rng : None, int, sequence of int, np.random.Generator, or np.random.RandomState
        Pseudorandom number generator state. When `rng` is None, a new
        `numpy.random.Generator` is created using entropy from the
        operating system. Types other than `numpy.random.Generator` are
        passed to `numpy.random.default_rng` to instantiate a ``Generator``.

    Returns
    -------
    y : np.ndarray [shape=(..., n)]
        time-domain signal reconstructed from ``C``

    See Also
    --------
    cqt
    icqt
    griffinlim_vqt
    griffinlim
    filters.get_window
    resample

    Examples
    --------
    A basic CQT inverse example

    >>> y, sr = librosa.loadx("trumpet", sr=None)
    >>> # Get the CQT magnitude, 7 octaves at 36 bins per octave
    >>> C = np.abs(librosa.cqt(y=y, sr=sr, bins_per_octave=36, n_bins=7 * 36))
    >>> # Invert using Griffin-Lim
    >>> y_inv = librosa.griffinlim_cqt(C, sr=sr, bins_per_octave=36)
    >>> # And invert without estimating phase
    >>> y_icqt = librosa.icqt(C, sr=sr, bins_per_octave=36)

    Wave-plot the results

    >>> import matplotlib.pyplot as plt
    >>> fig, ax = plt.subplots(nrows=3, sharex=True, sharey=True)
    >>> librosa.display.waveshow(y, sr=sr, color="C0", ax=ax[0])
    >>> ax[0].set(title="Original", xlabel=None)
    >>> ax[0].label_outer()
    >>> librosa.display.waveshow(y_inv, sr=sr, color="C1", ax=ax[1])
    >>> ax[1].set(title="Griffin-Lim reconstruction", xlabel=None)
    >>> ax[1].label_outer()
    >>> librosa.display.waveshow(y_icqt, sr=sr, color="C2", ax=ax[2])
    >>> ax[2].set(title="Magnitude-only icqt reconstruction")
    """
    if momentum < 0:
        raise ParameterValueError(f"griffinlim_cqt() called with momentum={momentum} < 0")

    return griffinlim_vqt(
        V=C,
        n_iter=n_iter,
        sr=sr,
        hop_length=hop_length,
        fmin=fmin,
        intervals="equal",
        gamma=0,
        bins_per_octave=bins_per_octave,
        tuning=tuning,
        filter_scale=filter_scale,
        norm=norm,
        sparsity=sparsity,
        window=window,
        scale=scale,
        pad_mode=pad_mode,
        res_type=res_type,
        dtype=dtype,
        length=length,
        momentum=momentum,
        init=init,
        rng=rng,
    )


@future_default(param_name="res_type", old_default="soxr_hq", new_default="kaiser2x", version="2.0.0")
def griffinlim_vqt(
    V: np.ndarray,
    *,
    n_iter: int = 32,
    sr: float = 22050,
    hop_length: int = 512,
    fmin: _FloatLike_co | str | None = None,
    intervals: str | Collection[float] = "equal",
    gamma: float | None = None,
    bins_per_octave: int = 12,
    tuning: float = 0.0,
    filter_scale: float = 1,
    norm: float | None = 1,
    sparsity: float = 0.01,
    window: _WindowSpec = "hann",
    scale: bool = True,
    pad_mode: _PadMode = "constant",
    res_type: str = "soxr_hq",
    dtype: DTypeLike | None = None,
    length: int | None = None,
    momentum: float = 0.99,
    init: str | None = "random",
    rng: RNGLike | SeedLike | None = None,
) -> np.ndarray:
    """Approximate variable-Q magnitude spectrogram inversion using the "fast" Griffin-Lim algorithm.

    Given the magnitude of a variable-Q spectrogram (``V``), the algorithm randomly initializes
    phase estimates, and then alternates forward- and inverse-VQT operations. [#]_

    This implementation is based on the (fast) Griffin-Lim method for Short-time Fourier Transforms, [#]_
    adapted for use with variable-Q spectrograms.

    .. [#] D. W. Griffin and J. S. Lim,
        "Signal estimation from modified short-time Fourier transform,"
        IEEE Trans. ASSP, vol.32, no.2, pp.236--243, Apr. 1984.

    .. [#] Perraudin, N., Balazs, P., & Søndergaard, P. L.
        "A fast Griffin-Lim algorithm,"
        IEEE Workshop on Applications of Signal Processing to Audio and Acoustics (pp. 1--4),
        Oct. 2013.

    Parameters
    ----------
    V : np.ndarray [shape=(..., n_bins, n_frames)]
        The variable-Q magnitude spectrogram.

    n_iter : int >= 0
        The number of iterations to run.

    sr : number > 0
        Audio sampling rate.

    hop_length : int > 0
        The hop length of the VQT.

    fmin : number > 0, str, or None
        Minimum frequency for the VQT (in Hz) or note name in SPN format (e.g., ``'C1'``).
        If not provided, it defaults to ``C1 ~= 32.70 Hz``.

    intervals : str or array of floats in [1, 2)
        Either a string specification for an interval set, e.g.,
        ``'equal'``, ``'pythagorean'``, ``'ji3'``, etc. or an array of
        intervals expressed as numbers between 1 and 2.
        See `librosa.interval_frequencies`.

    gamma : number >= 0 or None [scalar]
        Bandwidth offset for determining filter lengths.
        If ``gamma=0``, produces constant-Q phase recovery (equivalent to `griffinlim_cqt`).
        If ``gamma=None`` (default), uses the ERB-based calculation matching `vqt`.

    bins_per_octave : int > 0
        Number of bins per octave. Ignored if ``intervals`` is provided as an array.

    tuning : float
        Tuning deviation from A440, in fractions of a bin.

    filter_scale : float > 0
        Filter scale factor. Small values (<1) use shorter windows
        for improved time resolution.

    norm : {inf, -inf, 0, float > 0, None}
        Type of norm to use for basis function normalization.
        See `librosa.util.normalize`.

    sparsity : float in [0, 1)
        Sparsify the VQT basis by discarding up to ``sparsity``
        fraction of the energy in each basis.

        Set ``sparsity=0`` to disable sparsification.

    window : str, tuple, number, or function
        Window specification for the basis filters.
        See `filters.get_window` for details.

    scale : bool
        If ``True``, scale the VQT response by square-root the length
        of each channel's filter. This is analogous to ``norm='ortho'``
        in FFT.

        If ``False``, do not scale the VQT. This is analogous to ``norm=None``
        in FFT.

    pad_mode : str
        Padding mode for centered frame analysis.

        See also: `librosa.stft` and `numpy.pad`.

    res_type : str
        The resampling mode for recursive downsampling.

        See `librosa.resample` for a list of available options.

        .. deprecated:: 1.2.0
            The default value of ``res_type`` will change from ``'soxr_hq'``
            to ``'kaiser2x'`` in librosa version 2.0.0.

    dtype : numeric type
        Real numeric type for ``y``. Default is inferred to match the precision
        of the input VQT.

    length : int > 0, optional
        If provided, the output ``y`` is zero-padded or clipped to exactly
        ``length`` samples.

    momentum : float >= 0
        The momentum parameter for fast Griffin-Lim.
        Setting this to 0 recovers the original Griffin-Lim method.
        Values near 1 can lead to faster convergence, but above 1 may not converge.

    init : None or 'random' [default]
        If ``'random'`` (the default), then phase values are initialized randomly
        according to ``rng``. This is recommended when the input ``V`` is
        a magnitude spectrogram with no initial phase estimates.

        If ``None``, then the phase is initialized from ``V``. This is useful when
        an initial guess for phase can be provided, or when you want to resume
        Griffin-Lim from a previous output.

    rng : None, int, sequence of int, np.random.Generator, or np.random.RandomState
        Pseudorandom number generator state. When ``rng`` is None, a new
        `numpy.random.Generator` is created using entropy from the
        operating system. Types other than `numpy.random.Generator` are
        passed to `numpy.random.default_rng` to instantiate a ``Generator``.

    Returns
    -------
    y : np.ndarray [shape=(..., n)]
        Time-domain signal reconstructed from ``V``.

    See Also
    --------
    vqt
    ivqt
    griffinlim_cqt
    griffinlim
    filters.get_window
    resample

    Examples
    --------
    A basic VQT inverse example

    >>> y, sr = librosa.loadx("trumpet", sr=None)
    >>> # Get the VQT magnitude, 7 octaves at 36 bins per octave
    >>> V = np.abs(
    ...     librosa.vqt(y=y, sr=sr, hop_length=256, bins_per_octave=36, n_bins=7 * 36)
    ... )
    >>> # Invert using Griffin-Lim
    >>> y_inv = librosa.griffinlim_vqt(V, sr=sr, hop_length=256, bins_per_octave=36)
    >>> # And invert without estimating phase
    >>> y_ivqt = librosa.ivqt(V, sr=sr, hop_length=256, bins_per_octave=36)
    """
    if n_iter < 0:
        raise ParameterValueError(f"n_iter={n_iter} must be non-negative")

    if sr <= 0:
        raise ParameterValueError(f"sr={sr} must be positive")

    if not util.is_positive_int(hop_length):
        raise ParameterValueError(f"hop_length={hop_length} must be a positive integer")

    if length is not None and length < 0:
        raise ParameterValueError(f"length={length} must be non-negative")

    if V.ndim < 2:
        raise ParameterShapeError(f"Input VQT must have at least 2 dimensions; got V.ndim={V.ndim}")

    # If intervals are provided as an array, override BPO
    if not isinstance(intervals, str):
        bins_per_octave = len(intervals)

    if bins_per_octave <= 0:
        raise ParameterValueError(f"bins_per_octave={bins_per_octave} must be positive")

    if fmin is None:
        fmin = float(note_to_hz("C1"))
    else:
        fmin = util._ensure_hz(fmin)

    if dtype is None:
        dtype = util.dtype_c2r(V.dtype)

    # Coerce the input into a proper Generator (supported natively for RandomState in numpy >= 2.2)
    rng = np.random.default_rng(rng)

    if momentum > 1:
        warnings.warn(
            f"Griffin-Lim with momentum={momentum} > 1 can be unstable. Proceed with caution!",
            stacklevel=2,
        )
    elif momentum < 0:
        raise ParameterValueError(f"griffinlim_vqt() called with momentum={momentum} < 0")

    fmin_tuned = fmin * 2.0 ** (tuning / bins_per_octave)
    if fmin_tuned >= sr / 2:
        raise ParameterValueError(f"fmin={fmin_tuned} must be less than sr/2={sr / 2}")

    n_bins = V.shape[-2]
    if n_bins < 1:
        raise ParameterShapeError(f"Input VQT must have at least 1 frequency bin; got n_bins={n_bins}")

    freqs = interval_frequencies(
        n_bins=n_bins,
        fmin=fmin_tuned,
        intervals=intervals,
        bins_per_octave=bins_per_octave,
        sort=True,
    )
    if n_bins == 1:
        alpha = __et_relative_bw(bins_per_octave)
        delta_f = alpha * freqs
    else:
        alpha = filters._relative_bandwidth(freqs=freqs)
        delta_f = np.gradient(freqs)

    lengths, filter_cutoff = filters.wavelet_lengths(
        freqs=freqs,
        sr=sr,
        window=window,
        filter_scale=filter_scale,
        gamma=gamma,
        alpha=alpha,
    )

    nyquist = sr / 2.0
    if filter_cutoff > nyquist:
        fmax_t = float(np.max(freqs[-bins_per_octave:]))
        raise ParameterValueError(
            f"Wavelet basis with max frequency={fmax_t} would exceed the Nyquist frequency={nyquist}. "
            "Try reducing the number of frequency bins."
        )

    basis_dtype = util.dtype_r2c(dtype)
    angles = np.empty(V.shape, dtype=basis_dtype)
    eps = util.tiny(angles)
    V_mag = np.abs(V)

    if init == "random":
        # randomly initialize the phase
        angles[:] = util.phasor(2 * np.pi * rng.random(size=V.shape))
    elif init is None:
        if np.iscomplexobj(V):
            angles[:] = V / (V_mag + eps)
        else:
            angles[:] = 1.0
    else:
        raise ParameterValueError(f"init={init} must be either None or 'random'")

    if length == 0 or V.shape[-1] == 0:
        out_len = 0 if length is None else length
        return np.zeros((*V.shape[:-2], out_len), dtype=dtype)

    # Precompute the octave schedule and both forward/inverse filter banks once
    # rather than rebuilding them on every Griffin-Lim iteration.
    octaves = __vqt_octave_schedule(
        sr=sr,
        freqs=freqs,
        alpha=alpha,
        hop_length=hop_length,
        bins_per_octave=bins_per_octave,
        window=window,
        filter_scale=filter_scale,
        gamma=gamma,
        filter_cutoff=filter_cutoff,
    )

    inv_bases = [
        __vqt_inv_filter_fft(
            my_sr,
            freqs[sl],
            my_hop,
            filter_scale,
            norm,
            sparsity,
            window=window,
            gamma=gamma,
            dtype=basis_dtype,
            alpha=alpha[sl],
        )
        for sl, my_sr, my_hop, _ in octaves
    ]

    fwd_bases = (
        [
            __vqt_filter_fft(
                my_sr,
                freqs[sl],
                filter_scale,
                norm,
                sparsity,
                window=window,
                gamma=gamma,
                dtype=basis_dtype,
                alpha=alpha[sl],
            )
            for sl, my_sr, _, _ in octaves
        ]
        if n_iter > 0
        else []
    )

    def _invert(X: np.ndarray) -> np.ndarray:
        return __ivqt_from_bases(
            V=X,
            sr=sr,
            hop_length=hop_length,
            delta_f=delta_f,
            lengths=lengths,
            octaves=octaves,
            inv_bases=inv_bases,
            scale=scale,
            length=length,
            res_type=res_type,
            dtype=dtype,
        )

    # Initialize the previous iterate
    rebuilt: np.ndarray | None = None

    for _ in range(n_iter):
        # Store the previous iterate
        tprev = rebuilt

        # Invert with our current estimate of the phases
        inverse = _invert(V_mag * angles)

        # Rebuild the spectrogram
        rebuilt = __vqt_from_bases(
            y=inverse,
            sr=sr,
            hop_length=hop_length,
            n_bins=n_bins,
            lengths=lengths,
            filter_cutoff=filter_cutoff,
            octaves=octaves,
            fwd_bases=fwd_bases,
            scale=scale,
            pad_mode=pad_mode,
            res_type=res_type,
            dtype=basis_dtype,
        )

        # Update our phase estimates
        if tprev is not None:
            angles[:] = rebuilt - (momentum / (1 + momentum)) * tprev
        else:
            angles[:] = rebuilt
        angles[:] /= np.abs(angles) + eps

    # Return the final phase estimates
    return _invert(V_mag * angles)


def __et_relative_bw(bins_per_octave: int) -> np.ndarray:
    """Compute the relative bandwidth coefficient for equal
    (geometric) freuqency spacing and a give number of bins
    per octave.

    This is a special case of the more general `relative_bandwidth`
    calculation that can be used when only a single basis frequency
    is used.

    Parameters
    ----------
    bins_per_octave : int

    Returns
    -------
    alpha : np.ndarray > 0
        Value is cast up to a 1d array to allow slicing
    """
    r = 2 ** (1 / bins_per_octave)
    return np.atleast_1d((r**2 - 1) / (r**2 + 1))


def __clip_freqs(
    freqs: NDArray, window: _WindowSpec, filter_scale: float, gamma: float | None, sr: float
) -> NDArray[np.float64]:
    """Clip a frequency set to avoid exceeding the Nyquist frequency.

    Parameters
    ----------
    freqs : np.ndarray [shape=(n_bins,)]
        Frequency set to clip.  At least two frequencies are
        needed.

    window : str, tuple, or function
        Window specification for the basis filters.

    filter_scale : float > 0
        Filter scale factor. Small values (<1) use shorter windows
        for improved time resolution.

    gamma : float >= 0 or None
        Bandwidth offset for determining filter lengths.
        If `None`, use the default ERB-based calculation.

    sr : number > 0
        Audio sampling rate

    Returns
    -------
    freqs : np.ndarray [shape=(n_bins,)]
        Frequency set clipped to avoid exceeding the Nyquist frequency.
    """
    logf = np.log2(freqs)
    window_bw = filters.window_bandwidth(window)

    # Use the reflection calculation for alpha, under the
    # assumption that each frequency could be acting as the
    # fmax.
    bpo = 1 / np.diff(logf, prepend=0)
    bpo[0] = 1 / (logf[1] - logf[0])
    alpha = (2.0 ** (2 / bpo) - 1) / (2.0 ** (2 / bpo) + 1)

    if gamma is None:
        gamma_ = alpha * 24.7 / 0.108
    else:
        gamma_ = gamma
    Q = float(filter_scale) / alpha

    # Assuming non-monotonicity here: find the
    # maximum cutoff frequency such that all frequencies
    # below it land below the Nyquist frequency.
    f_cutoff = np.maximum.accumulate(
        freqs * (1 + 0.5 * window_bw / Q) + 0.5 * window_bw * gamma_ / float(filter_scale)
    )

    idx = np.searchsorted(f_cutoff, sr / 2.0, side="left")

    if idx < 1:
        raise ParameterValueError(f"Unable to construct wavelet basis for fmin={freqs[0]:.2f} Hz and sr={sr:.2f} Hz.")

    return freqs[:idx]
