#!/usr/bin/env python
"""Constant-Q transforms"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, overload

import numpy as np
import scipy

from .. import filters, util
from .._cache import cache
from ..exceptions import (
    ParameterShapeError,
    ParameterValueError,
)
from ..util.decorators import deprecated
from ..util.deprecation import Deprecated, rename_kw
from . import audio
from .convert import cqt_frequencies, note_to_hz
from .intervals import interval_frequencies
from .pitch import estimate_tuning
from .spectrum import istft, stft

if TYPE_CHECKING:
    from collections.abc import Collection

    from numpy.typing import DTypeLike, NDArray

    from .._typing import (
        RNGLike,
        SeedLike,
        _FloatLike_co,
        _PadMode,
        _WindowSpec,
    )

__all__ = ["cqt", "hybrid_cqt", "pseudo_cqt", "icqt", "griffinlim_cqt", "vqt"]

# TODO: ivqt, griffinlim_vqt


@overload
def cqt[ScalarT: np.inexact](
    y: np.ndarray,
    *,
    sr: float = ...,
    hop_length: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    n_bins: int | None = ...,
    bins_per_octave: int = ...,
    tuning: float | None = ...,
    filter_scale: float = ...,
    norm: float | None = ...,
    sparsity: float = ...,
    window: _WindowSpec = ...,
    scale: bool = ...,
    pad_mode: _PadMode = ...,
    res_type: str = ...,
    dtype: type[ScalarT] | np.dtype[ScalarT],
) -> NDArray[ScalarT]: ...
@overload
def cqt(  # type: ignore[overload-overlap]
    y: NDArray[np.float16] | NDArray[np.float32],
    *,
    sr: float = ...,
    hop_length: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    n_bins: int | None = ...,
    bins_per_octave: int = ...,
    tuning: float | None = ...,
    filter_scale: float = ...,
    norm: float | None = ...,
    sparsity: float = ...,
    window: _WindowSpec = ...,
    scale: bool = ...,
    pad_mode: _PadMode = ...,
    res_type: str = ...,
    dtype: None = ...,
) -> NDArray[np.complex64]: ...
@overload
def cqt(
    y: NDArray[np.float64],
    *,
    sr: float = ...,
    hop_length: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    n_bins: int | None = ...,
    bins_per_octave: int = ...,
    tuning: float | None = ...,
    filter_scale: float = ...,
    norm: float | None = ...,
    sparsity: float = ...,
    window: _WindowSpec = ...,
    scale: bool = ...,
    pad_mode: _PadMode = ...,
    res_type: str = ...,
    dtype: None = ...,
) -> NDArray[np.complex128]: ...
@overload
def cqt(
    y: np.ndarray,
    *,
    sr: float = ...,
    hop_length: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    n_bins: int | None = ...,
    bins_per_octave: int = ...,
    tuning: float | None = ...,
    filter_scale: float = ...,
    norm: float | None = ...,
    sparsity: float = ...,
    window: _WindowSpec = ...,
    scale: bool = ...,
    pad_mode: _PadMode = ...,
    res_type: str = ...,
    dtype: DTypeLike | None = ...,
) -> np.ndarray: ...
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


@overload
def hybrid_cqt(  # type: ignore[overload-overlap]
    y: np.ndarray,
    *,
    sr: float = ...,
    hop_length: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    n_bins: int | None = ...,
    bins_per_octave: int = ...,
    tuning: float | None = ...,
    filter_scale: float = ...,
    norm: float | None = ...,
    sparsity: float = ...,
    window: _WindowSpec = ...,
    scale: bool = ...,
    pad_mode: _PadMode = ...,
    res_type: str = ...,
    dtype: type[np.float32 | np.complex64] | np.dtype[np.float32] | np.dtype[np.complex64],
) -> NDArray[np.float32]: ...
@overload
def hybrid_cqt(
    y: np.ndarray,
    *,
    sr: float = ...,
    hop_length: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    n_bins: int | None = ...,
    bins_per_octave: int = ...,
    tuning: float | None = ...,
    filter_scale: float = ...,
    norm: float | None = ...,
    sparsity: float = ...,
    window: _WindowSpec = ...,
    scale: bool = ...,
    pad_mode: _PadMode = ...,
    res_type: str = ...,
    dtype: type[np.float64 | np.complex128] | np.dtype[np.float64] | np.dtype[np.complex128],
) -> NDArray[np.float64]: ...
@overload
def hybrid_cqt(  # type: ignore[overload-overlap]
    y: NDArray[np.float16] | NDArray[np.float32],
    *,
    sr: float = ...,
    hop_length: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    n_bins: int | None = ...,
    bins_per_octave: int = ...,
    tuning: float | None = ...,
    filter_scale: float = ...,
    norm: float | None = ...,
    sparsity: float = ...,
    window: _WindowSpec = ...,
    scale: bool = ...,
    pad_mode: _PadMode = ...,
    res_type: str = ...,
    dtype: None = ...,
) -> NDArray[np.float32]: ...
@overload
def hybrid_cqt(
    y: NDArray[np.float64],
    *,
    sr: float = ...,
    hop_length: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    n_bins: int | None = ...,
    bins_per_octave: int = ...,
    tuning: float | None = ...,
    filter_scale: float = ...,
    norm: float | None = ...,
    sparsity: float = ...,
    window: _WindowSpec = ...,
    scale: bool = ...,
    pad_mode: _PadMode = ...,
    res_type: str = ...,
    dtype: None = ...,
) -> NDArray[np.float64]: ...
@overload
def hybrid_cqt(
    y: np.ndarray,
    *,
    sr: float = ...,
    hop_length: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    n_bins: int | None = ...,
    bins_per_octave: int = ...,
    tuning: float | None = ...,
    filter_scale: float = ...,
    norm: float | None = ...,
    sparsity: float = ...,
    window: _WindowSpec = ...,
    scale: bool = ...,
    pad_mode: _PadMode = ...,
    res_type: str = ...,
    dtype: DTypeLike | None = ...,
) -> np.ndarray: ...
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
        fmin = note_to_hz("C1")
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


@overload
def pseudo_cqt(  # type: ignore[overload-overlap]
    y: np.ndarray,
    *,
    sr: float = ...,
    hop_length: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    n_bins: int | None = ...,
    bins_per_octave: int = ...,
    tuning: float | None = ...,
    filter_scale: float = ...,
    norm: float | None = ...,
    sparsity: float = ...,
    window: _WindowSpec = ...,
    scale: bool = ...,
    pad_mode: _PadMode = ...,
    dtype: type[np.float32 | np.complex64] | np.dtype[np.float32] | np.dtype[np.complex64],
) -> NDArray[np.float32]: ...
@overload
def pseudo_cqt(
    y: np.ndarray,
    *,
    sr: float = ...,
    hop_length: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    n_bins: int | None = ...,
    bins_per_octave: int = ...,
    tuning: float | None = ...,
    filter_scale: float = ...,
    norm: float | None = ...,
    sparsity: float = ...,
    window: _WindowSpec = ...,
    scale: bool = ...,
    pad_mode: _PadMode = ...,
    dtype: type[np.float64 | np.complex128] | np.dtype[np.float64] | np.dtype[np.complex128],
) -> NDArray[np.float64]: ...
@overload
def pseudo_cqt(  # type: ignore[overload-overlap]
    y: NDArray[np.float16] | NDArray[np.float32],
    *,
    sr: float = ...,
    hop_length: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    n_bins: int | None = ...,
    bins_per_octave: int = ...,
    tuning: float | None = ...,
    filter_scale: float = ...,
    norm: float | None = ...,
    sparsity: float = ...,
    window: _WindowSpec = ...,
    scale: bool = ...,
    pad_mode: _PadMode = ...,
    dtype: None = ...,
) -> NDArray[np.float32]: ...
@overload
def pseudo_cqt(
    y: NDArray[np.float64],
    *,
    sr: float = ...,
    hop_length: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    n_bins: int | None = ...,
    bins_per_octave: int = ...,
    tuning: float | None = ...,
    filter_scale: float = ...,
    norm: float | None = ...,
    sparsity: float = ...,
    window: _WindowSpec = ...,
    scale: bool = ...,
    pad_mode: _PadMode = ...,
    dtype: None = ...,
) -> NDArray[np.float64]: ...
@overload
def pseudo_cqt(
    y: np.ndarray,
    *,
    sr: float = ...,
    hop_length: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    n_bins: int | None = ...,
    bins_per_octave: int = ...,
    tuning: float | None = ...,
    filter_scale: float = ...,
    norm: float | None = ...,
    sparsity: float = ...,
    window: _WindowSpec = ...,
    scale: bool = ...,
    pad_mode: _PadMode = ...,
    dtype: DTypeLike | None = ...,
) -> np.ndarray: ...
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
        fmin = note_to_hz("C1")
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


@overload
def icqt(
    C: np.ndarray,
    *,
    sr: float = ...,
    hop_length: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    bins_per_octave: int = ...,
    tuning: float = ...,
    filter_scale: float = ...,
    norm: float | None = ...,
    sparsity: float = ...,
    window: _WindowSpec = ...,
    scale: bool = ...,
    length: int | None = ...,
    res_type: str = ...,
    dtype: None = ...,
) -> NDArray[np.float64]: ...
@overload
def icqt[FloatT: np.floating](
    C: np.ndarray,
    *,
    sr: float = ...,
    hop_length: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    bins_per_octave: int = ...,
    tuning: float = ...,
    filter_scale: float = ...,
    norm: float | None = ...,
    sparsity: float = ...,
    window: _WindowSpec = ...,
    scale: bool = ...,
    length: int | None = ...,
    res_type: str = ...,
    dtype: type[FloatT] | np.dtype[FloatT],
) -> NDArray[FloatT]: ...
@overload
def icqt(
    C: np.ndarray,
    *,
    sr: float = ...,
    hop_length: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    bins_per_octave: int = ...,
    tuning: float = ...,
    filter_scale: float = ...,
    norm: float | None = ...,
    sparsity: float = ...,
    window: _WindowSpec = ...,
    scale: bool = ...,
    length: int | None = ...,
    res_type: str = ...,
    dtype: DTypeLike | None = ...,
) -> np.ndarray: ...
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

    dtype : numeric type
        Real numeric type for ``y``.  Default is inferred to match the numerical
        precision of the input CQT.

    Returns
    -------
    y : np.ndarray, [shape=(..., n_samples), dtype=np.float]
        Audio time-series reconstructed from the CQT representation.

    See Also
    --------
    cqt
    librosa.resample

    Notes
    -----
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
    if fmin is None:
        fmin = note_to_hz("C1")
    else:
        fmin = util._ensure_hz(fmin)

    # Apply tuning correction
    fmin = fmin * 2.0 ** (tuning / bins_per_octave)

    # Get the top octave of frequencies
    n_bins = C.shape[-2]

    n_octaves = int(np.ceil(float(n_bins) / bins_per_octave))

    freqs = cqt_frequencies(fmin=fmin, n_bins=n_bins, bins_per_octave=bins_per_octave)
    if n_bins == 1:
        alpha = __et_relative_bw(bins_per_octave)
    else:
        alpha = filters._relative_bandwidth(freqs=freqs)

    lengths, _f_cutoff = filters.wavelet_lengths(
        freqs=freqs, sr=sr, window=window, filter_scale=filter_scale, alpha=alpha
    )

    # Trim the CQT to only what's necessary for reconstruction
    if length is not None:
        n_frames = int(np.ceil((length + max(lengths)) / hop_length))
        C = C[..., :n_frames]

    C_scale = np.sqrt(lengths)

    # This shape array will be used for broadcasting the basis scale
    # we'll have to adapt this per octave within the loop
    y: np.ndarray | None = None

    # Assume the top octave is at the full rate
    srs = [sr]
    hops = [hop_length]

    for _i in range(n_octaves - 1):
        if hops[0] % 2 == 0:
            # We can downsample:
            srs.insert(0, srs[0] * 0.5)
            hops.insert(0, hops[0] // 2)
        else:
            # We're out of downsamplings, carry forward
            srs.insert(0, srs[0])
            hops.insert(0, hops[0])

    for i, (my_sr, my_hop) in enumerate(zip(srs, hops, strict=True)):
        # How many filters are in this octave?
        n_filters = min(bins_per_octave, n_bins - bins_per_octave * i)

        # Slice out the current octave
        sl = slice(bins_per_octave * i, bins_per_octave * i + n_filters)

        fft_basis, n_fft, _ = __vqt_filter_fft(
            my_sr,
            freqs[sl],
            filter_scale,
            norm,
            sparsity,
            window=window,
            alpha=alpha[sl],
        )

        # Transpose the basis
        inv_basis = fft_basis.conjugate().T.toarray()

        # Compute each filter's frequency-domain power
        freq_power = 1 / np.sum(util.abs2(inv_basis), axis=0)

        # Compensate for length normalization in the forward transform
        freq_power *= n_fft / lengths[sl]

        # Inverse-project the basis for each octave
        if scale:
            # scale=True ==> re-scale by sqrt(lengths)
            D_oct = np.einsum(
                "fc,c,c,...ct->...ft",
                inv_basis,
                C_scale[sl],
                freq_power,
                C[..., sl, :],
                optimize=True,
            )
        else:
            D_oct = np.einsum("fc,c,...ct->...ft", inv_basis, freq_power, C[..., sl, :], optimize=True)

        y_oct = istft(D_oct, window="ones", hop_length=my_hop, dtype=dtype)

        y_oct = audio.resample(
            y_oct,
            orig_sr=1,
            target_sr=sr // my_sr,
            res_type=res_type,
            scale=False,
            fix=False,
        )

        if y is None:
            y = y_oct
        else:
            y[..., : y_oct.shape[-1]] += y_oct
    # make mypy happy
    assert y is not None

    if length:
        y = util.fix_length(y, size=length)

    return y


@overload
def vqt[ScalarT: np.inexact](
    y: np.ndarray,
    *,
    sr: float = ...,
    hop_length: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    n_bins: int | None = ...,
    intervals: str | Collection[float] = ...,
    gamma: float | None = ...,
    bins_per_octave: int = ...,
    tuning: float | None = ...,
    filter_scale: float = ...,
    norm: float | None = ...,
    sparsity: float = ...,
    window: _WindowSpec = ...,
    scale: bool = ...,
    pad_mode: _PadMode = ...,
    res_type: str = ...,
    dtype: type[ScalarT] | np.dtype[ScalarT],
) -> NDArray[ScalarT]: ...
@overload
def vqt(  # type: ignore[overload-overlap]
    y: NDArray[np.float16] | NDArray[np.float32],
    *,
    sr: float = ...,
    hop_length: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    n_bins: int | None = ...,
    intervals: str | Collection[float] = ...,
    gamma: float | None = ...,
    bins_per_octave: int = ...,
    tuning: float | None = ...,
    filter_scale: float = ...,
    norm: float | None = ...,
    sparsity: float = ...,
    window: _WindowSpec = ...,
    scale: bool = ...,
    pad_mode: _PadMode = ...,
    res_type: str = ...,
    dtype: None = ...,
) -> NDArray[np.complex64]: ...
@overload
def vqt(
    y: NDArray[np.float64],
    *,
    sr: float = ...,
    hop_length: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    n_bins: int | None = ...,
    intervals: str | Collection[float] = ...,
    gamma: float | None = ...,
    bins_per_octave: int = ...,
    tuning: float | None = ...,
    filter_scale: float = ...,
    norm: float | None = ...,
    sparsity: float = ...,
    window: _WindowSpec = ...,
    scale: bool = ...,
    pad_mode: _PadMode = ...,
    res_type: str = ...,
    dtype: None = ...,
) -> NDArray[np.complex128]: ...
@overload
def vqt(
    y: np.ndarray,
    *,
    sr: float = ...,
    hop_length: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    n_bins: int | None = ...,
    intervals: str | Collection[float] = ...,
    gamma: float | None = ...,
    bins_per_octave: int = ...,
    tuning: float | None = ...,
    filter_scale: float = ...,
    norm: float | None = ...,
    sparsity: float = ...,
    window: _WindowSpec = ...,
    scale: bool = ...,
    pad_mode: _PadMode = ...,
    res_type: str = ...,
    dtype: DTypeLike | None = ...,
) -> np.ndarray: ...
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
    # If intervals are provided as an array, override BPO
    if not isinstance(intervals, str):
        bins_per_octave = len(intervals)

    if fmin is None:
        # C1 by default
        fmin = note_to_hz("C1")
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

    # How many octaves are we dealing with?
    n_octaves = int(np.ceil(float(n_bins) / bins_per_octave))
    n_filters = min(bins_per_octave, n_bins)

    y, sr, hop_length = __early_downsample(y, sr, hop_length, res_type, n_octaves, nyquist, filter_cutoff, scale)

    vqt_resp = []

    # Iterate down the octaves
    my_y, my_sr, my_hop = y, sr, hop_length

    for i in range(n_octaves):
        # Slice out the current octave of filters
        if i == 0:
            sl = slice(-n_filters, None)
        else:
            sl = slice(-n_filters * (i + 1), -n_filters * i)

        # This may be incorrect with early downsampling
        freqs_oct = freqs[sl]
        alpha_oct = alpha[sl]

        fft_basis, n_fft, _ = __vqt_filter_fft(
            my_sr,
            freqs_oct,
            filter_scale,
            norm,
            sparsity,
            window=window,
            gamma=gamma,
            dtype=dtype,
            alpha=alpha_oct,
        )

        # Re-scale the filters to compensate for downsampling
        fft_basis[:] *= np.sqrt(sr / my_sr)

        # Compute the vqt filter response and append to the stack
        vqt_resp.append(__cqt_response(my_y, n_fft, my_hop, fft_basis, pad_mode, dtype=dtype))

        # We can downsample here if the hop length is even, and the highest frequency
        # in the next octave down is comfortably below the target Nyquist frequency.
        # We'll assume that rolloff from downsampling starts at ~80% Nyquist.
        # This is equivalent to 40% of the target sampling rate, or 20% of the current sampling
        # rate.
        # Only downsample if we're not in the last octave.
        if i < n_octaves - 1:
            f_max_next = freqs[sl.start - 1]
            if my_hop % 2 == 0 and f_max_next <= my_sr / 5:
                my_hop //= 2
                my_sr /= 2.0
                my_y = audio.resample(my_y, orig_sr=2, target_sr=1, res_type=res_type, scale=True)

    V = __trim_stack(vqt_resp, n_bins, dtype)

    if scale:
        # Recompute lengths here because early downsampling may have changed
        # our sampling rate
        lengths, _ = filters.wavelet_lengths(
            freqs=freqs,
            sr=sr,
            window=window,
            filter_scale=filter_scale,
            gamma=gamma,
            alpha=alpha,
        )

        # reshape lengths to match V shape
        lengths = util.expand_to(lengths, ndim=V.ndim, axes=-2)
        V /= np.sqrt(lengths)

    return V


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
    )

    # Filters are padded up to the nearest integral power of 2
    n_fft = basis.shape[1]

    if hop_length is not None and n_fft < 2.0 ** (1 + np.ceil(np.log2(hop_length))):
        n_fft = int(2.0 ** (1 + np.ceil(np.log2(hop_length))))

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
        # By default, take the whole octave
        n_oct = c_i.shape[-2]
        # If the whole octave is more than we can fit,
        # take the highest bins from c_i
        if end < n_oct:
            cqt_out[..., :end, :] = c_i[..., -end:, :max_col]
        else:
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
            raise ParameterShapeError(f"Input signal length={len(y):d} is too short for {n_octaves:d}-octave CQT")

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


@overload
def griffinlim_cqt(
    C: np.ndarray,
    *,
    n_iter: int = ...,
    sr: float = ...,
    hop_length: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    bins_per_octave: int = ...,
    tuning: float = ...,
    filter_scale: float = ...,
    norm: float | None = ...,
    sparsity: float = ...,
    window: _WindowSpec = ...,
    scale: bool = ...,
    pad_mode: _PadMode = ...,
    res_type: str = ...,
    dtype: None = ...,
    length: int | None = ...,
    momentum: float = ...,
    init: str | None = ...,
    rng: RNGLike | SeedLike | None = ...,
    random_state: int | np.random.RandomState | np.random.Generator | Deprecated | None = ...,
) -> NDArray[np.float64]: ...
@overload
def griffinlim_cqt[FloatT: np.floating](
    C: np.ndarray,
    *,
    n_iter: int = ...,
    sr: float = ...,
    hop_length: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    bins_per_octave: int = ...,
    tuning: float = ...,
    filter_scale: float = ...,
    norm: float | None = ...,
    sparsity: float = ...,
    window: _WindowSpec = ...,
    scale: bool = ...,
    pad_mode: _PadMode = ...,
    res_type: str = ...,
    dtype: type[FloatT] | np.dtype[FloatT],
    length: int | None = ...,
    momentum: float = ...,
    init: str | None = ...,
    rng: RNGLike | SeedLike | None = ...,
    random_state: int | np.random.RandomState | np.random.Generator | Deprecated | None = ...,
) -> NDArray[FloatT]: ...
@overload
def griffinlim_cqt(
    C: np.ndarray,
    *,
    n_iter: int = ...,
    sr: float = ...,
    hop_length: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    bins_per_octave: int = ...,
    tuning: float = ...,
    filter_scale: float = ...,
    norm: float | None = ...,
    sparsity: float = ...,
    window: _WindowSpec = ...,
    scale: bool = ...,
    pad_mode: _PadMode = ...,
    res_type: str = ...,
    dtype: DTypeLike | None = ...,
    length: int | None = ...,
    momentum: float = ...,
    init: str | None = ...,
    rng: RNGLike | SeedLike | None = ...,
    random_state: int | np.random.RandomState | np.random.Generator | Deprecated | None = ...,
) -> np.ndarray: ...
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
    random_state: int | np.random.RandomState | np.random.Generator | Deprecated | None = Deprecated(),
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

    n_iter : int > 0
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

    dtype : numeric type
        Real numeric type for ``y``.  Default is inferred to match the precision
        of the input CQT.

    length : int > 0, optional
        If provided, the output ``y`` is zero-padded or clipped to exactly
        ``length`` samples.

    momentum : float > 0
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

    random_state : None, int, np.random.RandomState, or np.random.Generator
        If int, random_state is the seed used by the random number generator
        for phase initialization.

        If `np.random.RandomState` or `np.random.Generator` instance, the random number generator itself.

        If ``None``, defaults to the `np.random.default_rng()` object.

        An exception is raised if both `rng` and `random_state` are provided.

        .. deprecated:: 1.0.0
            This parameter is deprecated and will be removed in version 1.2.0.
            Use ``rng`` instead.

    Returns
    -------
    y : np.ndarray [shape=(..., n)]
        time-domain signal reconstructed from ``C``

    See Also
    --------
    cqt
    icqt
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
    if fmin is None:
        fmin = note_to_hz("C1")
    else:
        fmin = util._ensure_hz(fmin)

    if not isinstance(random_state, Deprecated):
        if rng is not None:
            raise ParameterValueError(
                f"Both random_state={random_state!r} and rng={rng!r} were provided. Please use only the rng parameter."
            )

        # Otherwise transfer the state object and throw a deprecation warning
        rng = rename_kw(
            old_name="random_state",
            old_value=random_state,
            new_name="rng",
            new_value=rng,
            version_deprecated="1.0.0",
            version_removed="1.2.0",
        )

    # Coerce the input into a proper Generator (supported natively for RandomState in numpy >= 2.2)
    rng = np.random.default_rng(rng)

    if momentum > 1:
        warnings.warn(
            f"Griffin-Lim with momentum={momentum} > 1 can be unstable. Proceed with caution!",
            stacklevel=2,
        )
    elif momentum < 0:
        raise ParameterValueError(f"griffinlim_cqt() called with momentum={momentum} < 0")

    # using complex64 will keep the result to minimal necessary precision
    angles = np.empty(C.shape, dtype=np.complex64)
    eps = util.tiny(angles)

    if init == "random":
        # randomly initialize the phase
        angles[:] = util.phasor(2 * np.pi * rng.random(size=C.shape))
    elif init is None:
        # Initialize an all ones complex matrix
        angles[:] = 1.0
    else:
        raise ParameterValueError(f"init={init} must either None or 'random'")

    # And initialize the previous iterate to 0
    rebuilt: np.ndarray = np.array(0.0)

    for _ in range(n_iter):
        # Store the previous iterate
        tprev = rebuilt

        # Invert with our current estimate of the phases
        inverse = icqt(
            C * angles,
            sr=sr,
            hop_length=hop_length,
            bins_per_octave=bins_per_octave,
            fmin=fmin,
            tuning=tuning,
            filter_scale=filter_scale,
            window=window,
            length=length,
            res_type=res_type,
            norm=norm,
            scale=scale,
            sparsity=sparsity,
            dtype=dtype,
        )

        # Rebuild the spectrogram
        rebuilt = cqt(
            inverse,
            sr=sr,
            bins_per_octave=bins_per_octave,
            n_bins=C.shape[-2],
            hop_length=hop_length,
            fmin=fmin,
            tuning=tuning,
            filter_scale=filter_scale,
            window=window,
            norm=norm,
            scale=scale,
            sparsity=sparsity,
            pad_mode=pad_mode,
            res_type=res_type,
        )

        # Update our phase estimates
        angles[:] = rebuilt - (momentum / (1 + momentum)) * tprev
        angles[:] /= np.abs(angles) + eps

    # Return the final phase estimates
    return icqt(
        C * angles,
        sr=sr,
        hop_length=hop_length,
        bins_per_octave=bins_per_octave,
        tuning=tuning,
        filter_scale=filter_scale,
        fmin=fmin,
        window=window,
        length=length,
        res_type=res_type,
        norm=norm,
        scale=scale,
        sparsity=sparsity,
        dtype=dtype,
    )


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
    f_cutoff = np.maximum.accumulate(freqs * (1 + 0.5 * window_bw / Q) + 0.5 * gamma_)

    idx = np.searchsorted(f_cutoff, sr / 2.0, side="left")

    if idx < 1:
        raise ParameterValueError(f"Unable to construct wavelet basis for fmin={freqs[0]:.2f} Hz and sr={sr:.2f} Hz.")

    return freqs[:idx]
