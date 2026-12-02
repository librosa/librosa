#!/usr/bin/env python
"""Harmonic calculations for frequency representations"""

from __future__ import annotations

from typing import TYPE_CHECKING, overload

import numpy as np

from .._cache import cache
from ..exceptions import ParameterShapeError
from ..util._interp import _interp1d
from ..util.deprecation import _warn_interp_kind
from .interpolate import _validate_coords, interp_frequency

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import Literal

    from numpy.typing import ArrayLike, NDArray

    from .._typing import _InterpKind

__all__ = ["salience", "interp_harmonics", "f0_harmonics"]


@overload
def salience(
    S: np.ndarray,
    *,
    freqs: np.ndarray,
    harmonics: Sequence[float] | np.ndarray,
    weights: ArrayLike | None = ...,
    aggregate: Callable | None = ...,
    filter_peaks: Literal[True] = ...,
    fill_value: float = ...,
    kind: _InterpKind = ...,
    axis: int = ...,
) -> NDArray[np.float64]: ...
@overload
def salience(
    S: NDArray[np.float16] | NDArray[np.float32] | NDArray[np.float64] | NDArray[np.integer] | NDArray[np.bool],
    *,
    freqs: np.ndarray,
    harmonics: Sequence[float] | np.ndarray,
    weights: ArrayLike | None = ...,
    aggregate: None = ...,
    filter_peaks: bool = ...,
    fill_value: float = ...,
    kind: _InterpKind = ...,
    axis: int = ...,
) -> NDArray[np.float64]: ...
@overload
def salience(
    S: np.ndarray,
    *,
    freqs: np.ndarray,
    harmonics: Sequence[float] | np.ndarray,
    weights: ArrayLike | None = ...,
    aggregate: Callable | None = ...,
    filter_peaks: bool = ...,
    fill_value: float = ...,
    kind: _InterpKind = ...,
    axis: int = ...,
) -> np.ndarray: ...
@cache(level=30)
def salience(
    S: np.ndarray,
    *,
    freqs: np.ndarray,
    harmonics: Sequence[float] | np.ndarray,
    weights: ArrayLike | None = None,
    aggregate: Callable | None = None,
    filter_peaks: bool = True,
    fill_value: float = np.nan,
    kind: _InterpKind = "linear",
    axis: int = -2,
) -> np.ndarray:
    """Harmonic salience function.

    Parameters
    ----------
    S : np.ndarray [shape=(..., d, n)]
        input time frequency magnitude representation (e.g. STFT or CQT magnitudes).
        Must be real-valued and non-negative.

    freqs : np.ndarray, shape=(S.shape[axis]) or shape=S.shape
        The frequency values corresponding to S's elements along the
        chosen axis.

        Frequencies can also be time-varying, e.g. as computed by
        `reassigned_spectrogram`, in which case the shape should
        match ``S``.

    harmonics : list-like, non-negative
        Harmonics to include in salience computation.  The first harmonic (1)
        corresponds to ``S`` itself. Values less than one (e.g., 1/2) correspond
        to sub-harmonics.

    weights : list-like
        The weight to apply to each harmonic in the summation. (default:
        uniform weights). Must be the same length as ``harmonics``.

    aggregate : function
        aggregation function (default: `np.average`)

        If ``aggregate=np.average``, then a weighted average is
        computed per-harmonic according to the specified weights.
        For all other aggregation functions, all harmonics
        are treated equally.

    filter_peaks : bool
        If true, returns harmonic summation only on frequencies of peak
        magnitude. Otherwise returns harmonic summation over the full spectrum.
        Defaults to True.

    fill_value : float
        The value to fill non-peaks in the output representation. (default:
        `np.nan`) Only used if ``filter_peaks == True``.

    kind : str
        Interpolation type for harmonic estimation.
        See `scipy.interpolate.interp1d`.

        .. deprecated:: 1.1.0
            ``kind='slinear'`` is deprecated and will be removed in version 2.0.0.
            Use ``kind='linear'`` instead.

    axis : int
        The axis along which to compute harmonics

    Returns
    -------
    S_sal : np.ndarray
        ``S_sal`` will have the same shape as ``S``, and measure
        the overall harmonic energy at each frequency.

    See Also
    --------
    interp_harmonics

    Notes
    -----
    This function caches at level 30.

    Examples
    --------
    >>> y, sr = librosa.loadx("trumpet", duration=3)
    >>> S = np.abs(librosa.stft(y))
    >>> freqs = librosa.fft_frequencies(sr=sr)
    >>> harms = [1, 2, 3, 4]
    >>> weights = [1.0, 0.5, 0.33, 0.25]
    >>> S_sal = librosa.salience(
    ...     S, freqs=freqs, harmonics=harms, weights=weights, fill_value=0
    ... )
    >>> print(S_sal.shape)
    (1025, 115)
    >>> import matplotlib.pyplot as plt
    >>> fig, ax = plt.subplots(nrows=2, sharex=True, sharey=True)
    >>> librosa.display.specshow(
    ...     S, vscale="dBFS", sr=sr, y_axis="log", x_axis="time", ax=ax[0]
    ... )
    >>> ax[0].set(title="Magnitude spectrogram")
    >>> ax[0].label_outer()
    >>> img = librosa.display.specshow(
    ...     S_sal, vscale="dBFS", sr=sr, y_axis="log", x_axis="time", ax=ax[1]
    ... )
    >>> ax[1].set(title="Salience spectrogram")
    >>> librosa.display.colorbar_db(img, ax=ax)
    """
    if aggregate is None:
        aggregate = np.average

    S_harm = interp_harmonics(S, freqs=freqs, harmonics=harmonics, kind=kind, axis=axis)

    weights_dtype = S_harm.real.dtype
    if weights is None:
        weights = np.ones((len(harmonics),), dtype=weights_dtype)
    else:
        weights = np.array(weights, dtype=weights_dtype)

    S_sal: np.ndarray
    if aggregate is np.average:
        S_sal = aggregate(S_harm, axis=axis - 1, weights=weights)
    else:
        S_sal = aggregate(S_harm, axis=axis - 1)

    if filter_peaks:
        import scipy.signal

        S_peaks = scipy.signal.argrelmax(S, axis=axis)
        out_dtype = S_sal.dtype if np.issubdtype(S_sal.dtype, np.inexact) else np.result_type(S_sal.dtype, fill_value)
        S_out = np.full(S_sal.shape, fill_value, dtype=out_dtype)
        S_out[S_peaks] = S_sal[S_peaks]

        S_sal = S_out

    return S_sal


@overload
def interp_harmonics(
    x: NDArray[np.float16]
    | NDArray[np.float32]
    | NDArray[np.complex64]
    | NDArray[np.longdouble]
    | NDArray[np.clongdouble],
    *,
    freqs: np.ndarray,
    harmonics: ArrayLike,
    kind: _InterpKind = ...,
    fill_value: float = ...,
    axis: int = ...,
) -> np.ndarray: ...
@overload
def interp_harmonics(
    x: NDArray[np.float64] | NDArray[np.integer] | NDArray[np.bool],
    *,
    freqs: np.ndarray,
    harmonics: ArrayLike,
    kind: _InterpKind = ...,
    fill_value: float = ...,
    axis: int = ...,
) -> NDArray[np.float64]: ...
@overload
def interp_harmonics(
    x: NDArray[np.complex128],
    *,
    freqs: np.ndarray,
    harmonics: ArrayLike,
    kind: _InterpKind = ...,
    fill_value: float = ...,
    axis: int = ...,
) -> NDArray[np.complex128]: ...
@overload
def interp_harmonics(
    x: np.ndarray,
    *,
    freqs: np.ndarray,
    harmonics: ArrayLike,
    kind: _InterpKind = ...,
    fill_value: float = ...,
    axis: int = ...,
) -> np.ndarray: ...
@cache(level=30)
def interp_harmonics(
    x: np.ndarray,
    *,
    freqs: np.ndarray,
    harmonics: ArrayLike,
    kind: _InterpKind = "linear",
    fill_value: float = 0,
    axis: int = -2,
) -> np.ndarray:
    """Compute the energy at harmonics of time-frequency representation.

    Given a frequency-based energy representation such as a spectrogram
    or tempogram, this function computes the energy at the chosen harmonics
    of the frequency axis.  (See examples below.)
    The resulting harmonic array can then be used as input to a salience
    computation.

    Parameters
    ----------
    x : np.ndarray
        The input energy
    freqs : np.ndarray, shape=(x.shape[axis]) or shape=x.shape
        The frequency values corresponding to x's elements along the
        chosen axis.
        Frequencies can also be time-varying, e.g. as computed by
        `reassigned_spectrogram`, in which case the shape should
        match ``x``.
    harmonics : list-like, non-negative
        Harmonics to compute as ``harmonics[i] * freqs``.
        The first harmonic (1) corresponds to ``freqs``.
        Values less than one (e.g., 1/2) correspond to sub-harmonics.
    kind : str
        Interpolation type.  See `scipy.interpolate.interp1d`.

        .. deprecated:: 1.1.0
            ``kind='slinear'`` is deprecated and will be removed in version 2.0.0.
            Use ``kind='linear'`` instead.
    fill_value : float
        The value to fill when extrapolating beyond the observed
        frequency range.
    axis : int
        The axis along which to compute harmonics

    Returns
    -------
    x_harm : np.ndarray
        ``x_harm[i]`` will have the same shape as ``x``, and measure
        the energy at the ``harmonics[i]`` harmonic of each frequency.
        A new dimension indexing harmonics will be inserted immediately
        before ``axis``.

    See Also
    --------
    scipy.interpolate.interp1d

    Notes
    -----
    This function caches at level 30.

    Examples
    --------
    Estimate the harmonics of a time-averaged tempogram

    >>> y, sr = librosa.loadx("sweetwaltz")
    >>> # Compute the time-varying tempogram and average over time
    >>> tempi = np.mean(librosa.feature.tempogram(y=y, sr=sr), axis=1)
    >>> # We'll measure the first five harmonics
    >>> harmonics = [1, 2, 3, 4, 5]
    >>> f_tempo = librosa.tempo_frequencies(len(tempi), sr=sr)
    >>> # Build the harmonic tensor; we only have one axis here (tempo)
    >>> t_harmonics = librosa.interp_harmonics(
    ...     tempi, freqs=f_tempo, harmonics=harmonics, axis=0
    ... )
    >>> print(t_harmonics.shape)
    (5, 384)

    >>> # And plot the results
    >>> import matplotlib.pyplot as plt
    >>> fig, ax = plt.subplots()
    >>> librosa.display.specshow(t_harmonics, x_axis="tempo", sr=sr, ax=ax)
    >>> ax.set(
    ...     yticks=np.arange(len(harmonics)),
    ...     yticklabels=["{:.3g}".format(_) for _ in harmonics],
    ...     ylabel="Harmonic",
    ...     xlabel="Tempo (BPM)",
    ... )
    >>> plt.show()

    We can also compute frequency harmonics for spectrograms.
    To calculate sub-harmonic energy, use values < 1.

    >>> y, sr = librosa.loadx("trumpet", duration=3)
    >>> harmonics = [1.0 / 3, 1.0 / 2, 1, 2, 3, 4]
    >>> S = np.abs(librosa.stft(y))
    >>> ref_value = np.max(S)  # Common reference for dB scaling
    >>> fft_freqs = librosa.fft_frequencies(sr=sr)
    >>> S_harm = librosa.interp_harmonics(
    ...     S, freqs=fft_freqs, harmonics=harmonics, axis=0
    ... )
    >>> print(S_harm.shape)
    (6, 1025, 646)

    >>> fig, ax = plt.subplots(nrows=3, ncols=2, sharex=True, sharey=True)
    >>> for i, _sh in enumerate(S_harm):
    ...     img = librosa.display.specshow(
    ...         _sh,
    ...         vscale=f"dB[{ref_value}]",
    ...         sr=sr,
    ...         y_axis="log",
    ...         x_axis="time",
    ...         ax=ax.flat[i],
    ...     )
    ...     ax.flat[i].set(title="h={:.3g}".format(harmonics[i]))
    ...     ax.flat[i].label_outer()
    >>> librosa.display.colorbar_db(img, ax=ax)
    >>> plt.show()
    """
    _warn_interp_kind(kind, stacklevel=3)
    _validate_coords(freqs, x.shape[axis], axis, name="Frequencies")

    if freqs.ndim == 1:
        # Build the 1-D interpolator.
        # All frames have a common domain, so we only need one interpolator here.
        f_out = np.multiply.outer(harmonics, freqs)
        return _interp1d(
            freqs,
            x,
            f_out,
            axis=axis,
            bounds_error=False,
            kind=kind,
            fill_value=fill_value,
        )

    elif freqs.shape == x.shape:
        # If we have time-varying frequencies, then it must match exactly the shape of the input
        norm_axis = axis % x.ndim

        def _f_interp(_a: np.ndarray, _b: np.ndarray) -> np.ndarray:
            return _interp1d(
                _a,
                _b,
                np.multiply.outer(harmonics, _a),
                axis=0,
                bounds_error=False,
                kind=kind,
                fill_value=fill_value,
            )

        # Array API note: np.vectorize is NumPy-only; replace with backend vmap, batched
        # gather, or _fallback_to_numpy for non-NumPy backends in v2.0 (Milestone M3).
        # Signature expands frequency into (harmonics, frequency)
        xfunc = np.vectorize(_f_interp, signature="(f),(f)->(h,f)")
        out = xfunc(np.moveaxis(freqs, norm_axis, -1), np.moveaxis(x, norm_axis, -1))
        return np.moveaxis(out, (-2, -1), (norm_axis, norm_axis + 1))
    else:
        raise ParameterShapeError(f"freqs.shape={freqs.shape} is incompatible with input shape={x.shape}")


@overload
def f0_harmonics(
    x: NDArray[np.float16]
    | NDArray[np.float32]
    | NDArray[np.complex64]
    | NDArray[np.longdouble]
    | NDArray[np.clongdouble],
    *,
    f0: np.ndarray,
    freqs: np.ndarray,
    harmonics: ArrayLike,
    kind: _InterpKind = ...,
    fill_value: float = ...,
    axis: int = ...,
) -> np.ndarray: ...
@overload
def f0_harmonics(
    x: NDArray[np.float64] | NDArray[np.integer] | NDArray[np.bool],
    *,
    f0: np.ndarray,
    freqs: np.ndarray,
    harmonics: ArrayLike,
    kind: _InterpKind = ...,
    fill_value: float = ...,
    axis: int = ...,
) -> NDArray[np.float64]: ...
@overload
def f0_harmonics(
    x: NDArray[np.complex128],
    *,
    f0: np.ndarray,
    freqs: np.ndarray,
    harmonics: ArrayLike,
    kind: _InterpKind = ...,
    fill_value: float = ...,
    axis: int = ...,
) -> NDArray[np.complex128]: ...
@overload
def f0_harmonics(
    x: np.ndarray,
    *,
    f0: np.ndarray,
    freqs: np.ndarray,
    harmonics: ArrayLike,
    kind: _InterpKind = ...,
    fill_value: float = ...,
    axis: int = ...,
) -> np.ndarray: ...
def f0_harmonics(
    x: np.ndarray,
    *,
    f0: np.ndarray,
    freqs: np.ndarray,
    harmonics: ArrayLike,
    kind: _InterpKind = "linear",
    fill_value: float = 0,
    axis: int = -2,
) -> np.ndarray:
    """Compute the energy at selected harmonics of a time-varying fundamental frequency.

    This function can be used to reduce a `frequency * time` representation
    to a `harmonic * time` representation, effectively normalizing out for
    the fundamental frequency.  The result can be used as a representation
    of timbre when f0 corresponds to pitch, or as a representation of
    rhythm when f0 corresponds to tempo.

    This function differs from `interp_harmonics`, which computes the
    harmonics of *all* frequencies.

    Parameters
    ----------
    x : np.ndarray [shape=(..., frequencies, n)]
        The input array (e.g., STFT magnitudes)
    f0 : np.ndarray [shape=(..., n)]
        The fundamental frequency (f0) of each frame in the input
        Shape should match ``x.shape[-1]``
    freqs : np.ndarray, shape=(x.shape[axis]) or shape=x.shape
        The frequency values corresponding to X's elements along the
        chosen axis.
        Frequencies can also be time-varying, e.g. as computed by
        `reassigned_spectrogram`, in which case the shape should
        match ``x``.
    harmonics : list-like, non-negative
        Harmonics to compute as ``harmonics[i] * f0``
        Values less than one (e.g., 1/2) correspond to sub-harmonics.
    kind : str
        Interpolation type.  See `scipy.interpolate.interp1d`.

        .. deprecated:: 1.1.0
            ``kind='slinear'`` is deprecated and will be removed in version 2.0.0.
            Use ``kind='linear'`` instead.
    fill_value : float
        The value to fill when extrapolating beyond the observed
        frequency range.
    axis : int
        The axis corresponding to frequency in ``x``

    Returns
    -------
    f0_harm : np.ndarray [shape=(..., len(harmonics), n)]
        Interpolated energy at each specified harmonic of the fundamental
        frequency for each time step.

    See Also
    --------
    interp_harmonics
    librosa.feature.tempogram_ratio

    Examples
    --------
    This example estimates the fundamental (f0), and then extracts the first
    12 harmonics

    >>> y, sr = librosa.loadx("trumpet")
    >>> f0, voicing, voicing_p = librosa.pyin(y=y, sr=sr, fmin=200, fmax=700)
    >>> S = np.abs(librosa.stft(y))
    >>> freqs = librosa.fft_frequencies(sr=sr)
    >>> harmonics = np.arange(1, 13)
    >>> f0_harm = librosa.f0_harmonics(S, freqs=freqs, f0=f0, harmonics=harmonics)

    >>> import matplotlib.pyplot as plt
    >>> fig, ax = plt.subplots(nrows=2, sharex=True)
    >>> librosa.display.specshow(
    ...     S, vscale="dBFS", x_axis="time", y_axis="log", ax=ax[0]
    ... )
    >>> times = librosa.times_like(f0)
    >>> highlight = librosa.display.highlight(ax=ax[0])
    >>> for h in harmonics:
    ...     ax[0].plot(times, h * f0, label=f"{h}*f0", path_effects=highlight)
    >>> ax[0].legend(ncols=4, loc="lower right")
    >>> ax[0].label_outer()
    >>> librosa.display.specshow(f0_harm, vscale="dBFS", x_axis="time", ax=ax[1])
    >>> ax[1].set_yticks(harmonics - 1)
    >>> ax[1].set_yticklabels(harmonics)
    >>> ax[1].set(ylabel="Harmonics")
    """
    if freqs.ndim != 1 and freqs.shape != x.shape:
        raise ParameterShapeError(f"freqs.shape={freqs.shape} is incompatible with input shape={x.shape}")

    target_freqs = np.moveaxis(np.multiply.outer(f0, harmonics), -1, axis)
    return interp_frequency(
        x,
        target_freqs=target_freqs,
        freqs=freqs,
        kind=kind,
        fill_value=fill_value,
        axis=axis,
    )
