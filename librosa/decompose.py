#!/usr/bin/env python
"""
librosa.decompose provides functions to decompose a feature matrix or spectrogram
into components.

This includes harmonic-percussive source separation (HPSS), nearest-neighbor filtering, and
general matrix decomposition (e.g. NMF).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, overload

import numpy as np
import scipy.sparse

from . import core, segment, util
from ._cache import cache
from .exceptions import (
    ParameterShapeError,
    ParameterTypeError,
    ParameterValueError,
)
from .filters import pitch_basis
from .util.deprecation import _warn_spmatrix

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence
    from typing import Any, Literal

    from numpy.typing import ArrayLike, NDArray

    from ._typing import _FloatLike_co, _IntLike_co, _SparseArray, _WindowSpec

__all__ = ["decompose", "hpss", "nn_filter", "pitch_basis", "pitch_nmf"]


@overload
def decompose(
    S: NDArray[np.float64] | NDArray[np.float16] | NDArray[np.longdouble] | NDArray[np.integer],
    *,
    n_components: int | None = ...,
    transformer: None = ...,
    sort: bool = ...,
    fit: bool = ...,
    components: np.ndarray | None = ...,
    activations: np.ndarray | None = ...,
    **kwargs: Any,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
@overload
def decompose(
    S: NDArray[np.float32],
    *,
    n_components: int | None = ...,
    transformer: None = ...,
    sort: bool = ...,
    fit: bool = ...,
    components: np.ndarray | None = ...,
    activations: np.ndarray | None = ...,
    **kwargs: Any,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]: ...
@overload
def decompose(
    S: np.ndarray,
    *,
    n_components: int | None = ...,
    transformer: object | None = ...,
    sort: bool = ...,
    fit: bool = ...,
    components: np.ndarray | None = ...,
    activations: np.ndarray | None = ...,
    **kwargs: Any,
) -> tuple[np.ndarray, np.ndarray]: ...
def decompose(
    S: np.ndarray,
    *,
    n_components: int | None = None,
    transformer: object | None = None,
    sort: bool = False,
    fit: bool = True,
    components: np.ndarray | None = None,
    activations: np.ndarray | None = None,
    **kwargs: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Decompose a feature matrix.

    Given a spectrogram ``S``, produce a decomposition into ``components``
    and ``activations`` such that ``S ~= components.dot(activations)``.

    By default, this is done with with non-negative matrix factorization (NMF),
    but any `sklearn.decomposition`-type object will work.

    Parameters
    ----------
    S : np.ndarray [shape=(..., n_features, n_samples), dtype=float]
        The input feature matrix (e.g., magnitude spectrogram)

        If the input has multiple channels (leading dimensions), they will be automatically
        flattened prior to decomposition.

        If the input is multi-channel, channels and features are automatically flattened into
        a single axis before the decomposition.
        For example, a stereo input `S` with shape `(2, n_features, n_samples)` is
        automatically reshaped to `(2 * n_features, n_samples)`.

    n_components : int > 0 [scalar] or None
        number of desired components

        if None and ``components`` is provided, ``components.shape[-1]`` is used.
        if None and ``components`` is None, then ``n_features`` components are used.

    transformer : None or object
        If None, use `sklearn.decomposition.NMF`

        Otherwise, any object with a similar interface to NMF should work.
        ``transformer`` must follow the scikit-learn convention, where
        input data is ``(n_samples, n_features)``.

        `transformer.fit_transform()` will be run on ``S.T`` (not ``S``),
        the return value of which is stored (transposed) as ``activations``

        The components will be retrieved as ``transformer.components_.T``::

            S ~= np.dot(activations, transformer.components_).T

        or equivalently::

            S ~= np.dot(transformer.components_.T, activations.T)

    sort : bool
        If ``True``, components are sorted by ascending peak frequency.

        .. note:: If used with ``transformer``, sorting is applied to copies
            of the decomposition parameters, and not to ``transformer``
            internal parameters.

        .. warning:: If the input array has more than two dimensions
            (e.g., if it's a multi-channel spectrogram), then axis sorting
            is not supported and a `ParameterError` exception is raised.

    fit : bool
        If `True`, components are estimated from the input ``S``.

        If `False`, components are assumed to be pre-computed and stored
        in ``transformer`` or passed via ``components``, and are not changed.

    components : np.ndarray, optional
        Pre-computed or initial components (basis).
        If ``fit=True``, these serve as custom initial basis components.
        If ``fit=False``, these components are kept fixed and only activations are estimated.
        If ``S`` is multi-channel, ``components`` may be 2D (automatically broadcast across channels)
        or match the leading channel dimensions of ``S``.

    activations : np.ndarray, optional
        Pre-computed or initial activations.
        Used when ``fit=True`` and custom initial components are provided.

    **kwargs : Additional keyword arguments to the default transformer
        `sklearn.decomposition.NMF`

    Returns
    -------
    components: np.ndarray [shape=(..., n_features, n_components)]
        matrix of components (basis elements).
    activations: np.ndarray [shape=(n_components, n_samples)]
        transformed matrix/activation matrix

    Raises
    ------
    ParameterError
        if ``fit`` is False and neither ``transformer`` nor ``components`` is provided.

        if the input array is multi-channel and ``sort=True`` is specified.

    See Also
    --------
    pitch_nmf
    pitch_basis
    sklearn.decomposition : SciKit-Learn matrix decomposition modules

    Examples
    --------
    Decompose a magnitude spectrogram into 16 components with NMF

    >>> y, sr = librosa.loadx("pistachio", duration=5)
    >>> S = np.abs(librosa.stft(y))
    >>> comps, acts = librosa.decompose.decompose(S, n_components=16)

    Sort components by ascending peak frequency

    >>> comps, acts = librosa.decompose.decompose(S, n_components=16, sort=True)

    Or with sparse dictionary learning

    >>> import sklearn.decomposition
    >>> T = sklearn.decomposition.MiniBatchDictionaryLearning(n_components=16)
    >>> scomps, sacts = librosa.decompose.decompose(S, transformer=T, sort=True)

    Decompose using fixed pre-computed basis components:

    >>> basis = librosa.filters.pitch_basis(sr=sr, n_fft=2048)
    >>> comps, acts = librosa.decompose.decompose(S, components=basis, fit=False)

    >>> import matplotlib.pyplot as plt
    >>> layout = [list(".AAAA"), list("BCCCC"), list(".DDDD")]
    >>> fig, ax = plt.subplot_mosaic(layout, constrained_layout=True)
    >>> librosa.display.specshow(
    ...     S, vscale="dBFS", y_axis="log", x_axis="time", ax=ax["A"]
    ... )
    >>> ax["A"].set(title="Input spectrogram")
    >>> ax["A"].label_outer()
    >>> librosa.display.specshow(comps, vscale="dBFS", y_axis="log", ax=ax["B"])
    >>> ax["B"].set(title="Components")
    >>> ax["B"].label_outer()
    >>> ax["B"].sharey(ax["A"])
    >>> librosa.display.specshow(acts, x_axis="time", ax=ax["C"], cmap="gray_r")
    >>> ax["C"].set(ylabel="Components", title="Activations")
    >>> ax["C"].sharex(ax["A"])
    >>> ax["C"].label_outer()
    >>> S_approx = comps.dot(acts)
    >>> img = librosa.display.specshow(
    ...     S_approx, vscale="dBFS", y_axis="log", x_axis="time", ax=ax["D"]
    ... )
    >>> ax["D"].set(title="Reconstructed spectrogram")
    >>> ax["D"].sharex(ax["A"])
    >>> ax["D"].sharey(ax["A"])
    >>> ax["D"].label_outer()
    >>> librosa.display.colorbar_db(img, ax=list(ax.values()))
    """
    orig_shape = list(S.shape)

    if S.ndim > 2 and sort:
        raise ParameterShapeError("Parameter sort=True is unsupported for input with more than two dimensions")

    # Move sample/time axis to front and unroll leading feature dimensions in C order
    S = np.moveaxis(S, -1, 0).reshape((S.shape[-1], -1))

    if components is not None:
        components = np.asarray(components)
        if len(orig_shape) > 2 and components.ndim == 2 and components.shape[0] == orig_shape[-2]:
            components = np.broadcast_to(components, (*orig_shape[:-1], components.shape[-1]))

        if components.shape[:-1] != tuple(orig_shape[:-1]):
            raise ParameterShapeError(
                f"components feature dimensions {components.shape[:-1]} "
                f"must match input S dimensions {tuple(orig_shape[:-1])}"
            )
        if n_components is None:
            n_components = components.shape[-1]
        elif n_components != components.shape[-1]:
            raise ParameterShapeError(
                f"n_components={n_components} does not match components.shape[-1]={components.shape[-1]}"
            )

    if n_components is None:
        n_components = S.shape[-1]

    if transformer is None:
        import sklearn.decomposition

        if not fit:
            if components is None:
                raise ParameterValueError("fit must be True if transformer and components are None")
            transformer = sklearn.decomposition.NMF(n_components=n_components, **kwargs)
            H_fixed = components.reshape((-1, n_components)).T.astype(S.dtype)
            transformer.components_ = H_fixed
            transformer.n_components_ = n_components
        else:
            init_mode = "custom" if components is not None else kwargs.pop("init", None)
            transformer = sklearn.decomposition.NMF(n_components=n_components, init=init_mode, **kwargs)

    fit_kwargs = {}
    if fit and components is not None:
        H_init = components.reshape((-1, n_components)).T.astype(S.dtype)
        fit_kwargs["H"] = H_init
        if activations is None:
            avg = np.sqrt(S.mean() / n_components)
            W_init = np.full((S.shape[0], n_components), avg, dtype=S.dtype)
        else:
            activations_arr = np.asarray(activations)
            if activations_arr.shape != (n_components, orig_shape[-1]):
                raise ParameterShapeError(
                    f"activations shape {activations_arr.shape} must match "
                    f"(n_components, n_samples) = {(n_components, orig_shape[-1])}"
                )
            W_init = activations_arr.T.astype(S.dtype)
        fit_kwargs["W"] = W_init

    # Suppressing type errors here because we don't want to overly restrict
    # the transformer object type
    activations_out: np.ndarray
    if fit:
        activations_out = transformer.fit_transform(S, **fit_kwargs).T  # type: ignore
    else:
        activations_out = transformer.transform(S).T  # type: ignore

    components_out: np.ndarray = transformer.components_  # type: ignore
    # Reshape back to (*orig_shape[:-1], n_components) matching C-order flattening of S
    components_out = np.moveaxis(components_out.reshape((-1, *orig_shape[:-1])), 0, -1)

    if sort:
        components_out, idx = util.axis_sort(components_out, index=True)
        activations_out = activations_out[idx]

    return components_out, activations_out


@overload
def pitch_nmf[FloatT: np.floating](
    S: NDArray[FloatT],
    *,
    sr: float = ...,
    n_fft: int | None = ...,
    freq_in: ArrayLike | None = ...,
    n_pitches: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    intervals: str | Collection[float] = ...,
    bins_per_octave: int = ...,
    tuning: float = ...,
    window: _WindowSpec = ...,
    harmonics: Sequence[float] | None = ...,
    harmonic_weights: Sequence[float] | None = ...,
    offset: float = ...,
    n_residual: int = ...,
    residual: ArrayLike | None = ...,
    norm: float | None = ...,
    fit: bool = ...,
    solver: str = ...,
    beta_loss: float | str = ...,
    max_iter: int = ...,
    transformer: None = ...,
    **kwargs: Any,
) -> tuple[NDArray[FloatT], NDArray[FloatT]]: ...
@overload
def pitch_nmf(
    S: np.ndarray,
    *,
    sr: float = ...,
    n_fft: int | None = ...,
    freq_in: ArrayLike | None = ...,
    n_pitches: int = ...,
    fmin: _FloatLike_co | str | None = ...,
    intervals: str | Collection[float] = ...,
    bins_per_octave: int = ...,
    tuning: float = ...,
    window: _WindowSpec = ...,
    harmonics: Sequence[float] | None = ...,
    harmonic_weights: Sequence[float] | None = ...,
    offset: float = ...,
    n_residual: int = ...,
    residual: ArrayLike | None = ...,
    norm: float | None = ...,
    fit: bool = ...,
    solver: str = ...,
    beta_loss: float | str = ...,
    max_iter: int = ...,
    transformer: object | None = ...,
    **kwargs: Any,
) -> tuple[np.ndarray, np.ndarray]: ...
@cache(level=30)
def pitch_nmf(
    S: np.ndarray,
    *,
    sr: float = 22050,
    n_fft: int | None = None,
    freq_in: ArrayLike | None = None,
    n_pitches: int = 84,
    fmin: _FloatLike_co | str | None = None,
    intervals: str | Collection[float] = "equal",
    bins_per_octave: int = 12,
    tuning: float = 0.0,
    window: _WindowSpec = "triangle",
    harmonics: Sequence[float] | None = None,
    harmonic_weights: Sequence[float] | None = None,
    offset: float = 1e-4,
    n_residual: int = 5,
    residual: ArrayLike | None = None,
    norm: float | None = 2,
    fit: bool = True,
    solver: str = "mu",
    beta_loss: float | str = "frobenius",
    max_iter: int = 200,
    **kwargs: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Perform pitch-informed Non-negative Matrix Factorization (NMF).

    This function constructs a pitch template basis matrix via `pitch_basis`
    and applies Non-negative Matrix Factorization to decompose the input spectrogram
    ``S ~= components.dot(activations)``.

    By default, it uses multiplicative updates (``solver='mu'``) initialized with
    harmonic comb templates (decaying as :math:`1/m`) and 5 DCT-based residual
    templates (broadband, low shelf, high shelf, mid-scoop, and mid-hump) to capture
    non-pitched transients and noise.

    Parameters
    ----------
    S : np.ndarray [shape=(..., n_features, n_samples)]
        Input spectrogram (e.g., magnitude spectrogram).
    sr : number > 0 [scalar], default=22050
        Audio sampling rate.
    n_fft : int > 0 [scalar, optional]
        FFT window length. If not provided and ``freq_in`` is not given,
        it is inferred from ``S.shape[-2]`` as ``2 * (S.shape[-2] - 1)``.
    freq_in : np.ndarray, optional
        Frequencies of the spectrogram rows.
    n_pitches : int > 0, default=84
        Number of pitch bands to generate. Default 84 covers 7 octaves.
    fmin : float > 0, str, or None, optional
        Minimum pitch center frequency (in Hz) or note name in SPN format (e.g. `'C1'`).
        Defaults to `'C1'` (~32.7 Hz).
    intervals : str or collection of float, default='equal'
        Interval system to use (`'equal'`, `'pythagorean'`, `'ji5'`, etc.).
    bins_per_octave : int > 0, default=12
        Number of bins per octave in the interval system.
    tuning : float, default=0.0
        Tuning deviation from A440 in fractions of a bin.
    window : str or callable, default='triangle'
        Filter shape for each pitch / harmonic peak.
    harmonics : sequence of float, optional
        Harmonics to include in each pitch template.
        If None, includes all harmonics up to Nyquist with :math:`1/m` decay.
        Pass ``harmonics=[1]`` for fundamental-only templates.
    harmonic_weights : sequence of float, optional
        Weights for each harmonic. If None, defaults to :math:`1/m`.
    offset : float >= 0, default=1e-4
        Small additive offset applied to all template values to ensure
        well-posed multiplicative updates.
    n_residual : int >= 0, default=5
        Number of DCT-based residual templates (for broadband transients/noise).
        Odd numbers (e.g., 1, 3, 5) produce symmetric shelf/hump pairs.
    residual : np.ndarray, optional
        Custom residual basis templates to append instead of DCT basis.
    norm : {None, number}, default=2
        Column normalization for basis templates.
    fit : bool, default=True
        If True, estimates components and activations via NMF starting from
        the pitch template basis.
        If False, uses the pitch template basis as fixed components and estimates
        only activations.
    solver : {'mu', 'cd'}, default='mu'
        NMF solver. Multiplicative updates (``'mu'``) is the standard in music
        audio decomposition.
    beta_loss : {'frobenius', 'kullback-leibler', 'itakura-saito'} or float, default='frobenius'
        Beta divergence loss to minimize.
    max_iter : int, default=200
        Maximum number of iterations.
    **kwargs : additional keyword arguments
        Additional arguments to `sklearn.decomposition.NMF` or `decompose`.
        Note: ``transformer`` is not supported and raises ``ParameterTypeError``.

    Returns
    -------
    components : np.ndarray [shape=(..., n_features, n_components)]
        Learned or fixed basis components, where ``n_components = n_pitches + n_residual``.
        Pitch components are in ``components[..., :n_pitches]``, and residual
        components are in ``components[..., n_pitches:]``.
    activations : np.ndarray [shape=(n_components, n_samples)]
        Temporal activations for each component.

    See Also
    --------
    decompose
    pitch_basis
    librosa.filters.pitch_filterbank

    Notes
    -----
    This function caches at level 30.

    Examples
    --------
    Decompose a trumpet spectrogram into pitch and residual components:

    >>> y, sr = librosa.loadx("trumpet", duration=3)
    >>> S = np.abs(librosa.stft(y))
    >>> comps, acts = librosa.decompose.pitch_nmf(S, sr=sr, n_pitches=72, fmin="C2")

    >>> import matplotlib.pyplot as plt
    >>> layout = [list(".AAAA"), list("BCCCC"), list(".DDDD")]
    >>> fig, ax = plt.subplot_mosaic(layout, constrained_layout=True)
    >>> librosa.display.specshow(
    ...     S, vscale="dBFS", y_axis="log", x_axis="time", ax=ax["A"]
    ... )
    >>> ax["A"].set(title="Input spectrogram")
    >>> ax["A"].label_outer()
    >>> librosa.display.specshow(comps, vscale="dBFS", y_axis="log", ax=ax["B"])
    >>> ax["B"].set(title="Components")
    >>> ax["B"].label_outer()
    >>> ax["B"].sharey(ax["A"])
    >>> librosa.display.specshow(acts, x_axis="time", ax=ax["C"], cmap="gray_r")
    >>> ax["C"].set(ylabel="Components", title="Activations")
    >>> ax["C"].sharex(ax["A"])
    >>> ax["C"].label_outer()
    >>> S_approx = comps.dot(acts)
    >>> img = librosa.display.specshow(
    ...     S_approx, vscale="dBFS", y_axis="log", x_axis="time", ax=ax["D"]
    ... )
    >>> ax["D"].set(title="Reconstructed spectrogram")
    >>> ax["D"].sharex(ax["A"])
    >>> ax["D"].sharey(ax["A"])
    >>> ax["D"].label_outer()
    >>> librosa.display.colorbar_db(img, ax=list(ax.values()))
    """
    if "transformer" in kwargs:
        raise ParameterTypeError("The 'transformer' keyword argument is not supported by pitch_nmf")

    if freq_in is None and n_fft is None:
        n_fft = 2 * (S.shape[-2] - 1)

    basis = pitch_basis(
        sr=sr,
        n_fft=n_fft,
        freq_in=freq_in,
        n_pitches=n_pitches,
        fmin=fmin,
        intervals=intervals,
        bins_per_octave=bins_per_octave,
        tuning=tuning,
        window=window,
        harmonics=harmonics,
        harmonic_weights=harmonic_weights,
        offset=offset,
        n_residual=n_residual,
        residual=residual,
        norm=norm,
        dtype=S.dtype,
    )

    return decompose(
        S,
        components=basis,
        fit=fit,
        solver=solver,
        beta_loss=beta_loss,
        max_iter=max_iter,
        **kwargs,
    )


@overload
def hpss[ScalarT: np.inexact](
    S: NDArray[ScalarT],
    *,
    kernel_size: _IntLike_co | tuple[_IntLike_co, _IntLike_co] | list[_IntLike_co] = ...,
    power: float = ...,
    mask: Literal[False] = ...,
    margin: _FloatLike_co | tuple[_FloatLike_co, _FloatLike_co] | list[_FloatLike_co] = ...,
) -> tuple[NDArray[ScalarT], NDArray[ScalarT]]: ...
@overload
def hpss(  # type: ignore[overload-overlap]
    S: NDArray[np.float32] | NDArray[np.complex64],
    *,
    kernel_size: _IntLike_co | tuple[_IntLike_co, _IntLike_co] | list[_IntLike_co] = ...,
    power: int = ...,
    mask: Literal[True],
    margin: _FloatLike_co | tuple[_FloatLike_co, _FloatLike_co] | list[_FloatLike_co] = ...,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]: ...
@overload
def hpss(
    S: NDArray[np.float64] | NDArray[np.complex128],
    *,
    kernel_size: _IntLike_co | tuple[_IntLike_co, _IntLike_co] | list[_IntLike_co] = ...,
    power: int = ...,
    mask: Literal[True],
    margin: _FloatLike_co | tuple[_FloatLike_co, _FloatLike_co] | list[_FloatLike_co] = ...,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
@overload
def hpss(
    S: np.ndarray,
    *,
    kernel_size: _IntLike_co | tuple[_IntLike_co, _IntLike_co] | list[_IntLike_co] = ...,
    power: float = ...,
    mask: bool = ...,
    margin: _FloatLike_co | tuple[_FloatLike_co, _FloatLike_co] | list[_FloatLike_co] = ...,
) -> tuple[np.ndarray, np.ndarray]: ...
@cache(level=30)
def hpss(
    S: np.ndarray,
    *,
    kernel_size: _IntLike_co | tuple[_IntLike_co, _IntLike_co] | list[_IntLike_co] = 31,
    power: float = 2.0,
    mask: bool = False,
    margin: _FloatLike_co | tuple[_FloatLike_co, _FloatLike_co] | list[_FloatLike_co] = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Median-filtering harmonic percussive source separation (HPSS).

    If ``margin = 1.0``, decomposes an input spectrogram ``S = H + P``
    where ``H`` contains the harmonic components,
    and ``P`` contains the percussive components.

    If ``margin > 1.0``, decomposes an input spectrogram ``S = H + P + R``
    where ``R`` contains residual components not included in ``H`` or ``P``.

    This implementation is based upon the algorithm described by [#]_ and [#]_.

    .. [#] Fitzgerald, Derry.
        "Harmonic/percussive separation using median filtering."
        13th International Conference on Digital Audio Effects (DAFX10),
        Graz, Austria, 2010.

    .. [#] Driedger, Müller, Disch.
        "Extending harmonic-percussive separation of audio."
        15th International Society for Music Information Retrieval Conference (ISMIR 2014),
        Taipei, Taiwan, 2014.

    Parameters
    ----------
    S : np.ndarray [shape=(..., d, n)]
        input spectrogram. May be real (magnitude) or complex.
        Multi-channel is supported.

    kernel_size : int or tuple (kernel_harmonic, kernel_percussive)
        kernel size(s) for the median filters.

        - If scalar, the same size is used for both harmonic and percussive.
        - If tuple, the first value specifies the width of the
          harmonic filter, and the second value specifies the width
          of the percussive filter.

    power : float > 0 [scalar]
        Exponent for the Wiener filter when constructing soft mask matrices.

    mask : bool
        Return the masking matrices instead of components.

        Masking matrices contain non-negative real values that
        can be used to measure the assignment of energy from ``S``
        into harmonic or percussive components.

        Components can be recovered by multiplying ``S * mask_H``
        or ``S * mask_P``.

    margin : float or tuple (margin_harmonic, margin_percussive)
        margin size(s) for the masks (as described in [2]_)

        - If scalar, the same size is used for both harmonic and percussive.
        - If tuple, the first value specifies the margin of the
          harmonic mask, and the second value specifies the margin
          of the percussive mask.

    Returns
    -------
    harmonic : np.ndarray [shape=(..., d, n)]
        harmonic component (or mask)
    percussive : np.ndarray [shape=(..., d, n)]
        percussive component (or mask)

    See Also
    --------
    librosa.util.softmask

    Notes
    -----
    This function caches at level 30.

    Examples
    --------
    Separate into harmonic and percussive

    >>> y, sr = librosa.loadx("choice", duration=5)
    >>> D = librosa.stft(y)
    >>> H, P = librosa.decompose.hpss(D)

    >>> import matplotlib.pyplot as plt
    >>> fig, ax = plt.subplots(nrows=3, sharex=True, sharey=True)
    >>> img = librosa.display.specshow(
    ...     D, vscale="dBFS", y_axis="log", x_axis="time", ax=ax[0]
    ... )
    >>> ax[0].set(title="Full power spectrogram")
    >>> ax[0].label_outer()
    >>> ref = np.max(np.abs(D))  # reference for dBFS scaling comes from full mix
    >>> librosa.display.specshow(
    ...     H, vscale=f"dB[{ref}]", y_axis="log", x_axis="time", ax=ax[1]
    ... )
    >>> ax[1].set(title="Harmonic power spectrogram")
    >>> ax[1].label_outer()
    >>> librosa.display.specshow(
    ...     P, vscale=f"dB[{ref}]", y_axis="log", x_axis="time", ax=ax[2]
    ... )
    >>> ax[2].set(title="Percussive power spectrogram")
    >>> librosa.display.colorbar_db(img, ax=ax)

    Or with a narrower horizontal filter

    >>> H, P = librosa.decompose.hpss(D, kernel_size=(13, 31))

    Just get harmonic/percussive masks, not the spectra

    >>> mask_H, mask_P = librosa.decompose.hpss(D, mask=True)
    >>> mask_H
    array([[1.853e-03, 1.701e-04, ..., 9.922e-01, 1.000e+00],
           [2.316e-03, 2.127e-04, ..., 9.989e-01, 1.000e+00],
           ...,
           [8.195e-05, 6.939e-05, ..., 3.105e-04, 4.231e-04],
           [3.159e-05, 4.156e-05, ..., 6.216e-04, 6.188e-04]],
          dtype=float32)
    >>> mask_P
    array([[9.981e-01, 9.998e-01, ..., 7.759e-03, 3.201e-05],
           [9.977e-01, 9.998e-01, ..., 1.122e-03, 4.451e-06],
           ...,
           [9.999e-01, 9.999e-01, ..., 9.997e-01, 9.996e-01],
           [1.000e+00, 1.000e+00, ..., 9.994e-01, 9.994e-01]],
          dtype=float32)

    Separate into harmonic/percussive/residual components by using a margin > 1.0

    >>> H, P = librosa.decompose.hpss(D, margin=3.0)
    >>> R = D - (H + P)
    >>> y_harm = librosa.istft(H)
    >>> y_perc = librosa.istft(P)
    >>> y_resi = librosa.istft(R)

    Get a more isolated percussive component by widening its margin

    >>> H, P = librosa.decompose.hpss(D, margin=(1.0, 5.0))
    """
    phase: float | np.ndarray

    if np.iscomplexobj(S):
        S, phase = core.magphase(S)
    else:
        phase = 1

    if isinstance(kernel_size, (tuple, list)):
        win_harm = kernel_size[0]
        win_perc = kernel_size[1]
    else:
        win_harm = kernel_size
        win_perc = kernel_size

    if isinstance(margin, (tuple, list)):
        margin_harm = margin[0]
        margin_perc = margin[1]
    else:
        margin_harm = margin
        margin_perc = margin

    # margin minimum is 1.0
    if margin_harm < 1 or margin_perc < 1:
        raise ParameterValueError("Margins must be >= 1.0. A typical range is between 1 and 10.")

    # shape for kernels
    harm_shape = [1] * S.ndim
    harm_shape[-1] = int(win_harm)

    perc_shape = [1] * S.ndim
    perc_shape[-2] = int(win_perc)

    # Compute median filters directly into output arrays.
    from scipy.ndimage import median_filter

    harm = np.empty_like(S)
    median_filter(S, size=harm_shape, mode="reflect", output=harm)

    perc = np.empty_like(S)
    median_filter(S, size=perc_shape, mode="reflect", output=perc)

    split_zeros = margin_harm == 1 and margin_perc == 1

    ref_perc = perc if margin_harm == 1 else perc * margin_harm
    mask_harm = util.softmask(harm, ref_perc, power=power, split_zeros=split_zeros)

    if split_zeros and np.isfinite(power):
        mask_perc = 1.0 - mask_harm
    else:
        ref_harm = harm if margin_perc == 1 else harm * margin_perc
        mask_perc = util.softmask(perc, ref_harm, power=power, split_zeros=split_zeros)

    if mask:
        return mask_harm, mask_perc

    return ((S * mask_harm) * phase, (S * mask_perc) * phase)


@cache(level=30)
def nn_filter[ScalarT: np.number](
    S: NDArray[ScalarT],
    *,
    rec: np.ndarray | _SparseArray | None = None,
    aggregate: Callable | None = None,
    axis: int = -1,
    **kwargs: Any,
) -> NDArray[ScalarT]:
    """Filter by nearest-neighbor aggregation.

    Each data point (e.g, spectrogram column) is replaced
    by aggregating its nearest neighbors in feature space.

    This can be useful for de-noising a spectrogram or feature matrix.

    The non-local means method [#]_ can be recovered by providing a
    weighted recurrence matrix as input and specifying ``aggregate=np.average``.

    Similarly, setting ``aggregate=np.median`` produces sparse de-noising
    as in REPET-SIM [#]_.

    .. [#] Buades, A., Coll, B., & Morel, J. M.
        (2005, June). A non-local algorithm for image denoising.
        In Computer Vision and Pattern Recognition, 2005.
        CVPR 2005. IEEE Computer Society Conference on (Vol. 2, pp. 60-65). IEEE.

    .. [#] Rafii, Z., & Pardo, B.
        (2012, October).  "Music/Voice Separation Using the Similarity Matrix."
        International Society for Music Information Retrieval Conference, 2012.

    Parameters
    ----------
    S : np.ndarray
        The input data (spectrogram) to filter. Multi-channel is supported.

    rec : (optional) scipy.sparse array or np.ndarray
        Optionally, a pre-computed nearest-neighbor array
        as provided by `librosa.segment.recurrence_matrix`

        .. deprecated:: 1.1.0
            Support for ``scipy.sparse.spmatrix`` inputs is deprecated and will
            be removed in version 2.0.0. Use ``scipy.sparse`` arrays instead.

    aggregate : function
        aggregation function (default: `np.mean`)

        If ``aggregate=np.average``, then a weighted average is
        computed according to the (per-row) weights in ``rec``.

        For all other aggregation functions, all neighbors
        are treated equally.

    axis : int
        The axis along which to filter (by default, columns)

    **kwargs
        Additional keyword arguments provided to
        `librosa.segment.recurrence_matrix` if ``rec`` is not provided

    Returns
    -------
    S_filtered : np.ndarray
        The filtered data, with shape equivalent to the input ``S``.

    Raises
    ------
    ParameterError
        if ``rec`` is provided and its shape is incompatible with ``S``.

    See Also
    --------
    decompose
    hpss
    librosa.segment.recurrence_matrix

    Notes
    -----
    This function caches at level 30.

    Examples
    --------
    De-noise a chromagram by non-local median filtering.
    By default this would use euclidean distance to select neighbors,
    but this can be overridden directly by setting the ``metric`` parameter.

    >>> y, sr = librosa.loadx("brahms", offset=30, duration=10)
    >>> chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    >>> chroma_med = librosa.decompose.nn_filter(
    ...     chroma, aggregate=np.median, metric="cosine"
    ... )

    To use non-local means, provide an affinity matrix and ``aggregate=np.average``.

    >>> rec = librosa.segment.recurrence_matrix(
    ...     chroma, mode="affinity", metric="cosine", sparse=True
    ... )
    >>> chroma_nlm = librosa.decompose.nn_filter(chroma, rec=rec, aggregate=np.average)

    >>> import matplotlib.pyplot as plt
    >>> fig, ax = plt.subplots(nrows=5, sharex=True, sharey=True, figsize=(10, 10))
    >>> librosa.display.specshow(chroma, y_axis="chroma", x_axis="time", ax=ax[0])
    >>> ax[0].set(title="Unfiltered")
    >>> ax[0].label_outer()
    >>> librosa.display.specshow(chroma_med, y_axis="chroma", x_axis="time", ax=ax[1])
    >>> ax[1].set(title="Median-filtered")
    >>> ax[1].label_outer()
    >>> imgc = librosa.display.specshow(
    ...     chroma_nlm, y_axis="chroma", x_axis="time", ax=ax[2]
    ... )
    >>> ax[2].set(title="Non-local means")
    >>> ax[2].label_outer()
    >>> imgr1 = librosa.display.specshow(
    ...     chroma - chroma_med, y_axis="chroma", x_axis="time", ax=ax[3]
    ... )
    >>> ax[3].set(title="Original - median")
    >>> ax[3].label_outer()
    >>> imgr2 = librosa.display.specshow(
    ...     chroma - chroma_nlm, y_axis="chroma", x_axis="time", ax=ax[4]
    ... )
    >>> ax[4].label_outer()
    >>> ax[4].set(title="Original - NLM")
    >>> fig.colorbar(imgc, ax=ax[:3])
    >>> fig.colorbar(imgr1, ax=[ax[3]])
    >>> fig.colorbar(imgr2, ax=[ax[4]])
    """
    if aggregate is None:
        aggregate = np.mean

    if rec is None:
        kwargs = dict(kwargs)
        kwargs["sparse"] = True
        rec_s = segment.recurrence_matrix(S, axis=axis, **kwargs)
    elif not scipy.sparse.issparse(rec):
        rec_s = scipy.sparse.csc_array(rec)
    else:
        _warn_spmatrix(rec, stacklevel=3)
        # Normalize any sparse input (matrix/array, any format) to csc_array
        rec_s = scipy.sparse.csc_array(rec)

    if rec_s.shape[0] != S.shape[axis] or rec_s.shape[0] != rec_s.shape[1]:
        raise ParameterShapeError(
            f"Invalid self-similarity matrix shape rec.shape={rec_s.shape} for S.shape={S.shape}"
        )

    return __nn_filter_helper(rec_s.data, rec_s.indices, rec_s.indptr, S.swapaxes(0, axis), aggregate).swapaxes(
        0, axis
    )


def __nn_filter_helper(R_data, R_indices, R_ptr, S: np.ndarray, aggregate: Callable) -> np.ndarray:
    """Nearest-neighbor filter helper function.

    This is an internal function, not for use outside of the decompose module.

    It applies the nearest-neighbor filter to S, assuming that the first index
    corresponds to observations.

    Parameters
    ----------
    R_data, R_indices, R_ptr : np.ndarrays
        The ``data``, ``indices``, and ``indptr`` of a scipy.sparse matrix
    S : np.ndarray
        The observation data to filter
    aggregate : callable
        The aggregation operator

    Returns
    -------
    S_out : np.ndarray like S
        The filtered data array
    """
    s_out = np.empty_like(S)

    for i in range(len(R_ptr) - 1):
        # Get the non-zeros out of the recurrence matrix
        targets = R_indices[R_ptr[i] : R_ptr[i + 1]]

        if not len(targets):
            s_out[i] = S[i]
            continue

        neighbors = np.take(S, targets, axis=0)

        if aggregate is np.average:
            weights = R_data[R_ptr[i] : R_ptr[i + 1]]
            s_out[i] = aggregate(neighbors, axis=0, weights=weights)
        else:
            s_out[i] = aggregate(neighbors, axis=0)

    return s_out
