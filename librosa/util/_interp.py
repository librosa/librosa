#!/usr/bin/env python
"""Internal 1D interpolation utilities built on NumPy primitives and SciPy splines."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np

from ..exceptions import ParameterShapeError, ParameterValueError

if TYPE_CHECKING:
    from typing import Any, Literal

    from numpy.typing import ArrayLike, DTypeLike

    from .._typing import _InterpKind

    type _FillValue = float | tuple[float, float] | Literal["extrapolate"] | ArrayLike

_STEP_AND_LINEAR_KINDS: frozenset[_InterpKind] = frozenset(
    {"linear", "nearest", "nearest-up", "zero", "previous", "next"}
)
# DEPRECATED: remove "slinear" from _SPLINE_ORDERS once kind="slinear" is removed in 2.0.0.
_SPLINE_ORDERS: dict[_InterpKind, int] = {"slinear": 1, "quadratic": 2, "cubic": 3}


def _validate_kind(kind: _InterpKind) -> None:
    """Validate that ``kind`` names a supported interpolation mode.

    Parameters
    ----------
    kind : _InterpKind
        Interpolation mode identifier to validate.

    Raises
    ------
    ParameterValueError
        If ``kind`` is not in the supported linear, step, or spline modes.
    """
    if kind not in _STEP_AND_LINEAR_KINDS and kind not in _SPLINE_ORDERS:
        raise ParameterValueError(f"Unsupported interpolation kind={kind!r}")


def _searchsorted_side(kind: _InterpKind) -> Literal["left", "right"]:
    """Return the ``searchsorted`` tie-breaking side for ``kind``.

    Parameters
    ----------
    kind : _InterpKind
        Interpolation mode identifier.

    Returns
    -------
    side : {'left', 'right'}
        Tie-breaking side matching ``scipy.interpolate.interp1d``.
    """
    return "right" if kind in ("linear", "zero", "previous") else "left"


def _resolve_fill_value(
    fill_value: _FillValue,
    bounds_error: bool | None,
) -> tuple[bool, bool, ArrayLike, ArrayLike]:
    """Parse out-of-bounds fill behavior into normalized flags and endpoints.

    Parameters
    ----------
    fill_value : float, tuple of (float, float), 'extrapolate', or ArrayLike
        Out-of-bounds specification passed by the caller.
    bounds_error : bool or None
        Whether to raise when query points fall outside the domain. If ``None``,
        defaults to ``False`` for ``fill_value == 'extrapolate'`` and ``True``
        otherwise.

    Returns
    -------
    extrapolate : bool
        ``True`` if out-of-bounds queries should extrapolate rather than fill.
    check_bounds : bool
        ``True`` if out-of-bounds queries should raise ``ParameterValueError``.
    fill_below : ArrayLike
        Fill value for query coordinates strictly below ``x[0]``.
    fill_above : ArrayLike
        Fill value for query coordinates strictly above ``x[-1]``.

    Raises
    ------
    ParameterValueError
        If ``fill_value`` is an unknown string, a sequence whose length is not 2,
        or ``'extrapolate'`` combined with ``bounds_error=True``.
    """
    if bounds_error is None:
        bounds_error = fill_value != "extrapolate"

    if isinstance(fill_value, str):
        if fill_value != "extrapolate":
            raise ParameterValueError(f"Unsupported string fill_value={fill_value!r}")
        if bounds_error:
            raise ParameterValueError("Cannot extrapolate and raise at the same time.")
        return True, False, np.nan, np.nan

    if isinstance(fill_value, (tuple, list)):
        if len(fill_value) != 2:
            raise ParameterValueError(
                f"Tuple fill_value must have length 2 (below, above), got length={len(fill_value)}"
            )
        return False, bounds_error, fill_value[0], fill_value[1]

    return False, bounds_error, fill_value, fill_value


def _check_bounds(below: np.ndarray, above: np.ndarray, check_bounds: bool) -> None:
    """Raise if domain checking is enabled and any query coordinate is out of bounds.

    Parameters
    ----------
    below : np.ndarray of bool
        Boolean mask where query points satisfy ``x_new < x[0]``.
    above : np.ndarray of bool
        Boolean mask where query points satisfy ``x_new > x[-1]``.
    check_bounds : bool
        If ``True``, raise when either mask contains a ``True`` entry.

    Raises
    ------
    ParameterValueError
        If ``check_bounds`` is ``True`` and at least one query point is out of bounds.
    """
    if check_bounds and (np.any(below) or np.any(above)):
        raise ParameterValueError("A value in x_new is outside the interpolation range.")


def _output_dtype(
    x_dtype: np.dtype[Any],
    y_dtype: np.dtype[Any],
    x_new_dtype: np.dtype[Any],
    kind: _InterpKind,
) -> np.dtype[Any]:
    """Determine output dtype for interpolation given input coordinate and value dtypes.

    Parameters
    ----------
    x_dtype : np.dtype
        Dtype of the source coordinate array ``x``.
    y_dtype : np.dtype
        Dtype of the source value array ``y``.
    x_new_dtype : np.dtype
        Dtype of the query coordinate array ``x_new``.
    kind : _InterpKind
        Interpolation mode identifier.

    Returns
    -------
    out_dtype : np.dtype
        Result dtype matching ``scipy.interpolate.interp1d`` while preserving
        ``float32`` precision on ``"zero"`` step interpolation.
    """
    if kind in _SPLINE_ORDERS:
        return np.dtype(np.complex128 if np.issubdtype(y_dtype, np.complexfloating) else np.float64)

    y_inexact = y_dtype if np.issubdtype(y_dtype, np.inexact) else np.dtype(np.float64)
    if kind == "linear":
        if np.issubdtype(x_dtype, np.floating) and np.issubdtype(x_new_dtype, np.floating):
            x_float = np.result_type(x_dtype, x_new_dtype, np.float32)
        else:
            x_float = np.dtype(np.float64)
        return np.result_type(y_inexact, x_float)

    return np.dtype(y_inexact)


def _sort_1d_along_axis(x: np.ndarray, y: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """Sort 1-D coordinate array ``x`` ascending and permute ``y`` along ``axis`` to match.

    Parameters
    ----------
    x : np.ndarray [shape=(n_coords,)]
        1-D source coordinates.
    y : np.ndarray [shape=(..., n_coords, ...)]
        N-D array of function values aligned with ``x`` along ``axis``.
    axis : int
        Axis of ``y`` corresponding to ``x`` (supports negative indexing).

    Returns
    -------
    x_sorted : np.ndarray [shape=(n_coords,)]
        Monotonically non-decreasing copy or reversed view of ``x``.
    y_sorted : np.ndarray [shape=(..., n_coords, ...)]
        ``y`` reordered along ``axis`` to match ``x_sorted``.
    """
    norm_axis = axis % y.ndim
    if x.shape[0] <= 1 or np.all(x[1:] >= x[:-1]):
        return x, y
    if np.all(x[1:] < x[:-1]):
        # Strictly decreasing (e.g., tempo_frequencies): O(1) view reversal with no duplicate ties
        rev_slice: list[slice] = [slice(None)] * y.ndim
        rev_slice[norm_axis] = slice(None, None, -1)
        return x[::-1], y[tuple(rev_slice)]
    ind = np.argsort(x, stable=True)
    return np.take(x, ind, axis=0), np.take(y, ind, axis=norm_axis)


def _gather_axis(
    values: np.ndarray,
    indices: np.ndarray,
    *,
    axis: int,
    dtype: np.dtype[Any],
) -> np.ndarray:
    """Gather slices of ``values`` along ``axis`` using an N-D index array.

    Parameters
    ----------
    values : np.ndarray [shape=(..., n_coords, ...)]
        Input array from which slices are indexed along ``axis``.
    indices : np.ndarray [shape=query_shape]
        Integer index array (of arbitrary shape ``query_shape``) selecting
        entries along ``axis``.
    axis : int
        Axis of ``values`` along which to gather (supports negative indexing).
    dtype : np.dtype
        Desired output dtype of the gathered result.

    Returns
    -------
    gathered : np.ndarray [shape=(*values.shape[:norm_axis], *indices.shape, *values.shape[norm_axis + 1:])]
        Newly allocated array formed by substituting ``indices.shape`` at
        normalized ``axis``, cast to ``dtype``.
    """
    norm_axis = axis % values.ndim
    # np.take only accepts 1-D indices per the Array API standard, so flatten indices then reshape back.
    out_shape = values.shape[:norm_axis] + indices.shape + values.shape[norm_axis + 1 :]
    gathered = np.take(values, np.reshape(indices, (-1,)), axis=norm_axis)
    return np.reshape(gathered, out_shape).astype(dtype, copy=False)


def _apply_mask(
    values: np.ndarray,
    mask: np.ndarray,
    fill_value: ArrayLike,
    *,
    broadcast_shape: tuple[int, ...],
) -> np.ndarray:
    """Replace elements of ``values`` where ``mask`` is True using ``np.where``.

    Parameters
    ----------
    values : np.ndarray
        Interpolated output array of shape matching ``broadcast_shape`` after broadcasting.
    mask : np.ndarray of bool [shape=query_shape]
        Boolean mask defined over query coordinates ``x_new``.
    fill_value : ArrayLike
        Replacement value(s) broadcastable to ``values`` and cast to ``values.dtype``.
    broadcast_shape : tuple of int
        Shape obtained by padding ``query_shape`` with singleton dimensions to
        align with ``values`` along the non-interpolation axes.

    Returns
    -------
    masked : np.ndarray
        ``values`` with masked positions replaced by ``fill_value``, or
        ``values`` unchanged if ``mask`` contains no ``True`` entries.
    """
    if not np.any(mask):
        return values
    mask_broadcast = np.reshape(mask, broadcast_shape)
    fill = np.asarray(fill_value, dtype=values.dtype)
    return np.where(mask_broadcast, fill, values)


def _apply_oob_and_nan(
    values: np.ndarray,
    *,
    x_new: np.ndarray,
    below: np.ndarray,
    above: np.ndarray,
    extrapolate: bool,
    fill_below: ArrayLike,
    fill_above: ArrayLike,
    kind: _InterpKind,
    broadcast_shape: tuple[int, ...],
) -> np.ndarray:
    """Apply out-of-bounds fill values, edge NaNs, and query-NaN propagation.

    Parameters
    ----------
    values : np.ndarray
        Interpolated array before out-of-bounds and NaN post-processing.
    x_new : np.ndarray [shape=query_shape]
        Query coordinates.
    below : np.ndarray of bool [shape=query_shape]
        Mask where ``x_new < x[0]``.
    above : np.ndarray of bool [shape=query_shape]
        Mask where ``x_new > x[-1]``.
    extrapolate : bool
        If ``True``, retain extrapolated values except step-mode edges where SciPy
        returns ``NaN`` (``"previous"`` below ``x[0]``, ``"next"`` above ``x[-1]``).
    fill_below : ArrayLike
        Fill value for ``below`` when ``extrapolate`` is ``False``.
    fill_above : ArrayLike
        Fill value for ``above`` when ``extrapolate`` is ``False``.
    kind : _InterpKind
        Interpolation mode identifier.
    broadcast_shape : tuple of int
        Shape aligning ``query_shape`` masks with ``values``.

    Returns
    -------
    result : np.ndarray
        Post-processed output array matching ``values.shape`` and ``values.dtype``.
    """
    if extrapolate:
        # Match scipy.interpolate.interp1d constant extrapolation for step modes:
        # "previous" is NaN below x[0]; "next" is NaN above x[-1].
        if kind == "previous":
            values = _apply_mask(values, below, np.nan, broadcast_shape=broadcast_shape)
        elif kind == "next":
            values = _apply_mask(values, above, np.nan, broadcast_shape=broadcast_shape)
    elif fill_below is fill_above:
        values = _apply_mask(values, below | above, fill_below, broadcast_shape=broadcast_shape)
    else:
        values = _apply_mask(values, below, fill_below, broadcast_shape=broadcast_shape)
        values = _apply_mask(values, above, fill_above, broadcast_shape=broadcast_shape)

    if kind in ("linear", "zero"):
        values = _apply_mask(values, np.isnan(x_new), np.nan, broadcast_shape=broadcast_shape)
    return values


def _linear_blend(
    x_new: np.ndarray,
    x_left: np.ndarray,
    x_right: np.ndarray,
    y_left: np.ndarray,
    y_right: np.ndarray,
    *,
    out_dtype: np.dtype[Any],
    has_nonfinite_y: bool,
    broadcast_shape: tuple[int, ...],
) -> np.ndarray:
    """Compute vectorized linear interpolation from bracketing coordinates and values.

    Parameters
    ----------
    x_new : np.ndarray [shape=query_shape]
        Query coordinates.
    x_left : np.ndarray [shape=query_shape]
        Left bracketing grid coordinates.
    x_right : np.ndarray [shape=query_shape]
        Right bracketing grid coordinates.
    y_left : np.ndarray
        Freshly gathered function values at ``x_left`` with dtype ``out_dtype``.
    y_right : np.ndarray
        Freshly gathered function values at ``x_right`` with dtype ``out_dtype``.
    out_dtype : np.dtype
        Floating or complex result dtype.
    has_nonfinite_y : bool
        If ``True``, guard exact grid-coordinate matches against non-finite
        neighbor values (e.g., ``inf`` or ``nan`` at the opposite endpoint).
    broadcast_shape : tuple of int
        Shape obtained by padding ``query_shape`` with singleton dimensions to
        broadcast slope and endpoint masks across ``y_left`` and ``y_right``.

    Returns
    -------
    interpolated : np.ndarray
        Linearly blended values with dtype ``out_dtype``.
    """
    interval_width = x_right - x_left
    exact_left = x_new == x_left
    exact_right = x_new == x_right
    # Zero out width==0 and exact endpoint hits before dividing so inf boundaries
    # (e.g., tempo_frequencies) and duplicate coordinates do not produce 0/0 or inf/inf NaNs.
    safe_width = np.where(interval_width == 0, 1.0, interval_width)
    safe_offset = np.where(exact_left | exact_right, 0.0, x_new - x_left)
    slope_dtype = np.finfo(cast("DTypeLike", out_dtype)).dtype
    slope = np.where(
        exact_right,
        1.0,
        np.where(exact_left, 0.0, safe_offset / safe_width),
    ).astype(slope_dtype, copy=False)
    slope_broadcast = np.reshape(slope, broadcast_shape)

    if not has_nonfinite_y:
        # Array API note: both `y_left` and `y_right` are freshly gathered buffers, so blending
        # in-place saves temporary allocations on NumPy; use `y_left + slope_broadcast * (y_right - y_left)` on xp.
        y_right -= y_left
        y_right *= slope_broadcast
        y_left += y_right
        return y_left

    # Preserve exact grid-point values even when the adjacent grid value is non-finite.
    exact_left_broadcast = np.reshape(exact_left, broadcast_shape)
    exact_right_broadcast = np.reshape(exact_right, broadcast_shape)
    blended = y_left + slope_broadcast * (y_right - y_left)
    res = np.where(exact_left_broadcast, y_left, blended)
    return np.where(exact_right_broadcast, y_right, res)


def _eval_from_pos(
    x: np.ndarray,
    y: np.ndarray,
    x_new: np.ndarray,
    insert_idx: np.ndarray,
    *,
    axis: int,
    kind: _InterpKind,
    out_dtype: np.dtype[Any],
    has_nonfinite_y: bool,
    broadcast_shape: tuple[int, ...],
) -> np.ndarray:
    """Evaluate linear or step interpolation given ``searchsorted`` insertion indices.

    Parameters
    ----------
    x : np.ndarray [shape=(n_coords,)]
        Monotonically non-decreasing 1-D source coordinates with ``n_coords >= 2``.
    y : np.ndarray [shape=(..., n_coords, ...)]
        N-D source values aligned with ``x`` along ``axis``.
    x_new : np.ndarray [shape=query_shape]
        Query coordinates.
    insert_idx : np.ndarray [shape=query_shape]
        Insertion indices returned by ``np.searchsorted(x, x_new, side=...)``.
    axis : int
        Normalized interpolation axis of ``y``.
    kind : _InterpKind
        Linear or step interpolation mode.
    out_dtype : np.dtype
        Resolved output dtype.
    has_nonfinite_y : bool
        Whether ``y`` contains any non-finite values.
    broadcast_shape : tuple of int
        Shape aligning ``query_shape`` masks and slopes with ``y`` along ``axis``.

    Returns
    -------
    interpolated : np.ndarray
        Interpolated values prior to out-of-bounds fill handling.
    """
    n_coords = x.shape[0]
    if kind == "linear":
        right_idx = np.clip(insert_idx, 1, n_coords - 1)
        left_idx = right_idx - 1
        return _linear_blend(
            x_new,
            _gather_axis(x, left_idx, axis=0, dtype=x.dtype),
            _gather_axis(x, right_idx, axis=0, dtype=x.dtype),
            _gather_axis(y, left_idx, axis=axis, dtype=out_dtype),
            _gather_axis(y, right_idx, axis=axis, dtype=out_dtype),
            out_dtype=out_dtype,
            has_nonfinite_y=has_nonfinite_y,
            broadcast_shape=broadcast_shape,
        )
    if kind in ("nearest", "nearest-up"):
        right_idx = np.clip(insert_idx, 1, n_coords - 1)
        left_idx = right_idx - 1
        dist_left = x_new - _gather_axis(x, left_idx, axis=0, dtype=x.dtype)
        dist_right = _gather_axis(x, right_idx, axis=0, dtype=x.dtype) - x_new
        # "nearest" breaks midpoint ties toward the lower neighbor; "nearest-up" breaks upward
        chosen_idx = np.where(
            (dist_left <= dist_right) if kind == "nearest" else (dist_left < dist_right), left_idx, right_idx
        )
        return _gather_axis(y, chosen_idx, axis=axis, dtype=out_dtype)
    if kind in ("zero", "previous"):
        return _gather_axis(y, np.clip(insert_idx - 1, 0, n_coords - 1), axis=axis, dtype=out_dtype)
    # kind == "next"
    return _gather_axis(y, np.clip(insert_idx, 0, n_coords - 1), axis=axis, dtype=out_dtype)


def _interp1d_spline(
    x: np.ndarray,
    y: np.ndarray,
    x_new: np.ndarray,
    *,
    axis: int,
    kind: _InterpKind,
    extrapolate: bool,
    below: np.ndarray,
    above: np.ndarray,
    fill_below: ArrayLike,
    fill_above: ArrayLike,
    broadcast_shape: tuple[int, ...],
) -> np.ndarray:
    """Evaluate spline interpolation modes via ``scipy.interpolate.make_interp_spline``.

    Parameters
    ----------
    x : np.ndarray [shape=(n_coords,)]
        Sorted 1-D source coordinates.
    y : np.ndarray [shape=(..., n_coords, ...)]
        N-D source values along ``axis``.
    x_new : np.ndarray [shape=query_shape]
        Query coordinates.
    axis : int
        Normalized interpolation axis of ``y``.
    kind : _InterpKind
        Spline mode name in ``_SPLINE_ORDERS``.
    extrapolate : bool
        If ``True``, evaluate the fitted spline outside ``[x[0], x[-1]]``.
    below : np.ndarray of bool [shape=query_shape]
        Mask where ``x_new < x[0]``.
    above : np.ndarray of bool [shape=query_shape]
        Mask where ``x_new > x[-1]``.
    fill_below : ArrayLike
        Replacement value below ``x[0]`` when ``extrapolate`` is ``False``.
    fill_above : ArrayLike
        Replacement value above ``x[-1]`` when ``extrapolate`` is ``False``.
    broadcast_shape : tuple of int
        Shape aligning ``below`` and ``above`` masks with the spline output.

    Returns
    -------
    interpolated : np.ndarray
        Spline-evaluated values with out-of-bounds fill applied.
    """
    # Array API note: spline modes ("quadratic", "cubic") remain SciPy-backed in v2.0
    # (native on NumPy/CPU; routed via ArrayAPIFallbackWarning fallback on GPU/JIT/autograd).
    import scipy.interpolate

    spline = scipy.interpolate.make_interp_spline(x, y, k=_SPLINE_ORDERS[kind], axis=axis)
    out = np.asarray(spline(x_new))
    if not extrapolate:
        if fill_below is fill_above:
            out = _apply_mask(out, below | above, fill_below, broadcast_shape=broadcast_shape)
        else:
            out = _apply_mask(out, below, fill_below, broadcast_shape=broadcast_shape)
            out = _apply_mask(out, above, fill_above, broadcast_shape=broadcast_shape)
    return out


def _interp1d(
    x: ArrayLike,
    y: ArrayLike,
    x_new: ArrayLike,
    *,
    axis: int = -1,
    kind: _InterpKind = "linear",
    bounds_error: bool | None = None,
    fill_value: _FillValue = np.nan,
    assume_sorted: bool = False,
    copy: bool = False,  # noqa: ARG001  # DEPRECATED: remove copy once hybrid_tempogram(**kwargs) is removed in 2.0.0.
) -> np.ndarray:
    """Interpolate a 1-D function across an N-D array along ``axis``.

    Implements ``"linear"``, ``"nearest"``, ``"nearest-up"``, ``"zero"``,
    ``"previous"``, and ``"next"`` using Array-API-compatible NumPy primitives,
    and delegates ``"quadratic"``, ``"cubic"``, and deprecated ``"slinear"`` to
    ``scipy.interpolate.make_interp_spline``.

    Parameters
    ----------
    x : np.ndarray [shape=(n_coords,)]
        1-D array of real coordinates.
    y : np.ndarray [shape=(..., n_coords, ...)]
        N-D array of function values matching ``len(x)`` along ``axis``.
    x_new : np.ndarray or scalar
        Points at which to evaluate the interpolant. Output inserts ``x_new.shape``
        in place of ``axis``.
    axis : int
        Axis of ``y`` along which to interpolate. Defaults to ``-1``.
    kind : _InterpKind
        Interpolation kind. Defaults to ``"linear"``.
    bounds_error : bool or None
        If ``True``, raise ``ParameterValueError`` for out-of-bounds queries.
        Defaults to ``True`` unless ``fill_value == "extrapolate"``.
    fill_value : float, tuple of (float, float), 'extrapolate', or ArrayLike
        Fill value for out-of-bounds points, or ``"extrapolate"``. Defaults to ``np.nan``.
    assume_sorted : bool
        If ``True``, assume ``x`` is monotonically non-decreasing.
    copy : bool
        Unused compatibility parameter retained for deprecated ``hybrid_tempogram(**kwargs)``.

    Returns
    -------
    y_new : np.ndarray
        Interpolated values with shape ``(*y.shape[:axis], *x_new.shape, *y.shape[axis + 1:])``.

    Raises
    ------
    ParameterShapeError
        If ``x`` is not 1-D, ``y`` is 0-D, ``axis`` is out of bounds, or ``y.shape[axis] != len(x)``.
    ParameterValueError
        If ``kind`` or ``fill_value`` is invalid, ``len(x) < 1``, or out-of-bounds queries
        occur when ``bounds_error=True``.
    """
    _validate_kind(kind)

    x_arr = np.asarray(x)
    y_arr = np.asarray(y)
    x_new_arr = np.asarray(x_new)

    if x_arr.ndim != 1:
        raise ParameterShapeError(f"x must be 1-dimensional, got shape={x_arr.shape}")
    n_coords = x_arr.shape[0]
    if n_coords < 1:
        raise ParameterValueError("x must contain at least 1 element")
    if y_arr.ndim < 1:
        raise ParameterShapeError(f"y must have at least 1 dimension, got ndim={y_arr.ndim}")
    if axis < -y_arr.ndim or axis >= y_arr.ndim:
        raise ParameterShapeError(f"axis={axis} is out of bounds for y.ndim={y_arr.ndim}")
    norm_axis = axis % y_arr.ndim
    if y_arr.shape[norm_axis] != n_coords:
        raise ParameterShapeError(f"len(x)={n_coords} does not match y.shape[{norm_axis}]={y_arr.shape[norm_axis]}")

    if not assume_sorted:
        x_arr, y_arr = _sort_1d_along_axis(x_arr, y_arr, norm_axis)

    extrapolate, check_bounds, fill_below, fill_above = _resolve_fill_value(fill_value, bounds_error)
    below = x_new_arr < x_arr[0]
    above = x_new_arr > x_arr[-1]
    _check_bounds(below, above, check_bounds)
    broadcast_shape = (1,) * norm_axis + x_new_arr.shape + (1,) * (y_arr.ndim - 1 - norm_axis)

    if kind in _SPLINE_ORDERS:
        return _interp1d_spline(
            x_arr,
            y_arr,
            x_new_arr,
            axis=norm_axis,
            kind=kind,
            extrapolate=extrapolate,
            below=below,
            above=above,
            fill_below=fill_below,
            fill_above=fill_above,
            broadcast_shape=broadcast_shape,
        )

    out_dtype = _output_dtype(x_arr.dtype, y_arr.dtype, x_new_arr.dtype, kind)
    if n_coords == 1:
        out = _gather_axis(y_arr, np.zeros(x_new_arr.shape, dtype=np.int64), axis=norm_axis, dtype=out_dtype)
    else:
        insert_idx = np.searchsorted(x_arr, x_new_arr, side=_searchsorted_side(kind))
        out = _eval_from_pos(
            x_arr,
            y_arr,
            x_new_arr,
            insert_idx,
            axis=norm_axis,
            kind=kind,
            out_dtype=out_dtype,
            has_nonfinite_y=not np.all(np.isfinite(y_arr)),
            broadcast_shape=broadcast_shape,
        )

    return _apply_oob_and_nan(
        out,
        x_new=x_new_arr,
        below=below,
        above=above,
        extrapolate=extrapolate,
        fill_below=fill_below,
        fill_above=fill_above,
        kind=kind,
        broadcast_shape=broadcast_shape,
    )
