#!/usr/bin/env python
"""Internal 1D interpolation utilities built on NumPy primitives and SciPy splines."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np

from ..exceptions import ParameterShapeError, ParameterValueError

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any, Literal

    from numpy.typing import ArrayLike, DTypeLike

    from .._typing import _InterpKind

_STEP_AND_LINEAR_KINDS = frozenset({"linear", "nearest", "nearest-up", "zero", "previous", "next"})
# DEPRECATED: remove "slinear" from _SPLINE_ORDERS once kind="slinear" is removed in 2.0.0.
_SPLINE_ORDERS: dict[str, int] = {"slinear": 1, "quadratic": 2, "cubic": 3}
# Match util.MAX_MEM_BLOCK (256 KB) without introducing a circular import.
_MAX_MEM_BLOCK = 2**8 * 2**10


def _validate_kind(kind: str) -> None:
    """Validate that ``kind`` is a supported interpolation mode."""
    if kind not in _STEP_AND_LINEAR_KINDS and kind not in _SPLINE_ORDERS:
        raise ParameterValueError(f"Unsupported interpolation kind={kind!r}")


def _searchsorted_side(kind: str) -> Literal["left", "right"]:
    """Return ``searchsorted`` tie-breaking side matching ``scipy.interpolate.interp1d``."""
    return "right" if kind in ("linear", "zero", "previous") else "left"


def _resolve_fill_value(
    fill_value: float | tuple[float, float] | Literal["extrapolate"] | ArrayLike,
    bounds_error: bool | None,
) -> tuple[bool, bool, Any, Any]:
    """Resolve out-of-bounds behavior into ``(extrapolate, check_bounds, fill_below, fill_above)``."""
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
    """Raise ``ParameterValueError`` if any query point lies outside the domain."""
    if check_bounds and (np.any(below) or np.any(above)):
        raise ParameterValueError("A value in x_new is outside the interpolation range.")


def _output_dtype(
    x_dtype: np.dtype[Any],
    y_dtype: np.dtype[Any],
    x_new_dtype: np.dtype[Any],
    kind: str,
) -> np.dtype[Any]:
    """Match ``scipy.interpolate.interp1d`` output dtype rules while preserving ``float32`` step modes."""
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


def _sort_1d_along_axis(x: np.ndarray, y: np.ndarray, ax: int) -> tuple[np.ndarray, np.ndarray]:
    """Sort 1D coordinate array ``x`` ascending and permute ``y`` along axis ``ax`` to match."""
    if x.shape[0] <= 1 or np.all(x[1:] >= x[:-1]):
        return x, y
    if np.all(x[1:] < x[:-1]):
        # Strictly decreasing (e.g., tempo_frequencies): O(1) view reversal with no duplicate ties
        rev_slice: list[slice] = [slice(None)] * y.ndim
        rev_slice[ax] = slice(None, None, -1)
        return x[::-1], y[tuple(rev_slice)]
    ind = np.argsort(x, stable=True)
    return np.take(x, ind, axis=0), np.take(y, ind, axis=ax)


def _gather_axis(
    y: np.ndarray,
    idx: np.ndarray,
    *,
    ax: int,
    dtype: np.dtype[Any],
) -> np.ndarray:
    """Gather elements along ``ax`` into a newly allocated array cast to ``dtype``."""
    # np.take only accepts 1D indices per the Array API standard, so flatten idx then reshape back
    out_shape = y.shape[:ax] + idx.shape + y.shape[ax + 1 :]
    gathered = np.take(y, np.reshape(idx, (-1,)), axis=ax)
    return np.reshape(gathered, out_shape).astype(dtype, copy=False)


def _set_mask_inplace(
    out: np.ndarray,
    mask: np.ndarray,
    val: Any,
    *,
    ax: int | None = None,
) -> None:
    """Assign ``val`` in-place on freshly allocated ``out`` where ``mask`` is True."""
    if not np.any(mask):
        return
    fill = np.asarray(val, dtype=out.dtype)
    # Array API note: in-place assignment avoids a full-array copy on NumPy;
    # replace with functional xp.where when porting to immutable/autograd backends.
    if mask.ndim == 0:
        out[...] = fill
    elif ax is None:
        out[mask] = fill
    else:
        out[(slice(None),) * ax + (mask,)] = fill


def _apply_oob_and_nan_inplace(
    out: np.ndarray,
    *,
    x_new: np.ndarray,
    below: np.ndarray,
    above: np.ndarray,
    extrapolate: bool,
    fill_below: Any,
    fill_above: Any,
    kind: str,
    ax: int | None,
) -> np.ndarray:
    """Apply out-of-bounds fill values or extrapolation NaN edge masks on ``out``."""
    if extrapolate:
        # Match scipy.interpolate.interp1d constant extrapolation for step modes:
        # "previous" is NaN below x[0]; "next" is NaN above x[-1].
        if kind == "previous":
            _set_mask_inplace(out, below, np.nan, ax=ax)
        elif kind == "next":
            _set_mask_inplace(out, above, np.nan, ax=ax)
    else:
        _set_mask_inplace(out, below, fill_below, ax=ax)
        _set_mask_inplace(out, above, fill_above, ax=ax)

    if kind in ("linear", "zero"):
        _set_mask_inplace(out, np.isnan(x_new), np.nan, ax=ax)
    return out


def _linear_blend(
    xq: np.ndarray,
    x_lo: np.ndarray,
    x_hi: np.ndarray,
    out: np.ndarray,
    y_hi: np.ndarray,
    *,
    out_dtype: np.dtype[Any],
    check_nonfinite_y: bool,
    bc_shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    """Evaluate vectorized linear interpolation from bracket bounds ``(x_lo, x_hi, out=y_lo, y_hi)``."""
    dx = x_hi - x_lo
    hit_lo = xq == x_lo
    hit_hi = xq == x_hi
    # Zero out dx==0 and exact endpoint hits before dividing so inf boundaries (e.g., tempo_frequencies)
    # and duplicate coordinates do not yield inf/inf or 0/0 NaNs.
    safe_dx = np.where(dx == 0, 1.0, dx)
    safe_num = np.where(hit_lo | hit_hi, 0.0, xq - x_lo)
    slope_dtype = np.finfo(cast("DTypeLike", out_dtype)).dtype
    slope = np.where(hit_hi, 1.0, np.where(hit_lo, 0.0, safe_num / safe_dx)).astype(slope_dtype, copy=False)
    slope_b = slope.reshape(bc_shape) if bc_shape is not None else slope

    if not check_nonfinite_y:
        # Array API note: both `out` (y_lo) and `y_hi` are freshly gathered buffers, so blending
        # in-place saves three temporary array allocations on NumPy; use `out + slope_b * (y_hi - out)` on xp.
        y_hi -= out
        y_hi *= slope_b
        out += y_hi
        return out

    # Preserve exact grid-point values even when the adjacent grid value is non-finite
    hit_lo_b = hit_lo.reshape(bc_shape) if bc_shape is not None else hit_lo
    hit_hi_b = hit_hi.reshape(bc_shape) if bc_shape is not None else hit_hi
    blended = out + slope_b * (y_hi - out)
    res = np.where(hit_lo_b, out, blended)
    return np.where(hit_hi_b, y_hi, res)


def _eval_from_pos(
    xq: np.ndarray,
    pos: np.ndarray,
    *,
    n: int,
    kind: str,
    gather_x: Callable[[np.ndarray], np.ndarray],
    gather_y: Callable[[np.ndarray], np.ndarray],
    out_dtype: np.dtype[Any],
    check_nonfinite_y: bool,
    bc_shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    """Evaluate linear or step interpolation from ``searchsorted`` bracket positions."""
    if kind == "linear":
        hi = np.clip(pos, 1, n - 1)
        lo = hi - 1
        return _linear_blend(
            xq,
            gather_x(lo),
            gather_x(hi),
            gather_y(lo),
            gather_y(hi),
            out_dtype=out_dtype,
            check_nonfinite_y=check_nonfinite_y,
            bc_shape=bc_shape,
        )
    if kind in ("nearest", "nearest-up"):
        hi = np.clip(pos, 1, n - 1)
        lo = hi - 1
        d_lo = xq - gather_x(lo)
        d_hi = gather_x(hi) - xq
        # "nearest" breaks midpoint ties toward the lower neighbor; "nearest-up" breaks upward
        idx = np.where((d_lo <= d_hi) if kind == "nearest" else (d_lo < d_hi), lo, hi)
        return gather_y(idx)
    if kind in ("zero", "previous"):
        return gather_y(np.clip(pos - 1, 0, n - 1))
    # kind == "next"
    return gather_y(np.clip(pos, 0, n - 1))


def _batched_searchsorted(
    x: np.ndarray,
    xq: np.ndarray,
    *,
    side: Literal["left", "right"],
) -> np.ndarray:
    """Find sorted insertion indices for 1D or batched ``x`` against ``xq`` along ``-1``."""
    idx_dtype = np.int32 if x.shape[-1] < 2**31 - 1 else np.int64
    if x.ndim == 1:
        return np.searchsorted(x, xq, side=side).astype(idx_dtype, copy=False)
    # Array API note: np.searchsorted requires 1D sorted inputs. Replace this per-row C loop
    # with vectorized batched binary search when porting non-NumPy backends in v2.0.
    b_size = int(np.prod(x.shape[:-1]))
    x_2d = np.reshape(x, (b_size, x.shape[-1]))
    xq_2d = np.reshape(xq, (b_size, xq.shape[-1]))
    pos_2d = np.empty(xq_2d.shape, dtype=idx_dtype)
    for b in range(b_size):
        pos_2d[b] = np.searchsorted(x_2d[b], xq_2d[b], side=side)
    return np.reshape(pos_2d, xq.shape)


def _eval_batched_linear_step(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    xq_arr: np.ndarray,
    *,
    kind: str,
    out_dtype: np.dtype,
    extrapolate: bool,
    check_bounds: bool,
    fill_below: np.ndarray | complex,
    fill_above: np.ndarray | complex,
    assume_sorted: bool,
) -> np.ndarray:
    """Evaluate batched 1D linear/step interpolation without chunking."""
    n = y_arr.shape[-1]
    if not assume_sorted and n > 1:
        if x_arr.ndim == 1:
            x_arr, y_arr = _sort_1d_along_axis(x_arr, y_arr, y_arr.ndim - 1)
        elif not np.all(x_arr[..., 1:] >= x_arr[..., :-1]):
            idx_sort = np.argsort(x_arr, axis=-1, stable=True)
            x_arr = np.take_along_axis(x_arr, idx_sort, axis=-1)
            y_arr = np.take_along_axis(y_arr, idx_sort, axis=-1)

    x_min = x_arr[:1] if x_arr.ndim == 1 else x_arr[..., :1]
    x_max = x_arr[-1:] if x_arr.ndim == 1 else x_arr[..., -1:]
    below = xq_arr < x_min
    above = xq_arr > x_max
    _check_bounds(below, above, check_bounds)

    if n == 1:
        out = np.broadcast_to(y_arr[..., :1], xq_arr.shape).astype(out_dtype, copy=True)
    else:
        pos = _batched_searchsorted(x_arr, xq_arr, side=_searchsorted_side(kind))
        gather_x: Callable[[np.ndarray], np.ndarray] = (
            (lambda idx: _gather_axis(x_arr, idx, ax=0, dtype=x_arr.dtype))
            if x_arr.ndim == 1
            else (lambda idx: np.take_along_axis(x_arr, idx, axis=-1))
        )
        out = _eval_from_pos(
            xq_arr,
            pos,
            n=n,
            kind=kind,
            gather_x=gather_x,
            gather_y=lambda idx: np.take_along_axis(y_arr, idx, axis=-1).astype(out_dtype, copy=False),
            out_dtype=out_dtype,
            check_nonfinite_y=not np.all(np.isfinite(y_arr)),
        )

    return _apply_oob_and_nan_inplace(
        out,
        x_new=xq_arr,
        below=below,
        above=above,
        extrapolate=extrapolate,
        fill_below=fill_below,
        fill_above=fill_above,
        kind=kind,
        ax=None,
    )


def _interp1d_spline(
    x: np.ndarray,
    y: np.ndarray,
    x_new: np.ndarray,
    *,
    ax: int,
    kind: str,
    extrapolate: bool,
    below: np.ndarray,
    above: np.ndarray,
    fill_below: Any,
    fill_above: Any,
) -> np.ndarray:
    """Evaluate spline interpolation modes via ``scipy.interpolate.make_interp_spline``."""
    # Array API note: spline modes ("quadratic", "cubic") remain SciPy-backed in v2.0
    # (native on NumPy/CPU; routed via ArrayAPIFallbackWarning fallback on GPU/JIT/autograd).
    import scipy.interpolate

    spline = scipy.interpolate.make_interp_spline(x, y, k=_SPLINE_ORDERS[kind], axis=ax)
    out = np.asarray(spline(x_new))
    if x_new.ndim == 0 and out.ndim == 0:
        out = out.copy()
    if not extrapolate:
        _set_mask_inplace(out, below, fill_below, ax=ax)
        _set_mask_inplace(out, above, fill_above, ax=ax)
    return out


def _interp1d(
    x: ArrayLike,
    y: ArrayLike,
    x_new: ArrayLike,
    *,
    axis: int = -1,
    kind: _InterpKind = "linear",
    bounds_error: bool | None = None,
    fill_value: float | tuple[float, float] | Literal["extrapolate"] | ArrayLike = np.nan,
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
    x : np.ndarray [shape=(n,)]
        1-D array of real coordinates.
    y : np.ndarray [shape=(..., n, ...)]
        N-D array of function values matching ``len(x)`` along ``axis``.
    x_new : np.ndarray or scalar
        Points at which to evaluate the interpolant. Output inserts ``x_new.shape``
        in place of ``axis``.
    axis : int
        Axis of ``y`` along which to interpolate. Defaults to ``-1``.
    kind : str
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
    n = x_arr.shape[0]
    if n < 1:
        raise ParameterValueError("x must contain at least 1 element")
    if y_arr.ndim < 1:
        raise ParameterShapeError(f"y must have at least 1 dimension, got ndim={y_arr.ndim}")
    if axis < -y_arr.ndim or axis >= y_arr.ndim:
        raise ParameterShapeError(f"axis={axis} is out of bounds for y.ndim={y_arr.ndim}")
    ax = axis % y_arr.ndim
    if y_arr.shape[ax] != n:
        raise ParameterShapeError(f"len(x)={n} does not match y.shape[{ax}]={y_arr.shape[ax]}")

    if not assume_sorted:
        x_arr, y_arr = _sort_1d_along_axis(x_arr, y_arr, ax)

    extrapolate, check_bounds, fill_below, fill_above = _resolve_fill_value(fill_value, bounds_error)
    below = x_new_arr < x_arr[0]
    above = x_new_arr > x_arr[-1]
    _check_bounds(below, above, check_bounds)

    if kind in _SPLINE_ORDERS:
        return _interp1d_spline(
            x_arr,
            y_arr,
            x_new_arr,
            ax=ax,
            kind=kind,
            extrapolate=extrapolate,
            below=below,
            above=above,
            fill_below=fill_below,
            fill_above=fill_above,
        )

    out_dtype = _output_dtype(x_arr.dtype, y_arr.dtype, x_new_arr.dtype, kind)
    if n == 1:
        out = _gather_axis(y_arr, np.zeros(x_new_arr.shape, dtype=np.int64), ax=ax, dtype=out_dtype)
    else:
        pos = np.searchsorted(x_arr, x_new_arr, side=_searchsorted_side(kind))
        bc_shape = (1,) * ax + x_new_arr.shape + (1,) * (y_arr.ndim - 1 - ax)
        out = _eval_from_pos(
            x_new_arr,
            pos,
            n=n,
            kind=kind,
            gather_x=lambda idx: _gather_axis(x_arr, idx, ax=0, dtype=x_arr.dtype),
            gather_y=lambda idx: _gather_axis(y_arr, idx, ax=ax, dtype=out_dtype),
            out_dtype=out_dtype,
            check_nonfinite_y=not np.all(np.isfinite(y_arr)),
            bc_shape=bc_shape,
        )

    return _apply_oob_and_nan_inplace(
        out,
        x_new=x_new_arr,
        below=below,
        above=above,
        extrapolate=extrapolate,
        fill_below=fill_below,
        fill_above=fill_above,
        kind=kind,
        ax=ax,
    )


def _interp1d_batched(
    x: ArrayLike,
    y: ArrayLike,
    x_new: ArrayLike,
    *,
    kind: _InterpKind = "linear",
    bounds_error: bool | None = None,
    fill_value: float | tuple[float, float] | Literal["extrapolate"] | ArrayLike = np.nan,
    assume_sorted: bool = False,
) -> np.ndarray:
    """Evaluate batched 1-D interpolation along the trailing axis ``-1``.

    Parameters
    ----------
    x : np.ndarray [shape=(..., n) or (n,)]
        Source coordinates. Either shared 1-D coordinates or per-slice coordinates
        matching the leading batch shape of ``y`` and ``x_new``.
    y : np.ndarray [shape=(..., n)]
        Source values along ``axis=-1``.
    x_new : np.ndarray [shape=(..., m)]
        Target query coordinates along ``axis=-1``. Must share the leading batch
        dimensions of ``y`` (and of ``x`` when ``x`` is multi-dimensional).
    kind : str
        Interpolation kind. Defaults to ``"linear"``.
    bounds_error : bool or None
        Whether to raise on out-of-bounds queries.
    fill_value : float, tuple of (float, float), 'extrapolate', or ArrayLike
        Out-of-bounds fill value or extrapolation behavior. Defaults to ``np.nan``.
    assume_sorted : bool
        If ``True``, ``x`` is assumed sorted ascending along ``axis=-1``.

    Returns
    -------
    y_new : np.ndarray [shape=(..., m)]
        Interpolated values matching the leading batch dimensions and ``x_new.shape[-1]``.

    Raises
    ------
    ParameterShapeError
        If input dimensions or leading batch shapes are incompatible.
    ParameterValueError
        If ``kind`` or ``fill_value`` is invalid, ``x`` is empty, or out-of-bounds
        queries occur when ``bounds_error=True``.
    """
    _validate_kind(kind)

    x_arr = np.asarray(x)
    y_arr = np.asarray(y)
    xq_arr = np.asarray(x_new)

    if y_arr.ndim < 1 or xq_arr.ndim < 1:
        raise ParameterShapeError("y and x_new must have at least 1 dimension")
    if x_arr.ndim == 1:
        if x_arr.shape[0] != y_arr.shape[-1]:
            raise ParameterShapeError(f"len(x)={x_arr.shape[0]} does not match y.shape[-1]={y_arr.shape[-1]}")
    elif x_arr.shape != y_arr.shape:
        raise ParameterShapeError(f"x.shape={x_arr.shape} must match y.shape={y_arr.shape}")
    if xq_arr.shape[:-1] != y_arr.shape[:-1]:
        raise ParameterShapeError(f"Batch shape mismatch between y={y_arr.shape} and x_new={xq_arr.shape}")

    batch_shape = y_arr.shape[:-1]
    n = y_arr.shape[-1]
    m = xq_arr.shape[-1]
    if n < 1:
        raise ParameterValueError("x must contain at least 1 element")

    out_dtype = _output_dtype(x_arr.dtype, y_arr.dtype, xq_arr.dtype, kind)
    b_size = int(np.prod(batch_shape)) if batch_shape else 1
    if b_size == 0:
        return np.empty((*batch_shape, m), dtype=out_dtype)

    if not batch_shape:
        return _interp1d(
            x_arr,
            y_arr,
            xq_arr,
            axis=-1,
            kind=kind,
            bounds_error=bounds_error,
            fill_value=fill_value,
            assume_sorted=assume_sorted,
        )

    if kind in _SPLINE_ORDERS:
        y_2d = np.reshape(y_arr, (b_size, n))
        xq_2d = np.reshape(xq_arr, (b_size, m))
        x_is_1d = x_arr.ndim == 1
        if x_is_1d and not assume_sorted:
            x_arr, y_2d = _sort_1d_along_axis(x_arr, y_2d, 1)
        x_2d = None if x_is_1d else np.reshape(x_arr, (b_size, n))
        rows = [
            _interp1d(
                x_arr if x_2d is None else x_2d[i],
                y_2d[i],
                xq_2d[i],
                axis=0,
                kind=kind,
                bounds_error=bounds_error,
                fill_value=fill_value,
                assume_sorted=True if x_is_1d else assume_sorted,
            )
            for i in range(b_size)
        ]
        return np.reshape(np.stack(rows, axis=0), (*batch_shape, m))

    extrapolate, check_bounds, fill_below, fill_above = _resolve_fill_value(fill_value, bounds_error)

    # Chunk batch rows to cap temporary allocation peaks (~12 intermediate arrays per chunk).
    chunk_rows = max(1, _MAX_MEM_BLOCK // max(1, m * max(out_dtype.itemsize, 8)))
    if b_size <= chunk_rows:
        return _eval_batched_linear_step(
            x_arr,
            y_arr,
            xq_arr,
            kind=kind,
            out_dtype=out_dtype,
            extrapolate=extrapolate,
            check_bounds=check_bounds,
            fill_below=fill_below,
            fill_above=fill_above,
            assume_sorted=assume_sorted,
        )

    y_2d = np.reshape(y_arr, (b_size, n))
    xq_2d = np.reshape(xq_arr, (b_size, m))
    x_2d = x_arr if x_arr.ndim == 1 else np.reshape(x_arr, (b_size, n))
    chunk_sorted = assume_sorted
    if x_2d.ndim == 1 and not assume_sorted and n > 1:
        x_2d, y_2d = _sort_1d_along_axis(x_2d, y_2d, 1)
        chunk_sorted = True

    # Array API note: out_2d[start:end] mutates a pre-allocated buffer; collect chunks and
    # join with xp.concat(..., axis=0) when targeting immutable/autograd backends in v2.0.
    out_2d = np.empty((b_size, m), dtype=out_dtype)
    for start in range(0, b_size, chunk_rows):
        end = min(start + chunk_rows, b_size)
        x_chunk = x_2d if x_2d.ndim == 1 else x_2d[start:end]
        out_2d[start:end] = _eval_batched_linear_step(
            x_chunk,
            y_2d[start:end],
            xq_2d[start:end],
            kind=kind,
            out_dtype=out_dtype,
            extrapolate=extrapolate,
            check_bounds=check_bounds,
            fill_below=fill_below,
            fill_above=fill_above,
            assume_sorted=chunk_sorted,
        )
    return np.reshape(out_2d, (*batch_shape, m))
