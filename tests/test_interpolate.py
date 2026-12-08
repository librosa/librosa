#!/usr/bin/env python
"""Unit tests for librosa.interp_time and librosa.interp_frequency."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, assert_type

import numpy as np
import numpy.typing as npt
import pytest
import scipy.interpolate

import librosa
from librosa.display.formatting import Transformf0
from librosa.util._interp import _gather_axis, _interp1d
from librosa.util.exceptions import ParameterShapeError, ParameterValueError

if TYPE_CHECKING:
    from librosa._typing import _InterpKind


def test_interp_time_1d():
    times = np.linspace(0, 1, 100)
    x = np.sin(2 * np.pi * 5 * times)
    target_times = np.linspace(0, 1, 150)

    res = librosa.interp_time(x, target_times=target_times, times=times, axis=0)
    assert res.shape == (150,)

    ref = scipy.interpolate.interp1d(times, x, axis=0, bounds_error=False, fill_value=0.0)(target_times)
    assert np.allclose(res, ref)


def test_interp_time_implicit():
    sr = 22050
    hop_length = 512
    n_frames = 100
    x = np.ones((10, n_frames))

    target_times = np.linspace(0, 1.0, 50)
    res = librosa.interp_time(x, target_times=target_times, sr=sr, hop_length=hop_length, axis=-1)
    assert res.shape == (10, 50)

    inferred_times = librosa.times_like(x, sr=sr, hop_length=hop_length, axis=-1)
    ref = librosa.interp_time(x, target_times=target_times, times=inferred_times, axis=-1)
    assert np.allclose(res, ref)


def test_interp_time_2d(rng):
    n_freqs = 32
    n_frames = 64
    x = rng.standard_normal((n_freqs, n_frames))
    times = np.linspace(0, 2.0, n_frames)
    target_times = np.linspace(0, 2.0, 48)

    res = librosa.interp_time(x, target_times=target_times, times=times, axis=-1)
    assert res.shape == (n_freqs, 48)

    for i in range(n_freqs):
        ref_slice = scipy.interpolate.interp1d(times, x[i], bounds_error=False, fill_value=0.0)(target_times)
        assert np.allclose(res[i], ref_slice)


def test_interp_time_axes(rng):
    x = rng.standard_normal((10, 20, 30))
    t = np.linspace(0, 1, 20)
    target_t = np.linspace(0, 1, 15)

    res_pos = librosa.interp_time(x, target_times=target_t, times=t, axis=1)
    res_neg = librosa.interp_time(x, target_times=target_t, times=t, axis=-2)
    assert res_pos.shape == (10, 15, 30)
    assert np.allclose(res_pos, res_neg)


def test_interp_frequency_1d():
    freqs = np.linspace(0, 1000, 11)
    x = np.arange(11, dtype=float)
    target_freqs = np.array([250.0, 500.0, 750.0])

    res = librosa.interp_frequency(x, target_freqs=target_freqs, freqs=freqs, axis=0)
    assert res.shape == (3,)
    assert np.allclose(res, [2.5, 5.0, 7.5])


def test_interp_frequency_2d(rng):
    sr = 22050
    n_fft = 2048
    n_frames = 20
    x = rng.standard_normal((n_fft // 2 + 1, n_frames))
    fft_freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    cqt_freqs = librosa.cqt_frequencies(n_bins=84, fmin=32.7)

    res = librosa.interp_frequency(x, target_freqs=cqt_freqs, freqs=fft_freqs, axis=-2)
    assert res.shape == (84, n_frames)

    for j in range(n_frames):
        ref_col = scipy.interpolate.interp1d(fft_freqs, x[:, j], bounds_error=False, fill_value=0.0)(cqt_freqs)
        assert np.allclose(res[:, j], ref_col)


def test_interp_fill_value():
    coords = np.array([1.0, 2.0, 3.0])
    x = np.array([10.0, 20.0, 30.0])
    target = np.array([0.0, 2.0, 4.0])

    # Default fill_value = 0.0
    res_default = librosa.interp_time(x, target_times=target, times=coords, axis=0)
    assert np.allclose(res_default, [0.0, 20.0, 0.0])

    # Custom fill_value
    res_custom = librosa.interp_time(x, target_times=target, times=coords, fill_value=-999.0, axis=0)
    assert np.allclose(res_custom, [-999.0, 20.0, -999.0])

    # Extrapolate
    res_extrap = librosa.interp_time(x, target_times=target, times=coords, fill_value="extrapolate", axis=0)
    assert np.allclose(res_extrap, [0.0, 20.0, 40.0])


def test_interp_kinds():
    coords = np.array([0.0, 1.0, 2.0, 3.0])
    x = np.array([0.0, 1.0, 8.0, 27.0])
    target = np.array([0.5, 1.5, 2.5])

    res_linear = librosa.interp_frequency(x, target_freqs=target, freqs=coords, kind="linear", axis=0)
    assert np.allclose(res_linear, [0.5, 4.5, 17.5])

    res_nearest = librosa.interp_frequency(x, target_freqs=target, freqs=coords, kind="nearest", axis=0)
    ref_nearest = scipy.interpolate.interp1d(coords, x, kind="nearest")(target)
    assert np.allclose(res_nearest, ref_nearest)


def test_interp_complex():
    times = np.arange(10, dtype=float)
    x = np.arange(10, dtype=float) + 1j * np.arange(10, 20, dtype=float)
    target = np.array([0.5, 1.5])

    res = librosa.interp_time(x, target_times=target, times=times, axis=0)
    assert np.iscomplexobj(res)
    assert np.allclose(res.real, [0.5, 1.5])
    assert np.allclose(res.imag, [10.5, 11.5])


def test_interp_variable_grids():
    y, sr = librosa.loadx("trumpet", duration=0.5)
    freqs, times, mags = librosa.reassigned_spectrogram(y, sr=sr, fill_nan=False)

    # 1. Variable frequencies locked to regular target frequency grid
    target_freqs = np.linspace(100, 2000, 64)
    with pytest.warns(UserWarning, match="not unique"):
        mags_f_locked = librosa.interp_frequency(mags, target_freqs=target_freqs, freqs=freqs, axis=-2)
    assert mags_f_locked.shape == (64, mags.shape[-1])
    assert not np.isnan(mags_f_locked).any()

    # 2. Variable times locked to regular target time grid
    target_times = np.linspace(0, 0.5, 50)
    with pytest.warns(UserWarning, match="not unique"):
        mags_t_locked = librosa.interp_time(mags, target_times=target_times, times=times, axis=-1)
    assert mags_t_locked.shape == (mags.shape[-2], 50)
    assert not np.isnan(mags_t_locked).any()


def test_interp_multidim_target():
    n_freqs = 10
    n_frames = 20
    x = np.arange(n_freqs * n_frames, dtype=float).reshape(n_freqs, n_frames)
    freqs = np.linspace(0, 100, n_freqs)

    # Multi-dimensional target grid: time-varying target frequencies of shape (5, n_frames)
    target_freqs = np.linspace(10, 90, 5)[:, None] + np.linspace(0, 5, n_frames)[None, :]
    assert target_freqs.shape == (5, n_frames)

    res = librosa.interp_frequency(x, target_freqs=target_freqs, freqs=freqs, axis=-2)
    assert res.shape == (5, n_frames)

    for t in range(n_frames):
        ref_t = scipy.interpolate.interp1d(freqs, x[:, t], bounds_error=False, fill_value=0.0)(target_freqs[:, t])
        assert np.allclose(res[:, t], ref_t)


def test_interp_validation_and_warnings():
    x = np.ones((10, 20))

    # Axis out of bounds
    with pytest.raises(ParameterShapeError):
        librosa.interp_time(x, target_times=np.ones(5), times=np.ones(10), axis=5)

    with pytest.raises(ParameterShapeError):
        librosa.interp_time(x, target_times=np.ones(5), times=np.ones(10), axis=-5)

    # Incompatible coordinate length (1D)
    with pytest.raises(ParameterShapeError):
        librosa.interp_time(x, target_times=np.ones(5), times=np.ones(15), axis=-1)

    # Incompatible coordinate shape (multidimensional)
    with pytest.raises(ParameterShapeError):
        librosa.interp_frequency(x, target_freqs=np.ones(5), freqs=np.ones((8, 20)), axis=-2)

    # Incompatible target coordinates broadcast
    with pytest.raises(ParameterShapeError):
        librosa.interp_frequency(x, target_freqs=np.ones((5, 12)), freqs=np.arange(10, dtype=float), axis=-2)

    # Non-unique coordinates warning (1D)
    non_unique_1d = np.array([0, 1, 1, 3, 4, 5, 6, 7, 8, 9])
    with pytest.warns(UserWarning, match="not unique"):
        librosa.interp_frequency(x, target_freqs=np.ones(5), freqs=non_unique_1d, axis=0)

    # Non-unique coordinates warning (2D)
    non_unique_2d = np.tile(non_unique_1d[:, None], (1, 20))
    with pytest.warns(UserWarning, match="not unique"):
        librosa.interp_frequency(x, target_freqs=np.ones(5), freqs=non_unique_2d, axis=-2)


def test_interp_nan_slice_and_spline_fallback():
    # All NaN coordinates for a slice in 2D
    x = np.ones((5, 2))
    freqs = np.array(
        [
            [0.0, np.nan],
            [1.0, np.nan],
            [2.0, np.nan],
            [3.0, np.nan],
            [4.0, np.nan],
        ]
    )
    target = np.array([0.5, 1.5])
    with pytest.warns(UserWarning, match="not unique"):
        res = librosa.interp_frequency(x, target_freqs=target, freqs=freqs, axis=0, fill_value=-1.0)
    assert res.shape == (2, 2)
    # Column 0 is valid
    assert np.allclose(res[:, 0], [1.0, 1.0])
    # Column 1 was all-NaN, should be filled with fill_value
    assert np.allclose(res[:, 1], [-1.0, -1.0])

    # Insufficient points for cubic spline (cubic requires >= 4 points, but we only have 2 finite)
    freqs_sparse = np.array(
        [
            [0.0, 0.0],
            [1.0, 1.0],
            [2.0, np.nan],
            [3.0, np.nan],
            [4.0, np.nan],
        ]
    )
    with pytest.warns(UserWarning, match="not unique"):
        res_cubic = librosa.interp_frequency(
            x, target_freqs=target, freqs=freqs_sparse, axis=0, kind="cubic", fill_value=-99.0
        )
    assert res_cubic.shape == (2, 2)
    # Column 0 has 5 points -> valid cubic
    assert np.allclose(res_cubic[:, 0], [1.0, 1.0])
    # Column 1 has only 2 points -> ValueError caught, fallback to fill_value
    assert np.allclose(res_cubic[:, 1], [-99.0, -99.0])


def test_interp_slinear_deprecated_and_valid_kinds():
    coords = np.array([0.0, 1.0, 2.0, 3.0])
    x = np.array([0.0, 1.0, 8.0, 27.0])
    target = np.array([0.5, 1.5, 2.5])

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        for kind in ("linear", "nearest", "nearest-up", "previous", "next", "zero", "quadratic", "cubic"):
            librosa.interp_time(x, target_times=target, times=coords, kind=kind, axis=0)
            librosa.interp_frequency(x, target_freqs=target, freqs=coords, kind=kind, axis=0)

    with pytest.warns(FutureWarning, match="slinear") as record_t:
        librosa.interp_time(x, target_times=target, times=coords, kind="slinear", axis=0)
    assert len(record_t) == 1

    with pytest.warns(FutureWarning, match="slinear") as record_f:
        librosa.interp_frequency(x, target_freqs=target, freqs=coords, kind="slinear", axis=0)
    assert len(record_f) == 1


@pytest.mark.parametrize(
    "kind",
    ["linear", "slinear", "nearest", "nearest-up", "zero", "previous", "next", "quadratic", "cubic"],
)
@pytest.mark.parametrize("fill_value", [0.0, (-1.0, 2.0), np.nan, "extrapolate"])
def test_internal_interp1d_kinds_and_fill(rng, kind, fill_value):
    x = np.linspace(0.0, 4.0, 9)
    y = rng.standard_normal((2, 9, 3))
    x_new = np.array([-0.5, 0.0, 0.25, 0.5, 1.25, 2.0, 3.5, 4.0, 4.75])

    ref = scipy.interpolate.interp1d(x, y, axis=1, kind=kind, bounds_error=False, fill_value=fill_value)(x_new)
    got = _interp1d(x, y, x_new, axis=1, kind=kind, bounds_error=False, fill_value=fill_value)
    assert got.shape == ref.shape
    assert got.dtype == ref.dtype
    assert np.allclose(got, ref, rtol=1e-12, atol=1e-12, equal_nan=True)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128, np.int32])
@pytest.mark.parametrize("kind", ["linear", "nearest", "previous", "cubic"])
def test_internal_interp1d_dtypes_and_edge_cases(dtype, kind):
    x = np.array([10.0, 5.0, 2.0, 0.0, -3.0], dtype=np.float32)  # strictly decreasing
    if np.issubdtype(dtype, np.complexfloating):
        y = (np.arange(5) + 2j * np.arange(5, 10)).astype(dtype)
    else:
        y = np.arange(5, dtype=dtype)
    x_new = np.array([-4.0, -3.0, 1.0, 5.0, 11.0], dtype=np.float32)

    ref = scipy.interpolate.interp1d(x, y, kind=kind, bounds_error=False, fill_value=0.0)(x_new)
    got = _interp1d(x, y, x_new, axis=0, kind=kind, bounds_error=False, fill_value=0.0)
    expected_dtype = dtype if np.issubdtype(dtype, np.inexact) else np.float64
    assert got.dtype == expected_dtype
    assert np.allclose(got, ref, rtol=1e-5, atol=1e-5, equal_nan=True)


def test_internal_interp1d_special_cases():
    # Unsorted with duplicate x, n==1, NaN in x_new, NaN in y, inf endpoints (tempo_frequencies style)
    x_dup = np.array([3.0, 3.0, 2.0, 1.0, 1.0, 0.0])
    y_dup = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    xq_dup = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    ref_dup = scipy.interpolate.interp1d(x_dup, y_dup, kind="linear")(xq_dup)
    got_dup = _interp1d(x_dup, y_dup, xq_dup, kind="linear")
    assert np.allclose(got_dup, ref_dup)

    # n == 1
    for k in ("linear", "nearest", "previous", "next", "zero"):
        ref1 = scipy.interpolate.interp1d([2.0], [7.0], kind=k, bounds_error=False, fill_value=-1.0)([1.0, 2.0, 3.0])
        got1 = _interp1d([2.0], [7.0], [1.0, 2.0, 3.0], kind=k, bounds_error=False, fill_value=-1.0)
        assert np.allclose(got1, ref1)

    # Descending tempo_frequencies with np.inf at index 0
    f_tempo = np.array([np.inf, 600.0, 300.0, 200.0, 150.0, 120.0])
    y_tempo = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    f_out = np.multiply.outer([0.5, 1.0, 2.0], f_tempo)
    ref_inf = scipy.interpolate.interp1d(f_tempo, y_tempo, bounds_error=False, fill_value=0.0)(f_out)
    got_inf = _interp1d(f_tempo, y_tempo, f_out, axis=0, bounds_error=False, fill_value=0.0)
    assert np.allclose(got_inf, ref_inf)

    # NaN in x_new and adjacent NaN in y
    xq_nan = np.array([0.0, np.nan, 1.5, 2.0])
    y_nan = np.array([10.0, np.nan, 30.0])
    x_grid = np.array([0.0, 1.0, 2.0])
    step_kinds: tuple[_InterpKind, ...] = ("linear", "nearest", "nearest-up", "zero", "previous", "next")
    for k in step_kinds:
        ref_n = scipy.interpolate.interp1d(x_grid, y_nan, kind=k, bounds_error=False, fill_value=0.0)(xq_nan)
        got_n = _interp1d(x_grid, y_nan, xq_nan, kind=k, bounds_error=False, fill_value=0.0)
        assert np.allclose(got_n, ref_n, equal_nan=True)

    # Guard errors
    with pytest.raises(ParameterValueError, match="Unsupported interpolation kind"):
        _interp1d(x_grid, y_nan, xq_nan, kind="bad")  # type: ignore[arg-type]
    with pytest.raises(ParameterValueError, match="Cannot extrapolate"):
        _interp1d(x_grid, y_nan, xq_nan, bounds_error=True, fill_value="extrapolate")
    with pytest.raises(ParameterValueError, match="outside the interpolation range"):
        _interp1d(x_grid, y_nan, np.array([-1.0]), bounds_error=True)


def test_internal_gather_axis_negative_axis(rng):
    arr = rng.standard_normal((4, 5, 6)).astype(np.float32)

    for ax in (-1, -2, 0, 1, 2):
        hi = arr.shape[ax] - 1
        idx_1d = np.array([hi, 0, 2, 2], dtype=np.int64)
        idx_2d = np.array([[0, 2], [hi, 1]], dtype=np.int32)
        for idx in (idx_1d, idx_2d):
            got = _gather_axis(arr, idx, axis=ax, dtype=np.dtype(np.float32))
            expected = np.take(arr, idx, axis=ax)
            assert got.shape == expected.shape
            assert got.dtype == np.float32
            assert np.array_equal(got, expected)

    for bad_ax in (3, -4):
        with pytest.raises(ParameterShapeError, match="out of bounds"):
            _gather_axis(arr, np.array([0]), axis=bad_ax, dtype=np.dtype(np.float32))


def test_internal_interp1d_adversarial(rng):
    # 0. Descending tempo frequencies in interp_harmonics (1D freqs)
    f_tempo = librosa.tempo_frequencies(32, sr=22050)
    y_tempo = np.abs(rng.standard_normal(len(f_tempo)))
    harms = [0.5, 1.0, 2.0]
    ref_h = scipy.interpolate.interp1d(f_tempo, y_tempo, bounds_error=False, fill_value=0.0)(
        np.multiply.outer(harms, f_tempo)
    )
    got_h = librosa.interp_harmonics(y_tempo, freqs=f_tempo, harmonics=harms, axis=0)
    assert np.allclose(got_h, ref_h)

    # 1. interp_harmonics with axis=0 on varying 2D freqs, stereo 3D freqs (axis=1), and empty batch (16, 0)
    f_2d = np.linspace(100, 1000, 16)[:, None] + rng.uniform(-5.0, 5.0, (16, 4))
    y_2d = np.abs(rng.standard_normal((16, 4))).astype(np.float32)
    h_vals = [0.5, 1.0, 2.0]
    got_h2d = librosa.interp_harmonics(y_2d, freqs=f_2d.astype(np.float32), harmonics=h_vals, axis=0)
    assert got_h2d.shape == (3, 16, 4)
    for t in range(4):
        ref_t = scipy.interpolate.interp1d(f_2d[:, t], y_2d[:, t], bounds_error=False, fill_value=0.0)(
            np.multiply.outer(h_vals, f_2d[:, t])
        )
        assert np.allclose(got_h2d[:, :, t], ref_t, rtol=1e-5, atol=1e-5)

    f_3d = np.stack([f_2d, f_2d * 1.1]).transpose(0, 1, 2).astype(np.float32)
    y_3d = np.stack([y_2d, y_2d * 0.5]).astype(np.float32)
    got_h3d = librosa.interp_harmonics(y_3d, freqs=f_3d, harmonics=h_vals, axis=1)
    assert got_h3d.shape == (2, 3, 16, 4)
    for ch in range(2):
        for t in range(4):
            ref_st = scipy.interpolate.interp1d(f_3d[ch, :, t], y_3d[ch, :, t], bounds_error=False, fill_value=0.0)(
                np.multiply.outer(h_vals, f_3d[ch, :, t])
            )
            assert np.allclose(got_h3d[ch, :, :, t], ref_st, rtol=1e-5, atol=1e-5)

    empty_h = librosa.interp_harmonics(
        np.empty((16, 0), dtype=np.float32),
        freqs=np.linspace(100, 1000, 16, dtype=np.float32),
        harmonics=h_vals,
        axis=0,
    )
    assert empty_h.shape == (3, 16, 0)
    empty_1d = _interp1d(
        np.linspace(0.0, 1.0, 16, dtype=np.float32),
        np.empty((0, 16), dtype=np.float32),
        np.linspace(0.0, 1.0, 5, dtype=np.float32),
        axis=-1,
        kind="linear",
        bounds_error=False,
    )
    assert empty_1d.shape == (0, 5)

    # 2. High dynamic-range geometric coordinates
    x_geo = np.geomspace(1e-6, 1e6, 200)
    y_geo = np.log10(x_geo)
    xq_geo = np.geomspace(2e-6, 9e5, 300)
    ref_geo = scipy.interpolate.interp1d(x_geo, y_geo, kind="linear", bounds_error=False, fill_value=0.0)(xq_geo)
    got_geo = _interp1d(x_geo, y_geo, xq_geo, kind="linear", bounds_error=False, fill_value=0.0)
    assert np.allclose(got_geo, ref_geo, rtol=1e-12, atol=1e-12)

    # 3. Exact midpoint ties: nearest vs nearest-up
    x_mid = np.array([0.0, 1.0, 2.0, 3.0])
    y_mid = np.array([10.0, 20.0, 30.0, 40.0])
    xq_mid = np.array([0.5, 1.5, 2.5])
    assert np.allclose(_interp1d(x_mid, y_mid, xq_mid, kind="nearest"), [10.0, 20.0, 30.0])
    assert np.allclose(_interp1d(x_mid, y_mid, xq_mid, kind="nearest-up"), [20.0, 30.0, 40.0])

    # 4. Non-contiguous transposed y
    S_t = np.ascontiguousarray(rng.standard_normal((16, 32))).T  # shape (32, 16), F-contiguous
    f_nc = np.linspace(0.0, 1.0, 16)
    xq_nc = np.linspace(0.0, 1.0, 11)
    ref_nc = scipy.interpolate.interp1d(f_nc, S_t, axis=-1, kind="linear", bounds_error=False, fill_value=0.0)(xq_nc)
    got_nc = _interp1d(f_nc, S_t, xq_nc, axis=-1, kind="linear", bounds_error=False, fill_value=0.0)
    assert np.allclose(got_nc, ref_nc)

    # 5. Transformf0 with NaN gaps in f0
    f0 = np.array([220.0, np.nan, 440.0, 330.0, np.nan])
    trans = Transformf0(f0, sr=22050, hop_length=512)
    pts = np.array([[0.0, 1.0], [0.025, 1.0], [0.05, 1.0], [10.0, 1.0]])
    out_pts = trans.transform_non_affine(pts)
    assert np.isclose(out_pts[0, 1], 2.0 ** (1.0 / 12) * 220.0)
    assert np.isnan(out_pts[1, 1])
    assert np.isnan(out_pts[3, 1])

    # 6. Scalar (0-D) x_new on 1D and 2D y (both in-bounds and OOB)
    x_s = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    y_1d_s = np.array([0.0, 10.0, 20.0, 30.0, 40.0])
    y_2d_s = np.stack([y_1d_s, y_1d_s + 5.0])
    scalar_kinds: tuple[_InterpKind, ...] = ("linear", "nearest", "previous", "cubic")
    for k in scalar_kinds:
        for q in (1.5, -1.0, 5.0):
            r1 = _interp1d(x_s, y_1d_s, q, kind=k, bounds_error=False, fill_value=-3.0)
            ref1 = scipy.interpolate.interp1d(x_s, y_1d_s, kind=k, bounds_error=False, fill_value=-3.0)(q)
            assert np.allclose(r1, ref1)

            r2 = _interp1d(x_s, y_2d_s, q, axis=-1, kind=k, bounds_error=False, fill_value=-3.0)
            ref2 = scipy.interpolate.interp1d(x_s, y_2d_s, axis=-1, kind=k, bounds_error=False, fill_value=-3.0)(q)
            assert r2.shape == ref2.shape
            assert np.allclose(r2, ref2)

    # 7. 2D tempo_frequencies with inf at index 0 produces finite results matching 1D (no NaN/warnings)
    f_t2d = librosa.tempo_frequencies(64, sr=22050)
    S_t2d = np.abs(rng.standard_normal((len(f_t2d), 8)))
    harms_t = [0.5, 1.0, 2.0, 3.0]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        got_t2d = librosa.interp_harmonics(S_t2d, freqs=f_t2d, harmonics=harms_t, axis=0)
    assert not np.isnan(got_t2d).any()
    for col in range(S_t2d.shape[1]):
        got_col = librosa.interp_harmonics(S_t2d[:, col], freqs=f_t2d, harmonics=harms_t, axis=0)
        assert np.allclose(got_t2d[:, :, col], got_col)

    # 8. Negative axes, ascending/descending/unsorted x, complex64, tuple fill, extrapolate, NaN in x_new
    y_c64 = (rng.standard_normal((2, 10, 3)) + 1j * rng.standard_normal((2, 10, 3))).astype(np.complex64)
    xq_edge = np.array([-1.5, 0.0, 2.5, np.nan, 11.5], dtype=np.float32)
    x_variants = [
        np.linspace(0.0, 10.0, 10, dtype=np.float32),
        np.linspace(10.0, 0.0, 10, dtype=np.float32),
        rng.permutation(10).astype(np.float32),
    ]
    edge_kinds: tuple[_InterpKind, ...] = ("linear", "nearest", "previous", "next", "quadratic")
    for x_var in x_variants:
        for k in edge_kinds:
            for fv in ((-1.5, 2.5), "extrapolate"):
                got_m2 = _interp1d(x_var, y_c64, xq_edge, axis=-2, kind=k, bounds_error=False, fill_value=fv)
                ref_m2 = scipy.interpolate.interp1d(x_var, y_c64, axis=-2, kind=k, bounds_error=False, fill_value=fv)(
                    xq_edge
                )
                assert got_m2.shape == ref_m2.shape
                assert np.allclose(got_m2, ref_m2, rtol=1e-4, atol=1e-4, equal_nan=True)

                got_m1 = _interp1d(
                    x_var, y_c64.swapaxes(-2, -1), xq_edge, axis=-1, kind=k, bounds_error=False, fill_value=fv
                )
                ref_m1 = scipy.interpolate.interp1d(
                    x_var, y_c64.swapaxes(-2, -1), axis=-1, kind=k, bounds_error=False, fill_value=fv
                )(xq_edge)
                assert got_m1.shape == ref_m1.shape
                assert np.allclose(got_m1, ref_m1, rtol=1e-4, atol=1e-4, equal_nan=True)


def test_internal_interp1d_validation_and_caller_parity(rng):
    x = np.linspace(0.0, 4.0, 5)
    y = np.arange(10.0).reshape(2, 5)

    # Empty x_new
    empty_res = _interp1d(x, y, np.array([]), axis=-1, kind="linear", fill_value=0.0)
    assert empty_res.shape == (2, 0)

    # n == 1 with extrapolate across linear/step kinds (previous=NaN below, next=NaN above)
    extrap_step_kinds: tuple[_InterpKind, ...] = ("linear", "nearest", "nearest-up", "zero", "previous", "next")
    for k in extrap_step_kinds:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            r1 = _interp1d([2.0], [7.0], [1.0, 2.0, 3.0], kind=k, fill_value="extrapolate")
        if k == "previous":
            assert np.allclose(r1, [np.nan, 7.0, 7.0], equal_nan=True)
        elif k == "next":
            assert np.allclose(r1, [7.0, 7.0, np.nan], equal_nan=True)
        else:
            assert np.allclose(r1, [7.0, 7.0, 7.0])
        if k != "linear":
            ref1 = scipy.interpolate.interp1d([2.0], [7.0], kind=k, fill_value="extrapolate")([1.0, 2.0, 3.0])
            assert np.allclose(r1, ref1, equal_nan=True)

    # Validation guards
    with pytest.raises(ParameterShapeError, match="1-dimensional"):
        _interp1d(np.ones((2, 2)), y, x)
    with pytest.raises(ParameterValueError, match="at least 1 element"):
        _interp1d(np.array([]), np.empty((2, 0)), x)
    with pytest.raises(ParameterShapeError, match="at least 1 dimension"):
        _interp1d([0.0], 1.0, [0.0])
    with pytest.raises(ParameterShapeError, match="out of bounds"):
        _interp1d(x, y, x, axis=5)
    with pytest.raises(ParameterShapeError, match="does not match"):
        _interp1d(x, y, x, axis=0)
    with pytest.raises(ParameterValueError, match="Unsupported string fill_value"):
        _interp1d(x, y, x, bounds_error=False, fill_value="invalid")
    with pytest.raises(ParameterValueError, match="length 2"):
        _interp1d(x, y, x, bounds_error=False, fill_value=(1.0, 2.0, 3.0))

    # n_coords == 1 with 0-D scalar x_new
    r_n1_oob = _interp1d([2.0], [7.0], 1.0, kind="linear", bounds_error=False, fill_value=-1.0)
    assert r_n1_oob.shape == () and np.isclose(r_n1_oob, -1.0)
    r_n1_ext = _interp1d([2.0], [7.0], 3.0, kind="linear", fill_value="extrapolate")
    assert r_n1_ext.shape == () and np.isclose(r_n1_ext, 7.0)

    # 1-D NumPy array fill_value with bounds_error=None (no warning/comparison issue)
    arr_fill = np.array([100.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ParameterValueError, match="outside the interpolation range"):
            _interp1d(x, y[0], np.array([-1.0, 2.0]), axis=-1, bounds_error=None, fill_value=arr_fill)
        got_arr_in = _interp1d(x, y[0], np.array([1.0, 2.0]), axis=-1, bounds_error=None, fill_value=arr_fill)
        assert np.allclose(got_arr_in, y[0, [1, 2]])
        got_arr_oob = _interp1d(x, y[0], np.array([-1.0, 2.0, 5.0]), axis=-1, bounds_error=False, fill_value=arr_fill)
        assert np.allclose(got_arr_oob, [100.0, 2.0, 100.0])

    # Direct caller parity against scipy.interpolate.interp1d
    # 1. path_to_steps on descending DTW path with duplicate column indices
    path_desc = np.array([[5, 4], [4, 4], [3, 3], [2, 2], [2, 1], [1, 1], [0, 1], [0, 0]])
    frames_in = np.arange(path_desc[:, 1].min(), path_desc[:, 1].max() + 1)
    ref_steps = scipy.interpolate.interp1d(path_desc[:, 1], path_desc[:, 0], kind="linear")(frames_in)
    assert np.allclose(librosa.sequence.path_to_steps(path_desc), ref_steps)

    # 2. interp_broadcast multi-channel with fill_value & nearest/cubic
    x1 = rng.standard_normal((2, 16)).astype(np.float32)
    x2 = rng.standard_normal((2, 12)).astype(np.float32)
    p1 = np.linspace(0.0, 1.0, 16)
    p2 = np.linspace(0.2, 0.9, 12)
    broadcast_kinds: tuple[_InterpKind, ...] = ("nearest", "cubic")
    for k in broadcast_kinds:
        b1, b2 = librosa.util.interp_broadcast(
            x1=x1, x1_pos=p1, x2=x2, x2_pos=p2, axis=-1, kind=k, fill_value=-2.0, op=None
        )
        r_b1 = scipy.interpolate.interp1d(p1, x1, axis=-1, kind=k, bounds_error=False, fill_value=-2.0)(p1)
        r_b2 = scipy.interpolate.interp1d(p2, x2, axis=-1, kind=k, bounds_error=False, fill_value=-2.0)(p1)
        assert np.allclose(b1, r_b1, rtol=1e-5, atol=1e-5)
        assert np.allclose(b2, r_b2, rtol=1e-5, atol=1e-5)

    # 3. Transformf0 round-trip with inverted() and NaN gaps
    f0 = np.array([220.0, np.nan, 440.0, 330.0])
    tf = Transformf0(f0, sr=22050, hop_length=512)
    pts = np.array([[0.0, 2.0], [0.025, 2.0], [0.05, -1.5], [10.0, 1.0]])
    rt = tf.inverted().transform_non_affine(tf.transform_non_affine(pts))
    assert np.allclose(rt[[0, 2]], pts[[0, 2]])
    assert np.isnan(rt[1, 1]) and np.isnan(rt[3, 1])


def test_internal_interp1d_scipy_parity_gaps(rng):
    # 1. kind="zero" on float32 preserves float32 (fixing SciPy's float64 spline upcast)
    x_f32 = np.linspace(0.0, 4.0, 5, dtype=np.float32)
    y_f32 = np.arange(5, dtype=np.float32)
    xq_f32 = np.array([-0.5, 0.0, 1.5, 4.0, 4.5], dtype=np.float32)
    got_zero = _interp1d(x_f32, y_f32, xq_f32, kind="zero", bounds_error=False, fill_value=-1.0)
    ref_zero = scipy.interpolate.interp1d(x_f32, y_f32, kind="zero", bounds_error=False, fill_value=-1.0)(xq_f32)
    assert got_zero.dtype == np.float32
    assert np.allclose(got_zero, ref_zero)

    # 2. Non-uniform grid extrapolation across all linear/step/spline modes
    x_nu = np.array([0.0, 0.25, 1.5, 4.0, 10.0])
    y_nu = np.array([1.0, 2.0, 0.5, 3.0, -2.0])
    xq_nu = np.array([-2.0, -0.1, 0.0, 0.1, 1.0, 10.0, 12.5])
    nu_kinds: tuple[_InterpKind, ...] = (
        "linear",
        "nearest",
        "nearest-up",
        "zero",
        "previous",
        "next",
        "quadratic",
        "cubic",
    )
    for k in nu_kinds:
        got_nu = _interp1d(x_nu, y_nu, xq_nu, kind=k, fill_value="extrapolate")
        ref_nu = scipy.interpolate.interp1d(x_nu, y_nu, kind=k, fill_value="extrapolate")(xq_nu)
        assert np.allclose(got_nu, ref_nu, equal_nan=True)

    # 3. 2-D x_new on 3-D y along axis=1 (tuple fill) and NaN in x_new for quadratic/cubic
    y_3d = rng.standard_normal((2, 5, 3))
    xq_2d = np.array([[-1.0, 0.5, 2.5], [1.5, 4.0, 5.5]])
    middle_kinds: tuple[_InterpKind, ...] = ("linear", "nearest", "cubic")
    for k in middle_kinds:
        got_3d = _interp1d(x_nu, y_3d, xq_2d, axis=1, kind=k, bounds_error=False, fill_value=(-10.0, 10.0))
        ref_3d = scipy.interpolate.interp1d(x_nu, y_3d, axis=1, kind=k, bounds_error=False, fill_value=(-10.0, 10.0))(
            xq_2d
        )
        assert got_3d.shape == ref_3d.shape
        assert np.allclose(got_3d, ref_3d)

    spline_kinds: tuple[_InterpKind, ...] = ("quadratic", "cubic")
    for k in spline_kinds:
        xq_sp_nan = np.array([0.5, np.nan, 5.0])
        got_sp_nan = _interp1d(x_nu, y_nu, xq_sp_nan, kind=k, bounds_error=False, fill_value=0.0)
        ref_sp_nan = scipy.interpolate.interp1d(x_nu, y_nu, kind=k, bounds_error=False, fill_value=0.0)(xq_sp_nan)
        assert np.allclose(got_sp_nan, ref_sp_nan, equal_nan=True)

    # 4. Integer source coords with float32 y and x_new preserve float32 consistently
    x_int = np.arange(5)
    xq_in = np.array([0.5, 1.5, 2.5], dtype=np.float32)
    int_kinds: tuple[_InterpKind, ...] = ("linear", "nearest", "cubic")
    for k in int_kinds:
        got_int = _interp1d(x_int, y_f32, xq_in, kind=k)
        ref_int = scipy.interpolate.interp1d(x_int, y_f32, kind=k)(xq_in)
        assert got_int.dtype == np.float32
        assert np.allclose(got_int, ref_int)

    # 5. bounds_error=True above x[-1] and deprecated copy=True passthrough
    with pytest.raises(ParameterValueError, match="outside the interpolation range"):
        _interp1d(x_f32, y_f32, np.array([4.5], dtype=np.float32), bounds_error=True)
    assert np.allclose(
        _interp1d(x_f32, y_f32, xq_f32, kind="linear", bounds_error=False, fill_value=0.0, copy=True),
        _interp1d(x_f32, y_f32, xq_f32, kind="linear", bounds_error=False, fill_value=0.0, copy=False),
    )

    # 6. Duplicate x parity across interior, triple, left-edge, and right-edge duplicates
    dup_cases = [
        (
            np.array([0.0, 1.0, 1.0, 2.0, 3.0]),
            np.array([10.0, 20.0, 30.0, 40.0, 50.0]),
            np.array([-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]),
        ),
        (
            np.array([0.0, 1.0, 1.0, 1.0, 2.0]),
            np.array([10.0, 20.0, 30.0, 40.0, 50.0]),
            np.array([0.0, 0.5, 1.0, 1.5, 2.0]),
        ),
        (
            np.array([1.0, 1.0, 2.0, 3.0]),
            np.array([10.0, 20.0, 30.0, 40.0]),
            np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]),
        ),
        (
            np.array([0.0, 1.0, 2.0, 2.0]),
            np.array([10.0, 20.0, 30.0, 40.0]),
            np.array([-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5]),
        ),
    ]
    step_dup_kinds: tuple[_InterpKind, ...] = ("nearest", "nearest-up", "previous", "next")
    for x_d, y_d, xq_d in dup_cases:
        for k in step_dup_kinds:
            for fv in (-1.0, "extrapolate"):
                got_d = _interp1d(x_d, y_d, xq_d, kind=k, bounds_error=False, fill_value=fv)
                ref_d = scipy.interpolate.interp1d(x_d, y_d, kind=k, bounds_error=False, fill_value=fv)(xq_d)
                assert np.allclose(got_d, ref_d, equal_nan=True)

        # Linear with numeric fill matches SciPy/np.interp across all duplicate cases
        got_lin = _interp1d(x_d, y_d, xq_d, kind="linear", bounds_error=False, fill_value=-1.0)
        ref_lin = scipy.interpolate.interp1d(x_d, y_d, kind="linear", bounds_error=False, fill_value=-1.0)(xq_d)
        assert np.allclose(got_lin, ref_lin, equal_nan=True)

    # Interior duplicates under extrapolate remain self-consistent with numeric fill in-bounds
    x_int_d, y_int_d, xq_int_d = dup_cases[0]
    in_bounds = (xq_int_d >= x_int_d[0]) & (xq_int_d <= x_int_d[-1])
    got_ext = _interp1d(x_int_d, y_int_d, xq_int_d, kind="linear", fill_value="extrapolate")
    got_num = _interp1d(x_int_d, y_int_d, xq_int_d, kind="linear", bounds_error=False, fill_value=-1.0)
    assert np.allclose(got_ext[in_bounds], got_num[in_bounds])


def test_interp_dtype_preservation():
    sr = 22050
    t_out = np.linspace(0.0, 0.05, 5)
    t_in = np.linspace(0.0, 0.05, 8)
    freqs_in = librosa.fft_frequencies(sr=sr, n_fft=16)
    freqs_out = freqs_in[::2]

    kinds: tuple[_InterpKind, ...] = ("linear", "nearest", "cubic")
    for dtype, expected in (
        (np.float32, np.float32),
        (np.float64, np.float64),
        (np.complex64, np.complex64),
        (np.complex128, np.complex128),
        (np.int32, np.float64),
    ):
        x = np.arange(len(freqs_in) * len(t_in), dtype=dtype).reshape(len(freqs_in), len(t_in))
        for k in kinds:
            assert librosa.interp_time(x, target_times=t_out, sr=sr, kind=k).dtype == expected
            assert librosa.interp_time(x, target_times=t_out, times=t_in, kind=k).dtype == expected
            assert librosa.interp_frequency(x, target_freqs=freqs_out, freqs=freqs_in, kind=k).dtype == expected


def test_interp_complex_duplicate_coords():
    # Duplicate source coordinates take the averaging path in _interp_slice,
    # which used np.bincount; bincount rejects complex weights, so complex
    # input raised a TypeError instead of interpolating.
    freqs = np.array([0.0, 100.0, 100.0, 200.0])
    target = np.array([[50.0, 150.0], [25.0, 175.0]])
    base = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0]])
    # The two rows at freq=100 average to [3, 4] and [5, 6] per column;
    # linear interpolation then gives [[1.5, 5.5], [0.75, 6.25]].
    expected = np.array([[1.5, 5.5], [0.75, 6.25]])
    for dtype in (np.float32, np.complex64, np.complex128):
        x = base.astype(dtype)
        if np.issubdtype(dtype, np.complexfloating):
            x = (base + base * 1j).astype(dtype)
            want = expected * (1 + 1j)
        else:
            want = expected
        with pytest.warns(UserWarning, match="not unique"):
            res = librosa.interp_frequency(x, target_freqs=target, freqs=freqs, axis=0)
        assert res.dtype == dtype
        assert np.allclose(res, want)


def test_interpolate_return_types():
    sr = 22050
    S32, _ = librosa.magphase(librosa.stft(np.ones(2048, dtype=np.float32), n_fft=512))
    S64 = S32.astype(np.float64)
    D64 = S64.astype(np.complex128)
    t32 = np.linspace(0, 0.05, 5, dtype=np.float32)
    t_in32 = np.linspace(0, 0.05, S32.shape[1], dtype=np.float32)
    freqs32 = librosa.fft_frequencies(sr=sr, n_fft=512).astype(np.float32)
    freqs64 = librosa.fft_frequencies(sr=sr, n_fft=512)
    arr_any: np.ndarray = S32

    it_imp32 = librosa.interp_time(S32, target_times=t32, sr=sr)
    it_imp_c64 = librosa.interp_time(S32.astype(np.complex64), target_times=t32, sr=sr)
    it_imp_ld = librosa.interp_time(S32.astype(np.longdouble), target_times=t32, sr=sr)
    it_imp_i32 = librosa.interp_time(S32.astype(np.int32), target_times=t32, sr=sr)
    it_exp32 = librosa.interp_time(S32, target_times=t32, times=t_in32)
    it_exp64 = librosa.interp_time(S64, target_times=t32, times=t_in32)
    it_exp_c128 = librosa.interp_time(D64, target_times=t32, times=t_in32)
    it_any = librosa.interp_time(arr_any, target_times=t32, times=t_in32)
    assert_type(it_imp32, npt.NDArray[np.float32])
    assert_type(it_imp_c64, npt.NDArray[np.complex64])
    assert_type(it_imp_ld, npt.NDArray[np.longdouble])
    assert_type(it_imp_i32, npt.NDArray[np.float64])
    assert_type(it_exp32, npt.NDArray[np.float32])
    assert_type(it_exp64, npt.NDArray[np.float64])
    assert_type(it_exp_c128, npt.NDArray[np.complex128])
    it_any_chk: np.ndarray = it_any
    assert it_any_chk.dtype == np.float32
    assert it_imp32.dtype == np.float32
    assert it_imp_c64.dtype == np.complex64
    assert it_imp_ld.dtype == np.longdouble
    assert it_imp_i32.dtype == np.float64
    assert it_exp32.dtype == np.float32
    assert it_exp64.dtype == np.float64

    if_32 = librosa.interp_frequency(S32, target_freqs=freqs32[:10], freqs=freqs32)
    if_64 = librosa.interp_frequency(S64, target_freqs=freqs64[:10], freqs=freqs64)
    if_c128 = librosa.interp_frequency(D64, target_freqs=freqs64[:10], freqs=freqs64)
    if_i32 = librosa.interp_frequency(S32.astype(np.int32), target_freqs=freqs32[:10], freqs=freqs32)
    if_any = librosa.interp_frequency(arr_any, target_freqs=freqs32[:10], freqs=freqs32)
    assert_type(if_32, npt.NDArray[np.float32])
    assert_type(if_64, npt.NDArray[np.float64])
    assert_type(if_c128, npt.NDArray[np.complex128])
    assert_type(if_i32, npt.NDArray[np.float64])
    if_any_chk: np.ndarray = if_any
    assert if_any_chk.dtype == np.float32
    assert if_32.dtype == np.float32
    assert if_64.dtype == np.float64
    assert if_c128.dtype == np.complex128
    assert if_i32.dtype == np.float64

    bad_it: npt.NDArray[np.float64] = it_imp32  # type: ignore[assignment]
    assert bad_it.dtype == np.float32
