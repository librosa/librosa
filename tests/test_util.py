#!/usr/bin/env python
# CREATED:2014-01-18 14:09:05 by Brian McFee <brm2132@columbia.edu>
# unit tests for util routines
from __future__ import annotations

import contextlib

# Disable cache
import os

with contextlib.suppress(KeyError):
    os.environ.pop("LIBROSA_CACHE_DIR")

import platform
import warnings
from typing import Any, assert_type

import numpy as np
import numpy.typing as npt
import pytest
import scipy.sparse

import librosa
from librosa._typing import _Array1D


@pytest.mark.parametrize("frame_length", [4, 8])
@pytest.mark.parametrize("hop_length", [2, 4])
@pytest.mark.parametrize("y", [np.arange(32)])
@pytest.mark.parametrize("axis", [0, -1])
def test_frame1d(frame_length, hop_length, axis, y):

    y_frame = librosa.util.frame(y, frame_length=frame_length, hop_length=hop_length, axis=axis)

    if axis == -1:
        y_frame = y_frame.T

    for i in range(y_frame.shape[0]):
        assert np.allclose(y_frame[i], y[i * hop_length : (i * hop_length + frame_length)])


@pytest.mark.parametrize("frame_length", [4, 8])
@pytest.mark.parametrize("hop_length", [2, 4])
@pytest.mark.parametrize(
    "y, axis",
    [
        (np.asfortranarray(np.vander(np.arange(16), 32)), -1),
        (np.ascontiguousarray(np.vander(np.arange(16), 32)), 0),
    ],
)
def test_frame2d(frame_length, hop_length, axis, y):

    y_frame = librosa.util.frame(y, frame_length=frame_length, hop_length=hop_length, axis=axis)

    if axis == -1:
        y_frame = y_frame.T
        y = y.T

    for i in range(y_frame.shape[0]):
        assert np.allclose(y_frame[i], y[i * hop_length : (i * hop_length + frame_length)])


def test_frame_0stride():
    x = np.arange(10)
    xpad = x[np.newaxis]

    xpad2 = np.atleast_2d(x)

    xf = librosa.util.frame(x, frame_length=3, hop_length=1)
    xfpad = librosa.util.frame(xpad, frame_length=3, hop_length=1)
    xfpad2 = librosa.util.frame(xpad2, frame_length=3, hop_length=1)

    assert np.allclose(xf, xfpad)
    assert np.allclose(xf, xfpad2)


@pytest.mark.parametrize("frame_length", [5, 10])
@pytest.mark.parametrize("hop_length", [1, 2])
@pytest.mark.parametrize("ndim", [2, 3, 4, 5])
def test_frame_highdim(frame_length, hop_length, ndim, rng):

    x = rng.standard_normal(size=tuple([20] * ndim))
    xf = librosa.util.frame(x, frame_length=frame_length, hop_length=hop_length)
    for i in range(x.shape[0]):
        xf0 = librosa.util.frame(x[i], frame_length=frame_length, hop_length=hop_length)

        assert np.allclose(xf[i], xf0)


@pytest.mark.parametrize(
    "in_shape,axis,out_shape",
    [
        ((20, 20, 20, 20), 0, (6, 10, 20, 20, 20)),
        ((20, 20, 20, 20), 1, (20, 6, 10, 20, 20)),
        ((20, 20, 20, 20), 2, (20, 20, 6, 10, 20)),
        ((20, 20, 20, 20), 3, (20, 20, 20, 6, 10)),
        ((20, 20, 20, 20), -1, (20, 20, 20, 10, 6)),
        ((20, 20, 20, 20), -2, (20, 20, 10, 6, 20)),
        ((20, 20, 20, 20), -3, (20, 10, 6, 20, 20)),
        ((20, 20, 20, 20), -4, (10, 6, 20, 20, 20)),
    ],
)
def test_frame_targetaxis(in_shape, axis, out_shape):
    x = np.empty(in_shape)
    xf = librosa.util.frame(x, frame_length=10, hop_length=2, axis=axis)
    assert xf.shape == out_shape


@pytest.mark.parametrize("axis", [0, -1])
@pytest.mark.parametrize("x", [np.arange(16)])
def test_frame_too_short(x, axis):
    with pytest.raises(librosa.ParameterShapeError):
        librosa.util.frame(x, frame_length=17, hop_length=1, axis=axis)


def test_frame_bad_hop():
    with pytest.raises(librosa.ParameterValueError):
        librosa.util.frame(np.arange(16), frame_length=4, hop_length=0)


@pytest.mark.parametrize("y", [np.ones((16,)), np.ones((16, 16))])
@pytest.mark.parametrize("m", [0, 10])
@pytest.mark.parametrize("axis", [0, -1])
@pytest.mark.parametrize("mode", ["constant", "edge", "reflect"])
def test_pad_center(y, m, axis, mode):

    n = m + y.shape[axis]
    y_out = librosa.util.pad_center(y, size=n, axis=axis, mode=mode)

    n_len = y.shape[axis]
    n_pad = int((n - n_len) / 2)

    eq_slice = [slice(None)] * y.ndim
    eq_slice[axis] = slice(n_pad, n_pad + n_len)

    assert np.allclose(y, y_out[tuple(eq_slice)])


@pytest.mark.parametrize("y", [np.ones((16,)), np.ones((16, 16))])
@pytest.mark.parametrize("n", [0, 10])
@pytest.mark.parametrize("axis", [0, -1])
@pytest.mark.parametrize("mode", ["constant", "edge", "reflect"])
def test_pad_center_fail(y, n, axis, mode):
    with pytest.raises(librosa.ParameterShapeError):
        librosa.util.pad_center(y, size=n, axis=axis, mode=mode)


@pytest.mark.parametrize("y", [np.ones((16,)), np.ones((16, 16))])
@pytest.mark.parametrize("m", [-5, 0, 5])
@pytest.mark.parametrize("axis", [0, -1])
def test_fix_length(y, m, axis):
    n = m + y.shape[axis]

    y_out = librosa.util.fix_length(y, size=n, axis=axis)

    eq_slice = [slice(None)] * y.ndim
    eq_slice[axis] = slice(y.shape[axis])

    if n > y.shape[axis]:
        assert np.allclose(y, y_out[tuple(eq_slice)])
    else:
        assert np.allclose(y[tuple(eq_slice)], y)


@pytest.mark.parametrize("frames", [np.arange(20, 100, step=15)])
@pytest.mark.parametrize("x_min", [0, 20])
@pytest.mark.parametrize("x_max", [20, 70, 120])
@pytest.mark.parametrize("pad", [False, True])
def test_fix_frames(frames, x_min, x_max, pad):

    f_fix = librosa.util.fix_frames(frames, x_min=x_min, x_max=x_max, pad=pad)

    if x_min is not None:
        if pad:
            assert f_fix[0] == x_min
        assert np.all(f_fix >= x_min)

    if x_max is not None:
        if pad:
            assert f_fix[-1] == x_max
        assert np.all(f_fix <= x_max)


@pytest.mark.parametrize("frames", [np.arange(-20, 100)])
@pytest.mark.parametrize("x_min", [None, 0, 20])
@pytest.mark.parametrize("x_max", [None, 0, 20])
@pytest.mark.parametrize("pad", [False, True])
def test_fix_frames_fail_negative(frames, x_min, x_max, pad):
    with pytest.raises(librosa.ParameterValueError):
        librosa.util.fix_frames(frames, x_min=x_min, x_max=x_max, pad=pad)


@pytest.mark.parametrize("norm", [np.inf, -np.inf, 0, 0.5, 1.0, 2.0, None])
@pytest.mark.parametrize(
    "ndims,axis",
    [(1, 0), (1, -1), (2, 0), (2, 1), (2, -1), (3, 0), (3, 1), (3, 2), (3, -1)],
)
def test_normalize(ndims, norm, axis, rng):
    X = rng.standard_normal(size=tuple([4] * ndims))
    X_norm = librosa.util.normalize(X, norm=norm, axis=axis)

    # Shape and dtype checks
    assert X_norm.dtype == X.dtype
    assert X_norm.shape == X.shape

    if norm is None:
        assert np.allclose(X, X_norm)
        return

    X_norm = np.abs(X_norm)

    if norm == np.inf:
        values = np.max(X_norm, axis=axis)
    elif norm == -np.inf:
        values = np.min(X_norm, axis=axis)
    elif norm == 0:
        # XXX: normalization here isn't quite right
        values = np.ones(1)

    else:
        values = np.sum(X_norm**norm, axis=axis) ** (1.0 / norm)

    assert np.allclose(values, np.ones_like(values))


@pytest.mark.parametrize("norm", ["inf", -0.5, -2])
@pytest.mark.parametrize("X", [np.ones((3, 3))])
def test_normalize_badnorm(X, norm):
    with pytest.raises(librosa.ParameterValueError):
        librosa.util.normalize(X, norm=norm)


@pytest.mark.parametrize("badval", [np.nan, np.inf, -np.inf])
def test_normalize_bad_input(badval):
    X = np.ones((3, 3))
    X[0] = badval
    with pytest.raises(librosa.ParameterValueError):
        librosa.util.normalize(X, norm=np.inf, axis=0)


@pytest.mark.parametrize("fill", [7, "foo"])
@pytest.mark.parametrize("X", [np.ones((2, 2))])
def test_normalize_badfill(X, fill):
    with pytest.raises(librosa.ParameterTypeError):
        librosa.util.normalize(X, fill=fill)


@pytest.mark.parametrize("x", [np.asarray([[0, 1, 2, 3]])])
@pytest.mark.parametrize(
    "threshold, result",
    [
        (None, [[0, 1, 1, 1]]),
        (1, [[0, 1, 1, 1]]),
        (2, [[0, 1, 1, 1]]),
        (3, [[0, 1, 2, 1]]),
        (4, [[0, 1, 2, 3]]),
    ],
)
def test_normalize_threshold(x, threshold, result):
    assert np.allclose(librosa.util.normalize(x, threshold=threshold), result)


@pytest.mark.parametrize("x", [np.asarray([[0, 1, 2, 3]])])
@pytest.mark.parametrize("threshold", [0, -1])
def test_normalize_threshold_fail(x, threshold):
    with pytest.raises(librosa.ParameterValueError):
        librosa.util.normalize(x, threshold=threshold)


def test_normalize_fill_l0():
    X = np.ones((2, 2))
    with pytest.raises(librosa.ParameterValueError):
        librosa.util.normalize(X, fill=True, norm=0)


@pytest.mark.parametrize("norm", [1, 2, np.inf])
@pytest.mark.parametrize("X", [np.zeros((3, 3))])
def test_normalize_fill_allaxes(X, norm):
    Xn = librosa.util.normalize(X, fill=True, axis=None, norm=norm)
    if norm is np.inf:
        assert np.allclose(Xn, 1)
    else:
        assert np.allclose(np.sum(Xn**norm) ** (1.0 / norm), 1)


@pytest.mark.parametrize("norm", [1, 2, np.inf])
@pytest.mark.parametrize("X", [np.zeros((3, 3))])
def test_normalize_nofill(X, norm):
    Xn = librosa.util.normalize(X, fill=False, norm=norm)
    assert np.allclose(Xn, 0)


@pytest.mark.parametrize("X", [np.asarray([[0.0, 1], [0, 1]])])
@pytest.mark.parametrize("norm,value", [(1, 0.5), (2, np.sqrt(2) / 2), (np.inf, 1)])
@pytest.mark.parametrize("threshold", [0.5, 2])
def test_normalize_fill(X, threshold, norm, value):
    Xn = librosa.util.normalize(X, fill=True, norm=norm, threshold=threshold)
    assert np.allclose(Xn, value)


@pytest.mark.parametrize("ndim", [1, 3])
@pytest.mark.parametrize("axis", [0, 1, -1])
@pytest.mark.parametrize("index", [False, True])
@pytest.mark.parametrize("value", [None, np.min, np.mean, np.max])
def test_axis_sort_badndim(ndim, axis, index, value):
    data = np.zeros([2] * ndim)
    with pytest.raises(librosa.ParameterShapeError):
        librosa.util.axis_sort(data, axis=axis, index=index, value=value)


@pytest.mark.parametrize("ndim", [2])
@pytest.mark.parametrize("axis", [0, 1, -1])
@pytest.mark.parametrize("index", [False, True])
@pytest.mark.parametrize("value", [None, np.min, np.mean, np.max])
def test_axis_sort(ndim, axis, index, value, rng):
    data = rng.standard_normal(size=tuple([10] * ndim))
    if index:
        Xsorted, idx = librosa.util.axis_sort(data, axis=axis, index=index, value=value)

        cmp_slice = [slice(None)] * ndim
        cmp_slice[axis] = idx

        assert np.allclose(data[tuple(cmp_slice)], Xsorted)

    else:
        Xsorted = librosa.util.axis_sort(data, axis=axis, index=index, value=value)

    compare_axis = np.mod(1 - axis, 2)

    if value is None:
        value = np.argmax

    sort_values = value(Xsorted, axis=compare_axis)

    assert np.allclose(sort_values, np.sort(sort_values))


@pytest.mark.parametrize(
    "int_from, int_to",
    [
        (np.asarray([[0, 2], [0, 4], [3, 6]]), np.zeros((0, 2), dtype=int)),
        (np.zeros((0, 2), dtype=int), np.asarray([[0, 2], [0, 4], [3, 6]])),
    ],
)
def test_match_intervals_empty(int_from, int_to):
    with pytest.raises(librosa.ParameterShapeError):
        librosa.util.match_intervals(int_from, int_to)


def test_match_intervals_strict_fail():
    int_from = np.asarray([[0, 3], [2, 4], [5, 7]])
    int_to = np.asarray([[0, 2], [0, 4]])
    with pytest.raises(librosa.ParameterValueError):
        librosa.util.match_intervals(int_from, int_to, strict=True)


@pytest.mark.parametrize("int_from", [np.asarray([[0, 3], [2, 4], [5, 7]])])
@pytest.mark.parametrize("int_to", [np.asarray([[0, 2], [0, 4], [3, 6]])])
@pytest.mark.parametrize("matches", [np.asarray([1, 1, 2])])
def test_match_intervals_strict(int_from, int_to, matches):

    test_matches = librosa.util.match_intervals(int_from, int_to, strict=True)
    assert np.array_equal(matches, test_matches)


@pytest.mark.parametrize("int_from", [np.asarray([[0, 3], [2, 4], [5, 7]])])
@pytest.mark.parametrize(
    "int_to,matches",
    [
        (np.asarray([[0, 2], [0, 4], [3, 6]]), np.asarray([1, 1, 2])),
        (np.asarray([[0, 2], [0, 4]]), np.asarray([1, 1, 1])),
    ],
)
def test_match_intervals_nonstrict(int_from, int_to, matches):
    test_matches = librosa.util.match_intervals(int_from, int_to, strict=False)
    assert np.array_equal(matches, test_matches)


def test_match_intervals_nonstrict_disjoint():
    targets = np.asarray([[20, 21], [2, 3], [8, 9]])
    queries = np.asarray([[0, 1], [6, 7], [10, 11], [18, 19], [25, 26]])
    matches = librosa.util.match_intervals(queries, targets, strict=False)
    np.testing.assert_array_equal(matches, [1, 2, 2, 0, 0])


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize(
    "targets,queries,expected",
    [
        (
            [[12, 16], [0, 3], [5, 10]],
            [[0, 2], [6, 9], [13, 15], [2, 8]],
            [1, 2, 0, 2],
        ),
        (
            [[2, 4], [0, 2], [4, 6]],
            [[0, 1], [2, 4], [3, 6]],
            [1, 0, 2],
        ),
        (
            [[0, 0], [0, 3], [3, 3], [5, 8], [9, 9]],
            [[1, 2], [5, 7], [5, 8]],
            [1, 3, 3],
        ),
        (
            [[2, 7]],
            [[2, 7], [3, 4], [2, 2], [7, 7]],
            [0, 0, 0, 0],
        ),
    ],
)
def test_match_intervals_nonoverlapping(dtype, strict, targets, queries, expected):
    """Keep original target indices when the target intervals do not overlap."""
    actual = librosa.util.match_intervals(
        np.asarray(queries, dtype=dtype), np.asarray(targets, dtype=dtype), strict=strict
    )
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == np.int32


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
@pytest.mark.parametrize("strict", [False, True])
def test_match_intervals_nonoverlapping_ties(dtype, strict):
    """Preserve existing matches when the highest Jaccard scores tie."""
    # Sorting by start must not change the existing result for equal best scores.
    targets = np.asarray([[2, 4], [0, 2]], dtype=dtype)
    queries = np.asarray([[1, 3], [2, 2], [0, 0], [4, 4]], dtype=dtype)
    actual = librosa.util.match_intervals(queries, targets, strict=strict)
    np.testing.assert_array_equal(actual, [0, 0, 1, 0])


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("gap", [0, 3])
def test_match_intervals_nonoverlapping_jaccard(dtype, strict, gap, rng):
    """Compare unique matches against an all-pairs Jaccard calculation."""
    widths = rng.integers(1, 8, size=32)
    starts = np.cumsum(np.r_[0, widths[:-1]]) + gap * np.arange(len(widths))
    targets = np.column_stack([starts, starts + widths]).astype(dtype)
    rng.shuffle(targets)
    query_starts = rng.integers(0, int(targets.max()), size=100)
    queries = np.column_stack([query_starts, query_starts + rng.integers(1, 20, 100)])

    intersection = np.maximum(
        0,
        np.minimum(queries[:, None, 1], targets[None, :, 1]) - np.maximum(queries[:, None, 0], targets[None, :, 0]),
    )
    union = np.maximum(queries[:, None, 1], targets[None, :, 1]) - np.minimum(queries[:, None, 0], targets[None, :, 0])
    scores = intersection / union
    sorted_scores = np.sort(scores, axis=1)
    unique = (sorted_scores[:, -1] > 0) & (sorted_scores[:, -1] > sorted_scores[:, -2])
    assert unique.any()
    expected = scores[unique].argmax(axis=1)
    actual = librosa.util.match_intervals(queries[unique].astype(dtype), targets, strict=strict)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("n", [1, 5, 20, 100])
@pytest.mark.parametrize("m", [1, 5, 20, 100])
def test_match_events(n, m, rng):

    ev1 = np.abs(rng.standard_normal(size=n))
    ev2 = np.abs(rng.standard_normal(size=m))

    match = librosa.util.match_events(ev1, ev2)

    for i in range(len(match)):
        values = np.asarray([np.abs(ev1[i] - e2) for e2 in ev2])
        assert not np.any(values < values[match[i]])


@pytest.mark.parametrize("ev1,ev2", [(np.array([]), np.arange(5)), (np.arange(5), np.array([]))])
def test_match_events_failempty(ev1, ev2):
    with pytest.raises(librosa.ParameterShapeError):
        librosa.util.match_events(ev1, ev2)


@pytest.mark.parametrize("events_from", [np.asarray([5, 15, 25])])
@pytest.mark.parametrize("events_to", [np.asarray([0, 10, 20, 30])])
@pytest.mark.parametrize("left,right,target", [(False, True, [10, 20, 30]), (True, False, [0, 10, 20])])
def test_match_events_onesided(events_from, events_to, left, right, target):

    events_from = np.asarray(events_from)
    events_to = np.asarray(events_to)
    match = librosa.util.match_events(events_from, events_to, left=left, right=right)

    assert np.allclose(target, events_to[match])


def test_match_events_twosided():
    events_from = np.asarray([5, 15, 25])
    events_to = np.asarray([5, 15, 25, 30])
    match = librosa.util.match_events(events_from, events_to, left=False, right=False)
    assert np.allclose(match, [0, 1, 2])


@pytest.mark.parametrize(
    "events_from,events_to,left,right",
    [
        ([40, 15, 25], [0, 10, 20, 30], False, True),  # right-sided fail
        ([-1, 15, 25], [0, 10, 20, 30], True, False),  # left-sided fail
        ([-1, 15, 25], [0, 10, 20, 30], False, False),  # two-sided fail
    ],
)
def test_match_events_onesided_fail(events_from, events_to, left, right):
    events_from = np.asarray(events_from)
    events_to = np.asarray(events_to)
    with pytest.raises(librosa.ParameterValueError):
        librosa.util.match_events(events_from, events_to, left=left, right=right)


@pytest.mark.parametrize("ndim, axis", [(n, m) for n in range(1, 5) for m in range(n)])
def test_localmax(ndim, axis, rng):

    data = rng.standard_normal(size=tuple([7] * ndim))
    lm = librosa.util.localmax(data, axis=axis)

    for hits in np.argwhere(lm):
        for offset in [-1, 1]:
            compare_idx = hits.copy()
            compare_idx[axis] += offset

            if compare_idx[axis] < 0:
                continue

            if compare_idx[axis] >= data.shape[axis]:
                continue

            if offset < 0:
                assert data[tuple(hits)] > data[tuple(compare_idx)]
            else:
                assert data[tuple(hits)] >= data[tuple(compare_idx)]


@pytest.mark.parametrize("ndim, axis", [(n, m) for n in range(1, 5) for m in range(n)])
def test_localmin(ndim, axis, rng):

    data = rng.standard_normal(size=tuple([7] * ndim))
    lm = librosa.util.localmin(data, axis=axis)

    for hits in np.argwhere(lm):
        for offset in [-1, 1]:
            compare_idx = hits.copy()
            compare_idx[axis] += offset

            if compare_idx[axis] < 0:
                continue

            if compare_idx[axis] >= data.shape[axis]:
                continue

            if offset < 0:
                assert data[tuple(hits)] < data[tuple(compare_idx)]
            else:
                assert data[tuple(hits)] <= data[tuple(compare_idx)]


@pytest.mark.parametrize("d", [1, 5, 10, 100])
@pytest.mark.parametrize("method", ["greedy", "dp_count", "dp_value"])
@pytest.mark.parametrize(
    "pre_max,post_max,pre_avg,post_avg,wait,delta",
    [
        (0, 1, 0, 1, 0, 0.05),  # Minimal boundary window & zero wait
        (1, 1, 1, 1, 1, 0.05),  # Standard symmetric small window
        (10, 10, 10, 10, 10, 0.05),  # Large window and large wait
        (0, 10, 1, 10, 1, 0.05),  # Asymmetric zero-pre window
        (10, 1, 10, 1, 1, 0.05),  # Asymmetric small-post window
        (1, 1, 1, 1, 1, 100.0),  # High delta (no peaks exceed threshold)
    ],
)
def test_peak_pick(d, pre_max, post_max, pre_avg, post_avg, delta, wait, method, rng):
    x = rng.standard_normal(size=d) ** 2

    peaks = librosa.util.peak_pick(
        x,
        pre_max=pre_max,
        post_max=post_max,
        pre_avg=pre_avg,
        post_avg=post_avg,
        delta=delta,
        wait=wait,
        sparse=True,
        method=method,
    )
    dpeaks = librosa.util.peak_pick(
        x,
        pre_max=pre_max,
        post_max=post_max,
        pre_avg=pre_avg,
        post_avg=post_avg,
        delta=delta,
        wait=wait,
        sparse=False,
        method=method,
    )

    for i in peaks:
        # Test 1: is it a peak in this window?
        s = i - pre_max
        if s < 0:
            s = 0
        t = i + post_max

        diff = x[i] - np.max(x[s:t])
        assert diff > 0 or np.isclose(diff, 0, rtol=1e-3, atol=1e-4)

        # Test 2: is it a big enough peak to count?
        s = i - pre_avg
        if s < 0:
            s = 0
        t = i + post_avg

        diff = x[i] - (delta + np.mean(x[s:t]))
        assert diff > 0 or np.isclose(diff, 0, rtol=1e-3, atol=1e-4)

    # Test 3: peak separation
    assert not np.any(np.diff(peaks) <= wait)

    # Test 4: check dense vs sparse
    assert np.allclose(np.flatnonzero(dpeaks), peaks)


@pytest.mark.parametrize("method", ["dp_count", "dp_value"])
def test_peak_pick_dp_long_float32(method):
    # The DP methods take window averages from a running sum over the whole
    # signal. A float32 sum loses precision as it grows, which used to move
    # peaks across the threshold on long signals.
    x = (np.random.default_rng(0).standard_normal(500_000) ** 2).astype(np.float32)
    kwargs: dict[str, Any] = dict(pre_max=1, post_max=1, pre_avg=4, post_avg=5, delta=0.07, wait=1)

    peaks = librosa.util.peak_pick(x, method=method, **kwargs)
    greedy = librosa.util.peak_pick(x, method="greedy", **kwargs)
    # With wait=0, the greedy method returns every frame that is a peak
    candidates = librosa.util.peak_pick(x, method="greedy", **{**kwargs, "wait": 0})

    assert np.all(np.isin(peaks, candidates))
    if method == "dp_count":
        # Picking the earliest peaks also maximizes their number
        assert len(peaks) == len(greedy)
    else:
        assert x[peaks].sum(dtype=np.float64) >= x[greedy].sum(dtype=np.float64)


@pytest.mark.parametrize(
    "pre_max,post_max,pre_avg,post_avg,delta,wait",
    [
        (-1, 1, 1, 1, 0.05, 1),  # negative pre-max
        (1, -1, 1, 1, 0.05, 1),  # negative post-max
        (1, 0, 1, 1, 0.05, 1),  # 0 post-max
        (1, 1, -1, 1, 0.05, 1),  # negative pre-avg
        (1, 1, 1, -1, 0.05, 1),  # negative post-avg
        (1, 1, 1, 0, 0.05, 1),  # zero post-avg
        (1, 1, 1, 1, -0.05, 1),  # negative delta
        (1, 1, 1, 1, 0.05, -1),  # negative wait
    ],
)
@pytest.mark.parametrize("d", [1, 5, 10, 100])
def test_peak_pick_fail(d, pre_max, post_max, pre_avg, post_avg, delta, wait, rng):
    x = rng.standard_normal(size=d) ** 2
    with pytest.raises(librosa.ParameterValueError):
        librosa.util.peak_pick(
            x,
            pre_max=pre_max,
            post_max=post_max,
            pre_avg=pre_avg,
            post_avg=post_avg,
            delta=delta,
            wait=wait,
        )


def test_peak_pick_badmethod():
    # suppress mypy type check here:
    with pytest.raises(librosa.ParameterValueError):
        librosa.util.peak_pick(
            np.zeros(100),
            pre_max=3,
            post_max=3,
            pre_avg=3,
            post_avg=3,
            delta=1,
            wait=1,
            method="foo",  # type: ignore
        )


@pytest.mark.parametrize("ndim", [3, 4])
def test_sparsify_rows_ndimfail(ndim):
    X = np.zeros([2] * ndim)
    with pytest.raises(librosa.ParameterShapeError):
        librosa.util.sparsify_rows(X)


@pytest.mark.parametrize("quantile", [1.0, -1, 2.0])
@pytest.mark.parametrize("X", [np.ones((3, 3))])
def test_sparsify_rows_badquantile(X, quantile):
    with pytest.raises(librosa.ParameterValueError):
        librosa.util.sparsify_rows(X, quantile=quantile)


@pytest.mark.parametrize("dtype", [None, np.float32, np.float64])
@pytest.mark.parametrize("ref_dtype", [np.float32, np.float64])
def test_sparsify_rows_dtype(dtype, ref_dtype):
    x = np.ones(10, dtype=ref_dtype)
    xs = librosa.util.sparsify_rows(x, dtype=dtype)

    if dtype is None:
        assert xs.dtype == x.dtype
    else:
        assert xs.dtype == dtype


@pytest.mark.parametrize("ndim", [1, 2])
@pytest.mark.parametrize("d", [1, 5, 10, 100])
@pytest.mark.parametrize("q", [0.0, 0.01, 0.25, 0.5, 0.99])
def test_sparsify_rows(ndim, d, q, rng):
    X = rng.standard_normal(size=tuple([d] * ndim)) ** 4  # always ndarray as size is specified

    xs = librosa.util.sparsify_rows(X, quantile=q)
    assert isinstance(xs, scipy.sparse.sparray)
    assert not isinstance(xs, scipy.sparse.spmatrix)

    if ndim == 1:
        X = X.reshape((1, -1))

    assert np.allclose(xs.shape, X.shape)

    # And make sure that xs matches X on nonzeros
    xsd = xs.toarray()  # always ndarray now

    for i in range(xs.shape[0]):
        # Get column indices for row i using CSR internal structure
        # (1D sparse slicing is not supported for sparse arrays)
        row_start = xs.indptr[i]
        row_end = xs.indptr[i + 1]
        row_indices = xs.indices[row_start:row_end]
        assert np.allclose(xsd[i, row_indices], X[i, row_indices])

    # Compute row-wise magnitude marginals
    v_in = np.sum(np.abs(X), axis=-1)
    v_out = np.sum(np.abs(xsd), axis=-1)

    # Ensure that v_out retains 1-q fraction of v_in
    assert np.all(v_out >= (1.0 - q) * v_in)


@pytest.fixture(scope="module")
def search_files(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("audio_test")
    test_files = [
        "test1_22050.mp3",
        "test1_22050.wav",
        "test1_44100.wav",
        "test2_8000.wav",
    ]

    paths = []
    subdir = tmp_path / "data"
    subdir.mkdir(parents=True, exist_ok=True)
    for filename in test_files:
        file_path = subdir / filename
        file_path.touch()  # Creates empty file
        paths.append(str(file_path))

    return tmp_path, paths


@pytest.mark.parametrize("ext", [None, "wav", "WAV", ["wav"], ["WAV"]])
@pytest.mark.parametrize("case_sensitive", list({False} | {platform.system() != "Windows"}))
@pytest.mark.parametrize("limit", [None, 1, 2])
@pytest.mark.parametrize("offset", [0, 1, -1])
def test_find_files(search_files, ext, case_sensitive, limit, offset):

    searchdir, output = search_files

    files = librosa.util.find_files(
        searchdir,
        ext=ext,
        recurse=True,
        case_sensitive=case_sensitive,
        limit=limit,
        offset=offset,
    )

    targets = output
    if ext is not None:
        # If we're only seeking wavs, bump off the mp3 file
        targets = targets[1:]

    s1 = slice(offset, None)
    s2 = slice(limit)

    if case_sensitive and ext not in (None, "wav", ["wav"]):
        assert len(files) == 0
    else:
        assert set(files) == set(targets[s1][s2])


def test_find_files_nonrecurse(search_files):
    searchdir, _ = search_files
    files = librosa.util.find_files(searchdir, recurse=False)
    assert len(files) == 0


# fail if ext is not none, we're case-sensitive, and looking for WAV
@pytest.mark.parametrize("ext", ["WAV", ["WAV"]])
def test_find_files_case_sensitive(search_files, ext):
    searchdir, files = search_files
    files = librosa.util.find_files(searchdir, ext=ext, case_sensitive=True)
    # On windows, this test won't work
    if platform.system() != "Windows":
        assert len(files) == 0


@pytest.mark.parametrize("x_in", np.linspace(-2, 2, num=6))
@pytest.mark.parametrize("cast", [None, np.floor, np.ceil])
def test_valid_int(x_in, cast):

    z = librosa.util.valid_int(x_in, cast=cast)

    assert isinstance(z, int)
    if cast is None:
        assert z == int(np.floor(x_in))
    else:
        assert z == int(cast(x_in))


@pytest.mark.parametrize("x", np.linspace(-2, 2, num=3))
@pytest.mark.parametrize("cast", [7])
def test_valid_int_fail(x, cast):
    # Test with a non-callable cast operator
    with pytest.raises(librosa.ParameterTypeError):
        librosa.util.valid_int(x, cast=cast)


@pytest.mark.parametrize("x", [1, 64, np.int32(1), np.int64(64)])
def test_is_positive_int(x):
    assert librosa.util.is_positive_int(x) is True


@pytest.mark.parametrize("x", [None, 0, -1, 1.1, np.float64(1.2), -np.inf, np.finfo(float).eps])
def test_is_positive_int_fail(x):
    assert librosa.util.is_positive_int(x) is False


@pytest.mark.parametrize(
    "ivals",
    [
        np.asarray([[0, 1], [1, 2]]),
        np.asarray([[0, 0], [1, 1]]),
        np.asarray([[0, 2], [1, 2]]),
    ],
)
def test_valid_intervals(ivals):
    librosa.util.valid_intervals(ivals)


@pytest.mark.parametrize(
    "ivals",
    [
        np.asarray([]),
        np.arange(2),
        np.ones((2, 2, 2)),
        np.ones((2, 3)),
    ],  # ndim=0  # ndim=1  # ndim=3
)  # ndim=2, shape[1] != 2
def test_valid_intervals_badshape(ivals):
    #   fail if ndim != 2 or shape[1] != 2
    with pytest.raises(librosa.ParameterShapeError):
        librosa.util.valid_intervals(ivals)


@pytest.mark.parametrize("intval", [np.asarray([[0, 1], [2, 1]])])
def test_valid_intervals_fail(intval):
    # Test for issue #712: intervals must have non-negative duration
    with pytest.raises(librosa.ParameterValueError):
        librosa.util.valid_intervals(intval)


def test_warning_deprecated():
    @librosa.util.decorators.deprecated(version="old_version", version_removed="new_version")
    def __placeholder():
        return True

    with pytest.warns(FutureWarning, match="Deprecated"):
        x = __placeholder()

        # Make sure we still get the right value
        assert x is True


def test_warning_moved():
    @librosa.util.decorators.moved(moved_from="from", version="old_version", version_removed="new_version")
    def __placeholder():
        return True

    with warnings.catch_warnings(record=True) as out:
        x = __placeholder()

        # Make sure we still get the right value
        assert x is True

        # And that the warning triggered
        assert len(out) > 0

        # And that the category is correct
        assert out[0].category is FutureWarning

        # And that it says the right thing (roughly)
        assert "moved" in str(out[0].message).lower()


def test_warning_future_default():
    @librosa.util.decorators.future_default(param_name="foo", old_default=1, new_default=2, version="1.0")
    def __placeholder(foo=1):
        return foo**2

    with warnings.catch_warnings(record=True) as out:
        v1 = __placeholder()
        v2 = __placeholder(foo=1)
        v3 = __placeholder(foo=2)

        assert v1 == 1
        assert v2 == 1
        assert v3 == 4

        # And that the warning triggered for the default case
        assert len(out) > 0

        # And that the category is correct
        assert out[0].category is FutureWarning

        # And that it says the right thing (roughly)
        assert "default" in str(out[0].message).lower()


def test_warning_rename_kw_pass():

    ov = librosa.util.Deprecated()
    nv = 23

    with warnings.catch_warnings(record=True) as out:
        v = librosa.util.rename_kw(
            old_name="old",
            old_value=ov,
            new_name="new",
            new_value=nv,
            version_deprecated="0",
            version_removed="1",
        )

        assert v == nv

        # Make sure no warning triggered
        assert len(out) == 0


def test_warning_rename_kw_fail():

    ov = 27
    nv = 23

    with pytest.warns(FutureWarning, match="renamed"):
        v = librosa.util.rename_kw(
            old_name="old",
            old_value=ov,
            new_name="new",
            new_value=nv,
            version_deprecated="0",
            version_removed="1",
        )

        assert v == ov


@pytest.mark.parametrize("idx", [np.arange(10, 90, 10), np.arange(10, 90, 15)])
@pytest.mark.parametrize("idx_min", [None, 5, 15])
@pytest.mark.parametrize("idx_max", [None, 85, 100])
@pytest.mark.parametrize("step", [None, 2])
@pytest.mark.parametrize("pad", [False, True])
def test_index_to_slice(idx, idx_min, idx_max, step, pad):

    slices = librosa.util.index_to_slice(idx, idx_min=idx_min, idx_max=idx_max, step=step, pad=pad)

    if pad:
        if idx_min is not None:
            assert slices[0].start == idx_min
            if idx.min() != idx_min:
                slices = slices[1:]
        if idx_max is not None:
            assert slices[-1].stop == idx_max
            if idx.max() != idx_max:
                slices = slices[:-1]

    if idx_min is not None:
        idx = idx[idx >= idx_min]

    if idx_max is not None:
        idx = idx[idx <= idx_max]

    idx = np.unique(idx)
    assert len(slices) == len(idx) - 1

    for sl, start, stop in zip(slices, idx, idx[1:], strict=False):
        assert sl.start == start
        assert sl.stop == stop
        assert sl.step == step


@pytest.mark.parametrize("aggregate", [None, np.mean, np.sum])
@pytest.mark.parametrize("ndim,axis", [(1, 0), (1, -1), (2, 0), (2, 1), (2, -1), (3, 0), (3, 2), (3, -1)])
def test_sync(aggregate, ndim, axis: int):
    data = np.ones([6] * ndim, dtype=float)

    # Make some slices that don't fill the entire dimension
    slices = [slice(1, 3), slice(3, 4)]
    dsync = librosa.util.sync(data, slices, aggregate=aggregate, axis=axis)

    # Check the axis shapes
    assert dsync.shape[axis] == len(slices)

    s_test = list(dsync.shape)
    del s_test[axis]
    s_orig = list(data.shape)
    del s_orig[axis]
    assert s_test == s_orig

    # The first slice will sum to 2 and have mean 1
    idx: list[slice | int] = [slice(None)] * ndim
    idx[axis] = 0
    if aggregate is np.sum:
        assert np.allclose(dsync[tuple(idx)], 2)
    else:
        assert np.allclose(dsync[tuple(idx)], 1)

    # The second slice will sum to 1 and have mean 1
    idx[axis] = 1
    assert np.allclose(dsync[tuple(idx)], 1)


@pytest.mark.parametrize("aggregate", [np.mean, np.max])
def test_sync_slices(aggregate):
    x = np.arange(8, dtype=float)
    slices = [slice(0, 2), slice(2, 4), slice(4, 6), slice(6, 8)]
    xsync = librosa.util.sync(x, slices, aggregate=aggregate)
    if aggregate is np.mean:
        assert np.allclose(xsync, [0.5, 2.5, 4.5, 6.5])
    elif aggregate is np.max:
        assert np.allclose(xsync, [1, 3, 5, 7])
    else:
        raise AssertionError


@pytest.mark.parametrize("aggregate", [np.mean, np.max])
@pytest.mark.parametrize("atype", [list, np.asarray])
def test_sync_frames(aggregate, atype):
    x = np.arange(8, dtype=float)
    frames = atype([0, 2, 4, 6, 8])
    xsync = librosa.util.sync(x, frames, aggregate=aggregate)
    if aggregate is np.mean:
        assert np.allclose(xsync, [0.5, 2.5, 4.5, 6.5])
    elif aggregate is np.max:
        assert np.allclose(xsync, [1, 3, 5, 7])
    else:
        raise AssertionError


@pytest.mark.parametrize("atype", [list, np.asarray])
@pytest.mark.parametrize("pad", [False, True])
def test_sync_frames_pad(atype, pad):
    x = np.arange(8, dtype=float)
    frames = atype([2, 4, 6])
    xsync = librosa.util.sync(x, frames, pad=pad)
    if pad:
        assert np.allclose(xsync, [0.5, 2.5, 4.5, 6.5])
    else:
        assert np.allclose(xsync, [2.5, 4.5])


@pytest.mark.parametrize("data", [np.mod(np.arange(135), 5)])
@pytest.mark.parametrize("idx", [["foo", "bar"], [None], [slice(None), None]])
def test_sync_fail(data, idx):
    with pytest.raises(librosa.ParameterTypeError):
        librosa.util.sync(data, idx)


@pytest.mark.parametrize("power", [1, 2, 50, 100, np.inf])
@pytest.mark.parametrize("split_zeros", [False, True])
def test_softmask(power, split_zeros, rng):

    X = np.abs(rng.standard_normal(size=(10, 10)))
    X_ref = np.abs(rng.standard_normal(size=(10, 10)))

    # Zero out some rows
    X[3, :] = 0
    X_ref[3, :] = 0

    M = librosa.util.softmask(X, X_ref, power=power, split_zeros=split_zeros)

    assert np.all(0 <= M) and np.all(M <= 1)

    if split_zeros and np.isfinite(power):
        assert np.allclose(M[3, :], 0.5)
    else:
        assert not np.any(M[3, :]), M[3]


def test_softmask_int():
    X = 2 * np.ones((3, 3), dtype=np.int32)
    X_ref = np.vander(np.arange(3))

    M1 = librosa.util.softmask(X, X_ref, power=1)
    M2 = librosa.util.softmask(X_ref, X, power=1)

    assert np.allclose(M1 + M2, 1)


@pytest.mark.parametrize(
    "x,x_ref,power,split_zeros",
    [
        (-np.ones(3), np.ones(3), 1, False),
        (np.ones(3), -np.ones(3), 1, False),
        (np.ones(3), np.ones(4), 1, False),
        (np.ones(3), np.ones(3), 0, False),
        (np.ones(3), np.ones(3), -1, False),
    ],
)
def test_softmask_fail(x, x_ref, power, split_zeros):
    with pytest.raises(librosa.ParameterValueError):
        librosa.util.softmask(x, x_ref, power=power, split_zeros=split_zeros)


@pytest.mark.parametrize(
    "x,value",
    [
        (1, np.finfo(np.float32).tiny),
        (np.ones(3, dtype=int), np.finfo(np.float32).tiny),
        (np.ones(3, dtype=np.float32), np.finfo(np.float32).tiny),
        (1.0, np.finfo(np.float64).tiny),
        (np.ones(3, dtype=np.float64), np.finfo(np.float64).tiny),
        (1j, np.finfo(np.complex128).tiny),
        (np.ones(3, dtype=np.complex64), np.finfo(np.complex64).tiny),
        (np.ones(3, dtype=np.complex128), np.finfo(np.complex128).tiny),
    ],
)
def test_tiny(x, value):
    assert value == librosa.util.tiny(x)


def test_util_fill_off_diagonal_8_8():
    # Case 1: Square matrix (N=M)
    mut_x = np.ones((8, 8))
    librosa.util.fill_off_diagonal(mut_x, radius=0.25)

    gt_x = np.array(
        [
            [1, 1, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0, 0, 0, 0],
            [0, 0, 1, 1, 1, 0, 0, 0],
            [0, 0, 0, 1, 1, 1, 0, 0],
            [0, 0, 0, 0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0, 1, 1, 1],
            [0, 0, 0, 0, 0, 0, 1, 1],
        ]
    )

    assert np.array_equal(mut_x, gt_x)
    assert np.array_equal(mut_x, gt_x.T)


def test_util_fill_off_diagonal_8_12():
    # Case 2a: N!=M
    mut_x = np.ones((8, 12))
    librosa.util.fill_off_diagonal(mut_x, radius=0.25)

    gt_x = np.array(
        [
            [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
            [0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
            [0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
            [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0],
            [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0],
            [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
        ]
    )

    assert np.array_equal(mut_x, gt_x)

    # Case 2b: (N!=M).T
    mut_x = np.ones((8, 12)).T
    librosa.util.fill_off_diagonal(mut_x, radius=0.25)

    assert np.array_equal(mut_x, gt_x.T)


@pytest.mark.parametrize("dtype_A", [np.float32, np.float64])
@pytest.mark.parametrize("dtype_B", [np.float32, np.float64])
def test_nnls_vector(dtype_A, dtype_B, rng):

    # Make a random basis
    A = rng.standard_normal(size=(7, 5)).astype(dtype_A)

    # Make a random latent vector
    x = rng.standard_normal(size=A.shape[1]) ** 2

    B = A.dot(x).astype(dtype_B)

    x_rec = librosa.util.nnls(A, B)

    assert np.all(x_rec >= 0)
    assert np.sqrt(np.mean((B - A.dot(x_rec)) ** 2)) <= 1e-6


@pytest.mark.parametrize("dtype_A", [np.float32, np.float64])
@pytest.mark.parametrize("dtype_B", [np.float32, np.float64])
@pytest.mark.parametrize("x_size", [3, 10])
def test_nnls_matrix(dtype_A, dtype_B, x_size, rng):

    # Make a random basis
    A = rng.standard_normal(size=(5, 7)).astype(dtype_A)

    # Make a random latent matrix
    #   when x_size is 3, B is 7x3 (smaller than A)
    x = rng.standard_normal(size=(A.shape[1], x_size)) ** 2

    B = A.dot(x).astype(dtype_B)

    x_rec = librosa.util.nnls(A, B)

    assert np.all(x_rec >= 0)
    assert np.sqrt(np.mean((B - A.dot(x_rec)) ** 2)) <= 2e-4


@pytest.mark.parametrize("dtype_A", [np.float32, np.float64])
@pytest.mark.parametrize("dtype_B", [np.float32, np.float64])
@pytest.mark.parametrize("x_size", [16, 64, 128])
def test_nnls_multiblock(dtype_A, dtype_B, x_size, rng):

    # Make a random basis
    A = rng.standard_normal(size=(4, 192)).astype(dtype_A)

    # Make a random latent matrix
    #   when x_size is 3, B is 7x3 (smaller than A)
    x = rng.standard_normal(size=(A.shape[1], x_size)) ** 2

    B = A.dot(x).astype(dtype_B)

    x_rec = librosa.util.nnls(A, B)

    assert np.all(x_rec >= 0)
    assert np.sqrt(np.mean((B - A.dot(x_rec)) ** 2)) <= 2e-4


@pytest.fixture
def psig():

    # [[0, 1, 2, 3, 4]]
    # axis=1 or -1 ==> [-1.5, 1, 1, 1, -1.5]
    # axis=0 ==> [0, 0, 0, 0, 0]
    return np.arange(0, 5, dtype=float)[np.newaxis]


@pytest.mark.parametrize("edge_order", [1, 2])
@pytest.mark.parametrize("axis", [0, 1, -1])
def test_cyclic_gradient(psig, edge_order, axis):
    grad = librosa.util.cyclic_gradient(psig, edge_order=edge_order, axis=axis)

    assert grad.shape == psig.shape
    assert grad.dtype == psig.dtype

    # Check the values
    if axis == 0:
        assert np.allclose(grad, 0)
    else:
        assert np.allclose(grad, [-1.5, 1, 1, 1, -1.5])


def test_shear_dense():

    E = np.eye(3)

    E_shear = librosa.util.shear(E, factor=1, axis=0)
    assert np.allclose(E_shear, np.asarray([[1, 0, 0], [0, 0, 1], [0, 1, 0]]))

    E_shear = librosa.util.shear(E, factor=1, axis=1)
    assert np.allclose(E_shear, np.asarray([[1, 0, 0], [0, 0, 1], [0, 1, 0]]))

    E_shear = librosa.util.shear(E, factor=-1, axis=1)
    assert np.allclose(E_shear, np.asarray([[1, 1, 1], [0, 0, 0], [0, 0, 0]]))

    E_shear = librosa.util.shear(E, factor=-1, axis=0)
    assert np.allclose(E_shear, np.asarray([[1, 0, 0], [1, 0, 0], [1, 0, 0]]))


@pytest.mark.parametrize("fmt", ["csc", "csr", "lil", "dok"])
def test_shear_sparse(fmt):
    E = scipy.sparse.eye_array(3, format=fmt)

    E_shear = librosa.util.shear(E, factor=1, axis=0)
    assert scipy.sparse.issparse(E_shear)
    assert not isinstance(E_shear, scipy.sparse.spmatrix)
    assert isinstance(
        E_shear,
        (scipy.sparse.csc_array, scipy.sparse.csr_array, scipy.sparse.lil_array, scipy.sparse.dok_array),
    )
    assert E_shear.format == fmt
    assert np.allclose(E_shear.toarray(), np.asarray([[1, 0, 0], [0, 0, 1], [0, 1, 0]]))

    E_shear = librosa.util.shear(E, factor=1, axis=1)
    assert scipy.sparse.issparse(E_shear)
    assert not isinstance(E_shear, scipy.sparse.spmatrix)
    assert isinstance(
        E_shear,
        (scipy.sparse.csc_array, scipy.sparse.csr_array, scipy.sparse.lil_array, scipy.sparse.dok_array),
    )
    assert E_shear.format == fmt
    assert np.allclose(E_shear.toarray(), np.asarray([[1, 0, 0], [0, 0, 1], [0, 1, 0]]))

    E_shear = librosa.util.shear(E, factor=-1, axis=1)
    assert scipy.sparse.issparse(E_shear)
    assert not isinstance(E_shear, scipy.sparse.spmatrix)
    assert isinstance(
        E_shear,
        (scipy.sparse.csc_array, scipy.sparse.csr_array, scipy.sparse.lil_array, scipy.sparse.dok_array),
    )
    assert E_shear.format == fmt
    assert np.allclose(E_shear.toarray(), np.asarray([[1, 1, 1], [0, 0, 0], [0, 0, 0]]))

    E_shear = librosa.util.shear(E, factor=-1, axis=0)
    assert scipy.sparse.issparse(E_shear)
    assert not isinstance(E_shear, scipy.sparse.spmatrix)
    assert isinstance(
        E_shear,
        (scipy.sparse.csc_array, scipy.sparse.csr_array, scipy.sparse.lil_array, scipy.sparse.dok_array),
    )
    assert E_shear.format == fmt
    assert np.allclose(E_shear.toarray(), np.asarray([[1, 0, 0], [1, 0, 0], [1, 0, 0]]))


@pytest.mark.parametrize("fmt", ["csc", "csr", "lil", "dok"])
def test_shear_sparse_matrix_preserves_type(fmt):
    E = scipy.sparse.eye(3, format=fmt)  # NOTE: matrix constructor

    with pytest.warns(FutureWarning, match="spmatrix") as record:
        E_shear = librosa.util.shear(E, factor=1, axis=0)
    assert len(record) == 1
    assert scipy.sparse.issparse(E_shear)
    assert isinstance(E_shear, scipy.sparse.spmatrix)
    assert not isinstance(E_shear, scipy.sparse.sparray)
    assert E_shear.format == fmt  # type: ignore[attr-defined]
    assert np.allclose(E_shear.toarray(), np.asarray([[1, 0, 0], [0, 0, 1], [0, 1, 0]]))  # type: ignore[attr-defined]


def test_interp_broadcast_slinear_deprecated():
    x1 = np.array([1.0, 1.0, 1.0])
    x1_pos = np.array([0.0, 0.5, 1.0])
    x2 = np.array([5.0, 10.0])
    x2_pos = np.array([0.0, 1.0])

    with pytest.warns(FutureWarning, match="slinear") as record:
        res = librosa.util.interp_broadcast(x1=x1, x1_pos=x1_pos, x2=x2, x2_pos=x2_pos, kind="slinear", axis=0)
    assert len(record) == 1
    assert np.allclose(res, [5.0, 7.5, 10.0])


def test_shear_badfactor():
    with pytest.raises(librosa.ParameterTypeError):
        librosa.util.shear(np.eye(3), factor=None)  # type: ignore


def test_shear_sparse_1d_raises():
    x = scipy.sparse.coo_array([1, 0, 2])
    with pytest.raises(librosa.ParameterShapeError, match="Input must be 2D"):
        librosa.util.shear(x, factor=1, axis=0)


def test_stack_contig():
    x1 = np.ones(3)
    x2 = -np.ones(3)

    xs = librosa.util.stack([x1, x2], axis=0)

    assert xs.flags["F_CONTIGUOUS"]
    assert np.allclose(xs, [[1, 1, 1], [-1, -1, -1]])


def test_stack_fail_shape():
    x1 = np.ones(3)

    x2 = np.ones(2)
    with pytest.raises(librosa.ParameterShapeError):
        librosa.util.stack([x1, x2])


def test_stack_fail_empty():
    with pytest.raises(librosa.ParameterShapeError):
        librosa.util.stack([])


@pytest.mark.parametrize("axis", [0, 1, -1])
def test_stack_consistent(axis, rng):
    x = rng.standard_normal(size=(5, 10, 20))
    xs = librosa.util.stack([x, x], axis=axis)
    xsnp = np.stack([x, x], axis=axis)

    assert np.allclose(xs, xsnp)
    if axis != 0:
        assert xs.flags["C_CONTIGUOUS"]


@pytest.mark.network
@pytest.mark.parametrize(
    "key",
    [
        "trumpet",
        "brahms",
        "nutcracker",
        "choice",
        "drese",
        "drese2",
        "humpback",
        "libri1",
        "libri2",
        "libri3",
        "pistachio",
        "robin",
        "snare",
        "sweetwaltz",
        "fishin",
        "vibeace",
    ],
)
@pytest.mark.parametrize("hq", [False, True])
def test_example(key, hq):

    fn = librosa.example(key, hq=hq)
    assert os.path.exists(fn)


def test_example_url():
    url = librosa.example("trumpet", url=True)
    assert url.startswith(("https://", "http://"))


def test_example_fail():
    with pytest.raises(librosa.ParameterKeyError):
        librosa.example("no such track")


@pytest.mark.network
@pytest.mark.parametrize(
    "key",
    [
        "trumpet",
        "brahms",
        "nutcracker",
        "choice",
        "drese",
        "drese2",
        "humpback",
        "libri1",
        "libri2",
        "libri3",
        "pistachio",
        "robin",
        "snare",
        "sweetwaltz",
        "fishin",
        "vibeace",
    ],
)
def test_example_info(key):

    librosa.util.example_info(key)


def test_example_info_fail():
    with pytest.raises(librosa.ParameterKeyError):
        librosa.util.example_info("no such track")


def test_list_examples():
    librosa.util.list_examples()


@pytest.mark.parametrize(
    "dtype,target",
    [
        (np.float32, np.complex64),
        (np.float64, np.complex128),
        (np.int32, np.complex64),
        (np.complex128, np.complex128),
    ],
)
def test_dtype_r2c(dtype, target):
    inf_type = librosa.util.dtype_r2c(dtype)

    # better to do a bidirectional subtype test than strict equality here
    assert np.issubdtype(inf_type, target) and np.issubdtype(target, inf_type)


@pytest.mark.parametrize(
    "dtype,target",
    [
        (np.float32, np.float32),
        (np.complex64, np.float32),
        (np.int32, np.float32),
        (np.complex128, np.float64),
        (complex, float),
        (np.dtype(complex), np.float64),
    ],
)
def test_dtype_c2r(dtype, target):
    inf_type = librosa.util.dtype_c2r(dtype)

    # better to do a bidirectional subtype test than strict equality here
    assert np.issubdtype(inf_type, target) and np.issubdtype(target, inf_type)


def test_expand_to_badshape():
    x = np.arange(3)
    with pytest.raises(librosa.ParameterShapeError):
        librosa.util.expand_to(x, ndim=2, axes=[0, 1])


def test_expand_to_badndim():
    x = np.zeros((3, 3))
    with pytest.raises(librosa.ParameterShapeError):
        librosa.util.expand_to(x, ndim=1, axes=[0, 1])


@pytest.mark.parametrize("axes", [0, 1, -1, [0], [1], [-1]])
@pytest.mark.parametrize("ndim", [2, 3, 4])
def test_expand_to_1d(axes, ndim):
    x = np.arange(5)
    xout = librosa.util.expand_to(x, ndim=ndim, axes=axes)

    assert xout.ndim == ndim
    assert xout.size == x.size
    assert np.allclose(x, xout.squeeze())

    if not hasattr(axes, "__iter__"):
        axes = [axes]

    # Verify that remaining dimensions match
    assert np.array_equal(x.shape, xout.squeeze().shape)

    # Verify that we have 1s on expanded dims
    for i, ax in enumerate(axes):
        assert xout.shape[ax] == x.shape[i]


@pytest.mark.parametrize("axes", [[0, 1], [0, 2], [1, 2]])
@pytest.mark.parametrize("ndim", [3, 4])
def test_expand_to_2d(axes, ndim):
    x = np.multiply.outer(np.arange(4), np.arange(6))
    xout = librosa.util.expand_to(x, ndim=ndim, axes=axes)

    assert xout.ndim == ndim
    assert xout.size == x.size
    assert np.allclose(x, xout.squeeze())

    # Verify that remaining dimensions match
    assert np.array_equal(x.shape, xout.squeeze().shape)

    # Verify that we have 1s on expanded dims
    for i, ax in enumerate(axes):
        assert xout.shape[ax] == x.shape[i]


def test_count_unique():

    x = np.vander(np.arange(5))

    x0 = librosa.util.count_unique(x, axis=0)
    x1 = librosa.util.count_unique(x, axis=1)

    assert np.allclose(x0, [5, 5, 5, 5, 1])
    assert np.allclose(x1, [2, 1, 5, 5, 5])


def test_is_unique():

    x = np.vander(np.arange(5))

    x0 = librosa.util.is_unique(x, axis=0)
    x1 = librosa.util.is_unique(x, axis=1)

    assert np.allclose(x0, [True, True, True, True, False])
    assert np.allclose(x1, [False, False, True, True, True])


@pytest.mark.parametrize("x", [-2, 3, np.arange(-3, 3)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_abs2_real(x, dtype):
    x = dtype(x)
    p = librosa.util.abs2(x)
    assert np.allclose(p, x**2)


@pytest.mark.parametrize("x", [(2 - 2j), (3 + 0j), (0.5j) ** np.arange(6)])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_abs2_complex(x, dtype):
    x_cast: np.complexfloating[Any, Any] | np.ndarray = dtype(x)
    p = librosa.util.abs2(x_cast)
    assert np.allclose(p, np.abs(x_cast) ** 2)
    assert p.dtype == librosa.util.dtype_c2r(x_cast.dtype)


def test_abs2_int_dtype():
    x = np.arange(5, dtype=np.int16)
    y = librosa.util.abs2(x, dtype=None)
    assert x.dtype == y.dtype

    z = librosa.util.abs2(x, dtype=np.float32)
    assert z.dtype == np.float32


def test_abs2_complex_dtype():
    x = np.arange(5, dtype=np.complex64)
    y = librosa.util.abs2(x, dtype=None)
    assert np.isrealobj(y)
    # complex64 -> float32 by default
    assert y.dtype == np.float32

    z = librosa.util.abs2(x, dtype=np.float64)
    # force it to float64
    assert z.dtype == np.float64

    s64 = librosa.util.abs2(np.complex128(3 + 4j))
    assert np.isscalar(s64)
    assert isinstance(s64, np.float64)
    assert np.isclose(s64, 25.0)

    s64_py = librosa.util.abs2(3 + 4j)
    assert np.isscalar(s64_py)
    assert isinstance(s64_py, np.float64)
    assert np.isclose(s64_py, 25.0)

    s32 = librosa.util.abs2(np.complex64(3 + 4j))
    assert np.isscalar(s32)
    assert isinstance(s32, np.float32)
    assert np.isclose(s32, 25.0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("angles", [np.pi / 2, [np.pi / 2, -np.pi / 3]])
@pytest.mark.parametrize("mag", [None, 2])
def test_phasor(dtype, angles, mag):

    angles_cast: np.floating[Any] | np.ndarray = dtype(angles)
    z = np.exp(1j * angles_cast)
    if mag is not None:
        mag = dtype(mag)
        z *= mag

    z2 = librosa.util.phasor(angles_cast, mag=mag)

    assert np.allclose(z, z2)
    assert z2.dtype == librosa.util.dtype_r2c(dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("order", ["C", "F"])
def test_phasor_order(dtype, order):
    angles = np.linspace(-10, 10, 600, dtype=dtype).reshape((20, 30), order=order)
    z = librosa.util.phasor(angles)
    # STFT phases are Fortran-ordered, so the output should keep the input layout
    assert z.flags.f_contiguous == angles.flags.f_contiguous
    assert np.allclose(z, np.exp(1j * angles))

    # Non-contiguous input
    angles = angles[::2, ::-3]
    assert np.allclose(librosa.util.phasor(angles), np.exp(1j * angles))


@pytest.mark.network
@pytest.mark.parametrize("bib", [False, True])
def test_cite_released(bib):
    version = "0.10.1"
    doi = "https://doi.org/10.5281/zenodo.8252662"
    result = librosa.cite(version=version, bib=bib)
    if bib:
        assert "@misc{" == result[:6]
        assert doi in result
    else:
        assert doi == result


@pytest.mark.network
def test_cite_badversion():
    with pytest.raises(librosa.ParameterValueError):
        librosa.cite(version="-1.5")


@pytest.mark.network
@pytest.mark.parametrize("bib", [False, True])
def test_cite_unreleased(bib):
    with pytest.raises(librosa.ParameterValueError):
        librosa.cite("0.10.0.dev0", bib=bib)


def _setup_cite_cache(monkeypatch, tmp_path, *, cached=None, remote=None):
    """Create an isolated Pooch instance and mocked HTTPDownloader for cite() tests."""
    import msgpack
    import pooch
    import pooch.downloaders

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()

    for fname, payload in (cached or {}).items():
        data = payload if isinstance(payload, bytes) else msgpack.packb(payload)
        (cache_dir / fname).write_bytes(data)

    remote_bytes = {}
    for fname, payload in (remote or {}).items():
        if isinstance(payload, (bytes, BaseException)):
            remote_bytes[fname] = payload
        else:
            remote_bytes[fname] = msgpack.packb(payload)

    downloads = []

    class FakeHTTPDownloader:
        def __init__(self, progressbar=False, **_kwargs):
            pass

        def __call__(self, url, output_file, _pooch, check_only=False):
            if check_only:
                return True
            fname = url.rsplit("/", 1)[-1]
            downloads.append(fname)
            payload = remote_bytes[fname]
            if isinstance(payload, BaseException):
                raise payload
            if hasattr(output_file, "write"):
                output_file.write(payload)
            else:
                with open(output_file, "wb") as fdesc:
                    fdesc.write(payload)
            return None

    test_pooch = pooch.create(
        path=cache_dir,
        base_url="https://example.invalid/data/audio/",
        registry={"version_index.msgpack": None, "bib_index.msgpack": None},
    )
    monkeypatch.setattr(librosa.util.files, "__GOODBOY", test_pooch)
    monkeypatch.setattr(pooch, "HTTPDownloader", FakeHTTPDownloader)
    monkeypatch.setattr(pooch.downloaders, "HTTPDownloader", FakeHTTPDownloader)
    return cache_dir, downloads


def test_cite_missing_bib_entry(monkeypatch, tmp_path):
    _, downloads = _setup_cite_cache(
        monkeypatch,
        tmp_path,
        cached={"version_index.msgpack": {"0.10.0": "doi_val"}, "bib_index.msgpack": {}},
        remote={"bib_index.msgpack": {}},
    )
    with pytest.raises(librosa.ParameterValueError, match="No BibTeX entry found"):
        librosa.cite("0.10.0", bib=True)
    assert downloads == ["bib_index.msgpack"]


def test_cite_cache_hit_no_network(monkeypatch, tmp_path):
    _, downloads = _setup_cite_cache(
        monkeypatch,
        tmp_path,
        cached={
            "version_index.msgpack": {"0.10.1": "10.5281/zenodo.8252662"},
            "bib_index.msgpack": {"0.10.1": "@misc{cached}"},
        },
        remote={
            "version_index.msgpack": AssertionError("unexpected network call"),
            "bib_index.msgpack": AssertionError("unexpected network call"),
        },
    )
    assert librosa.cite("0.10.1") == "https://doi.org/10.5281/zenodo.8252662"
    assert librosa.cite("0.10.1", bib=True) == "@misc{cached}"
    assert downloads == []


def test_cite_stale_version_index_refreshes(monkeypatch, tmp_path):
    cache_dir, downloads = _setup_cite_cache(
        monkeypatch,
        tmp_path,
        cached={"version_index.msgpack": {"0.10.0": "10.5281/zenodo.1"}},
        remote={
            "version_index.msgpack": {
                "0.10.0": "10.5281/zenodo.1",
                "1.1.0": "10.5281/zenodo.2",
            }
        },
    )
    assert librosa.cite("1.1.0") == "https://doi.org/10.5281/zenodo.2"
    assert downloads == ["version_index.msgpack"]

    # Subsequent lookup hits the updated local cache without downloading again
    assert librosa.cite("1.1.0") == "https://doi.org/10.5281/zenodo.2"
    assert downloads == ["version_index.msgpack"]
    assert sorted(p.name for p in cache_dir.iterdir()) == ["version_index.msgpack"]


def test_cite_stale_bib_index_refreshes(monkeypatch, tmp_path):
    cache_dir, downloads = _setup_cite_cache(
        monkeypatch,
        tmp_path,
        cached={
            "version_index.msgpack": {"0.10.0": "10.5281/zenodo.1", "1.1.0": "10.5281/zenodo.2"},
            "bib_index.msgpack": {"0.10.0": "@misc{old}"},
        },
        remote={
            "bib_index.msgpack": {"0.10.0": "@misc{old}", "1.1.0": "@misc{new}"},
        },
    )
    assert librosa.cite("1.1.0", bib=True) == "@misc{new}"
    assert downloads == ["bib_index.msgpack"]

    # Subsequent lookup hits the updated local cache without downloading again
    assert librosa.cite("1.1.0", bib=True) == "@misc{new}"
    assert downloads == ["bib_index.msgpack"]
    assert sorted(p.name for p in cache_dir.iterdir()) == ["bib_index.msgpack", "version_index.msgpack"]


def test_cite_cold_cache_miss_no_double_download(monkeypatch, tmp_path):
    _, downloads = _setup_cite_cache(
        monkeypatch,
        tmp_path,
        cached={},
        remote={"version_index.msgpack": {"0.10.0": "10.5281/zenodo.1"}},
    )
    with pytest.raises(librosa.ParameterValueError, match="not found in the citation index"):
        librosa.cite("99.0.0")
    assert downloads == ["version_index.msgpack"]


@pytest.mark.parametrize("bib", [False, True])
def test_cite_dev_version_skips_network(monkeypatch, tmp_path, bib):
    _, downloads = _setup_cite_cache(
        monkeypatch,
        tmp_path,
        cached={},
        remote={"version_index.msgpack": AssertionError("unexpected network call")},
    )
    with pytest.raises(librosa.ParameterValueError, match="not yet released"):
        librosa.cite("1.2.0dev", bib=bib)
    assert downloads == []


def test_cite_refresh_network_error_preserves_cache(monkeypatch, tmp_path):
    cache_dir, downloads = _setup_cite_cache(
        monkeypatch,
        tmp_path,
        cached={"version_index.msgpack": {"0.10.0": "10.5281/zenodo.1"}},
        remote={"version_index.msgpack": ConnectionError("offline")},
    )
    with pytest.raises(ConnectionError, match="offline"):
        librosa.cite("1.1.0")
    assert downloads == ["version_index.msgpack"]

    # Existing cached copy must still be intact and usable offline
    assert librosa.cite("0.10.0") == "https://doi.org/10.5281/zenodo.1"
    assert downloads == ["version_index.msgpack"]
    assert sorted(p.name for p in cache_dir.iterdir()) == ["version_index.msgpack"]


@pytest.mark.parametrize("bad_payload", [b"\xc1", [1, 2, 3]])
def test_cite_refresh_corrupt_download_preserves_cache(monkeypatch, tmp_path, bad_payload):
    import msgpack

    cache_dir, downloads = _setup_cite_cache(
        monkeypatch,
        tmp_path,
        cached={"version_index.msgpack": {"0.10.0": "10.5281/zenodo.1"}},
        remote={"version_index.msgpack": bad_payload},
    )
    with pytest.raises((msgpack.ExtraData, msgpack.UnpackException, ValueError)):
        librosa.cite("1.1.0")
    assert downloads == ["version_index.msgpack"]

    # Existing cached copy must not have been overwritten
    assert librosa.cite("0.10.0") == "https://doi.org/10.5281/zenodo.1"
    assert downloads == ["version_index.msgpack"]
    assert sorted(p.name for p in cache_dir.iterdir()) == ["version_index.msgpack"]


@pytest.mark.parametrize("bad_local", [b"", b"\xc1", [1, 2, 3]])
def test_cite_corrupt_local_cache_self_heals(monkeypatch, tmp_path, bad_local):
    _, downloads = _setup_cite_cache(
        monkeypatch,
        tmp_path,
        cached={"version_index.msgpack": bad_local},
        remote={"version_index.msgpack": {"0.10.0": "10.5281/zenodo.1"}},
    )
    assert librosa.cite("0.10.0") == "https://doi.org/10.5281/zenodo.1"
    assert downloads == ["version_index.msgpack"]

    # Repaired cache should serve subsequent lookups without re-downloading
    assert librosa.cite("0.10.0") == "https://doi.org/10.5281/zenodo.1"
    assert downloads == ["version_index.msgpack"]


def test_cite_cold_cache_corrupt_download_no_retry(monkeypatch, tmp_path):
    cache_dir, downloads = _setup_cite_cache(
        monkeypatch,
        tmp_path,
        cached={},
        remote={"version_index.msgpack": [1, 2, 3]},
    )
    with pytest.raises(ValueError, match="Expected mapping"):
        librosa.cite("0.10.0")
    assert downloads == ["version_index.msgpack"]
    assert list(cache_dir.iterdir()) == []


def test_cite_refresh_miss_preserves_local_edits(monkeypatch, tmp_path):
    """A lookup for a nonexistent version must not clobber unpushed local index entries."""
    cache_dir, downloads = _setup_cite_cache(
        monkeypatch,
        tmp_path,
        cached={
            "version_index.msgpack": {
                "0.10.0": "10.5281/zenodo.1",
                "1.2.0": "10.5281/zenodo.unpushed",
            }
        },
        remote={"version_index.msgpack": {"0.10.0": "10.5281/zenodo.1"}},
    )
    with pytest.raises(librosa.ParameterValueError, match="not found in the citation index"):
        librosa.cite("-1.5")
    assert downloads == ["version_index.msgpack"]

    # Local unpushed entry must remain intact on disk with no leftover temp files
    assert librosa.cite("1.2.0") == "https://doi.org/10.5281/zenodo.unpushed"
    assert downloads == ["version_index.msgpack"]
    assert sorted(p.name for p in cache_dir.iterdir()) == ["version_index.msgpack"]


def test_cite_default_version(monkeypatch, tmp_path):
    _, downloads = _setup_cite_cache(
        monkeypatch,
        tmp_path,
        cached={"version_index.msgpack": {"1.1.0": "10.5281/zenodo.2"}},
    )
    monkeypatch.setattr(librosa.util.files, "librosa_version", "1.1.0")
    assert librosa.cite() == "https://doi.org/10.5281/zenodo.2"
    assert downloads == []


@pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="POSIX non-root permissions required for read-only directory test",
)
def test_cite_readonly_cache_dir_fallback(monkeypatch, tmp_path):
    cache_dir, downloads = _setup_cite_cache(
        monkeypatch,
        tmp_path,
        cached={"version_index.msgpack": {"0.10.0": "10.5281/zenodo.1"}},
        remote={
            "version_index.msgpack": {
                "0.10.0": "10.5281/zenodo.1",
                "1.1.0": "10.5281/zenodo.2",
            }
        },
    )
    cache_dir.chmod(0o555)
    try:
        assert librosa.cite("1.1.0") == "https://doi.org/10.5281/zenodo.2"
        assert downloads == ["version_index.msgpack"]
    finally:
        cache_dir.chmod(0o755)


@pytest.mark.parametrize("n_bytes", [1, 2, 4])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_buf_to_float(n_bytes, dtype):
    x = np.arange(-10, 10, dtype=f"<i{n_bytes:d}")
    x_float = librosa.util.buf_to_float(x, n_bytes=n_bytes, dtype=dtype)

    assert x_float.dtype == dtype
    assert np.allclose(x_float, x.astype(dtype) / (2 ** (n_bytes * 8 - 1)))


@pytest.fixture(scope="module")
def interp_arrays():
    x1 = np.array([1, 2, 4, 8, 16])
    x1_pos = np.linspace(0, 2, len(x1))
    x2 = np.array([32, 64, 128, 256, 1024])
    x2_pos = np.linspace(1, 3, len(x2))
    # expected result when we interp x2 on x1 and multiply them
    x2_on_x1 = np.array([0, 0, 128, 512, 2048])
    return x1, x1_pos, x2, x2_pos, x2_on_x1


def test_interp_broadcast_1d(interp_arrays):
    x1, x1_pos, x2, x2_pos, x2_on_x1 = interp_arrays

    result = librosa.util.interp_broadcast(
        x1=x1,
        x1_pos=x1_pos,
        x2=x2,
        x2_pos=x2_pos,
        axis=0,
    )

    assert np.allclose(result, x2_on_x1)


def test_interp_broadcast_2d(interp_arrays):
    x1, x1_pos, x2, x2_pos, x2_on_x1 = interp_arrays
    # stack two 1D arrays to create a 2D array
    x1 = np.column_stack([x1, x1])
    x2 = np.column_stack([x2, x2])

    result = librosa.util.interp_broadcast(
        x1=x1,
        x1_pos=x1_pos,
        x2=x2,
        x2_pos=x2_pos,
    )

    assert np.allclose(result, np.column_stack([x2_on_x1, x2_on_x1]))


def test_interp_broadcast_op(interp_arrays):
    # test that custom operators work
    x1, x1_pos, x2, x2_pos, _ = interp_arrays

    result = librosa.util.interp_broadcast(x1=x1, x1_pos=x1_pos, x2=x2, x2_pos=x2_pos, axis=0, op=np.add)

    y1, y2 = librosa.util.interp_broadcast(x1=x1, x1_pos=x1_pos, x2=x2, x2_pos=x2_pos, axis=0, op=None)

    assert np.allclose(result, np.add(y1, y2))


def test_interp_broadcast_missing_dims():
    # test with missing dims
    result = librosa.util.interp_broadcast(
        x1=np.zeros((9, 1)), x1_pos=np.arange(9), x2=np.zeros((5, 8, 1)), x2_pos=np.arange(8), axis=-2
    )
    assert result.shape == (5, 9, 1)


def test_interp_broadcast_compatible_shape():
    # test with unequal dims, if one dim is 1
    result = librosa.util.interp_broadcast(
        x1=np.zeros((2, 9, 10)), x1_pos=np.arange(9), x2=np.zeros((2, 8, 1)), x2_pos=np.arange(8), axis=-2
    )
    assert result.shape == (2, 9, 10)


def test_interp_broadcast_incompatible_shape():
    # test with unequal dims, neither dim is 1
    with pytest.raises(librosa.ParameterShapeError):
        librosa.util.interp_broadcast(
            x1=np.zeros((2, 9, 10)), x1_pos=np.arange(9), x2=np.zeros((2, 8, 11)), x2_pos=np.arange(8), axis=-2
        )


def test_interp_broadcast_axis_lower_bound():
    with pytest.raises(librosa.ParameterShapeError):
        librosa.util.interp_broadcast(
            x1=np.zeros((9, 1)),
            x1_pos=np.arange(9),
            x2=np.zeros((9, 1)),
            x2_pos=np.arange(9),
            axis=-3,
        )


def test_interp_broadcast_axis_upper_bound():
    with pytest.raises(librosa.ParameterShapeError):
        librosa.util.interp_broadcast(
            x1=np.zeros((9, 1)),
            x1_pos=np.arange(9),
            x2=np.zeros((9, 1)),
            x2_pos=np.arange(9),
            axis=2,
        )


def test_align_samples():
    """Test librosa.util.align_samples with various sampling rates and alignments."""
    # Target same as orig or target_sr is None
    assert librosa.util.align_samples(512, orig_sr=22050) == 512
    assert librosa.util.align_samples(512, orig_sr=22050, target_sr=22050) == 512

    # Integer multiples (e.g. 2:1 upsampling and 2:1 downsampling)
    assert librosa.util.align_samples(512, orig_sr=22050, target_sr=44100) == 1024
    assert librosa.util.align_samples(1024, orig_sr=44100, target_sr=22050) == 512
    assert librosa.util.align_samples(480, orig_sr=48000, target_sr=16000) == 160

    # Non-integer ratio returns None by default
    assert librosa.util.align_samples(512, orig_sr=48000, target_sr=22050) is None
    assert librosa.util.align_samples(512, orig_sr=48000, target_sr=22050, error=False) is None

    # Non-integer ratio with error=True raises ParameterError
    with pytest.raises(librosa.ParameterValueError, match=r"fractional sample count"):
        librosa.util.align_samples(512, orig_sr=48000, target_sr=22050, error=True)

    # Ratio producing less than 1 sample returns None or raises ParameterError
    assert librosa.util.align_samples(1, orig_sr=48000, target_sr=10) is None
    with pytest.raises(librosa.ParameterValueError, match=r"fractional sample count"):
        librosa.util.align_samples(1, orig_sr=48000, target_sr=10, error=True)

    # Validation errors
    with pytest.raises(librosa.ParameterValueError, match=r"n_samples"):
        librosa.util.align_samples(0, orig_sr=22050)
    with pytest.raises(librosa.ParameterValueError, match=r"n_samples"):
        librosa.util.align_samples(-512, orig_sr=22050)
    with pytest.raises(librosa.ParameterValueError, match=r"orig_sr"):
        librosa.util.align_samples(512, orig_sr=0)
    with pytest.raises(librosa.ParameterValueError, match=r"orig_sr"):
        librosa.util.align_samples(512, orig_sr=-22050)
    with pytest.raises(librosa.ParameterValueError, match=r"target_sr"):
        librosa.util.align_samples(512, orig_sr=22050, target_sr=-11025)


def test_util_return_types():
    s32 = np.array([[3.0, 1.0], [2.0, 4.0]], dtype=np.float32)
    sorted32 = librosa.util.axis_sort(s32)
    assert_type(sorted32, np.ndarray[tuple[int, int], np.dtype[np.float32]])
    assert sorted32.dtype == np.float32

    sorted32_idx, idx = librosa.util.axis_sort(s32, index=True)
    assert_type(sorted32_idx, np.ndarray[tuple[int, int], np.dtype[np.float32]])
    assert_type(idx, np.ndarray[tuple[int], np.dtype[np.int_]])
    assert sorted32_idx.dtype == np.float32
    assert idx.dtype == np.int_

    dyn_idx: bool = False
    sorted_dyn = librosa.util.axis_sort(s32, index=dyn_idx)
    assert_type(
        sorted_dyn,
        np.ndarray[tuple[int, int], np.dtype[np.float32]]
        | tuple[np.ndarray[tuple[int, int], np.dtype[np.float32]], np.ndarray[tuple[int], np.dtype[np.int_]]],
    )

    x32 = np.array([0.0, 1.0, 0.0, 2.0, 0.0], dtype=np.float32)
    pk_sparse = librosa.util.peak_pick(
        x32, pre_max=1, post_max=1, pre_avg=1, post_avg=1, delta=0.1, wait=0, sparse=True
    )
    assert_type(pk_sparse, npt.NDArray[np.int_])
    assert pk_sparse.dtype == np.int_

    pk_dense = librosa.util.peak_pick(
        x32, pre_max=1, post_max=1, pre_avg=1, post_avg=1, delta=0.1, wait=0, sparse=False
    )
    assert_type(pk_dense, npt.NDArray[np.bool])
    assert pk_dense.dtype == np.bool_

    dyn_sparse: bool = True
    pk_dyn = librosa.util.peak_pick(
        x32, pre_max=1, post_max=1, pre_avg=1, post_avg=1, delta=0.1, wait=0, sparse=dyn_sparse
    )
    assert_type(pk_dyn, np.ndarray)
    assert pk_dyn.dtype == np.int_

    t32 = librosa.util.tiny(x32)
    assert_type(t32, np.float32)
    assert isinstance(t32, np.float32)

    def _check_untyped(arr_any: np.ndarray) -> None:
        s_any = librosa.util.axis_sort(arr_any)
        assert_type(s_any, np.ndarray[tuple[int, int], np.dtype[Any]])
        assert s_any.dtype == arr_any.dtype

    _check_untyped(s32)

    bad_sorted: np.ndarray[tuple[int, int], np.dtype[np.float64]] = sorted32  # type: ignore[assignment]
    assert bad_sorted.dtype == np.float32


def test_util_phase2_return_types():
    f32 = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    c64 = np.array([1.0 + 2.0j, 3.0 + 4.0j, 5.0 + 6.0j, 7.0 + 8.0j], dtype=np.complex64)
    i32 = np.array([1, 2, 3, 4], dtype=np.int32)

    # Dtype-preserving shape/norm primitives
    assert_type(librosa.util.frame(f32, frame_length=2, hop_length=1), npt.NDArray[np.float32])
    assert_type(librosa.util.frame(c64, frame_length=2, hop_length=1), npt.NDArray[np.complex64])
    assert_type(librosa.util.frame(i32, frame_length=2, hop_length=1), npt.NDArray[np.int32])
    assert_type(librosa.util.pad_center(f32, size=6), npt.NDArray[np.float32])
    assert_type(librosa.util.pad_center(c64, size=6), npt.NDArray[np.complex64])
    assert_type(librosa.util.fix_length(f32, size=6), npt.NDArray[np.float32])
    assert_type(librosa.util.fix_length(i32, size=6), npt.NDArray[np.int32])
    assert_type(librosa.util.normalize(f32), npt.NDArray[np.float32])
    assert_type(librosa.util.normalize(c64), npt.NDArray[np.complex64])
    assert librosa.util.frame(f32, frame_length=2, hop_length=1).dtype == np.float32
    assert librosa.util.pad_center(c64, size=6).dtype == np.complex64
    assert librosa.util.fix_length(i32, size=6).dtype == np.int32
    assert librosa.util.normalize(f32).dtype == np.float32

    # buf_to_float
    b = np.array([0, 1], dtype=np.int16)
    bf_def = librosa.util.buf_to_float(b)
    bf_64 = librosa.util.buf_to_float(b, dtype=np.float64)
    bf_str = librosa.util.buf_to_float(b, dtype="float64")
    assert_type(bf_def, npt.NDArray[np.float32])
    assert_type(bf_64, npt.NDArray[np.float64])
    assert_type(bf_str, np.ndarray)
    assert bf_def.dtype == np.float32
    assert bf_64.dtype == np.float64
    assert bf_str.dtype == np.float64

    # dtype_r2c & dtype_c2r
    r2c_32 = librosa.util.dtype_r2c(f32.dtype)
    r2c_64 = librosa.util.dtype_r2c(np.float64)
    r2c_str = librosa.util.dtype_r2c("float32")
    assert_type(r2c_32, np.dtype[np.complex64])
    assert_type(r2c_64, np.dtype[np.complex128])
    assert_type(r2c_str, np.dtype[np.complexfloating])
    assert r2c_32 == np.complex64
    assert r2c_64 == np.complex128

    c2r_32 = librosa.util.dtype_c2r(c64.dtype)
    c2r_64 = librosa.util.dtype_c2r(np.float64)
    c2r_str = librosa.util.dtype_c2r("complex128")
    assert_type(c2r_32, np.dtype[np.float32])
    assert_type(c2r_64, np.dtype[np.float64])
    assert_type(c2r_str, np.dtype[np.floating])
    assert c2r_32 == np.float32
    assert c2r_64 == np.float64

    # tiny
    assert_type(librosa.util.tiny(1), np.float32)
    assert_type(librosa.util.tiny(1.0), np.float64)
    assert_type(librosa.util.tiny(np.float32(1.0)), np.float32)
    assert_type(librosa.util.tiny(np.complex64(1.0)), np.float32)
    assert_type(librosa.util.tiny(np.complex128(1.0)), np.float64)
    assert_type(librosa.util.tiny(i32), np.float32)
    assert_type(librosa.util.tiny(np.array([1.0], dtype=np.float64)), np.float64)
    assert isinstance(librosa.util.tiny(1), np.float32)
    assert isinstance(librosa.util.tiny(1.0), np.float64)
    assert isinstance(librosa.util.tiny(i32), np.float32)

    # abs2
    a2_f32 = librosa.util.abs2(f32)
    a2_c64 = librosa.util.abs2(c64)
    a2_c64_64 = librosa.util.abs2(c64, dtype=np.float64)
    a2_i32 = librosa.util.abs2(i32)
    a2_s_int = librosa.util.abs2(2)
    a2_s_flt = librosa.util.abs2(2.0)
    a2_s_f32 = librosa.util.abs2(np.float32(2.0))
    a2_s_c64 = librosa.util.abs2(np.complex64(1.0 + 2.0j))
    a2_s_cplx = librosa.util.abs2(1.0 + 2.0j)
    a2_s_cast = librosa.util.abs2(np.float32(2.0), dtype=np.float64)
    assert_type(a2_f32, npt.NDArray[np.float32])
    assert_type(a2_c64, npt.NDArray[np.float32])
    assert_type(a2_c64_64, npt.NDArray[np.float64])
    assert_type(a2_i32, npt.NDArray[np.int32])
    assert_type(a2_s_int, np.int_)
    assert_type(a2_s_flt, np.float64)
    assert_type(a2_s_f32, np.float32)
    assert_type(a2_s_c64, np.float32)
    assert_type(a2_s_cplx, np.float64)
    assert_type(a2_s_cast, np.float64)
    assert a2_c64.dtype == np.float32
    assert a2_c64_64.dtype == np.float64
    assert a2_i32.dtype == np.int32
    assert isinstance(a2_s_c64, np.float32)
    assert isinstance(a2_s_cplx, np.float64)

    # phasor (mag does not widen output dtype)
    ph_f32 = librosa.util.phasor(f32, mag=np.float64(2.0))
    ph_i32 = librosa.util.phasor(i32)
    ph_f64 = librosa.util.phasor(np.array([0.5], dtype=np.float64))
    ph_s_f32 = librosa.util.phasor(np.float32(0.5), mag=np.float64(2.0))
    ph_s_flt = librosa.util.phasor(0.5)
    ph_s_int = librosa.util.phasor(1)
    assert_type(ph_f32, npt.NDArray[np.complex64])
    assert_type(ph_i32, npt.NDArray[np.complex64])
    assert_type(ph_f64, npt.NDArray[np.complex128])
    assert_type(ph_s_f32, np.complex64)
    assert_type(ph_s_flt, np.complex128)
    assert_type(ph_s_int, np.complex64)
    assert ph_f32.dtype == np.complex64
    assert ph_i32.dtype == np.complex64
    assert ph_f64.dtype == np.complex128
    assert isinstance(ph_s_f32, np.complex64)

    # Negative checks
    frame_f32 = librosa.util.frame(f32, frame_length=2, hop_length=1)
    bad_frame: npt.NDArray[np.float64] = frame_f32  # type: ignore[assignment]
    bad_bf: npt.NDArray[np.float64] = bf_def  # type: ignore[assignment]
    bad_tiny: np.float64 = librosa.util.tiny(1)  # type: ignore[assignment]
    bad_abs2: npt.NDArray[np.float64] = a2_c64  # type: ignore[assignment]
    bad_phasor: npt.NDArray[np.complex128] = ph_f32  # type: ignore[assignment]
    bad_r2c: np.dtype[np.complex128] = r2c_32  # type: ignore[assignment]
    assert bad_frame.dtype == np.float32
    assert bad_bf.dtype == np.float32
    assert isinstance(bad_tiny, np.float32)
    assert bad_abs2.dtype == np.float32
    assert bad_phasor.dtype == np.complex64
    assert bad_r2c == np.complex64


def test_util_phase4_return_types():
    f32 = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    f64 = f32.astype(np.float64)
    i32 = np.array([1, 2, 3, 4], dtype=np.int32)
    arr_any: np.ndarray = np.ones((4, 4), dtype=np.float32)

    ex32 = librosa.util.expand_to(f32, ndim=3, axes=1)
    assert_type(ex32, npt.NDArray[np.float32])
    assert ex32.dtype == np.float32

    S32 = np.ones((4, 8), dtype=np.float32)
    S64 = S32.astype(np.float64)
    sy32 = librosa.util.sync(S32, [0, 4, 8])
    sy_any = librosa.util.sync(arr_any, [0, 2, 4])
    assert_type(sy32, npt.NDArray[np.float32])
    assert_type(sy_any, np.ndarray)
    assert sy32.dtype == np.float32

    sm32 = librosa.util.softmask(S32, S64, power=2)
    sm_inf = librosa.util.softmask(S32, S64, power=np.inf)
    assert_type(sm32, npt.NDArray[np.float32])
    assert_type(sm_inf, np.ndarray)
    assert sm32.dtype == np.float32
    assert sm_inf.dtype == np.bool_

    cg32 = librosa.util.cyclic_gradient(f32)
    cg_i32 = librosa.util.cyclic_gradient(i32)
    cg_any = librosa.util.cyclic_gradient(arr_any)
    assert_type(cg32, npt.NDArray[np.float32])
    assert_type(cg_i32, npt.NDArray[np.float64])
    cg_any_chk: np.ndarray = cg_any
    assert cg_any_chk.dtype == np.float32
    assert cg32.dtype == np.float32
    assert cg_i32.dtype == np.float64

    sh32 = librosa.util.shear(S32)
    assert_type(sh32, npt.NDArray[np.float32])
    assert sh32.dtype == np.float32

    st32 = librosa.util.stack([f32, f32])
    st_mix = librosa.util.stack([f32, f64])
    assert_type(st32, npt.NDArray[np.float32])
    assert_type(st_mix, np.ndarray)
    assert st32.dtype == np.float32
    assert st_mix.dtype == np.float64

    A32 = np.eye(4, dtype=np.float32)
    B64 = np.ones((4, 3), dtype=np.float64)
    nn32 = librosa.util.nnls(A32, B64)
    assert_type(nn32, npt.NDArray[np.float32])
    assert nn32.dtype == np.float32

    me = librosa.util.match_events(np.array([0, 7, 14]), np.array([0, 10, 20]))
    assert_type(me, _Array1D[np.int32])
    assert me.dtype == np.int32

    bad_sync: npt.NDArray[np.float64] = sy32  # type: ignore[assignment]
    bad_sm: npt.NDArray[np.float64] = sm32  # type: ignore[assignment]
    assert bad_sync.dtype == np.float32
    assert bad_sm.dtype == np.float32
