#!/usr/bin/env python
# CREATED:2013-03-11 18:14:30 by Brian McFee <brm2132@columbia.edu>
#  unit tests for librosa.beat

# Disable cache
import contextlib
import os

with contextlib.suppress(KeyError):
    os.environ.pop("LIBROSA_CACHE_DIR")

from contextlib import nullcontext as dnr
from typing import assert_type

import numpy as np
import numpy.typing as npt
import pytest
import scipy.stats

import librosa


@pytest.fixture(scope="module", params=[22050, 44100])
def ysr(request):
    # Generate a pulse train at 120BPM
    y = np.zeros(5 * request.param)
    y[:: request.param // 2] = 1
    return y, request.param


@pytest.mark.parametrize("tempo", [60, 160])
@pytest.mark.parametrize("sr", [22050, 16000])
@pytest.mark.parametrize("hop_length", [512, 1024])
@pytest.mark.parametrize("ac_size", [4, 8])
@pytest.mark.parametrize("aggregate", [None, np.mean])
@pytest.mark.parametrize("prior", [None, scipy.stats.uniform(60, 240)])
def test_tempo(tempo, sr, hop_length, ac_size, aggregate, prior):

    y = np.zeros(20 * sr)
    delay = librosa.time_to_samples(60.0 / tempo, sr=sr).item()
    y[::delay] = 1

    tempo_est = librosa.feature.tempo(
        y=y,
        sr=sr,
        hop_length=hop_length,
        ac_size=ac_size,
        aggregate=aggregate,
        prior=prior,
    )

    # Being within 5% for the stable frames is close enough
    if aggregate is None:
        win_size = int(ac_size * sr // hop_length)
        assert np.all(np.abs(tempo_est[win_size:-win_size] - tempo) <= 0.05 * tempo)
    else:
        assert np.abs(tempo_est - tempo) <= 0.05 * tempo, (tempo, tempo_est)


def test_beat_no_input():

    with pytest.raises(librosa.ParameterValueError):
        librosa.beat.beat_track(y=None, onset_envelope=None)


def test_beat_no_onsets():

    sr = 22050
    hop_length = 512
    duration = 30

    onsets = np.zeros(duration * sr // hop_length)

    # Sparse case
    tempo, beats = librosa.beat.beat_track(onset_envelope=onsets, sr=sr, hop_length=hop_length, sparse=True)

    assert np.allclose(tempo, 0)
    assert len(beats) == 0

    # Dense case
    tempo, beats = librosa.beat.beat_track(onset_envelope=onsets, sr=sr, hop_length=hop_length, sparse=False)

    assert np.allclose(tempo, 0)
    assert beats.shape == onsets.shape
    assert not np.any(beats)


@pytest.mark.parametrize("start_bpm", [40, 60, 117, 235])
@pytest.mark.parametrize("aggregate", [None, np.mean])
@pytest.mark.parametrize("onsets", [np.zeros(30 * 22050 // 512)])
@pytest.mark.parametrize("sr", [22050])
@pytest.mark.parametrize("hop_length", [512])
def test_tempo_no_onsets(start_bpm, aggregate, onsets, sr, hop_length):

    tempo = librosa.feature.tempo(
        onset_envelope=onsets,
        sr=sr,
        hop_length=hop_length,
        start_bpm=start_bpm,
        aggregate=aggregate,
    )
    # Depending on bin resolution, we might not be able to match exactly
    assert np.allclose(tempo, start_bpm, atol=1e0)


@pytest.fixture(scope="module")
def hop():
    return 512


@pytest.fixture(scope="module")
def oenv(ysr, hop):
    y, sr = ysr
    return librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)


@pytest.mark.parametrize("with_audio", [False, True])
@pytest.mark.parametrize("trim", [False, True])
@pytest.mark.parametrize("start_bpm", [60, 120, 240])
@pytest.mark.parametrize("bpm", [None, 150, 360])
@pytest.mark.parametrize("tightness", [1e2, 1e4])
@pytest.mark.parametrize("prior", [None, scipy.stats.uniform(60, 240)])
def test_beat(ysr, hop, oenv, with_audio, start_bpm, bpm, trim, tightness, prior):

    y, sr = ysr

    if with_audio:
        _y = y
        _ons = None
    else:
        _y = None
        _ons = oenv

    tempo, beats = librosa.beat.beat_track(
        y=_y,
        sr=sr,
        onset_envelope=_ons,
        hop_length=hop,
        start_bpm=start_bpm,
        tightness=tightness,
        trim=trim,
        bpm=bpm,
        prior=prior,
    )

    assert tempo >= 0

    if len(beats) > 0:
        assert beats.min() >= 0
        assert beats.max() <= len(oenv)


@pytest.mark.parametrize("trim", [False, True])
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("oenv", [-np.ones(200), -np.linspace(1, 2, 200)])
def test_beat_nonpositive_onsets(oenv, trim, sparse):
    # Every frame of the local score here lands at or below the trim threshold,
    # so the leading and trailing trim scans have no in-range frame to stop on.
    _tempo, beats = librosa.beat.beat_track(
        onset_envelope=oenv.astype(np.float32),
        sr=22050,
        hop_length=512,
        bpm=120.0,
        trim=trim,
        sparse=sparse,
    )

    if sparse:
        assert len(beats) == 0
    else:
        assert beats.shape == oenv.shape
        assert not np.any(beats)


@pytest.mark.parametrize("tightness", [-1, -0.5, 0])
def test_beat_bad_tightness(ysr, tightness):
    y, sr = ysr
    with pytest.raises(librosa.ParameterValueError):
        librosa.beat.beat_track(y=y, sr=sr, tightness=tightness)


@pytest.mark.parametrize("bpm", [-1, -0.5, 0])
def test_beat_bad_bpm(ysr, bpm):
    y, sr = ysr
    with pytest.raises(librosa.ParameterValueError):
        librosa.beat.beat_track(y=y, sr=sr, bpm=bpm)


@pytest.mark.parametrize("start_bpm", [-1, -0.5, 0])
def test_beat_bad_start_bpm(ysr, start_bpm):
    y, sr = ysr
    with pytest.raises(librosa.ParameterValueError):
        librosa.beat.beat_track(y=y, sr=sr, start_bpm=start_bpm)


@pytest.mark.parametrize("hop_length", [512, 1024])
@pytest.mark.parametrize(
    "units,ctx",
    [
        ("frames", dnr()),
        ("time", dnr()),
        ("samples", dnr()),
        ("bad units", pytest.raises(librosa.ParameterValueError)),
    ],
)
def test_beat_units(ysr, hop_length, units, ctx):

    y, sr = ysr
    with ctx:
        _, b2 = librosa.beat.beat_track(y=y, sr=sr, hop_length=hop_length, units=units)
        _tempo, b1 = librosa.beat.beat_track(y=y, sr=sr, hop_length=hop_length)
        t1 = librosa.frames_to_time(b1, sr=sr, hop_length=hop_length)

        if units == "time":
            t2 = b2
        elif units == "samples":
            t2 = librosa.samples_to_time(b2, sr=sr)
        elif units == "frames":
            t2 = librosa.frames_to_time(b2, sr=sr, hop_length=hop_length)
        else:
            raise AssertionError

        assert np.allclose(t1, t2)


def test_beat_sparse(ysr):
    y, sr = ysr
    _tempo, beats = librosa.beat.beat_track(y=y, sr=sr, sparse=True)
    _, beatsd = librosa.beat.beat_track(y=y, sr=sr, sparse=False)

    # Verify that frame indices correspond to detections
    assert np.all(beatsd[beats])
    assert not np.any(~beatsd[beats])


@pytest.mark.parametrize("hop_length", [256, 512])
@pytest.mark.parametrize("win_length", [192, 384])
@pytest.mark.parametrize("use_onset", [False, True])
@pytest.mark.parametrize(
    "tempo_min,tempo_max,ctx",
    [
        (30, 300, dnr()),
        (None, 240, dnr()),
        (60, None, dnr()),
        (120, 80, pytest.raises(librosa.ParameterValueError)),
    ],
)
@pytest.mark.parametrize("prior", [None, scipy.stats.lognorm(s=1, loc=np.log(120), scale=120)])
@pytest.mark.filterwarnings("ignore:n_fft=.*is too large")  # our test signal is short, but this is fine here
def test_plp(ysr, hop_length, win_length, tempo_min, tempo_max, use_onset, prior, ctx):

    y, sr = ysr
    oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)

    with ctx:
        if use_onset:
            pulse = librosa.beat.plp(
                y=y,
                sr=sr,
                onset_envelope=oenv,
                hop_length=hop_length,
                win_length=win_length,
                tempo_min=tempo_min,
                tempo_max=tempo_max,
                prior=prior,
            )
        else:
            pulse = librosa.beat.plp(
                y=y,
                sr=sr,
                hop_length=hop_length,
                win_length=win_length,
                tempo_min=tempo_min,
                tempo_max=tempo_max,
                prior=prior,
            )

        assert len(pulse) == len(oenv)

        assert np.all(pulse >= 0)
        assert np.all(pulse <= 1)


def test_tempo_tgin(ysr):
    # Test that tempo estimation tempogram input matches without
    y, sr = ysr
    # Use a non-standard win length
    ac_size = 5
    t1 = librosa.feature.tempo(y=y, sr=sr, ac_size=ac_size, aggregate=None)

    win_length = librosa.time_to_frames(ac_size, sr=sr).item()
    tg = librosa.feature.tempogram(y=y, sr=sr, win_length=win_length)
    t2 = librosa.feature.tempo(tg=tg, sr=sr, aggregate=None)

    assert np.allclose(t1, t2)


def test_beat_tracker_bad_bpm_shape():
    from librosa.beat import __beat_tracker

    with pytest.raises(librosa.ParameterShapeError, match="Invalid bpm shape"):
        __beat_tracker(np.ones(100), np.ones(5), 43.0, 100, True)


def test_last_beat_all_masked_no_warning():
    import warnings

    from librosa.beat import __last_beat

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        tail_1d = __last_beat(np.zeros(20))
        assert tail_1d == 19

        # Multichannel with one active peak row and one silent row
        scores = np.array([[0.0, 1.0, 0.0, 2.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]])
        tail_2d = __last_beat(scores)
        assert tail_2d.shape == (2,)
        assert tail_2d[0] == 3
        assert tail_2d[1] == 4

        tempo, beats = librosa.beat.beat_track(onset_envelope=np.zeros(100))
        assert np.all(tempo >= 0)
        assert beats.shape == (0,)


def test_beat_track_return_types():
    sr = 22050
    y32 = np.zeros(5 * sr, dtype=np.float32)
    y32[:: sr // 2] = 1.0

    # Default bpm=None, units="frames", sparse=True
    t0, b0 = librosa.beat.beat_track(y=y32, sr=sr)
    assert_type(t0, float | npt.NDArray[np.float64])
    assert_type(b0, npt.NDArray[np.int_])
    assert b0.dtype == np.int_

    # units="time", bpm=None
    t1, b1 = librosa.beat.beat_track(y=y32, sr=sr, units="time")
    assert_type(t1, float | npt.NDArray[np.float64])
    assert_type(b1, npt.NDArray[np.float64])
    assert b1.dtype == np.float64

    # sparse=False, bpm=None
    t2, b2 = librosa.beat.beat_track(y=y32, sr=sr, sparse=False)
    assert_type(t2, npt.NDArray[np.float64])
    assert_type(b2, npt.NDArray[np.bool])
    assert t2.dtype == np.float64
    assert b2.dtype == np.bool_

    # Explicit scalar and ndarray bpm preserve caller type
    t3, b3 = librosa.beat.beat_track(y=y32, sr=sr, bpm=120.0)
    assert_type(t3, float)
    assert_type(b3, npt.NDArray[np.int_])
    assert t3 == 120.0

    t4, b4 = librosa.beat.beat_track(y=y32, sr=sr, bpm=np.float32(120.0), units="time")
    assert_type(t4, np.float32)
    assert_type(b4, npt.NDArray[np.float64])
    assert isinstance(t4, np.float32)
    assert b4.dtype == np.float64

    y_2ch = np.stack([y32, y32])
    bpm_arr32 = np.array([120.0, 120.0], dtype=np.float32)
    t5, b5 = librosa.beat.beat_track(y=y_2ch, sr=sr, bpm=bpm_arr32, sparse=False)
    assert_type(t5, npt.NDArray[np.float32])
    assert_type(b5, npt.NDArray[np.bool])
    assert t5.dtype == np.float32
    assert b5.dtype == np.bool_

    # Dynamic sparse fallback
    dyn_sparse: bool = True
    t6, b6 = librosa.beat.beat_track(y=y32, sr=sr, sparse=dyn_sparse)
    assert_type(t6, float | np.floating | np.integer | np.ndarray)
    assert_type(b6, np.ndarray)
    assert b6.dtype == np.int_

    # Bidirectional negative checks
    bad_beats: npt.NDArray[np.float64] = b0  # type: ignore[assignment]
    bad_bpm: npt.NDArray[np.float64] = t5  # type: ignore[assignment]
    bad_bpm_scalar: np.float64 = t4  # type: ignore[assignment]
    assert bad_beats.dtype == np.int_
    assert bad_bpm.dtype == np.float32
    assert isinstance(bad_bpm_scalar, np.float32)
