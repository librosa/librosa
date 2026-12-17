#!/usr/bin/env python
# CREATED:2013-03-08 15:25:18 by Brian McFee <brm2132@columbia.edu>
#  unit tests for multi-channel functionality
#

# Disable cache
import contextlib
import os

with contextlib.suppress(KeyError):
    os.environ.pop("LIBROSA_CACHE_DIR")


import numpy as np
import pytest
import scipy.stats

import librosa


@pytest.fixture(scope="module")
def y_multi():
    sr = 44100
    duration = 5.0
    y1 = librosa.chirp(fmin=100, fmax=2000, sr=sr, duration=duration)
    y1 += librosa.clicks(sr=sr, times=np.arange(0, duration, 0.33), length=len(y1))
    y2 = librosa.chirp(fmin=50, fmax=1000, sr=sr, duration=duration)
    y2 += librosa.clicks(sr=sr, times=np.arange(0, duration, 0.5), length=len(y2))
    y = np.vstack([y1, y2])
    return y, sr


@pytest.fixture(scope="module")
def s_multi(y_multi):
    y, sr = y_multi
    return np.abs(librosa.stft(y)), sr


@pytest.fixture(scope="module")
def tfr_multi(y_multi):
    y, _sr = y_multi
    return librosa.reassigned_spectrogram(y, fill_nan=True)


@pytest.mark.parametrize("aggregate", [None, np.mean, np.sum])
@pytest.mark.parametrize(
    "ndim,axis",
    [
        (1, 0),
        (1, -1),
        (2, 0),
        (2, 1),
        (2, -1),
        (3, 0),
        (3, 2),
        (3, -1),
        (4, 0),
        (4, 3),
        (4, -1),
    ],
)
def test_sync_multi(aggregate, ndim: int, axis: int):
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


def test_stft_multi(y_multi):

    # Verify that a stereo STFT matches on
    # each channel individually
    y, _sr = y_multi

    D = librosa.stft(y)

    D0 = librosa.stft(y[0])
    D1 = librosa.stft(y[1])

    # Check each channel
    assert np.allclose(D[0], D0)
    assert np.allclose(D[1], D1)

    # Check that they're not both the same
    assert not np.allclose(D0, D1)


def test_onset_strength(y_multi):

    # Verify that a stereo spectral flux onset strength envelope matches on
    # each channel individually
    y, _sr = y_multi

    S = librosa.stft(y)

    D = librosa.onset.onset_strength(S=S)

    D0 = librosa.onset.onset_strength(S=S[0])
    D1 = librosa.onset.onset_strength(S=S[1])

    # Check each channel
    assert np.allclose(D[0], D0)
    assert np.allclose(D[1], D1)

    # Check that they're not both the same
    assert not np.allclose(D0, D1)


def test_tempogram(s_multi):

    # Verify that a stereo tempogram matches on
    # each channel individually
    S, sr = s_multi

    D = librosa.onset.onset_strength(S=S)
    t = librosa.feature.tempogram(y=None, sr=sr, onset_envelope=D, hop_length=512)

    D0 = librosa.onset.onset_strength(S=S[0])
    D1 = librosa.onset.onset_strength(S=S[1])
    t0 = librosa.feature.tempogram(y=None, sr=sr, onset_envelope=D0, hop_length=512)
    t1 = librosa.feature.tempogram(y=None, sr=sr, onset_envelope=D1, hop_length=512)

    # Check each channel
    assert np.allclose(t[0], t0)
    assert np.allclose(t[1], t1)

    # Check that they're not both the same
    assert not np.allclose(t0, t1)


def test_fourier_tempogram(s_multi):

    # Verify that a stereo fourier tempogram matches on
    # each channel individually
    S, sr = s_multi

    D = librosa.onset.onset_strength(S=S)
    t = librosa.feature.fourier_tempogram(sr=sr, onset_envelope=D)

    D0 = librosa.onset.onset_strength(S=S[0])
    D1 = librosa.onset.onset_strength(S=S[1])
    t0 = librosa.feature.fourier_tempogram(sr=sr, onset_envelope=D0)
    t1 = librosa.feature.fourier_tempogram(sr=sr, onset_envelope=D1)

    # Check each channel
    assert np.allclose(t[0], t0, atol=1e-6, rtol=1e-6)
    assert np.allclose(t[1], t1, atol=1e-6, rtol=1e-6)

    # Check that they're not both the same
    assert not np.allclose(t0, t1, atol=1e-6, rtol=1e-6)


def test_tempo_multi():

    sr = 22050
    tempi = [78, 128]

    y = np.zeros((2, 20 * sr))

    delay = [librosa.time_to_samples(60 / tempo, sr=sr).item() for tempo in tempi]
    y[0, :: delay[0]] = 1
    y[1, :: delay[1]] = 1

    t = librosa.feature.tempo(y=y, sr=sr, hop_length=512, ac_size=4, aggregate=np.mean, prior=None)

    t0 = librosa.feature.tempo(y=y[0], sr=sr, hop_length=512, ac_size=4, aggregate=np.mean, prior=None)

    t1 = librosa.feature.tempo(y=y[1], sr=sr, hop_length=512, ac_size=4, aggregate=np.mean, prior=None)

    # Check each channel
    assert np.allclose(t[0], t0)
    assert np.allclose(t[1], t1)

    # Check that they're not both the same
    assert not np.allclose(t0, t1)


@pytest.mark.parametrize("hop_length", [512])
@pytest.mark.parametrize("win_length", [384])
@pytest.mark.parametrize(
    "tempo_min,tempo_max",
    [
        (30, 300),
        (60, None),
    ],
)
@pytest.mark.parametrize("prior", [None, scipy.stats.lognorm(s=1, loc=np.log(120), scale=120)])
def test_plp_multi(s_multi, hop_length, win_length, tempo_min, tempo_max, prior):

    S, sr = s_multi
    D = librosa.onset.onset_strength(S=S, sr=sr, hop_length=hop_length)
    D0 = librosa.onset.onset_strength(S=S[0], sr=sr, hop_length=hop_length)
    D1 = librosa.onset.onset_strength(S=S[1], sr=sr, hop_length=hop_length)

    pulse = librosa.beat.plp(
        sr=sr,
        onset_envelope=D,
        hop_length=hop_length,
        win_length=win_length,
        tempo_min=tempo_min,
        tempo_max=tempo_max,
        prior=prior,
    )
    pulse0 = librosa.beat.plp(
        sr=sr,
        onset_envelope=D0,
        hop_length=hop_length,
        win_length=win_length,
        tempo_min=tempo_min,
        tempo_max=tempo_max,
        prior=prior,
    )
    pulse1 = librosa.beat.plp(
        sr=sr,
        onset_envelope=D1,
        hop_length=hop_length,
        win_length=win_length,
        tempo_min=tempo_min,
        tempo_max=tempo_max,
        prior=prior,
    )

    # Check each channel
    assert np.allclose(pulse[0], pulse0, atol=1e-6, rtol=1e-6)
    assert np.allclose(pulse[1], pulse1, atol=1e-6, rtol=1e-6)

    # Check that they're not both the same
    assert not np.allclose(pulse0, pulse1, atol=1e-6, rtol=1e-6)


def test_istft_multi(y_multi):

    # Verify that a stereo ISTFT matches on each channel
    y, _sr = y_multi

    # Assume the forward transform works properly in stereo
    D = librosa.stft(y)

    # Invert per channel
    y0m = librosa.istft(D[0])
    y1m = librosa.istft(D[1])

    # Invert both channels at once
    ys = librosa.istft(D)

    # Check each channel
    assert np.allclose(y0m, ys[0])
    assert np.allclose(y1m, ys[1])

    # Check that they're not both the same
    assert not np.allclose(ys[0], ys[1])


def test_griffinlim_multi(y_multi):
    y, _sr = y_multi

    # Compute the stft
    D = librosa.stft(y)

    # Run a couple of iterations of griffin-lim
    yout = librosa.griffinlim(np.abs(D), n_iter=2, length=y.shape[-1])

    # Check the lengths
    assert np.allclose(y.shape, yout.shape)


@pytest.mark.parametrize("scale", [False, True])
@pytest.mark.parametrize("res_type", ["polyphase"])
def test_cqt_multi(y_multi, scale, res_type):

    y, sr = y_multi

    # Assuming single-channel CQT is well behaved
    C0 = librosa.cqt(y=y[0], sr=sr, scale=scale, res_type=res_type)
    C1 = librosa.cqt(y=y[1], sr=sr, scale=scale, res_type=res_type)
    Call = librosa.cqt(y=y, sr=sr, scale=scale, res_type=res_type)

    # Check each channel
    assert np.allclose(C0, Call[0])
    assert np.allclose(C1, Call[1])

    # Verify that they're not all the same
    assert not np.allclose(Call[0], Call[1])


@pytest.mark.parametrize("scale", [False, True])
@pytest.mark.parametrize("res_type", ["polyphase"])
def test_hybrid_cqt_multi(y_multi, scale, res_type):

    y, sr = y_multi

    # Assuming single-channel CQT is well behaved
    with pytest.warns(FutureWarning, match=r"[Dd]eprecated"):
        C0 = librosa.hybrid_cqt(y=y[0], sr=sr, scale=scale, res_type=res_type)
        C1 = librosa.hybrid_cqt(y=y[1], sr=sr, scale=scale, res_type=res_type)
        Call = librosa.hybrid_cqt(y=y, sr=sr, scale=scale, res_type=res_type)

    # Check each channel
    assert np.allclose(C0, Call[0])
    assert np.allclose(C1, Call[1])

    # Verify that they're not all the same
    assert not np.allclose(Call[0], Call[1])


@pytest.mark.parametrize("scale", [False, True])
@pytest.mark.parametrize("length", [None, 22050])
def test_icqt_multi(y_multi, scale, length):

    y, sr = y_multi

    # Assuming the forward transform is well-behaved
    C = librosa.cqt(y=y, sr=sr, scale=scale)

    yboth = librosa.icqt(C, sr=sr, scale=scale, length=length)
    y0 = librosa.icqt(C[0], sr=sr, scale=scale, length=length)
    y1 = librosa.icqt(C[1], sr=sr, scale=scale, length=length)

    if length is not None:
        assert yboth.shape[-1] == length

    # Check each channel - slightly relaxed tolerance here
    assert np.allclose(yboth[0], y0, atol=1e-6), np.max(np.abs(yboth[0] - y0))
    assert np.allclose(yboth[1], y1, atol=1e-6), np.max(np.abs(yboth[1] - y1))

    # Check that they're not the same
    assert not np.allclose(yboth[0], yboth[1])


def test_griffinlim_cqt_multi(y_multi):
    y, sr = y_multi

    # Compute the stft
    C = librosa.cqt(y, sr=sr)

    # Run a couple of iterations of griffin-lim
    yout = librosa.griffinlim_cqt(np.abs(C), n_iter=2, length=y.shape[-1])

    # Check the lengths
    assert np.allclose(y.shape, yout.shape)


@pytest.mark.parametrize("scale", [False, True])
@pytest.mark.parametrize("length", [None, 22050])
def test_ivqt_multi(y_multi, scale, length):

    y, sr = y_multi

    V = librosa.vqt(y=y, sr=sr, scale=scale)

    yboth = librosa.ivqt(V, sr=sr, scale=scale, length=length)
    y0 = librosa.ivqt(V[0], sr=sr, scale=scale, length=length)
    y1 = librosa.ivqt(V[1], sr=sr, scale=scale, length=length)

    if length is not None:
        assert yboth.shape[-1] == length

    assert np.allclose(yboth[0], y0, atol=1e-6), np.max(np.abs(yboth[0] - y0))
    assert np.allclose(yboth[1], y1, atol=1e-6), np.max(np.abs(yboth[1] - y1))
    assert not np.allclose(yboth[0], yboth[1])


def test_griffinlim_vqt_multi(y_multi):
    y, sr = y_multi

    V = librosa.vqt(y, sr=sr)
    yout = librosa.griffinlim_vqt(np.abs(V), sr=sr, n_iter=2, length=y.shape[-1], rng=0)

    assert np.allclose(y.shape, yout.shape)
    assert np.all(np.isfinite(yout))
    assert not np.allclose(yout[0], yout[1])


def test_spectral_centroid_multi(s_multi):

    S, sr = s_multi

    freq = None

    # Assuming single-channel CQT is well behaved
    C0 = librosa.feature.spectral_centroid(sr=sr, freq=freq, S=S[0])
    C1 = librosa.feature.spectral_centroid(sr=sr, freq=freq, S=S[1])
    Call = librosa.feature.spectral_centroid(sr=sr, freq=freq, S=S)

    # Check each channel
    assert np.allclose(C0, Call[0])
    assert np.allclose(C1, Call[1])

    # Verify that they're not all the same
    assert not np.allclose(Call[0], Call[1])


def test_spectral_centroid_multi_variable(s_multi, rng):

    S, sr = s_multi

    freq = np.asarray(rng.standard_normal(size=S.shape))

    # compare each channel
    C0 = librosa.feature.spectral_centroid(sr=sr, freq=freq[0], S=S[0])
    C1 = librosa.feature.spectral_centroid(sr=sr, freq=freq[1], S=S[1])
    Call = librosa.feature.spectral_centroid(sr=sr, freq=freq, S=S)

    # Check each channel
    assert np.allclose(C0, Call[0])
    assert np.allclose(C1, Call[1])

    # Verify that they're not all the same
    assert not np.allclose(Call[0], Call[1])


def test_spectral_bandwidth_multi(s_multi):
    S, sr = s_multi

    freq = None

    # compare each channel
    C0 = librosa.feature.spectral_bandwidth(sr=sr, freq=freq, S=S[0])
    C1 = librosa.feature.spectral_bandwidth(sr=sr, freq=freq, S=S[1])
    Call = librosa.feature.spectral_bandwidth(sr=sr, freq=freq, S=S)

    # Check each channel
    assert np.allclose(C0, Call[0])
    assert np.allclose(C1, Call[1])

    # Verify that they're not all the same
    assert not np.allclose(Call[0], Call[1])


def test_spectral_bandwidth_multi_variable(s_multi, rng):
    S, sr = s_multi

    freq = np.asarray(rng.standard_normal(size=S.shape))

    # compare each channel
    C0 = librosa.feature.spectral_bandwidth(sr=sr, freq=freq[0], S=S[0])
    C1 = librosa.feature.spectral_bandwidth(sr=sr, freq=freq[1], S=S[1])
    Call = librosa.feature.spectral_bandwidth(sr=sr, freq=freq, S=S)

    # Check each channel
    assert np.allclose(C0, Call[0])
    assert np.allclose(C1, Call[1])

    # Verify that they're not all the same
    assert not np.allclose(Call[0], Call[1])


def test_spectral_contrast_multi(s_multi):
    S, sr = s_multi

    freq = None

    # compare each channel
    # FIXME: using linear mode because dB scaling has cross-channel sensitivities
    C0 = librosa.feature.spectral_contrast(sr=sr, freq=freq, S=S[0], linear=True)
    C1 = librosa.feature.spectral_contrast(sr=sr, freq=freq, S=S[1], linear=True)
    Call = librosa.feature.spectral_contrast(sr=sr, freq=freq, S=S, linear=True)

    # Check each channel
    assert np.allclose(C0, Call[0])
    assert np.allclose(C1, Call[1])

    # Verify that they're not all the same
    assert not np.allclose(Call[0], Call[1])


def test_spectral_rolloff_multi(s_multi):
    S, sr = s_multi

    freq = None

    # compare each channel
    C0 = librosa.feature.spectral_rolloff(sr=sr, freq=freq, S=S[0])
    C1 = librosa.feature.spectral_rolloff(sr=sr, freq=freq, S=S[1])
    Call = librosa.feature.spectral_rolloff(sr=sr, freq=freq, S=S)

    # Check each channel
    assert np.allclose(C0, Call[0])
    assert np.allclose(C1, Call[1])

    # Verify that they're not all the same
    assert not np.allclose(Call[0], Call[1])


def test_spectral_rolloff_multi_variable(s_multi, rng):
    S, sr = s_multi

    freq = np.asarray(rng.standard_normal(size=S.shape))

    # compare each channel
    C0 = librosa.feature.spectral_rolloff(sr=sr, freq=freq[0], S=S[0])
    C1 = librosa.feature.spectral_rolloff(sr=sr, freq=freq[1], S=S[1])
    Call = librosa.feature.spectral_rolloff(sr=sr, freq=freq, S=S)

    # Check each channel
    assert np.allclose(C0, Call[0])
    assert np.allclose(C1, Call[1])

    # Verify that they're not all the same
    assert not np.allclose(Call[0], Call[1])


def test_spectral_flatness_multi(s_multi):
    S, _sr = s_multi

    # compare each channel
    C0 = librosa.feature.spectral_flatness(S=S[0])
    C1 = librosa.feature.spectral_flatness(S=S[1])
    Call = librosa.feature.spectral_flatness(S=S)

    # Check each channel
    assert np.allclose(C0, Call[0], atol=1e-5)
    assert np.allclose(C1, Call[1])

    # Verify that they're not all the same
    assert not np.allclose(Call[0], Call[1])


def test_poly_multi_static(s_multi):
    mags, _sr = s_multi

    Pall = librosa.feature.poly_features(S=mags, order=5)

    # Compute per channel
    P0 = librosa.feature.poly_features(S=mags[0], order=5)
    P1 = librosa.feature.poly_features(S=mags[1], order=5)

    # Check results
    assert np.allclose(Pall[0], P0)
    assert np.allclose(Pall[1], P1)
    assert not np.allclose(P0, P1)


# Not worried about polyfit conditioning for this test
@pytest.mark.filterwarnings("ignore:Polyfit may be poorly conditioned")
def test_poly_multi_varying(tfr_multi):

    # Get some time-varying frequencies
    _times, freqs, mags = tfr_multi
    Pall = librosa.feature.poly_features(S=mags, freq=freqs, order=5)

    # Compute per channel
    P0 = librosa.feature.poly_features(S=mags[0], freq=freqs[0], order=5)
    P1 = librosa.feature.poly_features(S=mags[1], freq=freqs[1], order=5)

    # Check results
    assert np.allclose(Pall[0], P0)
    assert np.allclose(Pall[1], P1)
    assert not np.allclose(P0, P1)


def test_rms_multi(s_multi):
    S, _sr = s_multi

    # compare each channel
    C0 = librosa.feature.rms(S=S[0])
    C1 = librosa.feature.rms(S=S[1])
    Call = librosa.feature.rms(S=S)

    assert Call.ndim == 3

    # Check each channel
    assert np.allclose(C0, Call[0])
    assert np.allclose(C1, Call[1])

    # Verify that they're not all the same
    assert not np.allclose(Call[0], Call[1])


def test_zcr_multi(y_multi):
    y, _sr = y_multi

    # compare each channel
    C0 = librosa.feature.zero_crossing_rate(y=y[0])
    C1 = librosa.feature.zero_crossing_rate(y=y[1])
    Call = librosa.feature.zero_crossing_rate(y=y)

    # Check each channel
    assert np.allclose(C0, Call[0])
    assert np.allclose(C1, Call[1])

    # Verify that they're not all the same
    assert not np.allclose(Call[0], Call[1])


def test_chroma_stft_multi(s_multi):
    S, _sr = s_multi

    # compare each channel
    C0 = librosa.feature.chroma_stft(S=S[0], tuning=0)
    C1 = librosa.feature.chroma_stft(S=S[1], tuning=0)
    Call = librosa.feature.chroma_stft(S=S, tuning=0)

    # Check each channel
    assert np.allclose(C0, Call[0])
    assert np.allclose(C1, Call[1])

    # Verify that they're not all the same
    assert not np.allclose(Call[0], Call[1])


def test_chroma_cqt_multi(y_multi):
    y, _sr = y_multi

    # compare each channel
    C0 = librosa.feature.chroma_cqt(y=y[0], tuning=0)
    C1 = librosa.feature.chroma_cqt(y=y[1], tuning=0)
    Call = librosa.feature.chroma_cqt(y=y, tuning=0)

    # Check each channel
    assert np.allclose(C0, Call[0])
    assert np.allclose(C1, Call[1])

    # Verify that they're not all the same
    assert not np.allclose(Call[0], Call[1])


def test_chroma_cens_multi(y_multi):
    y, _sr = y_multi

    # compare each channel
    C0 = librosa.feature.chroma_cens(y=y[0], tuning=0)
    C1 = librosa.feature.chroma_cens(y=y[1], tuning=0)
    Call = librosa.feature.chroma_cens(y=y, tuning=0)

    # Check each channel
    assert np.allclose(C0, Call[0])
    assert np.allclose(C1, Call[1])

    # Verify that they're not all the same
    assert not np.allclose(Call[0], Call[1])


def test_tonnetz_multi(y_multi):
    y, _sr = y_multi

    # compare each channel
    C0 = librosa.feature.tonnetz(y=y[0], tuning=0)
    C1 = librosa.feature.tonnetz(y=y[1], tuning=0)
    Call = librosa.feature.tonnetz(y=y, tuning=0)

    # Check each channel
    assert np.allclose(C0, Call[0], atol=1e-7)
    assert np.allclose(C1, Call[1], atol=1e-7)

    # Verify that they're not all the same
    assert not np.allclose(Call[0], Call[1])


def test_mfcc_multi(s_multi):
    S, _sr = s_multi

    # compare each channel
    C0 = librosa.feature.mfcc(S=librosa.core.amplitude_to_db(S=S[0], top_db=None))
    C1 = librosa.feature.mfcc(S=librosa.core.amplitude_to_db(S=S[1], top_db=None))
    Call = librosa.feature.mfcc(S=librosa.core.amplitude_to_db(S=S, top_db=None))

    # Check each channel
    assert np.allclose(C0, Call[0])
    assert np.allclose(C1, Call[1])

    # Verify that they're not all the same
    assert not np.allclose(Call[0], Call[1])


def test_mfcc_multi_time(y_multi):
    y, sr = y_multi

    # compare each channel
    C0 = librosa.feature.mfcc(y=y[0], sr=sr)
    C1 = librosa.feature.mfcc(y=y[1], sr=sr)
    Call = librosa.feature.mfcc(y=y, sr=sr)

    # Verify that they're not all the same
    assert not np.allclose(Call[0], Call[1])

    # Check each channel
    assert np.allclose(C0, Call[0]), np.max(np.abs(C0 - Call[0]))
    assert np.allclose(C1, Call[1]), np.max(np.abs(C1 - Call[1]))


def test_melspectrogram_multi(s_multi):
    S, _sr = s_multi

    # compare each channel
    C0 = librosa.feature.melspectrogram(S=S[0])
    C1 = librosa.feature.melspectrogram(S=S[1])
    Call = librosa.feature.melspectrogram(S=S)

    # Check each channel
    assert np.allclose(C0, Call[0])
    assert np.allclose(C1, Call[1])

    # Verify that they're not all the same
    assert not np.allclose(Call[0], Call[1])


def test_melspectrogram_multi_time(y_multi):
    y, _sr = y_multi

    # compare each channel
    C0 = librosa.feature.melspectrogram(y=y[0])
    C1 = librosa.feature.melspectrogram(y=y[1])
    Call = librosa.feature.melspectrogram(y=y)

    # Check each channel
    assert np.allclose(C0, Call[0])
    assert np.allclose(C1, Call[1])

    # Verify that they're not all the same
    assert not np.allclose(Call[0], Call[1])


def test_logfrequency_spectrogram_multi(s_multi):
    S, sr = s_multi

    C0 = librosa.feature.logfrequency_spectrogram(S=S[0], sr=sr)
    C1 = librosa.feature.logfrequency_spectrogram(S=S[1], sr=sr)
    Call = librosa.feature.logfrequency_spectrogram(S=S, sr=sr)

    assert np.allclose(C0, Call[0])
    assert np.allclose(C1, Call[1])
    assert not np.allclose(Call[0], Call[1])


def test_logfrequency_spectrogram_multi_time(y_multi):
    y, sr = y_multi

    C0 = librosa.feature.logfrequency_spectrogram(y=y[0], sr=sr)
    C1 = librosa.feature.logfrequency_spectrogram(y=y[1], sr=sr)
    Call = librosa.feature.logfrequency_spectrogram(y=y, sr=sr)

    assert np.allclose(C0, Call[0])
    assert np.allclose(C1, Call[1])
    assert not np.allclose(Call[0], Call[1])


def test_pitch_spectrogram_multi(s_multi):
    S, sr = s_multi

    C0 = librosa.feature.pitch_spectrogram(S=S[0], sr=sr)
    C1 = librosa.feature.pitch_spectrogram(S=S[1], sr=sr)
    Call = librosa.feature.pitch_spectrogram(S=S, sr=sr)

    assert np.allclose(C0, Call[0])
    assert np.allclose(C1, Call[1])
    assert not np.allclose(Call[0], Call[1])


def test_pitch_spectrogram_multi_time(y_multi):
    y, sr = y_multi

    C0 = librosa.feature.pitch_spectrogram(y=y[0], sr=sr)
    C1 = librosa.feature.pitch_spectrogram(y=y[1], sr=sr)
    Call = librosa.feature.pitch_spectrogram(y=y, sr=sr)

    assert np.allclose(C0, Call[0])
    assert np.allclose(C1, Call[1])
    assert not np.allclose(Call[0], Call[1])


@pytest.mark.parametrize("rate", [0.5, 2])
def test_phase_vocoder(y_multi, rate):
    y, _sr = y_multi
    D = librosa.stft(y)

    D0 = librosa.phase_vocoder(D[0], rate=rate)
    D1 = librosa.phase_vocoder(D[1], rate=rate)
    D2 = librosa.phase_vocoder(D, rate=rate)

    assert np.allclose(D2[0], D0)
    assert np.allclose(D2[1], D1)
    assert not np.allclose(D2[0], D2[1])


@pytest.mark.parametrize("delay", [1, -1])
def test_stack_memory_multi(delay, rng):
    data = rng.standard_normal(size=(2, 5, 200))

    # compare each channel
    C0 = librosa.feature.stack_memory(data[0], delay=delay)
    C1 = librosa.feature.stack_memory(data[1], delay=delay)
    Call = librosa.feature.stack_memory(data, delay=delay)

    # Check each channel
    assert np.allclose(C0, Call[0])
    assert np.allclose(C1, Call[1])

    # Verify that they're not all the same
    assert not np.allclose(Call[0], Call[1])


def test_interp_harmonics_multi_static(s_multi):
    S, sr = s_multi

    freqs = librosa.fft_frequencies(sr=sr)
    Hall = librosa.interp_harmonics(S, freqs=freqs, harmonics=[0.5, 1, 2])
    H0 = librosa.interp_harmonics(S[0], freqs=freqs, harmonics=[0.5, 1, 2])
    H1 = librosa.interp_harmonics(S[1], freqs=freqs, harmonics=[0.5, 1, 2])

    assert np.allclose(Hall[0], H0)
    assert np.allclose(Hall[1], H1)

    assert not np.allclose(H0, H1)


# Not worried about this warning here
@pytest.mark.filterwarnings("ignore:Frequencies are not unique")
def test_interp_harmonics_multi_vary(tfr_multi):
    _times, freqs, mags = tfr_multi

    Hall = librosa.interp_harmonics(mags, freqs=freqs, harmonics=[0.5, 1, 2], kind="nearest")
    H0 = librosa.interp_harmonics(mags[0], freqs=freqs[0], harmonics=[0.5, 1, 2], kind="nearest")
    H1 = librosa.interp_harmonics(mags[1], freqs=freqs[1], harmonics=[0.5, 1, 2], kind="nearest")

    assert np.allclose(Hall[0], H0)
    assert np.allclose(Hall[1], H1)

    assert not np.allclose(H0, H1)


def test_interp_time_multi_static(s_multi):
    S, sr = s_multi

    times = librosa.times_like(S, sr=sr)
    target_times = np.linspace(times[0], times[-1], 50)
    Tall = librosa.interp_time(S, target_times=target_times, times=times)
    T0 = librosa.interp_time(S[0], target_times=target_times, times=times)
    T1 = librosa.interp_time(S[1], target_times=target_times, times=times)

    assert np.allclose(Tall[0], T0)
    assert np.allclose(Tall[1], T1)
    assert not np.allclose(T0, T1)


def test_interp_frequency_multi_static(s_multi):
    S, sr = s_multi

    freqs = librosa.fft_frequencies(sr=sr)
    target_freqs = librosa.cqt_frequencies(n_bins=84, fmin=32.7)
    Fall = librosa.interp_frequency(S, target_freqs=target_freqs, freqs=freqs)
    F0 = librosa.interp_frequency(S[0], target_freqs=target_freqs, freqs=freqs)
    F1 = librosa.interp_frequency(S[1], target_freqs=target_freqs, freqs=freqs)

    assert np.allclose(Fall[0], F0)
    assert np.allclose(Fall[1], F1)
    assert not np.allclose(F0, F1)


@pytest.mark.filterwarnings("ignore:.*are not unique.*")
def test_interp_time_multi_vary(tfr_multi):
    _freqs, times, mags = tfr_multi

    target_times = np.linspace(np.nanmin(times), np.nanmax(times), 50)
    Tall = librosa.interp_time(mags, target_times=target_times, times=times, kind="nearest")
    T0 = librosa.interp_time(mags[0], target_times=target_times, times=times[0], kind="nearest")
    T1 = librosa.interp_time(mags[1], target_times=target_times, times=times[1], kind="nearest")

    assert np.allclose(Tall[0], T0)
    assert np.allclose(Tall[1], T1)
    assert not np.allclose(T0, T1)


@pytest.mark.filterwarnings("ignore:.*are not unique.*")
def test_interp_frequency_multi_vary(tfr_multi):
    freqs, _times, mags = tfr_multi

    target_freqs = np.linspace(100, 4000, 64)
    Fall = librosa.interp_frequency(mags, target_freqs=target_freqs, freqs=freqs, kind="nearest")
    F0 = librosa.interp_frequency(mags[0], target_freqs=target_freqs, freqs=freqs[0], kind="nearest")
    F1 = librosa.interp_frequency(mags[1], target_freqs=target_freqs, freqs=freqs[1], kind="nearest")

    assert np.allclose(Fall[0], F0)
    assert np.allclose(Fall[1], F1)
    assert not np.allclose(F0, F1)


@pytest.mark.parametrize("filter_peaks", [False, True])
def test_salience_multi_static(s_multi, filter_peaks):
    S, sr = s_multi

    freqs = librosa.fft_frequencies(sr=sr)

    sal_all = librosa.salience(
        S,
        freqs=freqs,
        harmonics=[0.5, 1, 2, 3],
        kind="linear",
        filter_peaks=filter_peaks,
        fill_value=0,
    )
    sal_0 = librosa.salience(
        S[0],
        freqs=freqs,
        harmonics=[0.5, 1, 2, 3],
        kind="linear",
        filter_peaks=filter_peaks,
        fill_value=0,
    )
    sal_1 = librosa.salience(
        S[1],
        freqs=freqs,
        harmonics=[0.5, 1, 2, 3],
        kind="linear",
        filter_peaks=filter_peaks,
        fill_value=0,
    )

    assert np.allclose(sal_all[0], sal_0)
    assert np.allclose(sal_all[1], sal_1)
    assert not np.allclose(sal_0, sal_1)


@pytest.mark.parametrize("filter_peaks", [False, True])
# Not worried about this warning here
@pytest.mark.filterwarnings("ignore:Frequencies are not unique")
def test_salience_multi_dynamic(tfr_multi, filter_peaks):
    _times, freqs, S = tfr_multi

    sal_all = librosa.salience(
        S,
        freqs=freqs,
        harmonics=[0.5, 1, 2, 3],
        kind="nearest",
        filter_peaks=filter_peaks,
        fill_value=0,
    )
    sal_0 = librosa.salience(
        S[0],
        freqs=freqs[0],
        harmonics=[0.5, 1, 2, 3],
        kind="nearest",
        filter_peaks=filter_peaks,
        fill_value=0,
    )
    sal_1 = librosa.salience(
        S[1],
        freqs=freqs[1],
        harmonics=[0.5, 1, 2, 3],
        kind="nearest",
        filter_peaks=filter_peaks,
        fill_value=0,
    )

    assert np.allclose(sal_all[0], sal_0)
    assert np.allclose(sal_all[1], sal_1)
    assert not np.allclose(sal_0, sal_1)


@pytest.mark.parametrize("center", [False, True])
def test_iirt_multi(y_multi, center):
    y, sr = y_multi
    Call = librosa.iirt(y=y, sr=sr, center=center)
    C0 = librosa.iirt(y=y[0], sr=sr, center=center)
    C1 = librosa.iirt(y=y[1], sr=sr, center=center)

    assert np.allclose(Call[0], C0)
    assert np.allclose(Call[1], C1)

    assert not np.allclose(C0, C1)


def test_lpc_multi(y_multi):
    y, _sr = y_multi

    Lall = librosa.lpc(y, order=6)
    L0 = librosa.lpc(y[0], order=6)
    L1 = librosa.lpc(y[1], order=6)

    assert np.allclose(Lall[0], L0)
    assert np.allclose(Lall[1], L1)
    assert not np.allclose(L0, L1)


def test_yin_multi(y_multi):
    y, _sr = y_multi

    Pall = librosa.yin(y, fmin=30, fmax=300)
    P0 = librosa.yin(y[0], fmin=30, fmax=300)
    P1 = librosa.yin(y[1], fmin=30, fmax=300)

    assert np.allclose(Pall[0], P0)
    assert np.allclose(Pall[1], P1)

    assert not np.allclose(P0, P1)


@pytest.mark.parametrize("ref", [None, 1.0])
def test_piptrack_multi(s_multi, ref):
    S, sr = s_multi

    pall, mall = librosa.piptrack(S=S, sr=sr, ref=ref)
    p0, m0 = librosa.piptrack(S=S[0], sr=sr, ref=ref)
    p1, m1 = librosa.piptrack(S=S[1], sr=sr, ref=ref)

    assert np.allclose(pall[0], p0)
    assert np.allclose(pall[1], p1)
    assert np.allclose(mall[0], m0)
    assert np.allclose(mall[1], m1)
    assert not np.allclose(p0, p1)
    assert not np.allclose(m0, m1)


def test_click_multi():

    click = np.ones((3, 100))

    yout = librosa.clicks(times=[0, 1, 2], sr=1000, click=click)

    assert yout.shape[0] == click.shape[0]

    assert np.allclose(yout[..., :100], click)
    assert np.allclose(yout[..., 1000:1100], click)
    assert np.allclose(yout[..., 2000:2100], click)


def test_nnls_multi(s_multi):

    # Verify that a stereo melspectrogram can be reconstructed
    # for each channel individually
    S, sr = s_multi
    S = S[..., : int(S.shape[-1] / 2)]

    # multichannel
    mel_basis = librosa.filters.mel(sr=sr, n_fft=2 * S.shape[-2] - 1, n_mels=256)
    M = np.einsum("...ft,mf->...mt", S, mel_basis)
    S_recover = librosa.util.nnls(mel_basis, M)

    # channel 0
    M0 = np.einsum("...ft,mf->...mt", S[0], mel_basis)
    S0_recover = librosa.util.nnls(mel_basis, M0)

    # channel 1
    M1 = np.einsum("...ft,mf->...mt", S[1], mel_basis)
    S1_recover = librosa.util.nnls(mel_basis, M1)

    # Check each channel
    assert np.allclose(S_recover[0], S0_recover, atol=1e-5, rtol=1e-5), np.max(np.abs(S_recover[0] - S0_recover))
    assert np.allclose(S_recover[1], S1_recover, atol=1e-5, rtol=1e-5), np.max(np.abs(S_recover[1] - S1_recover))

    # Check that they're not both the same
    assert not np.allclose(S0_recover, S1_recover)


# -- feature inversion tests
@pytest.mark.parametrize("power", [1, 2])
@pytest.mark.parametrize("n_fft", [1024, 2048])
def test_mel_to_stft_multi(power, n_fft, rng):

    # Make a random mel spectrum, 4 frames
    mel_basis = librosa.filters.mel(sr=22050, n_fft=n_fft, n_mels=128)

    stft_orig = rng.standard_normal(size=(2, n_fft // 2 + 1, 4)) ** power

    mels = np.einsum("...ft,mf->...mt", stft_orig, mel_basis)
    stft = librosa.feature.inverse.mel_to_stft(mels, power=power, n_fft=n_fft)
    mels0 = np.einsum("...ft,mf->...mt", stft_orig[0], mel_basis)
    stft0 = librosa.feature.inverse.mel_to_stft(mels0, power=power, n_fft=n_fft)
    mels1 = np.einsum("...ft,mf->...mt", stft_orig[1], mel_basis)
    stft1 = librosa.feature.inverse.mel_to_stft(mels1, power=power, n_fft=n_fft)

    # Check each channel
    assert np.allclose(stft[0], stft0, atol=1e-6)
    assert np.allclose(stft[1], stft1, atol=1e-6)

    # Check that they're not both the same
    assert not np.allclose(stft0, stft1)


@pytest.mark.parametrize("power", [1, 2])
@pytest.mark.parametrize("n_fft", [1024, 2048])
def test_logfrequency_to_stft_multi(power, n_fft, rng):
    sr = 22050
    bins_per_octave = 12
    fb = librosa.filters.logfrequency(sr=sr, n_fft=n_fft, bins_per_octave=bins_per_octave)

    stft_orig = np.abs(rng.standard_normal(size=(2, n_fft // 2 + 1, 4))) ** power

    L = np.einsum("...ft,mf->...mt", stft_orig, fb)
    stft = librosa.feature.inverse.logfrequency_to_stft(
        L, sr=sr, power=power, n_fft=n_fft, bins_per_octave=bins_per_octave
    )
    L0 = np.einsum("...ft,mf->...mt", stft_orig[0], fb)
    stft0 = librosa.feature.inverse.logfrequency_to_stft(
        L0, sr=sr, power=power, n_fft=n_fft, bins_per_octave=bins_per_octave
    )
    L1 = np.einsum("...ft,mf->...mt", stft_orig[1], fb)
    stft1 = librosa.feature.inverse.logfrequency_to_stft(
        L1, sr=sr, power=power, n_fft=n_fft, bins_per_octave=bins_per_octave
    )

    # Check each channel
    assert np.allclose(stft[0], stft0, atol=1e-6)
    assert np.allclose(stft[1], stft1, atol=1e-6)

    # Check that they're not both the same
    assert not np.allclose(stft0, stft1)


@pytest.mark.parametrize("power", [1, 2])
@pytest.mark.parametrize("n_fft", [1024, 2048])
def test_pitch_to_stft_multi(power, n_fft, rng):
    sr = 22050
    n_pitches = 84
    fb = librosa.filters.pitch_filterbank(sr=sr, n_fft=n_fft, n_pitches=n_pitches, fmin="C1")

    stft_orig = np.abs(rng.standard_normal(size=(2, n_fft // 2 + 1, 4))) ** power

    P = np.einsum("...ft,mf->...mt", stft_orig, fb)
    stft = librosa.feature.inverse.pitch_to_stft(P, sr=sr, power=power, n_fft=n_fft, n_pitches=n_pitches, fmin="C1")
    P0 = np.einsum("...ft,mf->...mt", stft_orig[0], fb)
    stft0 = librosa.feature.inverse.pitch_to_stft(P0, sr=sr, power=power, n_fft=n_fft, n_pitches=n_pitches, fmin="C1")
    P1 = np.einsum("...ft,mf->...mt", stft_orig[1], fb)
    stft1 = librosa.feature.inverse.pitch_to_stft(P1, sr=sr, power=power, n_fft=n_fft, n_pitches=n_pitches, fmin="C1")

    # Check each channel
    assert np.allclose(stft[0], stft0, atol=1e-6)
    assert np.allclose(stft[1], stft1, atol=1e-6)

    # Check that they're not both the same
    assert not np.allclose(stft0, stft1)


@pytest.mark.parametrize("n_mfcc", [13, 20])
@pytest.mark.parametrize("n_mels", [64, 128])
@pytest.mark.parametrize("dct_type", [2, 3])
def test_mfcc_to_mel_multi(s_multi, n_mfcc, n_mels, dct_type):

    S, _sr = s_multi

    # compare each channel
    mfcc0 = librosa.feature.mfcc(S=librosa.core.amplitude_to_db(S=S[0], top_db=None), n_mfcc=n_mfcc)
    mfcc1 = librosa.feature.mfcc(S=librosa.core.amplitude_to_db(S=S[1], top_db=None), n_mfcc=n_mfcc)
    mfcc = librosa.feature.mfcc(S=librosa.core.amplitude_to_db(S=S, top_db=None), n_mfcc=n_mfcc)

    mel_recover = librosa.feature.inverse.mfcc_to_mel(mfcc, n_mels=n_mels, dct_type=dct_type)
    mel_recover0 = librosa.feature.inverse.mfcc_to_mel(mfcc0, n_mels=n_mels, dct_type=dct_type)
    mel_recover1 = librosa.feature.inverse.mfcc_to_mel(mfcc1, n_mels=n_mels, dct_type=dct_type)

    # Check each channel
    assert np.allclose(mel_recover[0], mel_recover0)
    assert np.allclose(mel_recover[1], mel_recover1)

    # Check that they're not both the same
    assert not np.allclose(mel_recover0, mel_recover1)


def test_trim_multichannel(y_multi):
    y, _sr = y_multi

    # Make one channel much quieter than the other
    y = y * np.array([[1e-6, 1e6]]).T
    _yt, ival = librosa.effects.trim(y)

    _yt0, ival0 = librosa.effects.trim(y[0])
    _yt1, ival1 = librosa.effects.trim(y[1])

    # Trim uses max aggregation across channels by default
    # So the multichannel trimming window will be the
    # intersection of the individual intervals
    assert ival[0] == max(ival0[0], ival1[0])
    assert ival[1] == min(ival0[1], ival1[1])


@pytest.mark.parametrize(
    "res_type", ("scipy", "polyphase", "sinc_fastest", "kaiser_fast", "soxr_qq", "kaiser2x", "kaiser2x_zero")
)
def test_resample_multichannel(y_multi, res_type):
    if res_type in ("linear", "zero_order_hold", "sinc_best", "sinc_fastest", "sinc_medium"):
        pytest.importorskip("samplerate")
    # Test multi-channel resampling with all backends: scipy, samplerate, resampy, soxr
    y, sr = y_multi

    y_res = librosa.resample(y=y, orig_sr=sr, target_sr=sr // 2, res_type=res_type)
    y0_res = librosa.resample(y=y[0], orig_sr=sr, target_sr=sr // 2, res_type=res_type)
    y1_res = librosa.resample(y=y[1], orig_sr=sr, target_sr=sr // 2, res_type=res_type)

    assert np.allclose(y_res[0], y0_res)
    assert np.allclose(y_res[1], y1_res)
    assert y_res[0].shape == y0_res.shape


@pytest.mark.parametrize(
    "res_type", ("scipy", "polyphase", "sinc_fastest", "kaiser_fast", "soxr_qq", "kaiser2x", "kaiser2x_zero")
)
@pytest.mark.parametrize("x", [np.zeros((2, 2, 2, 22050))])
def test_resample_highdim(x, res_type):
    if res_type in ("linear", "zero_order_hold", "sinc_best", "sinc_fastest", "sinc_medium"):
        pytest.importorskip("samplerate")
    # Just run these to verify that it doesn't crash with ndim>2
    librosa.resample(x, orig_sr=22050, target_sr=11025, res_type=res_type)


@pytest.mark.parametrize(
    "res_type", ("scipy", "polyphase", "sinc_fastest", "kaiser_fast", "soxr_qq", "kaiser2x", "kaiser2x_zero")
)
@pytest.mark.parametrize("x, axis", [(np.zeros((2, 2, 2, 22050)), -1), (np.zeros((22050, 2, 3)), 0)])
def test_resample_highdim_axis(x, axis, res_type):
    if res_type in ("linear", "zero_order_hold", "sinc_best", "sinc_fastest", "sinc_medium"):
        pytest.importorskip("samplerate")
    # Resample along the target axis
    y = librosa.resample(x, orig_sr=22050, target_sr=11025, axis=axis, res_type=res_type)

    # Verify that the target axis is the correct shape
    assert y.shape[axis] == 11025
    assert y.ndim == x.ndim


@pytest.mark.parametrize("dynamic", [False, True])
# Not worried about this warning here
@pytest.mark.filterwarnings("ignore:Frequencies are not unique")
def test_f0_harmonics(y_multi, dynamic, rng):

    y, sr = y_multi
    Df, _, S = librosa.reassigned_spectrogram(y, sr=sr, fill_nan=True)
    freqs = librosa.fft_frequencies(sr=sr)

    harmonics = np.array([1, 2, 3])

    f0 = 100 + 30 * rng.random(size=(S.shape[0], S.shape[-1]))

    if dynamic:
        out = librosa.f0_harmonics(S, freqs=Df, f0=f0, harmonics=harmonics)
        out0 = librosa.f0_harmonics(S[0], freqs=Df[0], f0=f0[0], harmonics=harmonics)
        out1 = librosa.f0_harmonics(S[1], freqs=Df[1], f0=f0[1], harmonics=harmonics)
    else:
        out = librosa.f0_harmonics(S, freqs=freqs, f0=f0, harmonics=harmonics)
        out0 = librosa.f0_harmonics(S[0], freqs=freqs, f0=f0[0], harmonics=harmonics)
        out1 = librosa.f0_harmonics(S[1], freqs=freqs, f0=f0[1], harmonics=harmonics)

    assert np.allclose(out[0], out0)
    assert np.allclose(out[1], out1)


@pytest.mark.parametrize("method", ["greedy", "dp_count", "dp_value"])
def test_peak_pick_multi(method, rng):

    x = rng.standard_normal(size=(3, 1000)) ** 2

    pre_max = 5
    post_max = 5
    pre_avg = 10
    post_avg = 10
    wait = 10
    delta = 0.5

    pm = librosa.util.peak_pick(
        x,
        pre_max=pre_max,
        post_max=post_max,
        pre_avg=pre_avg,
        post_avg=post_avg,
        wait=wait,
        delta=delta,
        sparse=False,
        axis=-1,
        method=method,
    )

    for i in range(x.shape[0]):
        pmi = librosa.util.peak_pick(
            x[i],
            pre_max=pre_max,
            post_max=post_max,
            pre_avg=pre_avg,
            post_avg=post_avg,
            wait=wait,
            delta=delta,
            sparse=False,
            axis=-1,
            method=method,
        )
        assert np.allclose(pmi, pm[i])


def test_peak_pick_axis(rng):

    x = rng.standard_normal(size=(100, 500)) ** 2

    pre_max = 5
    post_max = 5
    pre_avg = 10
    post_avg = 10
    wait = 10
    delta = 0.5

    peaks = librosa.util.peak_pick(
        x,
        pre_max=pre_max,
        post_max=post_max,
        pre_avg=pre_avg,
        post_avg=post_avg,
        wait=wait,
        delta=delta,
        sparse=False,
        axis=-1,
    )
    peaks_t = librosa.util.peak_pick(
        x.T,
        pre_max=pre_max,
        post_max=post_max,
        pre_avg=pre_avg,
        post_avg=post_avg,
        wait=wait,
        delta=delta,
        sparse=False,
        axis=0,
    )

    assert np.allclose(peaks_t.T, peaks)


def test_peak_pick_multi_fail(rng):

    x = rng.standard_normal(size=(3, 1000)) ** 2

    pre_max = 5
    post_max = 5
    pre_avg = 10
    post_avg = 10
    wait = 10
    delta = 0.5

    with pytest.raises(librosa.ParameterValueError):
        librosa.util.peak_pick(
            x,
            pre_max=pre_max,
            post_max=post_max,
            pre_avg=pre_avg,
            post_avg=post_avg,
            wait=wait,
            delta=delta,
            sparse=True,
            axis=-1,
        )


def test_onset_detect(y_multi):

    # Verify that a stereo onset detection matches each channel individually
    y, sr = y_multi

    # Pre-compute the onset strength here using both channels to avoid any
    # channel normalization issues if we were to process fully independently
    oenv = librosa.onset.onset_strength(y=y, sr=sr)

    D = librosa.onset.onset_detect(onset_envelope=oenv, sr=sr, sparse=False)
    D0 = librosa.onset.onset_detect(onset_envelope=oenv[0], sr=sr, sparse=False)
    D1 = librosa.onset.onset_detect(onset_envelope=oenv[1], sr=sr, sparse=False)

    # Check each channel
    assert np.allclose(D[0], D0)
    assert np.allclose(D[1], D1)

    # Check that they're not both the same
    assert not np.allclose(D0, D1)


@pytest.mark.parametrize("trim", [False, True])
def test_beat_track_multi(y_multi, trim):
    y, sr = y_multi

    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, trim=trim, sparse=False)
    tempo0, beats0 = librosa.beat.beat_track(y=y[0], sr=sr, trim=trim, sparse=False)
    tempo1, beats1 = librosa.beat.beat_track(y=y[1], sr=sr, trim=trim, sparse=False)

    assert isinstance(tempo, np.ndarray)
    assert np.allclose(tempo[0], tempo0)
    assert np.allclose(tempo[1], tempo1)
    assert np.allclose(beats[0], beats0)
    assert np.allclose(beats[1], beats1)


def test_beat_track_multi_bpm_scalar(y_multi):
    y, sr = y_multi

    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, sparse=False, bpm=100)
    tempo0, beats0 = librosa.beat.beat_track(y=y[0], sr=sr, sparse=False, bpm=100)
    tempo1, beats1 = librosa.beat.beat_track(y=y[1], sr=sr, sparse=False, bpm=100)

    assert np.isscalar(tempo)

    assert np.allclose(tempo, tempo0)
    assert np.allclose(tempo, tempo1)
    assert np.allclose(beats[0], beats0)
    assert np.allclose(beats[1], beats1)


def test_beat_track_multi_bpm_vector(y_multi):
    y, sr = y_multi

    bpm = np.array([[150], [75]])
    assert isinstance(bpm, np.ndarray)

    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, sparse=False, bpm=bpm)
    tempo0, beats0 = librosa.beat.beat_track(y=y[0], sr=sr, sparse=False, bpm=bpm[0])
    tempo1, beats1 = librosa.beat.beat_track(y=y[1], sr=sr, sparse=False, bpm=bpm[1])

    assert isinstance(tempo, np.ndarray)
    assert np.allclose(tempo, bpm)
    assert np.allclose(tempo[0], tempo0)
    assert np.allclose(tempo[1], tempo1)
    assert np.allclose(beats[0], beats0)
    assert np.allclose(beats[1], beats1)


def test_beat_track_multi_sparse(y_multi):
    y, sr = y_multi
    with pytest.raises(librosa.ParameterValueError):
        librosa.beat.beat_track(y=y, sr=sr, sparse=True)
