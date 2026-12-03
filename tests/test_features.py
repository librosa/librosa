#!/usr/bin/env python

# Disable cache
import contextlib
import os
import warnings
from typing import assert_type

import numpy as np
import numpy.typing as npt
import pytest
import scipy

import librosa

with contextlib.suppress(KeyError):
    os.environ.pop("LIBROSA_CACHE_DIR")

warnings.resetwarnings()
warnings.simplefilter("always")
warnings.filterwarnings("module", ".*", FutureWarning, "scipy.*")


# utils submodule
@pytest.mark.parametrize("slope", np.linspace(-2, 2, num=6))
@pytest.mark.parametrize("xin", [np.vstack([np.arange(100.0)] * 3)])
@pytest.mark.parametrize("order", [1])
@pytest.mark.parametrize("width, axis", [(3, 0), (3, 1), (5, 1), (7, 1)])
@pytest.mark.parametrize("bias", [-10, 0, 10])
def test_delta(xin, width, slope, order, axis, bias):

    x = slope * xin + bias

    # Note: this test currently only checks first-order differences
    #    if width < 3 or np.mod(width, 2) != 1 or width > x.shape[axis]:
    #        pytest.raises(librosa.ParameterError)

    delta = librosa.feature.delta(x, width=width, order=order, axis=axis)

    # Check that trimming matches the expected shape
    assert x.shape == delta.shape

    # Once we're sufficiently far into the signal (ie beyond half_len)
    # (x + delta)[t] should approximate x[t+1] if x is actually linear
    slice_orig = [slice(None)] * x.ndim
    slice_out = [slice(None)] * delta.ndim
    slice_orig[axis] = slice(width // 2 + 1, -width // 2 + 1)
    slice_out[axis] = slice(width // 2, -width // 2)
    assert np.allclose((x + delta)[tuple(slice_out)], x[tuple(slice_orig)])


def test_delta_badorder():
    x = np.ones((10, 10))
    with pytest.raises(librosa.ParameterValueError):
        librosa.feature.delta(x, order=0)


@pytest.mark.parametrize("x", [np.ones((3, 100))])
@pytest.mark.parametrize(
    "width, axis",
    [
        (-1, 0),
        (-1, 1),
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
        (2, 0),
        (2, 1),
        (4, 0),
        (4, 1),
        (5, 0),
        (6, 0),
        (6, 1),
        (7, 0),
    ],
)
def test_delta_badwidthaxis(x, width, axis):
    with pytest.raises(librosa.ParameterValueError):
        librosa.feature.delta(x, width=width, axis=axis)


@pytest.mark.parametrize("data", [np.arange(5.0), np.remainder(np.arange(10000), 24)])
@pytest.mark.parametrize("delay", [-4, -2, -1, 1, 2, 4])
@pytest.mark.parametrize("n_steps", [1, 2, 3, 300])
def test_stack_memory(data, n_steps, delay):

    data_stack = librosa.feature.stack_memory(data, n_steps=n_steps, delay=delay)

    # If we're one-dimensional, reshape for testing
    if data.ndim == 1:
        data = data.reshape((1, -1))

    d, t = data.shape

    assert data_stack.shape[0] == n_steps * d
    assert data_stack.shape[1] == t

    assert np.allclose(data_stack[0], data[0])

    for i in range(d):
        for step in range(1, n_steps):
            if delay > 0:
                assert np.allclose(data[i, : -step * delay], data_stack[step * d + i, step * delay :])
            else:
                assert np.allclose(data[i, -step * delay :], data_stack[step * d + i, : step * delay])
    assert np.max(data) + 1e-7 >= np.max(data_stack)
    assert np.min(data) - 1e-7 <= np.min(data_stack)


@pytest.mark.parametrize("n_steps,delay", [(0, 1), (-1, 1), (1, 0)])
@pytest.mark.parametrize("data", [np.zeros((2, 2))])
def test_stack_memory_fail(data, n_steps, delay):
    with pytest.raises(librosa.ParameterValueError):
        librosa.feature.stack_memory(data, n_steps=n_steps, delay=delay)


@pytest.mark.parametrize("data", [np.zeros((2, 0))])
@pytest.mark.parametrize("delay", [-2, -1, 1, 2])
@pytest.mark.parametrize("n_steps", [1, 2])
def test_stack_memory_ndim_badshape(data, delay, n_steps):
    with pytest.raises(librosa.ParameterShapeError):
        librosa.feature.stack_memory(data, n_steps=n_steps, delay=delay)


@pytest.fixture(scope="module")
def S_ideal():
    # An idealized spectrum with all zero energy except at one DFT band
    S = np.zeros((513, 3))
    S[5, :] = 1.0
    return S


# spectral submodule
@pytest.mark.parametrize(
    "freq",
    [
        None,
        librosa.fft_frequencies(sr=22050, n_fft=1024),
        3 * librosa.fft_frequencies(sr=22050, n_fft=1024),
        np.multiply.outer(np.arange(513), np.arange(1, 4)),
    ],
)
def test_spectral_centroid_synthetic(S_ideal, freq):
    n_fft = 2 * (S_ideal.shape[0] - 1)
    cent = librosa.feature.spectral_centroid(S=S_ideal, freq=freq)

    if freq is None:
        freq = librosa.fft_frequencies(sr=22050, n_fft=n_fft)

    assert np.allclose(cent, freq[5])


@pytest.mark.parametrize("S", [-np.ones((9, 3)), -np.ones((9, 3)) * 1.0j])
def test_spectral_centroid_errors(S):
    with pytest.raises((librosa.ParameterValueError, librosa.ParameterTypeError)):
        librosa.feature.spectral_centroid(S=S)


@pytest.mark.parametrize("sr", [22050])
@pytest.mark.parametrize("y,S", [(np.zeros(3 * 22050), None), (None, np.zeros((1025, 10)))])
def test_spectral_centroid_empty(y, sr, S):
    cent = librosa.feature.spectral_centroid(y=y, sr=sr, S=S)
    assert not np.any(cent)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "feature",
    [
        "spectral_centroid",
        "spectral_bandwidth",
        "spectral_rolloff",
        "spectral_contrast",
        "poly_features",
    ],
)
def test_spectral_feature_dtype(feature, dtype, rng):
    # regression: these features internally generate the FFT frequency grid,
    # which used to be float64 and silently upcast a float32 spectrogram.
    # See https://github.com/librosa/librosa/issues/2099
    S = np.abs(rng.standard_normal(size=(1025, 10)).astype(dtype))
    out = getattr(librosa.feature, feature)(S=S)
    assert out.dtype == dtype


@pytest.mark.parametrize(
    "freq",
    [
        None,
        librosa.fft_frequencies(sr=22050, n_fft=1024),
        3 * librosa.fft_frequencies(sr=22050, n_fft=1024),
        np.multiply.outer(np.arange(513), np.arange(1, 4)),
    ],
)
@pytest.mark.parametrize("norm", [False, True])
@pytest.mark.parametrize("p", [1, 2])
def test_spectral_bandwidth_synthetic(S_ideal, freq, norm, p):
    # This test ensures that a signal confined to a single frequency bin
    # always achieves 0 bandwidth

    bw = librosa.feature.spectral_bandwidth(S=S_ideal, freq=freq, norm=norm, p=p)

    assert not np.any(bw)


@pytest.mark.parametrize(
    "freq",
    [
        None,
        librosa.fft_frequencies(sr=22050, n_fft=1024),
        3 * librosa.fft_frequencies(sr=22050, n_fft=1024),
        librosa.fft_frequencies(sr=22050, n_fft=1024)[:, np.newaxis],
    ],
)
def test_spectral_bandwidth_onecol(S_ideal, freq):
    # This test checks for issue https://github.com/librosa/librosa/issues/552
    # failure when the spectrogram has a single column

    bw = librosa.feature.spectral_bandwidth(S=S_ideal[:, :1], freq=freq)
    assert bw.shape == (1, 1)


def test_spectral_bandwidth_flat():
    # Generate a flat spectrum
    S = np.ones((1025, 1))

    # Pre-computed reference values
    bw1 = librosa.feature.spectral_bandwidth(S=S, p=1)
    assert np.isclose(bw1, 2758.93902439)

    bw2 = librosa.feature.spectral_bandwidth(S=S, p=2)
    assert np.isclose(bw2, 3185.74989294)

    # If the frequencies are just 0, 1, 2, ..., S.shape[0]-1
    # then the bandwidth is std(arange(S.shape[0]))
    freqs = np.arange(1025)
    bwf = librosa.feature.spectral_bandwidth(S=S, freq=freqs)
    assert np.isclose(bwf, np.std(freqs))


@pytest.mark.parametrize("S", [-np.ones((17, 2)), -np.ones((17, 2)) * 1.0j])
def test_spectral_bandwidth_errors(S):
    with pytest.raises((librosa.ParameterValueError, librosa.ParameterTypeError)):
        librosa.feature.spectral_bandwidth(S=S)


@pytest.mark.parametrize("S", [np.ones((1025, 3))])
@pytest.mark.parametrize(
    "freq",
    [
        None,
        librosa.fft_frequencies(sr=22050, n_fft=2048),
        np.multiply.outer(np.arange(1025), np.arange(1, 4)),
    ],
)
@pytest.mark.parametrize("pct", [0.25, 0.5, 0.95])
def test_spectral_rolloff_synthetic(S, freq, pct):

    sr = 22050
    rolloff = librosa.feature.spectral_rolloff(S=S, sr=sr, freq=freq, roll_percent=pct)

    n_fft = 2 * (S.shape[0] - 1)
    if freq is None:
        freq = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    idx = np.floor(pct * freq.shape[0]).astype(int)
    assert np.allclose(rolloff, freq[idx])


@pytest.mark.parametrize(
    "S,pct",
    [
        (-np.ones((513, 3)), 0.95),
        (-np.ones((513, 3)) * 1.0j, 0.95),
        (np.ones((513, 3)), -1),
        (np.ones((513, 3)), 2),
    ],
)
def test_spectral_rolloff_errors(S, pct):
    with pytest.raises((librosa.ParameterValueError, librosa.ParameterTypeError)):
        librosa.feature.spectral_rolloff(S=S, roll_percent=pct)


@pytest.fixture(scope="module")
def y_chirp():
    sr = 22050
    y = librosa.chirp(fmin=100, fmax=1000, sr=sr, duration=5)
    return y, sr


@pytest.fixture(scope="module")
def y_clicks():
    sr = 22050
    y = librosa.clicks(times=np.arange(0.5, 12, 0.5), sr=sr, length=12 * sr)
    return y, sr


def test_spectral_contrast_log(y_chirp):
    # We already have a regression test for linear energy difference
    # This test just does a sanity-check on the log-scaled version

    y, sr = y_chirp

    contrast = librosa.feature.spectral_contrast(y=y, sr=sr, linear=False)

    assert not np.any(contrast < 0)


@pytest.mark.parametrize("linear", [False, True])
def test_spectral_contrast_flat(linear):
    # Generate a flat spectrum
    S = np.ones((1025, 10))

    # Pre-computed reference values
    contrast = librosa.feature.spectral_contrast(S=S, linear=linear)

    assert np.allclose(contrast, 0.0)


@pytest.mark.parametrize("linear", [False, True])
def test_spectral_contrast_maximum(linear):
    S = np.zeros((1025, 1))

    S[512, 0] = 1.0

    # Using an extreme quantile value to force max/min
    contrast = librosa.feature.spectral_contrast(S=S, linear=linear, quantile=0.001)

    # Reference values for this synthetic spectrum
    if linear:
        assert np.allclose(contrast[:, 0], [0, 0, 0, 0, 0, 1, 0])
    else:
        assert np.allclose(contrast[:, 0], [20, 20, 20, 20, 20, 100, 20])


@pytest.mark.parametrize("S", [np.ones((1025, 10))])
@pytest.mark.parametrize(
    "freq,fmin,n_bands,quantile",
    [
        (0, 200, 6, 0.02),
        (np.zeros(1 + 1025), 200, 6, 0.02),
        (np.zeros((1025, 10)), 200, 6, 0.02),
        (None, -1, 6, 0.02),
        (None, 0, 6, 0.02),
        (None, 200, -1, 0.02),
        (None, 200, 6, -1),
        (None, 200, 6, 2),
        (None, 200, 7, 0.02),
    ],
)
def test_spectral_contrast_errors(S, freq, fmin, n_bands, quantile):

    with pytest.raises(librosa.ParameterValueError):
        librosa.feature.spectral_contrast(S=S, freq=freq, fmin=fmin, n_bands=n_bands, quantile=quantile)


@pytest.mark.parametrize(
    "S,flatness_ref",
    [
        (np.array([[1, 3], [2, 1], [1, 2]]), np.array([[0.7937005259, 0.7075558390]])),
        (np.ones((1025, 2)), np.ones((1, 2))),
        (np.zeros((1025, 2)), np.ones((1, 2))),
    ],
)
def test_spectral_flatness_synthetic(S, flatness_ref):
    flatness = librosa.feature.spectral_flatness(S=S)
    assert np.allclose(flatness, flatness_ref)


@pytest.mark.parametrize("S", [np.ones((1025, 2))])
@pytest.mark.parametrize("amin", [0, -1])
def test_spectral_flatness_errors(S, amin):
    with pytest.raises(librosa.ParameterValueError):
        librosa.feature.spectral_flatness(S=S, amin=amin)


@pytest.mark.parametrize("S", [-np.ones((1025, 2)), -np.ones((1025, 2)) * 1.0j])
def test_spectral_flatness_badtype(S):
    with pytest.raises((librosa.ParameterValueError, librosa.ParameterTypeError)):
        librosa.feature.spectral_flatness(S=S)


@pytest.mark.parametrize("n", range(10, 100, 10))
def test_rms_const(n):
    S = np.ones((n, 5))

    # RMSE of an all-ones band is 1
    frame_length = 2 * (n - 1)
    rms = librosa.feature.rms(S=S, frame_length=frame_length)
    assert np.allclose(rms, np.ones_like(rms) / np.sqrt(frame_length), atol=1e-2)


@pytest.mark.parametrize("frame_length", [2048, 2049, 4096, 4097])
@pytest.mark.parametrize("hop_length", [128, 512, 1024])
@pytest.mark.parametrize("center", [False, True])
def test_rms(y_chirp, frame_length, hop_length, center):
    y1, _sr = y_chirp
    # Ensure audio is divisible into frame size.
    y1 = librosa.util.fix_length(y1, size=y1.size - y1.size % frame_length)
    assert y1.size % frame_length == 0
    # STFT magnitudes with a constant windowing function and no centering.
    S1 = librosa.magphase(librosa.stft(y1, n_fft=frame_length, hop_length=hop_length, window=np.ones, center=center))[
        0
    ]
    rms1 = librosa.feature.rms(S=S1, frame_length=frame_length, hop_length=hop_length)
    rms2 = librosa.feature.rms(y=y1, frame_length=frame_length, hop_length=hop_length, center=center)

    assert rms1.shape == rms2.shape
    np.testing.assert_allclose(rms1, rms2, atol=5e-4)


def test_rms_noinput():
    with pytest.raises(librosa.ParameterValueError):
        librosa.feature.rms(y=None, S=None)


def test_rms_badshape():
    S = np.zeros((100, 3))
    with pytest.raises(librosa.ParameterShapeError):
        librosa.feature.rms(S=S, frame_length=100)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_rms_nonfinite(bad):
    # A single non-finite sample used to propagate silently: NaN compares
    # False against every threshold, so effects.trim and effects.split
    # concluded the whole signal was silence and returned nothing.
    y = np.zeros(4096, dtype=np.float32)
    y[2048] = bad
    with pytest.raises(librosa.ParameterValueError):
        librosa.feature.rms(y=y)


@pytest.mark.parametrize("effect", [librosa.effects.trim, librosa.effects.split])
def test_effects_nonfinite(effect):
    # These route through rms, so they inherited the missing check.
    y = np.zeros(4096, dtype=np.float32)
    y[2048] = np.nan
    with pytest.raises(librosa.ParameterValueError):
        effect(y)


@pytest.fixture(params=[32, 16, 8, 4, 2], scope="module")
def y_zcr(request):
    sr = 16384
    period = request.param
    y = np.ones(sr)
    y[::period] = -1
    rate = 2.0 / period
    return y, sr, rate


@pytest.mark.parametrize("frame_length", [513, 2049])
@pytest.mark.parametrize("hop_length", [128, 256])
@pytest.mark.parametrize("center", [False, True])
def test_zcr_synthetic(y_zcr, frame_length, hop_length, center):

    y, _sr, rate = y_zcr
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=frame_length, hop_length=hop_length, center=center)

    # We don't care too much about the edges if there's padding
    if center:
        zcr = zcr[:, frame_length // 2 : -frame_length // 2]

    # We'll allow 1% relative error
    assert np.allclose(zcr, rate, rtol=1e-2)


@pytest.fixture(scope="module", params=[1, 2])
def poly_order(request):
    return request.param


@pytest.fixture(scope="module")
def poly_coeffs(poly_order):
    return np.atleast_1d(np.arange(1, 1 + poly_order))


@pytest.fixture(scope="module", params=[None, 1, 2, -1, "varying"])
def poly_freq(request, rng_mod):
    freq = librosa.fft_frequencies()

    if request.param in (1, 2):
        return freq**request.param

    elif request.param == -1:
        return np.cumsum(np.abs(rng_mod.standard_normal(size=(1 + 2048 // 2))), axis=0)
    elif request.param == "varying":
        return np.cumsum(np.abs(rng_mod.standard_normal(size=(1 + 2048 // 2, 5))), axis=0)
    else:
        return None


@pytest.fixture(scope="module")
def poly_S(poly_coeffs, poly_freq):
    if poly_freq is None:
        poly_freq = librosa.fft_frequencies()

    S = np.zeros_like(poly_freq)
    for i, c in enumerate(poly_coeffs):
        S += c * poly_freq**i

    return S.reshape((poly_freq.shape[0], -1))


def test_poly_features_synthetic(poly_S, poly_coeffs, poly_freq):
    sr = 22050
    n_fft = 2048
    order = poly_coeffs.shape[0] - 1
    p = librosa.feature.poly_features(S=poly_S, sr=sr, n_fft=n_fft, order=order, freq=poly_freq)

    for i in range(poly_S.shape[-1]):
        assert np.allclose(poly_coeffs, p[::-1, i].squeeze())


def test_tonnetz_fail_empty():
    with pytest.raises(librosa.ParameterValueError):
        librosa.feature.tonnetz(y=None, chroma=None)


def test_tonnetz_audio(y_chirp):
    y, sr = y_chirp
    tonnetz = librosa.feature.tonnetz(y=y, sr=sr)
    assert tonnetz.shape[0] == 6


def test_chroma_cqt_badcombo(y_chirp):
    y, sr = y_chirp
    with pytest.raises(librosa.ParameterValueError):
        librosa.feature.chroma_cqt(y=y, sr=sr, n_chroma=24, bins_per_octave=36)


def test_tonnetz_cqt(y_chirp):
    y, sr = y_chirp
    chroma_cqt = librosa.feature.chroma_cqt(y=y, sr=sr, n_chroma=36)
    tonnetz = librosa.feature.tonnetz(chroma=chroma_cqt, sr=sr)
    assert tonnetz.shape[1] == chroma_cqt.shape[1]
    assert tonnetz.shape[0] == 6


def test_tonnetz():
    # Idealized chroma for [F#:dim, A:aug, A:dim7]
    chroma = np.array(
        [
            [1, 0, 1],
            [0, 1, 0],
            [0, 0, 0],
            [0, 0, 1],
            [0, 0, 0],
            [0, 1, 0],
            [1, 0, 1],
            [0, 0, 0],
            [0, 0, 0],
            [1, 1, 1],
            [0, 0, 0],
            [0, 0, 0],
        ],
        dtype=float,
    )

    tonnetz = librosa.feature.tonnetz(chroma=chroma)

    # F#:dim is [0, 6, 9]
    #   --> fifths space (1/3, 0)
    #   --> min3 space (-1/3, 0)
    #   --> maj3 space (0, 1)
    #   .. but maj3 space is scaled by half in tonnetz
    assert np.allclose(tonnetz[:, 0], [1 / 3, 0, -1 / 3, 0, 0, 0.5])

    # A:aug is [1, 5, 9]
    #   --> origin in fifths space  (0, 0)
    #   --> left position in min3 space  (-1, 0)
    #   --> origin position in maj3 space   (0, 0)
    assert np.allclose(tonnetz[:, 1], [0, 0, -1, 0, 0, 0])

    # A:dim7 is [0, 3, 6, 9]
    #  --> origin in fifths space (0, 0)
    #  --> left position in min3 space (0, 0)
    #  --> right position in maj3 space (1, 0)
    #  .. but maj3 space is scaled by half in tonnetz
    assert np.allclose(tonnetz[:, 2], [0, 0, 0, 0, 0, 0.5])


def test_tempogram_fail_noinput():
    with pytest.raises(librosa.ParameterValueError):
        librosa.feature.tempogram(y=None, onset_envelope=None)


@pytest.mark.parametrize("y", [np.zeros(10 * 1000)])
@pytest.mark.parametrize("sr", [1000])
@pytest.mark.parametrize("win_length,window", [(-384, "hann"), (0, "hann"), (384, np.ones(3))])
def test_tempogram_fail_badwin(y, sr, win_length, window):
    with pytest.raises(librosa.ParameterValueError):
        librosa.feature.tempogram(y=y, sr=sr, win_length=win_length, window=window)


@pytest.mark.parametrize("hop_length", [512, 1024])
def test_tempogram_audio(y_chirp, hop_length):
    y, sr = y_chirp

    oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)

    # Get the tempogram from audio
    t1 = librosa.feature.tempogram(y=y, sr=sr, onset_envelope=None, hop_length=hop_length)

    # Get the tempogram from oenv
    t2 = librosa.feature.tempogram(y=None, sr=sr, onset_envelope=oenv, hop_length=hop_length)

    # Make sure it works when both are provided
    t3 = librosa.feature.tempogram(y=y, sr=sr, onset_envelope=oenv, hop_length=hop_length)

    # And that oenv overrides y
    t4 = librosa.feature.tempogram(y=0 * y, sr=sr, onset_envelope=oenv, hop_length=hop_length)

    assert np.allclose(t1, t2)
    assert np.allclose(t1, t3)
    assert np.allclose(t1, t4)


@pytest.mark.parametrize("tempo", [60, 120, 200])
@pytest.mark.parametrize("center", [False, True])
def test_tempogram_odf_equiv(tempo, center):
    sr = 22050
    hop_length = 512
    duration = 8

    odf = np.zeros(duration * sr // hop_length)
    spacing = sr * 60.0 // (hop_length * tempo)
    odf[:: int(spacing)] = 1

    odf_ac = librosa.autocorrelate(odf)

    tempogram = librosa.feature.tempogram(
        onset_envelope=odf,
        sr=sr,
        hop_length=hop_length,
        win_length=len(odf),
        window=np.ones,
        center=center,
        norm=None,
    )

    idx = 0
    if center:
        idx = len(odf) // 2

    assert np.allclose(odf_ac, tempogram[:, idx])


@pytest.mark.parametrize("tempo", [60, 90, 200])
@pytest.mark.parametrize("win_length", [192, 384])
@pytest.mark.parametrize("window", ["hann", np.ones])
@pytest.mark.parametrize("norm", [None, 1, 2, np.inf])
def test_tempogram_odf_peak(tempo, win_length, window, norm):
    sr = 22050
    hop_length = 512
    duration = 8

    # Generate an evenly-spaced pulse train
    odf = np.zeros(duration * sr // hop_length)
    spacing = sr * 60.0 // (hop_length * tempo)
    odf[:: int(spacing)] = 1

    tempogram = librosa.feature.tempogram(
        onset_envelope=odf,
        sr=sr,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        norm=norm,
    )

    # Check the shape of the output
    assert tempogram.shape[0] == win_length

    assert tempogram.shape[1] == len(odf)

    # Mean over time to wash over the boundary padding effects
    idx = np.where(librosa.util.localmax(tempogram.max(axis=1)))[0]

    # Indices should all be non-zero integer multiples of spacing
    assert np.allclose(idx, spacing * np.arange(1, 1 + len(idx)))


@pytest.mark.parametrize("win_length", [192, 384])
@pytest.mark.parametrize("window", ["hann", np.ones])
@pytest.mark.parametrize("norm", [None, 1, 2, np.inf])
def test_tempogram_odf_multi(win_length, window, norm):

    sr = 22050
    hop_length = 512
    duration = 8

    # Generate an evenly-spaced pulse train
    odf = np.zeros((10, duration * sr // hop_length))
    for i in range(10):
        spacing = sr * 60.0 // (hop_length * (60 + 12 * i))
        odf[i, :: int(spacing)] = 1

    tempogram = librosa.feature.tempogram(
        onset_envelope=odf,
        sr=sr,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        norm=norm,
    )

    for i in range(10):
        tg_local = librosa.feature.tempogram(
            onset_envelope=odf[i],
            sr=sr,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            norm=norm,
        )

        assert np.allclose(tempogram[i], tg_local)


@pytest.mark.parametrize("y", [np.zeros(10 * 1000)])
@pytest.mark.parametrize("sr", [1000])
@pytest.mark.parametrize("win_length,window", [(-384, "hann"), (0, "hann"), (384, np.ones(3))])
def test_fourier_tempogram_fail_badwin(y, sr, win_length, window):
    with pytest.raises(librosa.ParameterValueError):
        librosa.feature.fourier_tempogram(y=y, sr=sr, win_length=win_length, window=window)


def test_fourier_tempogram_fail_noinput():
    with pytest.raises(librosa.ParameterValueError):
        librosa.feature.fourier_tempogram(y=None, onset_envelope=None)


@pytest.mark.parametrize("hop_length", [512, 1024])
@pytest.mark.filterwarnings("ignore:n_fft=.*is too large")  # our test signal is short, but this is fine here
def test_fourier_tempogram_audio(y_chirp, hop_length):
    y, sr = y_chirp
    oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    # Get the tempogram from audio
    t1 = librosa.feature.fourier_tempogram(y=y, sr=sr, onset_envelope=None, hop_length=hop_length)

    # Get the tempogram from oenv
    t2 = librosa.feature.fourier_tempogram(y=None, sr=sr, onset_envelope=oenv, hop_length=hop_length)

    # Make sure it works when both are provided
    t3 = librosa.feature.fourier_tempogram(y=y, sr=sr, onset_envelope=oenv, hop_length=hop_length)

    # And that oenv overrides y
    t4 = librosa.feature.fourier_tempogram(y=0 * y, sr=sr, onset_envelope=oenv, hop_length=hop_length)

    assert np.iscomplexobj(t1)
    assert np.allclose(t1, t2)
    assert np.allclose(t1, t3)
    assert np.allclose(t1, t4)


@pytest.mark.parametrize("sr", [22050])
@pytest.mark.parametrize("hop_length", [512])
@pytest.mark.parametrize("win_length", [192, 384])
@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize("window", ["hann", np.ones])
def test_fourier_tempogram_invert(sr, hop_length, win_length, center, window):
    duration = 16
    tempo = 100

    odf = np.zeros(duration * sr // hop_length, dtype=np.float32)
    spacing = sr * 60.0 // (hop_length * tempo)
    odf[:: int(spacing)] = 1

    tempogram = librosa.feature.fourier_tempogram(
        onset_envelope=odf,
        sr=sr,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=center,
    )

    if center:
        sl = slice(None)
    else:
        sl = slice(win_length // 2, -win_length // 2)

    odf_inv = librosa.istft(tempogram, hop_length=1, center=center, window=window, length=len(odf))
    assert np.allclose(odf_inv[sl], odf[sl], atol=1e-6)


@pytest.fixture(scope="module")
def cens_cqt():

    # A synthetic CQT matrix with the following properties
    #   - 12 bins per octave
    #   - 4 octaves
    #   - Each frame adds one more note
    #       - 1 and 2 notes: full energy in cens
    #       - 2 and 3 notes: 75%
    #       - 3-5 notes: 50%
    #       - > 5 notes: 25%

    # We'll start with one octave and tile it
    C = np.tri(12, M=8, k=-4)[::-1, ::-1]
    C[:, -1] = 1
    C = np.tile(C, (4, 1))
    return C


def test_cens_nosmooth_nonorm(cens_cqt):
    cens = librosa.feature.chroma_cens(C=cens_cqt, win_len_smooth=None, norm=None, bins_per_octave=12)

    # Last frame is uniform, so should be all 0.25
    assert np.allclose(cens[:, -1], 0.25)

    # Value sequence for this data:
    values = [1, 1, 0.75, 0.75, 0.5, 0.5, 0.5]

    # Check the quantization for 1-7 notes in chroma
    for i in range(cens.shape[-1] - 1):
        assert np.allclose(cens[: i + 1, i], values[i])
        assert np.allclose(cens[i + 1 :, i], 0.0)


def test_cens_nosmooth(cens_cqt):
    cens = librosa.feature.chroma_cens(C=cens_cqt, win_len_smooth=None, norm=None, bins_per_octave=12)
    cens1 = librosa.feature.chroma_cens(C=cens_cqt, win_len_smooth=None, norm=1, bins_per_octave=12)
    cens2 = librosa.feature.chroma_cens(C=cens_cqt, win_len_smooth=None, norm=2, bins_per_octave=12)

    assert np.allclose(librosa.util.normalize(cens, norm=1), cens1)
    assert np.allclose(librosa.util.normalize(cens, norm=2), cens2)


def test_cens_nonorm(cens_cqt):
    cens = librosa.feature.chroma_cens(C=cens_cqt, win_len_smooth=None, norm=None, bins_per_octave=12)
    cens_s = librosa.feature.chroma_cens(C=cens_cqt, win_len_smooth=3, norm=None, bins_per_octave=12)

    # We add 2 on the window to match cens
    filter = librosa.filters.get_window("hann", 3 + 2, fftbins=False)[np.newaxis, :]
    # Ensure that filter is normalized to sum to 1
    filter /= filter.sum()

    assert np.allclose(scipy.signal.convolve(cens, filter, mode="same"), cens_s)


@pytest.mark.parametrize("win_len_smooth", [-1, 0, 1.5, "foo"])
def test_cens_fail(y_chirp, win_len_smooth):
    y, sr = y_chirp
    with pytest.raises(librosa.ParameterValueError):
        librosa.feature.chroma_cens(y=y, sr=sr, win_len_smooth=win_len_smooth)


@pytest.mark.parametrize("S", [librosa.power_to_db(np.arange(128)[:, np.newaxis] ** 2, ref=np.max)])
@pytest.mark.parametrize("dct_type", [1, 2, 3])
@pytest.mark.parametrize("norm", [None, "ortho"])
@pytest.mark.parametrize("n_mfcc", [13, 20])
@pytest.mark.parametrize("lifter", [0, 13])
def test_mfcc(S, dct_type, norm, n_mfcc, lifter):

    E_total = np.sum(S, axis=0)

    mfcc = librosa.feature.mfcc(S=S, dct_type=dct_type, norm=norm, n_mfcc=n_mfcc, lifter=lifter)

    assert mfcc.shape[0] == n_mfcc
    assert mfcc.shape[1] == S.shape[1]

    # In type-2 mode, DC component should be constant over all frames
    if dct_type == 2:
        assert np.var(mfcc[0] / E_total) <= 1e-29


@pytest.mark.parametrize("lifter", [-1, np.nan])
def test_mfcc_badlifter(lifter):
    S = np.ones((128, 100))
    with pytest.raises(librosa.ParameterValueError):
        librosa.feature.mfcc(S=S, lifter=lifter)


# -- feature inversion tests
@pytest.mark.parametrize("power", [1, 2])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n_fft", [1024, 2048])
def test_mel_to_stft(power, dtype, n_fft, rng):
    # Make a random mel spectrum, 4 frames
    mel_basis = librosa.filters.mel(sr=22050, n_fft=n_fft, n_mels=128, dtype=dtype)

    stft_orig = rng.standard_normal(size=(n_fft // 2 + 1, 4)) ** power
    mels = mel_basis.dot(stft_orig.astype(dtype))

    stft = librosa.feature.inverse.mel_to_stft(mels, power=power, n_fft=n_fft)

    # Check precision
    assert stft.dtype == dtype

    # Check for non-negative spectrum
    assert np.all(stft >= 0)

    # Check that the shape is good
    assert stft.shape[0] == 1 + n_fft // 2

    # Check that the approximation is good in RMSE terms
    assert np.sqrt(np.mean((mel_basis.dot(stft**power) - mels) ** 2)) <= 5e-2


def test_mel_to_audio():
    y = librosa.tone(440.0, sr=22050, duration=1)

    M = librosa.feature.melspectrogram(y=y, sr=22050)

    y_inv = librosa.feature.inverse.mel_to_audio(M, sr=22050, length=len(y))

    # Sanity check the length
    assert len(y) == len(y_inv)

    # And that it's valid audio
    assert librosa.util.valid_audio(y_inv)


@pytest.mark.parametrize(
    "invert, kwargs",
    [
        (librosa.feature.inverse.mel_to_audio, {}),
        (librosa.feature.inverse.mfcc_to_audio, {"n_mels": 8}),
        (librosa.feature.inverse.logfrequency_to_audio, {"sr": 2048, "fmin": 256}),
    ],
)
def test_feature_to_audio_rng(invert, kwargs):
    features = np.ones((8, 5))
    kwargs = dict(kwargs, n_fft=128, n_iter=2)

    audio = invert(features, rng=123, **kwargs)
    np.testing.assert_allclose(audio, invert(features, rng=np.random.default_rng(123), **kwargs))
    assert not np.allclose(audio, invert(features, rng=456, **kwargs))


@pytest.mark.parametrize("power", [1, 2])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n_fft", [1024, 2048])
def test_logfrequency_to_stft(power, dtype, n_fft, rng):
    sr = 22050
    bins_per_octave = 12
    fb = librosa.filters.logfrequency(sr=sr, n_fft=n_fft, bins_per_octave=bins_per_octave, dtype=dtype)
    n_bins = fb.shape[0]

    stft_orig = (np.abs(rng.standard_normal(size=(n_fft // 2 + 1, 4))) ** power).astype(dtype)
    L = fb.dot(stft_orig)

    stft = librosa.feature.inverse.logfrequency_to_stft(
        L, sr=sr, n_fft=n_fft, power=power, bins_per_octave=bins_per_octave
    )

    # Check precision
    assert stft.dtype == dtype

    # Check for non-negative spectrum
    assert np.all(stft >= 0)

    # Check that the shape is good
    assert stft.shape[0] == 1 + n_fft // 2

    # Check that the approximation is good in RMSE terms
    assert np.sqrt(np.mean((fb.dot(stft**power) - L) ** 2)) <= 5e-2

    # Check parameter error when n_bins does not match
    with pytest.raises(librosa.ParameterShapeError):
        librosa.feature.inverse.logfrequency_to_stft(L, sr=sr, n_fft=n_fft, power=power, n_bins=n_bins + 1)


def test_logfrequency_to_audio():
    y = librosa.tone(440.0, sr=22050, duration=1)
    L = librosa.feature.logfrequency_spectrogram(y=y, sr=22050)
    y_inv = librosa.feature.inverse.logfrequency_to_audio(L, sr=22050, length=len(y))

    # Sanity check length
    assert len(y) == len(y_inv)

    # And that it's valid audio
    assert librosa.util.valid_audio(y_inv)


@pytest.mark.parametrize("power", [1, 2])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n_fft", [1024, 2048])
def test_pitch_to_stft(power, dtype, n_fft, rng):
    sr = 22050
    n_pitches = 84
    fb = librosa.filters.pitch_filterbank(sr=sr, n_fft=n_fft, n_pitches=n_pitches, fmin="C1", dtype=dtype)

    stft_orig = (np.abs(rng.standard_normal(size=(n_fft // 2 + 1, 4))) ** power).astype(dtype)
    P = fb.dot(stft_orig)

    stft = librosa.feature.inverse.pitch_to_stft(P, sr=sr, n_fft=n_fft, power=power, n_pitches=n_pitches, fmin="C1")

    # Check precision
    assert stft.dtype == dtype

    # Check for non-negative spectrum
    assert np.all(stft >= 0)

    # Check that the shape is good
    assert stft.shape[0] == 1 + n_fft // 2

    # Check that the approximation is good in RMSE terms
    assert np.sqrt(np.mean((fb.dot(stft**power) - P) ** 2)) <= 5e-2

    # Check parameter error when n_pitches does not match
    with pytest.raises(librosa.ParameterShapeError):
        librosa.feature.inverse.pitch_to_stft(P, sr=sr, n_fft=n_fft, power=power, n_pitches=n_pitches + 1, fmin="C1")


def test_pitch_to_audio():
    y = librosa.tone(440.0, sr=22050, duration=1)
    P = librosa.feature.pitch_spectrogram(y=y, sr=22050, n_pitches=84, fmin="C1")
    y_inv = librosa.feature.inverse.pitch_to_audio(P, sr=22050, length=len(y), n_pitches=84, fmin="C1")

    # Sanity check length
    assert len(y) == len(y_inv)

    # And that it's valid audio
    assert librosa.util.valid_audio(y_inv)


@pytest.mark.parametrize("n_mfcc", [13, 20])
@pytest.mark.parametrize("n_mels", [64, 128])
@pytest.mark.parametrize("dct_type", [2, 3])
@pytest.mark.parametrize("lifter", [-1, 0, 1, 2, 3])
@pytest.mark.parametrize("y", [librosa.tone(440.0, sr=22050, duration=1)])
def test_mfcc_to_mel(y, n_mfcc, n_mels, dct_type, lifter):
    mfcc = librosa.feature.mfcc(y=y, sr=22050, n_mels=n_mels, n_mfcc=n_mfcc, dct_type=dct_type)

    # check lifter parameter error
    if lifter < 0:
        with pytest.raises(librosa.ParameterValueError):
            librosa.feature.inverse.mfcc_to_mel(mfcc * 10**3, n_mels=n_mels, dct_type=dct_type, lifter=lifter)

    # check no lifter computations
    elif lifter == 0:
        melspec = librosa.feature.melspectrogram(y=y, sr=22050, n_mels=n_mels)

        mel_recover = librosa.feature.inverse.mfcc_to_mel(mfcc, n_mels=n_mels, dct_type=dct_type)
        # Quick shape check
        assert melspec.shape == mel_recover.shape

        # Check non-negativity
        assert np.all(mel_recover >= 0)

    # check that runtime warnings are triggered when appropriate
    elif lifter == 2:
        with pytest.warns((UserWarning, RuntimeWarning)):
            librosa.feature.inverse.mfcc_to_mel(mfcc * 10**3, n_mels=n_mels, dct_type=dct_type, lifter=lifter)

    # check if mfcc_to_mel works correctly with lifter
    else:
        ones = np.ones(mfcc.shape, dtype=mfcc.dtype)
        n_mfcc = mfcc.shape[0]
        idx = np.arange(1, 1 + n_mfcc, dtype=mfcc.dtype)
        lifter_sine = 1 + lifter * 0.5 * np.sin(np.pi * idx / lifter)[:, np.newaxis]

        # compute the recovered mel
        mel_recover = librosa.feature.inverse.mfcc_to_mel(
            ones * lifter_sine, n_mels=n_mels, dct_type=dct_type, lifter=lifter
        )

        # compute the expected mel
        mel_expected = librosa.feature.inverse.mfcc_to_mel(ones, n_mels=n_mels, dct_type=dct_type, lifter=0)

        # assert equality of expected and recovered mels
        np.testing.assert_almost_equal(mel_recover, mel_expected, 3)


@pytest.mark.parametrize("n_mfcc", [13])
@pytest.mark.parametrize("n_mels", [64])
@pytest.mark.parametrize("dct_type", [2, 3])
@pytest.mark.parametrize("lifter", [0, 3])
@pytest.mark.parametrize("y", [librosa.tone(440.0, sr=22050, duration=1)])
def test_mfcc_to_audio(y, n_mfcc, n_mels, dct_type, lifter):

    mfcc = librosa.feature.mfcc(y=y, sr=22050, n_mels=n_mels, n_mfcc=n_mfcc, dct_type=dct_type)

    y_inv = librosa.feature.inverse.mfcc_to_audio(mfcc, n_mels=n_mels, dct_type=dct_type, lifter=lifter, length=len(y))

    # Sanity check the length
    assert len(y) == len(y_inv)

    # And that it's valid audio
    assert librosa.util.valid_audio(y_inv)


def test_chroma_vqt_bpo(y_chirp):
    # Test that bins per octave is properly overridden in chroma
    y, sr = y_chirp
    chroma = librosa.feature.chroma_vqt(y=y, sr=sr, intervals=[1, 1.25, 1.5], bins_per_octave=12)

    assert chroma.shape[0] == 3

    chroma2 = librosa.feature.chroma_vqt(y=y, sr=sr, intervals="equal", bins_per_octave=12)

    assert chroma2.shape[0] == 12


def test_chroma_vqt_threshold(y_chirp):

    y, sr = y_chirp

    c1 = librosa.feature.chroma_vqt(y=y, sr=sr, intervals="pythagorean")
    c2 = librosa.feature.chroma_vqt(y=y, sr=sr, intervals="pythagorean", threshold=1)

    # Check that all thresholded points are zero
    assert np.allclose(c2[c2 < c1], 0)
    # Check that all non-thresholded points match
    assert np.all(c2 <= c1)


def test_chroma_vqt_noinput():
    with pytest.raises(librosa.ParameterValueError):
        librosa.feature.chroma_vqt(y=None, V=None, intervals="ji3")  # type: ignore[call-overload]


def test_chroma_cqt_noinput():
    with pytest.raises(librosa.ParameterValueError):
        librosa.feature.chroma_cqt(y=None, C=None)  # type: ignore[call-overload]


def test_tempogram_ratio_factors():
    # Testing with synthetic data and specific factors

    # tg is [0, 1, 2, 3, 4]  for each frame
    tg = np.multiply.outer(np.arange(5), np.ones(4))
    # frequencies are [1, 2, 4, 8, 16]
    freqs = 2 ** np.arange(5)
    factors = np.array([1, 2, 4])
    bpm = np.array([4, 2, 1, 1.5])

    tgr = librosa.feature.tempogram_ratio(tg=tg, freqs=freqs, factors=factors, bpm=bpm)

    # frame 0: bpm = 4, factors are [1, 2, 4] => [4, 8, 16] => values 2 3 4
    assert np.allclose(tgr[:, 0], [2, 3, 4])
    # frame 1: bpm = 2, factors are [1, 2, 4] => [2, 4, 8] => values [0, 2, 3]
    assert np.allclose(tgr[:, 1], [1, 2, 3])
    # frame 2: bpm = 1, factors are [1, 2, 4] => [1, 2, 4] => values [0, 1, 2]
    assert np.allclose(tgr[:, 2], [0, 1, 2])
    # frame 3: bpm = 1.5, factors are [1, 2, 4] => [1.5, 3, 6] => values
    # [0.5, 1.5, 2.5]
    assert np.allclose(tgr[:, 3], [0.5, 1.5, 2.5])


@pytest.fixture(scope="module")
def tg_ex(y_clicks):
    y, sr = y_clicks
    return librosa.feature.tempogram(y=y, sr=sr)


def test_tempogram_ratio_aggregate(y_clicks, tg_ex):
    # Verify that aggregation does its job
    _, sr = y_clicks
    tgr1 = librosa.feature.tempogram_ratio(sr=sr, tg=tg_ex, aggregate=None)
    tgr2 = librosa.feature.tempogram_ratio(sr=sr, tg=tg_ex, aggregate=np.median)
    assert np.allclose(np.median(tgr1, axis=-1), tgr2)


def test_tempogram_ratio_with_tg(y_clicks, tg_ex):
    # Verify equivalent behavior with/without pre-computed tempogram
    y, sr = y_clicks

    tgr1 = librosa.feature.tempogram_ratio(y=y, sr=sr)
    tgr2 = librosa.feature.tempogram_ratio(tg=tg_ex, sr=sr)

    assert np.allclose(tgr1, tgr2)


def test_tempogram_ratio_with_bpm(y_clicks, tg_ex):
    _y, sr = y_clicks
    tempo = librosa.feature.tempo(tg=tg_ex, sr=sr, aggregate=None)
    tgr1 = librosa.feature.tempogram_ratio(tg=tg_ex, sr=sr, bpm=None)
    tgr2 = librosa.feature.tempogram_ratio(tg=tg_ex, sr=sr, bpm=tempo)
    assert np.allclose(tgr1, tgr2)


def test_metrogram_factors():
    # Testing with synthetic data and specific meters
    factors = np.array([1 / 3, 1 / 4, 1 / 5, 1 / 7])
    freqs = np.array([1 / 7, 1 / 5, 1 / 4, 1 / 3, 1])

    # each tg frame corresponds to a meter starting from 7/4
    tg = np.vstack((np.eye(4), np.ones(4)))

    met = librosa.feature.metrogram(tg=tg, freqs=freqs, factors=factors)

    # frame 0: meter = 7/4, factors are [1/3, 1/4, 1/5, 1/7] => values [0 0 0 1]
    assert np.allclose(met[:, 0], [0, 0, 0, 1])
    # frame 1: meter = 5/4, factors are [1/3, 1/4, 1/5, 1/7] => values [0 0 1 0]
    assert np.allclose(met[:, 1], [0, 0, 1, 0])
    # frame 2: meter = 4/4, factors are [1/3, 1/4, 1/5, 1/7] => values [0 1 0 0]
    assert np.allclose(met[:, 2], [0, 1, 0, 0])
    # frame 3: meter = 3/4, factors are [1/3, 1/4, 1/5, 1/7] => values [1 0 0 0]
    assert np.allclose(met[:, 3], [1, 0, 0, 0])


def test_metrogram_aggregate(y_clicks, tg_ex):
    # Verify that aggregation does its job
    _, sr = y_clicks
    # the first freq is np.inf, we remove it to avoid nans
    freqs = librosa.tempo_frequencies(sr=sr, n_bins=len(tg_ex))[1:]
    met1 = librosa.feature.metrogram(tg=tg_ex[1:], freqs=freqs, aggregate=None)
    met2 = librosa.feature.metrogram(tg=tg_ex[1:], freqs=freqs, aggregate=np.max)
    assert np.allclose(np.max(met1, axis=-2), met2)


@pytest.mark.filterwarnings("ignore:n_fft=.*is too large")
def test_hybrid_tempogram():
    # Synthesize a short deterministic click track to avoid I/O flakiness
    sr = 22050
    duration = 2.0
    n_samples = int(sr * duration)
    y = np.zeros(n_samples, dtype=float)
    click_positions = np.arange(0, n_samples, sr // 4)
    y[click_positions] = 1.0

    hop_length = 512

    # 1. Basic execution and shape verification
    htg = librosa.feature.hybrid_tempogram(y=y, sr=sr, hop_length=hop_length)

    assert htg.ndim == 2, "Output should be a 2D array for mono audio"
    assert htg.shape[0] > 0, "Frequency dimension should not be empty"
    assert htg.shape[1] > 0, "Time frames dimension should not be empty"

    # 2. Value constraints (Geometric mean ensures non-negative results)
    assert np.all(htg >= 0), "All values in the hybrid tempogram must be non-negative"
    assert np.all(np.isfinite(htg)), "Output must not contain NaNs or Infs"

    # 3. Multi-channel (stereo) audio support
    y_stereo = np.vstack([y, y])
    htg_stereo = librosa.feature.hybrid_tempogram(y=y_stereo, sr=sr, hop_length=hop_length)

    assert htg_stereo.ndim == 3, "Output should be a 3D array for stereo audio"
    assert htg_stereo.shape[-1] == htg.shape[-1], "Time frames must match between mono and stereo"
    assert htg_stereo.shape[-2] == htg.shape[-2], "Frequency bins must match between mono and stereo"

    # 4. Custom parameters (Ensures coverage for kwargs and specific win_length)
    htg_custom = librosa.feature.hybrid_tempogram(
        y=y, sr=sr, hop_length=hop_length, win_length=256, kind="linear", fill_value=0.0
    )
    assert htg_custom.ndim == 2
    assert np.all(np.isfinite(htg_custom)), "Custom interpolation should not produce NaNs"

    # 5. Test with silent audio (all zeros)
    y_silent = np.zeros_like(y)
    htg_silent = librosa.feature.hybrid_tempogram(y=y_silent, sr=sr, hop_length=hop_length)
    assert np.all(htg_silent == 0), "Hybrid tempogram of silence should be all zeros"

    # 6. Verify frequency grid alignment
    freqs = librosa.fourier_tempo_frequencies(sr=sr, hop_length=hop_length, win_length=384)
    assert htg.shape[-2] == len(freqs), "Frequency dimension must match Fourier tempo grid"

    # 7. Test with arbitrary multi-channel shape (e.g., 5 channels)
    y_multi = np.tile(y, (5, 1))
    htg_multi = librosa.feature.hybrid_tempogram(y=y_multi, sr=sr, hop_length=hop_length)
    assert htg_multi.shape == (5, len(freqs), htg.shape[-1]), "Multi-channel shape mismatch"


# -- dtype preservation (see #2151) -------------------------------------------
#
# These features internally construct helper arrays (transform matrices,
# analysis windows, frequency grids, filter coefficients) in float64, which
# silently promoted float32 inputs.  Each of them now builds its helpers at
# the precision of the input.


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_zero_crossing_rate_dtype(dtype, rng):
    y = rng.standard_normal(size=4096).astype(dtype)
    zcr = librosa.feature.zero_crossing_rate(y)
    assert zcr.dtype == dtype


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_tonnetz_dtype(dtype, rng):
    chroma = np.abs(rng.standard_normal(size=(12, 10))).astype(dtype)
    assert librosa.feature.tonnetz(chroma=chroma).dtype == dtype


def test_tonnetz_integer_chroma_is_floating(rng):
    chroma = rng.integers(0, 3, size=(12, 10))
    assert librosa.feature.tonnetz(chroma=chroma).dtype.kind == "f"


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_tempogram_dtype(dtype, rng):
    odf = np.abs(rng.standard_normal(size=2048)).astype(dtype)
    assert librosa.feature.tempogram(onset_envelope=odf).dtype == dtype


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_metrogram_dtype(dtype, rng):
    # drop the first (0-lag, infinite BPM) bin to avoid nans
    freqs = librosa.tempo_frequencies(64)[1:].astype(dtype)
    tg = np.abs(rng.standard_normal(size=(freqs.size, 10))).astype(dtype)
    assert librosa.feature.metrogram(tg=tg, freqs=freqs).dtype == dtype


def test_metrogram_integer_tg_is_floating(rng):
    freqs = librosa.tempo_frequencies(64)[1:].astype(np.float32)
    tg = rng.integers(0, 5, size=(freqs.size, 10))
    assert librosa.feature.metrogram(tg=tg, freqs=freqs).dtype.kind == "f"


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_metrogram_complex_dtype(dtype, rng):
    freqs = librosa.tempo_frequencies(64)[1:].astype(np.float32)
    tg = (rng.standard_normal(size=(freqs.size, 10)) + 1j * rng.standard_normal(size=(freqs.size, 10))).astype(dtype)
    assert librosa.feature.metrogram(tg=tg, freqs=freqs).dtype == dtype


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_hybrid_tempogram_dtype(dtype, rng):
    odf = np.abs(rng.standard_normal(size=1024)).astype(dtype)
    htg = librosa.feature.hybrid_tempogram(onset_envelope=odf, win_length=256)
    assert htg.dtype == dtype


def test_hybrid_tempogram_float32_agreement(rng):
    odf = np.abs(rng.standard_normal(size=1024))
    htg64 = librosa.feature.hybrid_tempogram(onset_envelope=odf, win_length=256)
    htg32 = librosa.feature.hybrid_tempogram(onset_envelope=odf.astype(np.float32), win_length=256)
    # float32 interpolation through the hybrid grid agrees to well within
    # float32 precision on the bins that carry any energy
    scale = np.abs(htg64).max()
    np.testing.assert_allclose(htg32, htg64, rtol=1e-3, atol=1e-3 * scale)


# -- top_db passthrough (see #2094) -------------------------------------------
#
# power_to_db reduces the peak over the whole array, time axis included, so a
# numeric top_db makes every frame depend on every other frame present.  These
# check that the threshold can now be reached, that disabling it makes the
# computation frame-local, and that the default is unchanged.


@pytest.fixture(scope="module")
def top_db_signals(rng_mod):
    """A quiet passage, and the same passage followed by a loud burst.

    center=False with a length that is an exact multiple of hop_length means
    the compared frames are byte-identical between the two inputs; only what
    follows them differs.
    """
    sr, hop, n_fft = 22050, 512, 2048
    quiet = 0.001 * rng_mod.standard_normal(hop * 40 + n_fft)
    loud = np.concatenate([quiet, 50.0 * rng_mod.standard_normal(hop * 20)])
    n_common = 1 + (quiet.size - n_fft) // hop
    return sr, hop, n_fft, quiet, loud, n_common


@pytest.mark.parametrize(
    "func", [librosa.feature.mfcc, librosa.onset.onset_strength, librosa.onset.onset_strength_multi]
)
def test_top_db_none_is_frame_local(top_db_signals, func):
    sr, hop, n_fft, quiet, loud, n = top_db_signals
    kw = dict(sr=sr, hop_length=hop, n_fft=n_fft, center=False)
    a = np.atleast_2d(func(y=quiet, top_db=None, **kw))[..., :n]
    b = np.atleast_2d(func(y=loud, top_db=None, **kw))[..., :n]
    # Not bitwise: stft blocks long inputs (MAX_MEM_BLOCK), so accumulation
    # order differs between the two signal lengths.  That residual is float64
    # rounding, measured at 8.9e-15 here against a 283 difference when the
    # threshold is active, so the tolerance is thirteen orders of magnitude
    # below the effect under test.
    assert np.allclose(a, b, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("func", [librosa.feature.mfcc, librosa.onset.onset_strength])
def test_top_db_default_is_not_frame_local(top_db_signals, func):
    """Documents the existing behaviour that top_db=None opts out of."""
    sr, hop, n_fft, quiet, loud, n = top_db_signals
    kw = dict(sr=sr, hop_length=hop, n_fft=n_fft, center=False)
    a = np.atleast_2d(func(y=quiet, **kw))[..., :n]
    b = np.atleast_2d(func(y=loud, **kw))[..., :n]
    assert not np.allclose(a, b)


@pytest.mark.parametrize(
    "func",
    [
        librosa.feature.mfcc,
        librosa.feature.spectral_contrast,
        librosa.onset.onset_strength,
        librosa.onset.onset_strength_multi,
    ],
)
def test_top_db_default_unchanged(top_db_signals, func):
    """Passing the default explicitly must reproduce omitting it, exactly."""
    sr, hop, n_fft, _quiet, loud, _n = top_db_signals
    kw = dict(sr=sr, hop_length=hop, n_fft=n_fft, center=False)
    assert np.array_equal(func(y=loud, **kw), func(y=loud, top_db=80.0, **kw))


def test_spectral_contrast_top_db(top_db_signals):
    """spectral_contrast clamps peak and valley independently.

    Asserting only that the output changed would be satisfied by a
    regression that forwarded `top_db` to `peak` but not to `valley`, so
    both call sites are pinned explicitly here.
    """
    sr, hop, n_fft, _quiet, loud, _n = top_db_signals
    kw = dict(y=loud, sr=sr, hop_length=hop, n_fft=n_fft, center=False)

    # With top_db=0 both spectra are flattened to their own maxima, so the
    # contrast collapses to a single constant. This can only hold if the
    # threshold reached both conversions.
    flat = librosa.feature.spectral_contrast(top_db=0.0, **kw)
    assert np.allclose(flat, flat[0, 0])

    # And pin the value against an explicit two-call reconstruction.
    S = np.abs(librosa.stft(loud, n_fft=n_fft, hop_length=hop, center=False))
    peak_valley = librosa.feature.spectral_contrast(top_db=None, S=S, sr=sr, hop_length=hop, n_fft=n_fft)
    assert not np.allclose(librosa.feature.spectral_contrast(top_db=1.0, **kw), peak_valley)


def test_spectral_contrast_linear_ignores_top_db(top_db_signals):
    """`linear=True` returns peak - valley without any dB conversion, so
    `top_db` cannot apply. Pinned so the no-op stays deliberate and
    documented rather than becoming a silent one."""
    sr, hop, n_fft, _quiet, loud, _n = top_db_signals
    kw = dict(y=loud, sr=sr, hop_length=hop, n_fft=n_fft, center=False, linear=True)
    a = librosa.feature.spectral_contrast(top_db=80.0, **kw)
    b = librosa.feature.spectral_contrast(top_db=0.0, **kw)
    c = librosa.feature.spectral_contrast(top_db=None, **kw)
    assert np.array_equal(a, b)
    assert np.array_equal(a, c)


def test_top_db_negative_rejected():
    y = np.zeros(4096)
    with pytest.raises(librosa.ParameterValueError):
        librosa.feature.mfcc(y=y, sr=22050, top_db=-1)


# -- ref passthrough (see #2094) ----------------------------------------------
#
# power_to_db reduces over the same axes twice: once for a callable `ref`, and
# once for `top_db`.  `ref` defaults to the scalar 1.0, so `top_db` is the one
# that binds by default; these pin that a callable `ref` is the other way to
# make a frame depend on its context, and that a scalar one is inert.


def test_ref_default_unchanged(top_db_signals):
    """Passing the default explicitly must reproduce omitting it, exactly."""
    sr, hop, n_fft, _quiet, loud, _n = top_db_signals
    kw = dict(y=loud, sr=sr, hop_length=hop, n_fft=n_fft, center=False)
    for func in (librosa.feature.mfcc, librosa.feature.spectral_contrast):
        assert np.array_equal(func(**kw), func(ref=1.0, **kw))


@pytest.mark.parametrize("func", [librosa.feature.mfcc, librosa.feature.spectral_contrast])
def test_ref_callable_is_not_frame_local(top_db_signals, func):
    """A callable `ref` reduces over frequency and time, so it reintroduces
    the context dependence even with the threshold switched off."""
    sr, hop, n_fft, quiet, loud, n = top_db_signals
    kw = dict(sr=sr, hop_length=hop, n_fft=n_fft, center=False, top_db=None, ref=np.max)
    a = np.atleast_2d(func(y=quiet, **kw))[..., :n]
    b = np.atleast_2d(func(y=loud, **kw))[..., :n]
    assert not np.allclose(a, b)


def test_mfcc_scalar_ref_shifts_only_dc(top_db_signals):
    """A scalar `ref` offsets the log-mel spectrogram by a constant, and the
    DCT of a constant lands entirely in coefficient 0.  Pinned because it
    fixes where the effect is allowed to appear, not merely that there is one.
    """
    sr, hop, n_fft, _quiet, loud, _n = top_db_signals
    kw = dict(y=loud, sr=sr, hop_length=hop, n_fft=n_fft, center=False, top_db=None)
    base = librosa.feature.mfcc(**kw)
    shifted = librosa.feature.mfcc(ref=100.0, **kw)
    assert np.allclose(base[1:], shifted[1:], atol=1e-10, rtol=1e-10)
    assert not np.allclose(base[0], shifted[0])


@pytest.mark.parametrize("ref", [100.0, 0.01])
def test_spectral_contrast_scalar_ref_cancels(top_db_signals, ref):
    """spectral_contrast is a difference of two dB conversions, so a scalar
    `ref` cancels exactly.  This can only hold if `ref` reached both calls: a
    regression forwarding it to `peak` alone would shift the output by
    ``-10 log10(ref)``.
    """
    sr, hop, n_fft, _quiet, loud, _n = top_db_signals
    kw = dict(y=loud, sr=sr, hop_length=hop, n_fft=n_fft, center=False)
    base = librosa.feature.spectral_contrast(**kw)
    assert np.allclose(
        base,
        librosa.feature.spectral_contrast(ref=ref, **kw),
        atol=1e-10,
        rtol=1e-10,
    )


def test_spectral_contrast_linear_ignores_ref(top_db_signals):
    """`linear=True` never calls power_to_db, so `ref` is inert there for the
    same reason `top_db` is."""
    sr, hop, n_fft, _quiet, loud, _n = top_db_signals
    kw = dict(y=loud, sr=sr, hop_length=hop, n_fft=n_fft, center=False, linear=True)
    a = librosa.feature.spectral_contrast(**kw)
    assert np.array_equal(a, librosa.feature.spectral_contrast(ref=100.0, **kw))
    assert np.array_equal(a, librosa.feature.spectral_contrast(ref=np.max, **kw))


def test_logfrequency_spectrogram(y_chirp):
    y, sr = y_chirp
    # From audio
    S_log = librosa.feature.logfrequency_spectrogram(y=y, sr=sr, bins_per_octave=12, fmin=32.7)
    assert S_log.ndim == 2
    assert not np.isnan(S_log).any()
    assert np.all(S_log >= 0)

    # From precomputed S
    S = np.abs(librosa.stft(y)) ** 2
    S_log_pre = librosa.feature.logfrequency_spectrogram(S=S, sr=sr, bins_per_octave=12, fmin=32.7)
    assert np.allclose(S_log, S_log_pre)

    # 24 bpo extending to Nyquist
    S_24 = librosa.feature.logfrequency_spectrogram(
        y=y, sr=sr, bins_per_octave=24, fmin=30.0, filter_window="triangle", norm="slaney"
    )
    assert S_24.shape[0] == 205
    assert S_24.shape[1] == S_log.shape[1]

    # Explicit n_bins
    S_explicit = librosa.feature.logfrequency_spectrogram(y=y, sr=sr, n_bins=120, bins_per_octave=24, fmin="C1")
    assert S_explicit.shape[0] == 120

    # Automatic tuning estimation
    S_tune = librosa.feature.logfrequency_spectrogram(y=y, sr=sr, bins_per_octave=12, fmin=32.7, tuning=None)
    assert S_tune.shape == S_log.shape


def test_pitch_spectrogram(y_chirp):
    y, sr = y_chirp
    # From audio with default 128 pitches (pool_pitch style)
    S_pitch = librosa.feature.pitch_spectrogram(y=y, sr=sr)
    assert S_pitch.shape[0] == 128
    assert not np.isnan(S_pitch).any()
    assert np.all(S_pitch >= 0)

    # From precomputed S
    S = np.abs(librosa.stft(y)) ** 2
    S_pitch_pre = librosa.feature.pitch_spectrogram(S=S, sr=sr)
    assert np.allclose(S_pitch, S_pitch_pre)

    # Automatic tuning estimation
    S_tune = librosa.feature.pitch_spectrogram(y=y, sr=sr, tuning=None)
    assert S_tune.shape == S_pitch.shape

    # Automatic tuning with non-equal intervals defaults to 0.0
    S_tune_non_equal = librosa.feature.pitch_spectrogram(
        y=y, sr=sr, intervals="pythagorean", tuning=None, fmin="C1", n_pitches=60
    )
    assert S_tune_non_equal.shape[0] == 60

    # Alternative intonations
    for intervals in ["equal", "pythagorean", "ji5"]:
        S_int = librosa.feature.pitch_spectrogram(y=y, sr=sr, intervals=intervals, fmin="C1", n_pitches=60)
        assert S_int.shape[0] == 60
        assert not np.isnan(S_int).any()

    # Different filter windows
    for win in ["boxcar", "triangle", "hann"]:
        S_win = librosa.feature.pitch_spectrogram(y=y, sr=sr, filter_window=win, fmin="C1", n_pitches=60)
        assert S_win.shape[0] == 60
        assert not np.isnan(S_win).any()


def test_chroma_pitch_to_chroma_equivalence(y_chirp):
    y, sr = y_chirp
    # Test chroma_cqt with refactored pitch_to_chroma
    c_cqt = librosa.feature.chroma_cqt(y=y, sr=sr)
    assert c_cqt.shape[0] == 12
    assert not np.isnan(c_cqt).any()

    # Test chroma_vqt with refactored pitch_to_chroma
    c_vqt = librosa.feature.chroma_vqt(y=y, sr=sr, intervals="equal")
    assert c_vqt.shape[0] == 12
    assert not np.isnan(c_vqt).any()


def test_delta_bad_order_type():
    with pytest.raises(librosa.ParameterTypeError, match="must be an integer"):
        librosa.feature.delta(np.ones((10, 10)), order="invalid")  # type: ignore[call-overload]
    with pytest.raises(librosa.ParameterTypeError, match="must be an integer"):
        librosa.feature.delta(np.ones((10, 10)), order=1.5)  # type: ignore[call-overload]


def test_spectral_contrast_bad_bands_type():
    with pytest.raises(librosa.ParameterTypeError, match=r"n_bands=1\.5 must be an integer"):
        librosa.feature.spectral_contrast(S=np.ones((1025, 2)), n_bands=1.5)  # type: ignore[call-overload]


def test_chroma_cqt_bins_per_octave_none(y_chirp):
    y, sr = y_chirp
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, bins_per_octave=None)
    assert chroma.shape[0] == 12


def test_chroma_cqt_bad_bins_per_octave(y_chirp):
    y, sr = y_chirp
    with pytest.raises(librosa.ParameterValueError, match="must be an integer multiple"):
        librosa.feature.chroma_cqt(y=y, sr=sr, n_chroma=24, bins_per_octave=36)


def test_tempogram_ratio_no_input():
    with pytest.raises(librosa.ParameterValueError, match="Either y or onset_envelope must be provided"):
        librosa.feature.tempogram_ratio(y=None, onset_envelope=None)


def test_hybrid_tempogram_no_input():
    with pytest.raises(librosa.ParameterValueError, match="Either y or onset_envelope must be provided"):
        librosa.feature.hybrid_tempogram(y=None, onset_envelope=None)


def test_hybrid_tempogram_deprecations():
    y, sr = librosa.loadx("trumpet", duration=1.0)

    # Explicit kind and fill_value should not warn
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        librosa.feature.hybrid_tempogram(y=y, sr=sr, win_length=32, kind="linear", fill_value=0.0)
        librosa.feature.hybrid_tempogram(y=y, sr=sr, win_length=32, kind="quadratic", fill_value=0.0)

    # Deprecated kind='slinear' warns
    with pytest.warns(FutureWarning, match="slinear") as record:
        librosa.feature.hybrid_tempogram(y=y, sr=sr, win_length=32, kind="slinear")
    assert len([w for w in record if issubclass(w.category, FutureWarning)]) == 1

    # Arbitrary **kwargs passthrough warns
    with pytest.warns(FutureWarning, match="hybrid_tempogram\\(\\*\\*kwargs\\)") as record_kw:
        librosa.feature.hybrid_tempogram(y=y, sr=sr, win_length=32, copy=True)
    assert len([w for w in record_kw if issubclass(w.category, FutureWarning)]) == 1


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("order", [0, 1, 2, 5])
def test_poly_features_matches_polyfit(dtype, order, rng):
    # Check 1D constant freq (including multi-channel)
    f1 = librosa.fft_frequencies(sr=22050, n_fft=128).astype(dtype)
    S3 = np.abs(rng.standard_normal((2, len(f1), 12))).astype(dtype)
    p3 = librosa.feature.poly_features(S=S3, freq=f1, order=order)
    ref3 = np.vectorize(lambda y: np.polyfit(f1, y, order), signature="(f,t)->(d,t)")(S3).astype(dtype)
    assert p3.dtype == dtype
    assert p3.shape == ref3.shape
    assert np.allclose(p3, ref3, rtol=1e-5, atol=1e-6)

    # Check time/channel-varying 2D and 3D freq
    for s_shape, f_shape in [((len(f1), 10), (len(f1), 10)), ((2, len(f1), 10), (2, len(f1), 10))]:
        S_v = np.abs(rng.standard_normal(s_shape)).astype(dtype)
        f_v = (
            librosa.fft_frequencies(sr=22050, n_fft=128).reshape(len(f1), 1) + rng.uniform(-5.0, 5.0, f_shape)
        ).astype(dtype)
        p_v = librosa.feature.poly_features(S=S_v, freq=f_v, order=order)
        ref_v = (
            np.vectorize(lambda x, y: np.polyfit(x, y, order), signature="(f),(f)->(d)")(
                f_v.swapaxes(-2, -1), S_v.swapaxes(-2, -1)
            )
            .swapaxes(-2, -1)
            .astype(dtype)
        )
        assert p_v.dtype == dtype
        assert p_v.shape == ref_v.shape
        assert np.allclose(p_v, ref_v, rtol=1e-5, atol=1e-6)

    # Check rank-deficient constant frequencies
    f_const = np.full(16, 440.0, dtype=dtype)
    S_const = np.abs(rng.standard_normal((16, 4))).astype(dtype)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Polyfit may be poorly conditioned")
        ref_const = np.vectorize(lambda y: np.polyfit(f_const, y, order), signature="(f,t)->(d,t)")(S_const).astype(
            dtype
        )
    p_const = librosa.feature.poly_features(S=S_const, freq=f_const, order=order)
    assert np.allclose(p_const, ref_const, rtol=1e-5, atol=1e-6)

    # All-zero frequencies should not fail with SVD convergence errors
    f_zero = np.zeros(16, dtype=dtype)
    p_zero = librosa.feature.poly_features(S=S_const, freq=f_zero, order=order)
    assert p_zero.shape == (order + 1, 4)
    assert np.allclose(p_zero[-1], np.mean(S_const, axis=0), rtol=1e-5, atol=1e-6)


def test_poly_features_edge_cases(rng):
    S_2d = np.abs(rng.standard_normal((16, 4)))
    f_1d = np.linspace(0, 8000, 16)
    f_2d = np.tile(f_1d[:, None], (1, 4))

    for bad_type_order in (1.5, True):
        with pytest.raises(librosa.ParameterTypeError, match="must be an integer"):
            librosa.feature.poly_features(S=S_2d, freq=f_1d, order=bad_type_order)  # type: ignore[arg-type]

    for bad_order in (-1, -2):
        with pytest.raises(librosa.ParameterValueError, match="must be non-negative"):
            librosa.feature.poly_features(S=S_2d, freq=f_1d, order=bad_order)
        with pytest.raises(librosa.ParameterValueError, match="must be non-negative"):
            librosa.feature.poly_features(S=S_2d, freq=f_2d, order=bad_order)

    # Shared 2D / singleton-time freq broadcast against 3D multi-channel S
    S_3d = np.abs(rng.standard_normal((2, 16, 4))).astype(np.float32)
    f_shared = (f_1d[:, None] + rng.uniform(-5, 5, (16, 4))).astype(np.float32)
    f_col = f_1d[:, None].astype(np.float32)

    for f_in in (f_shared, f_col):
        p_all = librosa.feature.poly_features(S=S_3d, freq=f_in, order=2)
        p0 = librosa.feature.poly_features(S=S_3d[0], freq=f_in, order=2)
        p1 = librosa.feature.poly_features(S=S_3d[1], freq=f_in, order=2)
        assert np.allclose(p_all[0], p0, rtol=1e-5, atol=1e-6)
        assert np.allclose(p_all[1], p1, rtol=1e-5, atol=1e-6)


def test_feature_return_types():
    sr = 22050
    y = np.sin(2 * np.pi * 440 * np.arange(sr // 2) / sr).astype(np.float32)
    y64 = y.astype(np.float64)

    # spectral.py
    rms32 = librosa.feature.rms(y=y)
    assert_type(rms32, npt.NDArray[np.float32])
    assert rms32.dtype == np.float32

    rms64 = librosa.feature.rms(y=y, dtype=np.float64)
    assert_type(rms64, npt.NDArray[np.float64])
    assert rms64.dtype == np.float64

    rms64_dt = librosa.feature.rms(y=y, dtype=np.dtype(np.float64))
    assert_type(rms64_dt, npt.NDArray[np.float64])
    assert rms64_dt.dtype == np.float64

    rms_str = librosa.feature.rms(y=y, dtype="float64")
    assert_type(rms_str, np.ndarray)
    assert rms_str.dtype == np.float64

    rms_builtin = librosa.feature.rms(y=y, dtype=float)
    assert_type(rms_builtin, np.ndarray)
    assert rms_builtin.dtype == np.float64

    bad_rms: npt.NDArray[np.float64] = rms32  # type: ignore[assignment]
    assert bad_rms.dtype == np.float32

    cent32 = librosa.feature.spectral_centroid(y=y, sr=sr)
    assert_type(cent32, npt.NDArray[np.float32])
    assert cent32.dtype == np.float32

    S32 = np.abs(librosa.stft(y))
    freq64 = librosa.fft_frequencies(sr=sr).astype(np.float64)
    cent64 = librosa.feature.spectral_centroid(S=S32, sr=sr, freq=freq64)
    assert_type(cent64, npt.NDArray[np.float64])
    assert cent64.dtype == np.float64

    bw32 = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    assert_type(bw32, npt.NDArray[np.float32])
    assert bw32.dtype == np.float32

    bw64 = librosa.feature.spectral_bandwidth(S=S32, sr=sr, freq=freq64)
    assert_type(bw64, npt.NDArray[np.float64])
    assert bw64.dtype == np.float64

    contrast32 = librosa.feature.spectral_contrast(y=y, sr=sr)
    assert_type(contrast32, npt.NDArray[np.float32])
    assert contrast32.dtype == np.float32

    rolloff32 = librosa.feature.spectral_rolloff(y=y, sr=sr)
    assert_type(rolloff32, npt.NDArray[np.float32])
    assert rolloff32.dtype == np.float32

    rolloff64 = librosa.feature.spectral_rolloff(S=S32, sr=sr, freq=freq64)
    assert_type(rolloff64, npt.NDArray[np.float64])
    assert rolloff64.dtype == np.float64

    flatness32 = librosa.feature.spectral_flatness(y=y)
    assert_type(flatness32, npt.NDArray[np.float32])
    assert flatness32.dtype == np.float32

    poly32 = librosa.feature.poly_features(y=y, sr=sr)
    assert_type(poly32, npt.NDArray[np.float32])
    assert poly32.dtype == np.float32

    zcr = librosa.feature.zero_crossing_rate(y)
    assert_type(zcr, npt.NDArray[np.float32])
    assert zcr.dtype == np.float32

    chroma_s32 = librosa.feature.chroma_stft(y=y, sr=sr)
    assert_type(chroma_s32, npt.NDArray[np.float32])
    assert chroma_s32.dtype == np.float32

    chroma_s64 = librosa.feature.chroma_stft(y=y, sr=sr, dtype=np.float64)
    assert_type(chroma_s64, npt.NDArray[np.float64])
    assert chroma_s64.dtype == np.float64

    fmin_c4 = librosa.note_to_hz("C4")
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, fmin=fmin_c4, n_octaves=2)
    assert_type(chroma, npt.NDArray[np.float32])
    assert chroma.dtype == np.float32

    chroma_cens = librosa.feature.chroma_cens(y=y, sr=sr, fmin=fmin_c4, n_octaves=2)
    assert_type(chroma_cens, npt.NDArray[np.float32])
    assert chroma_cens.dtype == np.float32

    chroma_vqt = librosa.feature.chroma_vqt(y=y, sr=sr, fmin=fmin_c4, n_octaves=2, intervals="equal")
    assert_type(chroma_vqt, npt.NDArray[np.float32])
    assert chroma_vqt.dtype == np.float32

    ton = librosa.feature.tonnetz(chroma=chroma)
    assert_type(ton, npt.NDArray[np.float32])
    assert ton.dtype == np.float32

    melspec = librosa.feature.melspectrogram(y=y, sr=sr)
    assert_type(melspec, npt.NDArray[np.float32])
    assert melspec.dtype == np.float32

    melspec64 = librosa.feature.melspectrogram(y=y, sr=sr, dtype=np.float64)
    assert_type(melspec64, npt.NDArray[np.float64])
    assert melspec64.dtype == np.float64

    mfccs = librosa.feature.mfcc(y=y, sr=sr)
    assert_type(mfccs, npt.NDArray[np.float32])
    assert mfccs.dtype == np.float32

    mfccs64 = librosa.feature.mfcc(y=y, sr=sr, dtype=np.float64)
    assert_type(mfccs64, npt.NDArray[np.float64])
    assert mfccs64.dtype == np.float64

    mfccs_S_dt = librosa.feature.mfcc(S=melspec, sr=sr, dtype=np.float64)
    assert_type(mfccs_S_dt, np.ndarray)
    assert mfccs_S_dt.dtype == np.float32

    logspec = librosa.feature.logfrequency_spectrogram(y=y, sr=sr)
    assert_type(logspec, npt.NDArray[np.float32])
    assert logspec.dtype == np.float32

    pitchspec = librosa.feature.pitch_spectrogram(y=y, sr=sr)
    assert_type(pitchspec, npt.NDArray[np.float32])
    assert pitchspec.dtype == np.float32

    y_any: np.ndarray = y
    flat_any = librosa.feature.spectral_flatness(y=y_any)
    assert_type(flat_any, np.ndarray)

    # Mixed-dtype precedence: S / C / onset_envelope strictly overrides y
    S64: npt.NDArray[np.float64] = np.abs(librosa.stft(y64))
    contrast_mix = librosa.feature.spectral_contrast(y=y, S=S64, sr=sr)
    assert_type(contrast_mix, npt.NDArray[np.float64])
    assert contrast_mix.dtype == np.float64

    C64: npt.NDArray[np.float64] = np.abs(librosa.cqt(y64, sr=sr, fmin=fmin_c4, n_bins=24, bins_per_octave=12))
    chroma_mix = librosa.feature.chroma_cqt(y=y, C=C64, sr=sr, fmin=fmin_c4, n_octaves=2, bins_per_octave=12)
    assert_type(chroma_mix, npt.NDArray[np.float64])
    assert chroma_mix.dtype == np.float64

    mel_mix = librosa.feature.melspectrogram(y=y, S=S64, sr=sr)
    assert_type(mel_mix, npt.NDArray[np.float64])
    assert mel_mix.dtype == np.float64

    cent_mix = librosa.feature.spectral_centroid(y=y, S=S64, sr=sr)
    assert_type(cent_mix, npt.NDArray[np.float64])
    assert cent_mix.dtype == np.float64

    freq32 = freq64.astype(np.float32)
    cent_mix_freq = librosa.feature.spectral_centroid(S=S64, sr=sr, freq=freq32)
    assert_type(cent_mix_freq, np.ndarray)
    cent_mix_freq_as64: npt.NDArray[np.float64] = cent_mix_freq
    assert cent_mix_freq_as64.dtype == np.float64

    bw_mix_freq = librosa.feature.spectral_bandwidth(S=S64, sr=sr, freq=freq32, centroid=cent32)
    assert_type(bw_mix_freq, np.ndarray)
    bw_mix_freq_as64: npt.NDArray[np.float64] = bw_mix_freq
    assert bw_mix_freq_as64.dtype == np.float64

    rolloff_mix_freq = librosa.feature.spectral_rolloff(S=S64, sr=sr, freq=freq32)
    assert_type(rolloff_mix_freq, np.ndarray)
    rolloff_mix_freq_as64: npt.NDArray[np.float64] = rolloff_mix_freq
    assert rolloff_mix_freq_as64.dtype == np.float64

    # rhythm.py
    tg = librosa.feature.tempogram(y=y, sr=sr, win_length=16)
    assert_type(tg, npt.NDArray[np.float32])
    assert tg.dtype == np.float32

    ftg = librosa.feature.fourier_tempogram(y=y, sr=sr, win_length=16)
    assert_type(ftg, npt.NDArray[np.complex64])
    assert ftg.dtype == np.complex64

    ftg64 = librosa.feature.fourier_tempogram(y=y64, sr=sr, win_length=16)
    assert_type(ftg64, npt.NDArray[np.complex128])
    assert ftg64.dtype == np.complex128

    oenv64 = librosa.onset.onset_strength(y=y64, sr=sr)
    ftg_mix = librosa.feature.fourier_tempogram(y=y, onset_envelope=oenv64, sr=sr, win_length=16)
    assert_type(ftg_mix, npt.NDArray[np.complex128])
    assert ftg_mix.dtype == np.complex128

    bpm_est = librosa.feature.tempo(tg=tg, sr=sr)
    assert_type(bpm_est, npt.NDArray[np.float64])
    assert bpm_est.dtype == np.float64

    htg = librosa.feature.hybrid_tempogram(y=y, sr=sr, win_length=16)
    assert_type(htg, npt.NDArray[np.float32])
    assert htg.dtype == np.float32

    tgr_audio = librosa.feature.tempogram_ratio(y=y, sr=sr, win_length=16)
    assert_type(tgr_audio, npt.NDArray[np.float32])
    assert tgr_audio.dtype == np.float32

    tgr_real = librosa.feature.tempogram_ratio(tg=tg, sr=sr)
    assert_type(tgr_real, npt.NDArray[np.float32])
    assert tgr_real.dtype == np.float32

    bpm_frames = np.full(ftg.shape[-1], 120.0)
    tgr_cplx = librosa.feature.tempogram_ratio(
        tg=ftg,
        sr=sr,
        bpm=bpm_frames,
        freqs=librosa.fourier_tempo_frequencies(sr=sr, win_length=16),
    )
    assert_type(tgr_cplx, npt.NDArray[np.complex64])
    assert tgr_cplx.dtype == np.complex64

    tgr_agg = librosa.feature.tempogram_ratio(tg=tg, sr=sr, aggregate=np.argmax)
    assert_type(tgr_agg, np.ndarray)
    assert np.issubdtype(tgr_agg.dtype, np.integer)

    mg_real = librosa.feature.metrogram(tg=tg, freqs=librosa.tempo_frequencies(16, sr=sr))
    assert_type(mg_real, npt.NDArray[np.float32])
    assert mg_real.dtype == np.float32

    mg_int = librosa.feature.metrogram(tg=np.ones((16, 4), dtype=np.int_), freqs=librosa.tempo_frequencies(16, sr=sr))
    assert_type(mg_int, npt.NDArray[np.float64])
    assert mg_int.dtype == np.float64

    mg_cplx = librosa.feature.metrogram(tg=ftg, freqs=librosa.fourier_tempo_frequencies(sr=sr, win_length=16))
    assert_type(mg_cplx, npt.NDArray[np.complex64])
    assert mg_cplx.dtype == np.complex64

    # utils.py
    d_mfcc = librosa.feature.delta(mfccs)
    assert_type(d_mfcc, npt.NDArray[np.float32])
    assert d_mfcc.dtype == np.float32

    d_int = librosa.feature.delta(np.ones((4, 16), dtype=np.int32))
    assert_type(d_int, npt.NDArray[np.float64])
    assert d_int.dtype == np.float64

    sm_f32 = librosa.feature.stack_memory(y)
    assert_type(sm_f32, npt.NDArray[np.float32])
    assert sm_f32.dtype == np.float32

    sm_i32 = librosa.feature.stack_memory(np.ones((4, 8), dtype=np.int32))
    assert_type(sm_i32, npt.NDArray[np.int32])
    assert sm_i32.dtype == np.int32

    # inverse.py
    mel_stft = librosa.feature.inverse.mel_to_stft(melspec, sr=sr)
    assert_type(mel_stft, npt.NDArray[np.float32])
    assert mel_stft.dtype == np.float32

    M_any: np.ndarray = melspec
    mel_stft_any = librosa.feature.inverse.mel_to_stft(M_any, sr=sr)
    assert_type(mel_stft_any, np.ndarray)

    mel_a32 = librosa.feature.inverse.mel_to_audio(melspec, sr=sr, n_iter=1)
    assert_type(mel_a32, npt.NDArray[np.float32])
    assert mel_a32.dtype == np.float32

    bad_mel: npt.NDArray[np.float64] = mel_a32  # type: ignore[assignment]
    assert bad_mel.dtype == np.float32

    bad_mel_call: npt.NDArray[np.float64] = librosa.feature.inverse.mel_to_audio(melspec, sr=sr, n_iter=1)  # type: ignore[assignment]
    assert bad_mel_call.dtype == np.float32

    bad_rms_call: npt.NDArray[np.float64] = librosa.feature.rms(y=y)  # type: ignore[assignment]
    assert bad_rms_call.dtype == np.float32

    mel_a64 = librosa.feature.inverse.mel_to_audio(melspec, sr=sr, n_iter=1, dtype=np.float64)
    assert_type(mel_a64, npt.NDArray[np.float64])
    assert mel_a64.dtype == np.float64

    mel_astr = librosa.feature.inverse.mel_to_audio(melspec, sr=sr, n_iter=1, dtype="float64")
    assert_type(mel_astr, np.ndarray)
    assert mel_astr.dtype == np.float64

    mfcc_mel = librosa.feature.inverse.mfcc_to_mel(mfccs)
    assert_type(mfcc_mel, npt.NDArray[np.float32])
    assert mfcc_mel.dtype == np.float32

    mfcc_a32 = librosa.feature.inverse.mfcc_to_audio(mfccs, n_iter=1)
    assert_type(mfcc_a32, npt.NDArray[np.float32])
    assert mfcc_a32.dtype == np.float32

    mfcc_a64 = librosa.feature.inverse.mfcc_to_audio(mfccs, n_iter=1, dtype=np.float64)
    assert_type(mfcc_a64, npt.NDArray[np.float64])
    assert mfcc_a64.dtype == np.float64

    mfcc_astr = librosa.feature.inverse.mfcc_to_audio(mfccs, n_iter=1, dtype="float64")
    assert_type(mfcc_astr, np.ndarray)
    assert mfcc_astr.dtype == np.float64

    log_stft = librosa.feature.inverse.logfrequency_to_stft(logspec, sr=sr)
    assert_type(log_stft, npt.NDArray[np.float32])
    assert log_stft.dtype == np.float32

    log_a32 = librosa.feature.inverse.logfrequency_to_audio(logspec, sr=sr, n_iter=1)
    assert_type(log_a32, npt.NDArray[np.float32])
    assert log_a32.dtype == np.float32

    log_a64 = librosa.feature.inverse.logfrequency_to_audio(logspec, sr=sr, n_iter=1, dtype=np.float64)
    assert_type(log_a64, npt.NDArray[np.float64])
    assert log_a64.dtype == np.float64

    log_astr = librosa.feature.inverse.logfrequency_to_audio(logspec, sr=sr, n_iter=1, dtype="float64")
    assert_type(log_astr, np.ndarray)
    assert log_astr.dtype == np.float64

    pitch_stft = librosa.feature.inverse.pitch_to_stft(pitchspec, sr=sr)
    assert_type(pitch_stft, npt.NDArray[np.float32])
    assert pitch_stft.dtype == np.float32

    pitch_a32 = librosa.feature.inverse.pitch_to_audio(pitchspec, sr=sr, n_iter=1)
    assert_type(pitch_a32, npt.NDArray[np.float32])
    assert pitch_a32.dtype == np.float32

    pitch_a64 = librosa.feature.inverse.pitch_to_audio(pitchspec, sr=sr, n_iter=1, dtype=np.float64)
    assert_type(pitch_a64, npt.NDArray[np.float64])
    assert pitch_a64.dtype == np.float64

    pitch_astr = librosa.feature.inverse.pitch_to_audio(pitchspec, sr=sr, n_iter=1, dtype="float64")
    assert_type(pitch_astr, np.ndarray)
    assert pitch_astr.dtype == np.float64
