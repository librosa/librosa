#!/usr/bin/env python
"""
CREATED:2015-03-01 by Eric Battenberg <ebattenberg@gmail.com>
unit tests for librosa core.constantq
"""

import contextlib

# Disable cache
import os

with contextlib.suppress(KeyError):
    os.environ.pop("LIBROSA_CACHE_DIR")


from typing import assert_type

import numpy as np
import numpy.typing as npt
import pytest
import scipy.sparse

import librosa
import librosa._cache


def __test_cqt_size(
    y,
    sr,
    hop_length,
    fmin,
    n_bins,
    bins_per_octave,
    tuning,
    filter_scale,
    norm,
    sparsity,
    res_type,
):

    cqt_output = np.abs(
        librosa.cqt(
            y,
            sr=sr,
            hop_length=hop_length,
            fmin=fmin,
            n_bins=n_bins,
            bins_per_octave=bins_per_octave,
            tuning=tuning,
            filter_scale=filter_scale,
            norm=norm,
            sparsity=sparsity,
            res_type=res_type,
        )
    )

    assert cqt_output.shape[0] == n_bins

    return cqt_output


def make_signal(sr, duration, fmin: str | None = "C1", fmax: str | None = "C8"):
    """Generates a linear sine sweep"""

    if fmin is None:
        fmin_normfreq = 0.01
    else:
        fmin_normfreq = librosa.note_to_hz(fmin) / sr

    if fmax is None:
        fmax_normfreq = 0.5
    else:
        fmax_normfreq = librosa.note_to_hz(fmax) / sr

    return np.sin(
        np.cumsum(2 * np.pi * np.logspace(np.log10(fmin_normfreq), np.log10(fmax_normfreq), num=int(duration * sr)))
    )


@pytest.fixture(scope="module")
def sr_cqt():
    return 11025


@pytest.fixture(scope="module")
def y_cqt(sr_cqt):
    return make_signal(sr_cqt, 2.0)


@pytest.fixture(scope="module")
def y_cqt_110(sr_cqt):
    return librosa.tone(110.0, sr=sr_cqt, duration=0.75)


@pytest.mark.parametrize("hop_length", [-1, 0])
@pytest.mark.parametrize("bpo", [12, 24])
def test_cqt_bad_hop(y_cqt, sr_cqt, hop_length, bpo):
    # incorrect hop lengths for a 6-octave analysis
    # num_octaves = 6, 2**(6-1) = 32 > 15
    with pytest.raises(librosa.ParameterValueError):
        librosa.cqt(y=y_cqt, sr=sr_cqt, hop_length=hop_length, n_bins=bpo * 6, bins_per_octave=bpo)


@pytest.mark.parametrize("bpo", [12, 24])
def test_cqt_exceed_passband(y_cqt, sr_cqt, bpo):
    # Filters going beyond nyquist: 500 Hz -> 4 octaves = 8000 > 11025/2
    with pytest.raises(librosa.ParameterValueError):
        librosa.cqt(y=y_cqt, sr=sr_cqt, fmin=500, n_bins=4 * bpo, bins_per_octave=bpo)


@pytest.mark.parametrize("fmin", [None, librosa.note_to_hz("C2")])
@pytest.mark.parametrize("n_bins", [1, 12, 24, 76])
@pytest.mark.parametrize("bins_per_octave", [12, 24])
@pytest.mark.parametrize("tuning", [None, 0, 0.25])
@pytest.mark.parametrize("filter_scale", [1])
@pytest.mark.parametrize("norm", [1])
@pytest.mark.parametrize("res_type", ["polyphase"])
@pytest.mark.parametrize("hop_length", [512, 2000])
@pytest.mark.parametrize("sparsity", [0.01])
@pytest.mark.filterwarnings("ignore:n_fft=.*is too large")  # this is fine here
@pytest.mark.filterwarnings("ignore:Trying to estimate tuning")  # we can ignore this too
def test_cqt(
    y_cqt_110,
    sr_cqt,
    hop_length,
    fmin,
    n_bins,
    bins_per_octave,
    tuning,
    filter_scale,
    norm,
    res_type,
    sparsity,
):

    C = librosa.cqt(
        y=y_cqt_110,
        sr=sr_cqt,
        hop_length=hop_length,
        fmin=fmin,
        n_bins=n_bins,
        bins_per_octave=bins_per_octave,
        tuning=tuning,
        filter_scale=filter_scale,
        norm=norm,
        sparsity=sparsity,
        res_type=res_type,
    )

    # type is complex
    assert np.iscomplexobj(C)

    # number of bins is correct
    assert C.shape[0] == n_bins

    if fmin is None:
        fmin = librosa.note_to_hz("C1")

    # check for peaks if 110 is within range
    if 110 <= fmin * 2 ** (n_bins / bins_per_octave):
        peaks = np.argmax(np.abs(C), axis=0)

        # This is our most common peak index in the CQT spectrum
        # we use the mode here over frames to sidestep transient effects
        # at the beginning and end of the CQT
        # common_peak = scipy.stats.mode(peaks, keepdims=True)[0][0]
        common_peak = np.argmax(np.bincount(peaks))

        # Convert peak index to frequency
        peak_frequency = fmin * 2 ** (common_peak / bins_per_octave)

        # Check that it matches 110, which is an analysis frequency
        assert np.isclose(peak_frequency, 110)


@pytest.mark.parametrize("hop_length", [256, 512])
def test_cqt_frame_rate(y_cqt_110, sr_cqt, hop_length):

    C = librosa.cqt(y=y_cqt_110, sr=sr_cqt, hop_length=hop_length, res_type="polyphase")

    # At sr=11025, hop of 256 gives 17 frames for default
    # analysis
    # hop of 512 gives 33 frames

    if hop_length == 256:
        assert C.shape[1] == 33
    elif hop_length == 512:
        assert C.shape[1] == 17
    else:
        # Unsupported test case
        raise AssertionError


def test_cqt_odd_hop(y_cqt_110, sr_cqt):
    librosa.cqt(y=y_cqt_110, sr=sr_cqt, hop_length=1001, res_type="polyphase")


def test_icqt_odd_hop(y_cqt_110, sr_cqt):
    C = librosa.cqt(y=y_cqt_110, sr=sr_cqt, hop_length=1001, res_type="polyphase")
    librosa.icqt(C, sr=sr_cqt, hop_length=1001, res_type="polyphase", length=len(y_cqt_110))


@pytest.mark.parametrize("fmin", [None, librosa.note_to_hz("C2")])
@pytest.mark.parametrize("n_bins", [1, 12, 24])
@pytest.mark.parametrize("gamma", [None, 0, 2.5])
@pytest.mark.parametrize("bins_per_octave", [12, 24])
@pytest.mark.parametrize("tuning", [0])
@pytest.mark.parametrize("filter_scale", [1])
@pytest.mark.parametrize("norm", [1])
@pytest.mark.parametrize("res_type", ["polyphase"])
@pytest.mark.parametrize("sparsity", [0.01])
@pytest.mark.parametrize("hop_length", [512])
@pytest.mark.filterwarnings("ignore:n_fft=.*is too large")
def test_vqt(
    y_cqt_110,
    sr_cqt,
    hop_length,
    fmin,
    n_bins,
    gamma,
    bins_per_octave,
    tuning,
    filter_scale,
    norm,
    res_type,
    sparsity,
):

    C = librosa.vqt(
        y=y_cqt_110,
        sr=sr_cqt,
        hop_length=hop_length,
        fmin=fmin,
        n_bins=n_bins,
        gamma=gamma,
        bins_per_octave=bins_per_octave,
        tuning=tuning,
        filter_scale=filter_scale,
        norm=norm,
        sparsity=sparsity,
        res_type=res_type,
    )

    # type is complex
    assert np.iscomplexobj(C)

    # number of bins is correct
    assert C.shape[0] == n_bins

    if fmin is None:
        fmin = librosa.note_to_hz("C1")

    # check for peaks if 110 is within range
    if 110 <= fmin * 2 ** (n_bins / bins_per_octave):
        peaks = np.argmax(np.abs(C), axis=0)

        # This is our most common peak index in the CQT spectrum
        # we use the mode here over frames to sidestep transient effects
        # at the beginning and end of the CQT
        # common_peak = scipy.stats.mode(peaks, keepdims=True)[0][0]
        common_peak = np.argmax(np.bincount(peaks))

        # Convert peak index to frequency
        peak_frequency = fmin * 2 ** (common_peak / bins_per_octave)

        # Check that it matches 110, which is an analysis frequency
        assert np.isclose(peak_frequency, 110)


@pytest.fixture(scope="module")
def y_hybrid():
    return make_signal(11025, 5.0, None)


@pytest.mark.parametrize("sr", [11025])
@pytest.mark.parametrize("hop_length", [512, 2000])
@pytest.mark.parametrize("sparsity", [0.01])
@pytest.mark.parametrize("fmin", [None, librosa.note_to_hz("C2")])
@pytest.mark.parametrize("n_bins", [1, 12, 48, 76])
@pytest.mark.parametrize("bins_per_octave", [12, 24])
@pytest.mark.parametrize("tuning", [None, 0, 0.25])
@pytest.mark.parametrize("resolution", [1])
@pytest.mark.parametrize("norm", [1])
@pytest.mark.parametrize("res_type", ["polyphase"])
@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_hybrid_cqt(
    y_hybrid,
    sr,
    hop_length,
    fmin,
    n_bins,
    bins_per_octave,
    tuning,
    resolution,
    norm,
    sparsity,
    res_type,
):
    # This test verifies that hybrid and full cqt agree down to 1e-4
    # on 99% of bins which are nonzero (> 1e-8) in either representation.

    C2 = librosa.hybrid_cqt(
        y_hybrid,
        sr=sr,
        hop_length=hop_length,
        fmin=fmin,
        n_bins=n_bins,
        bins_per_octave=bins_per_octave,
        tuning=tuning,
        filter_scale=resolution,
        norm=norm,
        sparsity=sparsity,
        res_type=res_type,
    )

    C1 = np.abs(
        librosa.cqt(
            y_hybrid,
            sr=sr,
            hop_length=hop_length,
            fmin=fmin,
            n_bins=n_bins,
            bins_per_octave=bins_per_octave,
            tuning=tuning,
            filter_scale=resolution,
            norm=norm,
            sparsity=sparsity,
            res_type=res_type,
        )
    )

    assert C1.shape == C2.shape

    # Check for numerical comparability
    idx1 = C1 > 1e-4 * C1.max()
    idx2 = C2 > 1e-4 * C2.max()

    perc = 0.99

    thresh = 1e-3

    idx = idx1 | idx2

    assert np.percentile(np.abs(C1[idx] - C2[idx]), perc) < thresh * max(C1.max(), C2.max())


@pytest.mark.parametrize("note_min", [12, 18, 24, 30, 36])
@pytest.mark.parametrize("sr", [22050])
@pytest.mark.parametrize("y", [np.sin(2 * np.pi * librosa.midi_to_hz(60) * np.arange(2 * 22050) / 22050.0)])
def test_cqt_position(y, sr, note_min: int):

    C = np.abs(librosa.cqt(y, sr=sr, fmin=float(librosa.midi_to_hz(note_min)))) ** 2

    # Average over time
    Cbar = np.median(C, axis=1)

    # Find the peak
    idx = int(np.argmax(Cbar))

    assert idx == 60 - note_min

    # Make sure that the max outside the peak is sufficiently small
    Cscale = Cbar / Cbar[idx]
    Cscale[idx] = np.nan
    assert np.nanmax(Cscale) < 6e-1, Cscale

    Cscale[idx - 1 : idx + 2] = np.nan
    assert np.nanmax(Cscale) < 5e-2, Cscale


def test_cqt_fail_short_early():

    # sampling rate is sufficiently above the top octave to trigger early downsampling
    y = np.zeros(16)
    with pytest.raises(librosa.ParameterShapeError):
        librosa.cqt(y, sr=44100, n_bins=36)


@pytest.fixture(scope="module", params=[11025, 16384, 22050, 32000, 44100])
def sr_impulse(request):
    return request.param


@pytest.fixture(scope="module", params=range(1, 9))
def hop_impulse(request):
    return 64 * request.param


@pytest.fixture(scope="module")
def y_impulse(sr_impulse, hop_impulse):
    x = np.zeros(sr_impulse)
    center = int((len(x) / (2.0 * float(hop_impulse))) * hop_impulse)
    x[center] = 1
    return x


@pytest.mark.filterwarnings("ignore:n_fft=.*is too large")
def test_cqt_impulse(y_impulse, sr_impulse, hop_impulse):
    # Test to resolve issue #348
    # Updated in #417 to use integrated energy, rather than frame-wise max

    C = np.abs(librosa.cqt(y=y_impulse, sr=sr_impulse, hop_length=hop_impulse))

    response = np.mean(C**2, axis=1)

    continuity = np.abs(np.diff(response))

    # Test that integrated energy is approximately constant
    assert np.max(continuity) < 5e-4, continuity


@pytest.mark.filterwarnings("ignore:n_fft=.*is too large", "ignore::FutureWarning")
def test_hybrid_cqt_impulse(y_impulse, sr_impulse, hop_impulse):
    # Test to resolve issue #341
    # Updated in #417 to use integrated energy instead of pointwise max

    hcqt = librosa.hybrid_cqt(y=y_impulse, sr=sr_impulse, hop_length=hop_impulse, tuning=0)

    response = np.mean(np.abs(hcqt) ** 2, axis=1)

    continuity = np.abs(np.diff(response))

    assert np.max(continuity) < 5e-4, continuity


@pytest.fixture(scope="module")
def sr_white():
    return 22050


@pytest.fixture(scope="module")
def y_white(sr_white, rng_mod):
    return rng_mod.standard_normal(size=10 * sr_white)


@pytest.mark.parametrize("scale", [False, True])
@pytest.mark.parametrize("fmin", list(librosa.note_to_hz(["C1", "C2"])))
@pytest.mark.parametrize("n_bins", [24, 36])
def test_cqt_white_noise(y_white, sr_white, fmin, n_bins, scale):

    C = np.abs(librosa.cqt(y=y_white, sr=sr_white, fmin=fmin, n_bins=n_bins, scale=scale))

    if not scale:
        freqs = librosa.cqt_frequencies(fmin=fmin, n_bins=n_bins)
        lengths, _ = librosa.filters.wavelet_lengths(sr=sr_white, freqs=freqs)
        C /= np.sqrt(lengths[:, np.newaxis])

    # Only compare statistics across the time dimension
    # we want ~ constant mean and variance across frequencies
    assert np.allclose(np.mean(C, axis=1), 1.0, atol=2.5e-1), np.mean(C, axis=1)
    assert np.allclose(np.std(C, axis=1), 0.5, atol=5e-1), np.std(C, axis=1)


@pytest.mark.parametrize("scale", [False, True])
@pytest.mark.parametrize("fmin", list(librosa.note_to_hz(["C1", "C2"])))
@pytest.mark.parametrize("n_bins", [72, 84])
@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_hybrid_cqt_white_noise(y_white, sr_white, fmin, n_bins, scale):
    C = librosa.hybrid_cqt(y=y_white, sr=sr_white, fmin=fmin, n_bins=n_bins, scale=scale)

    if not scale:
        freqs = fmin * 2.0 ** (np.arange(n_bins) / 12)
        lengths, _ = librosa.filters.wavelet_lengths(freqs=freqs, sr=sr_white)
        C /= np.sqrt(lengths[:, np.newaxis])

    assert np.allclose(np.mean(C, axis=1), 1.0, atol=2.5e-1), np.mean(C, axis=1)
    assert np.allclose(np.std(C, axis=1), 0.5, atol=5e-1), np.std(C, axis=1)


@pytest.fixture(scope="module", params=[22050, 16000])
def sr_icqt(request):
    return request.param


@pytest.fixture(scope="module")
def y_icqt(sr_icqt):
    return make_signal(sr_icqt, 1.5, fmin="C2", fmax="C4")


@pytest.mark.parametrize("over_sample", [1, 3])
@pytest.mark.parametrize("scale", [False, True])
@pytest.mark.parametrize("hop_length", [384, 512])
@pytest.mark.parametrize("res_type", ["soxr_lq", "polyphase"])
@pytest.mark.filterwarnings("ignore:n_fft=.*is too large")  # our test signal is short; this is fine
def test_icqt(y_icqt, sr_icqt, scale, hop_length, over_sample, res_type):

    bins_per_octave = over_sample * 12
    n_bins = 7 * bins_per_octave

    C = librosa.cqt(
        y_icqt,
        sr=sr_icqt,
        n_bins=n_bins,
        bins_per_octave=bins_per_octave,
        scale=scale,
        hop_length=hop_length,
        res_type=res_type,
    )

    _len = len(y_icqt)

    yinv = librosa.icqt(
        C,
        sr=sr_icqt,
        scale=scale,
        hop_length=hop_length,
        bins_per_octave=bins_per_octave,
        length=_len,
        res_type=res_type,
    )

    # Only test on the middle section
    assert len(y_icqt) == len(yinv)

    y_icqt = y_icqt[sr_icqt // 2 : -sr_icqt // 2]
    yinv = yinv[sr_icqt // 2 : -sr_icqt // 2]

    residual = np.abs(y_icqt - yinv)
    # Tightened from 0.06 to 0.01 after dual-frame and win_length COLA fixes

    resnorm = np.sqrt(np.mean(residual**2))
    assert resnorm <= 0.01, resnorm


@pytest.mark.parametrize("hop_length", [384, 512])
def test_icqt_nolength(y_icqt, sr_icqt, hop_length):
    bins_per_octave = 12
    n_bins = 7 * bins_per_octave

    C = librosa.cqt(
        y_icqt,
        sr=sr_icqt,
        n_bins=n_bins,
        bins_per_octave=bins_per_octave,
        scale=True,
        hop_length=hop_length,
    )

    yinv = librosa.icqt(
        C,
        sr=sr_icqt,
        scale=True,
        hop_length=hop_length,
        bins_per_octave=bins_per_octave,
        length=None,
        res_type="polyphase",
    )
    yinv = librosa.util.fix_length(yinv, size=len(y_icqt))

    y_icqt = y_icqt[sr_icqt // 2 : -sr_icqt // 2]
    yinv = yinv[sr_icqt // 2 : -sr_icqt // 2]

    residual = np.abs(y_icqt - yinv)
    resnorm = np.sqrt(np.mean(residual**2))
    assert resnorm <= 0.01, resnorm


def test_icqt_dtype(y_icqt, sr_icqt):
    C = librosa.cqt(y_icqt, sr=sr_icqt)
    y = librosa.icqt(C, sr=sr_icqt, dtype=np.float32)
    assert y.dtype == np.float32
    y = librosa.icqt(C, sr=sr_icqt, dtype=np.float64)
    assert y.dtype == np.float64


@pytest.fixture(scope="module")
def y_chirp():
    sr = 22050
    y = librosa.chirp(fmin=55, fmax=55 * 2**3, length=sr // 8, sr=sr)
    return y


@pytest.mark.parametrize("hop_length", [512, 1024])
@pytest.mark.parametrize("window", ["hann", "hamming"])
@pytest.mark.parametrize("use_length", [False, True])
@pytest.mark.parametrize("over_sample", [1, 3])
@pytest.mark.parametrize("res_type", ["polyphase"])
@pytest.mark.parametrize("pad_mode", ["reflect"])
@pytest.mark.parametrize("scale", [False, True])
@pytest.mark.parametrize("momentum", [0.99])
@pytest.mark.parametrize("rng", [0])
@pytest.mark.parametrize("fmin", [40.0])
@pytest.mark.parametrize("dtype", [np.float32])
@pytest.mark.parametrize("init", [None])
@pytest.mark.filterwarnings("ignore:n_fft=.*is too large")
def test_griffinlim_cqt(
    y_chirp,
    hop_length,
    window,
    use_length,
    over_sample,
    fmin,
    res_type,
    pad_mode,
    scale,
    momentum,
    init,
    rng,
    dtype,
):

    if use_length:
        length = len(y_chirp)
    else:
        length = None

    sr = 22050
    bins_per_octave = 12 * over_sample
    n_bins = 6 * bins_per_octave
    C = librosa.cqt(
        y_chirp,
        sr=sr,
        hop_length=hop_length,
        window=window,
        fmin=fmin,
        bins_per_octave=bins_per_octave,
        n_bins=n_bins,
        scale=scale,
        pad_mode=pad_mode,
        res_type=res_type,
    )

    Cmag = np.abs(C)

    y_rec = librosa.griffinlim_cqt(
        Cmag,
        hop_length=hop_length,
        window=window,
        sr=sr,
        fmin=fmin,
        bins_per_octave=bins_per_octave,
        scale=scale,
        pad_mode=pad_mode,
        n_iter=1,
        momentum=momentum,
        rng=rng,
        length=length,
        res_type=res_type,
        init=init,
        dtype=dtype,
    )

    librosa.icqt(
        Cmag,
        sr=sr,
        fmin=fmin,
        hop_length=hop_length,
        window=window,
        bins_per_octave=bins_per_octave,
        scale=scale,
        length=length,
        res_type=res_type,
    )

    # First check for length
    if use_length:
        assert len(y_rec) == length

    # Check that the data is okay
    assert np.all(np.isfinite(y_rec))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.filterwarnings("ignore:n_fft=.*is too large")
def test_griffinlim_cqt_dtype(y_chirp, dtype):
    C = librosa.cqt(y_chirp, sr=22050, res_type="polyphase")
    y = librosa.griffinlim_cqt(np.abs(C), sr=22050, dtype=dtype, n_iter=2, res_type="polyphase")
    assert y.dtype == dtype


@pytest.mark.parametrize("momentum", [0, 0.95])
@pytest.mark.filterwarnings("ignore:n_fft=.*is too large")
def test_griffinlim_cqt_momentum(y_chirp, momentum):

    C = librosa.cqt(y=y_chirp, sr=22050, res_type="polyphase")
    y_rec = librosa.griffinlim_cqt(np.abs(C), sr=22050, n_iter=2, momentum=momentum, res_type="polyphase")

    assert np.all(np.isfinite(y_rec))


@pytest.mark.parametrize("rng", [None, 0, np.random.RandomState()])
@pytest.mark.filterwarnings("ignore:n_fft=.*is too large")
def test_griffinlim_cqt_rng(y_chirp, rng):

    C = librosa.cqt(y=y_chirp, sr=22050, res_type="polyphase")
    y_rec = librosa.griffinlim_cqt(np.abs(C), sr=22050, n_iter=2, rng=rng, res_type="polyphase")

    y_rec2 = librosa.griffinlim_cqt(np.abs(C), sr=22050, n_iter=2, rng=rng, res_type="polyphase")

    if not isinstance(rng, np.random.RandomState) and rng is not None:
        assert np.allclose(y_rec, y_rec2)


@pytest.mark.parametrize("init", [None, "random"])
@pytest.mark.filterwarnings("ignore:n_fft=.*is too large")
def test_griffinlim_cqt_init(y_chirp, init):
    C = librosa.cqt(y=y_chirp, sr=22050, res_type="polyphase")
    y_rec = librosa.griffinlim_cqt(np.abs(C), sr=22050, n_iter=2, init=init, res_type="polyphase")

    assert np.all(np.isfinite(y_rec))


@pytest.mark.filterwarnings("ignore:n_fft=.*is too large")
def test_griffinlim_cqt_badinit():
    x = np.zeros((33, 3))
    with pytest.raises(librosa.ParameterValueError):
        librosa.griffinlim_cqt(x, init="garbage")


@pytest.mark.filterwarnings("ignore:n_fft=.*is too large")
def test_griffinlim_cqt_badrng():
    x = np.zeros((33, 3))
    with pytest.raises(TypeError):
        librosa.griffinlim_cqt(x, rng="garbage")  # type: ignore


def test_griffinlim_cqt_bad_momentum():
    x = np.zeros((33, 3))
    with pytest.raises(librosa.ParameterValueError):
        librosa.griffinlim_cqt(x, momentum=-1)


def test_griffinlim_cqt_momentum_warn():
    x = np.zeros((33, 3))
    with pytest.warns(UserWarning):
        librosa.griffinlim_cqt(x, momentum=2)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_cqt_precision(y_cqt, sr_cqt, dtype):
    C = librosa.cqt(y=y_cqt, sr=sr_cqt, dtype=dtype)
    assert np.dtype(C.dtype) == np.dtype(dtype)


@pytest.mark.parametrize("n_bins_missing", range(-11, 11))
def test_cqt_partial_octave(y_cqt, sr_cqt, n_bins_missing):
    # Test what happens when n_bins is +- 1 bin from complete octaves
    librosa.cqt(y=y_cqt, sr=sr_cqt, n_bins=72 - n_bins_missing, bins_per_octave=12)


def test_vqt_provided_intervals(y_cqt, sr_cqt):

    # Generate a 20-ET vqt
    V1 = librosa.vqt(y=y_cqt, sr=sr_cqt, bins_per_octave=20, n_bins=60, intervals="equal")

    # Generate the same thing with a pre-set list of intervals
    intervals = 2.0 ** (np.arange(20) / 20.0)

    V2 = librosa.vqt(y=y_cqt, sr=sr_cqt, n_bins=60, intervals=intervals)

    assert np.allclose(V1, V2)


@pytest.mark.parametrize("bins_per_octave", [12, 24, 60])
@pytest.mark.filterwarnings("ignore:n_fft=.*is too large")
def test_cqt_nbins_none(y_cqt, sr_cqt, bins_per_octave):
    # Test that n_bins=None works
    C = librosa.cqt(y=y_cqt, sr=sr_cqt, n_bins=None, bins_per_octave=bins_per_octave)
    # We'll compare to explicitly setting n_bins to match
    C2 = librosa.cqt(y=y_cqt, sr=sr_cqt, n_bins=C.shape[-2], bins_per_octave=bins_per_octave)

    assert np.allclose(C, C2)

    # Now verify that going one step further would raise an error
    with pytest.raises(librosa.ParameterValueError):
        librosa.cqt(y=y_cqt, sr=sr_cqt, n_bins=C.shape[-2] + 1, bins_per_octave=bins_per_octave)


@pytest.mark.parametrize(
    "bins_per_octave,intervals,gamma,fmin",
    [
        (12, "equal", None, 32),
        (24, "equal", 0, 64),
        (60, "equal", None, 128),
        (12, "ji5", 0, 32),
        (24, "ji5", None, 64),
        (60, "ji5", 0, 128),
        (12, "ji7", None, 32),
        (24, "ji7", 0, 64),
        (60, "ji7", None, 128),
    ],
)
def test_vqt_nbins_none(y_cqt, sr_cqt, bins_per_octave, intervals, gamma, fmin):
    # Test that n_bins=None works for VQT
    V = librosa.vqt(
        y=y_cqt,
        sr=sr_cqt,
        fmin=fmin,
        n_bins=None,
        bins_per_octave=bins_per_octave,
        intervals=intervals,
        gamma=gamma,
    )
    # We'll compare to explicitly setting n_bins to match
    V2 = librosa.vqt(
        y=y_cqt,
        sr=sr_cqt,
        fmin=fmin,
        n_bins=V.shape[-2],
        bins_per_octave=bins_per_octave,
        intervals=intervals,
        gamma=gamma,
    )

    assert np.allclose(V, V2)

    # Now verify that going one step further would raise an error
    with pytest.raises(librosa.ParameterValueError):
        librosa.vqt(
            y=y_cqt,
            sr=sr_cqt,
            fmin=fmin,
            n_bins=V.shape[-2] + 1,
            bins_per_octave=bins_per_octave,
            intervals=intervals,
            gamma=gamma,
        )


def test_vqt_fmin_high(y_cqt):
    with pytest.raises(librosa.ParameterValueError):
        librosa.vqt(y=y_cqt, sr=2000, fmin=999, n_bins=2, bins_per_octave=1)


def test_vqt_nbins_none_small(y_cqt):
    with pytest.raises(librosa.ParameterValueError):
        librosa.vqt(y=y_cqt, sr=2000, fmin=999, n_bins=None, bins_per_octave=1)


def test_vqt_fmin_over(y_cqt):
    with pytest.raises(librosa.ParameterValueError):
        librosa.vqt(y=y_cqt, sr=2000, fmin=1500, n_bins=12)


@pytest.mark.parametrize("bins_per_octave", [12, 24, 60])
@pytest.mark.parametrize("fmin", [32, 64, 128])
@pytest.mark.filterwarnings("ignore::FutureWarning", "ignore:n_fft=.*is too large")
def test_hybrid_cqt_nbins_none(y_cqt, sr_cqt, bins_per_octave, fmin):
    # Test that n_bins=None works for hybrid CQT
    V = librosa.hybrid_cqt(
        y=y_cqt,
        sr=sr_cqt,
        fmin=fmin,
        n_bins=None,
        bins_per_octave=bins_per_octave,
    )
    # We'll compare to explicitly setting n_bins to match
    V2 = librosa.hybrid_cqt(
        y=y_cqt,
        sr=sr_cqt,
        fmin=fmin,
        n_bins=V.shape[-2],
        bins_per_octave=bins_per_octave,
    )

    assert np.allclose(V, V2)

    # Now verify that going one step further would raise an error
    with pytest.raises(librosa.ParameterValueError):
        librosa.hybrid_cqt(
            y=y_cqt,
            sr=sr_cqt,
            fmin=fmin,
            n_bins=V.shape[-2] + 1,
            bins_per_octave=bins_per_octave,
        )


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_hybrid_cqt_fmin_high(y_cqt):
    with pytest.raises(librosa.ParameterValueError):
        librosa.hybrid_cqt(y=y_cqt, sr=2000, fmin=999, n_bins=2, bins_per_octave=1)


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_hybrid_cqt_nbins_none_small(y_cqt):
    with pytest.raises(librosa.ParameterValueError):
        librosa.hybrid_cqt(y=y_cqt, sr=2000, fmin=999, n_bins=None, bins_per_octave=1)


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_hybrid_cqt_fmin_over(y_cqt):
    with pytest.raises(librosa.ParameterValueError):
        librosa.hybrid_cqt(y=y_cqt, sr=2000, fmin=1500, n_bins=12)


def test_pseudo_cqt_deprecated(y_cqt, sr_cqt):
    with pytest.warns(FutureWarning, match=r"pseudo_cqt\n\tDeprecated"):
        librosa.pseudo_cqt(y=y_cqt, sr=sr_cqt)


@pytest.mark.filterwarnings("ignore:.*pseudo_cqt.*")
def test_hybrid_cqt_deprecated(y_cqt, sr_cqt):
    with pytest.warns(FutureWarning, match=r"hybrid_cqt\n\tDeprecated"):
        librosa.hybrid_cqt(y=y_cqt, sr=sr_cqt)


@pytest.mark.parametrize("bins_per_octave", [12, 24, 60])
@pytest.mark.parametrize("fmin", [32, 64, 128])
@pytest.mark.filterwarnings("ignore::FutureWarning", "ignore:n_fft=.*is too large")
def test_pseudo_cqt_nbins_none(y_cqt, sr_cqt, bins_per_octave, fmin):
    # Test that n_bins=None works for pseudo CQT
    V = librosa.pseudo_cqt(
        y=y_cqt,
        sr=sr_cqt,
        fmin=fmin,
        n_bins=None,
        bins_per_octave=bins_per_octave,
    )
    # We'll compare to explicitly setting n_bins to match
    V2 = librosa.pseudo_cqt(
        y=y_cqt,
        sr=sr_cqt,
        fmin=fmin,
        n_bins=V.shape[-2],
        bins_per_octave=bins_per_octave,
    )

    assert np.allclose(V, V2)

    # Now verify that going one step further would raise an error
    with pytest.raises(librosa.ParameterValueError):
        librosa.pseudo_cqt(
            y=y_cqt,
            sr=sr_cqt,
            fmin=fmin,
            n_bins=V.shape[-2] + 1,
            bins_per_octave=bins_per_octave,
        )


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_pseudo_cqt_fmin_high(y_cqt):
    with pytest.raises(librosa.ParameterValueError):
        librosa.pseudo_cqt(y=y_cqt, sr=2000, fmin=999, n_bins=2, bins_per_octave=1)


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_pseudo_cqt_nbins_none_small(y_cqt):
    with pytest.raises(librosa.ParameterValueError):
        librosa.pseudo_cqt(y=y_cqt, sr=2000, fmin=999, n_bins=None, bins_per_octave=1)


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_pseudo_cqt_fmin_over(y_cqt):
    with pytest.raises(librosa.ParameterValueError):
        librosa.pseudo_cqt(y=y_cqt, sr=2000, fmin=1500, n_bins=12)


@pytest.mark.parametrize(
    "x,expected",
    [
        (-8, 0),
        (-1, 0),
        (0, 0),
        (1, 0),
        (3, 0),
        (2, 1),
        (4, 2),
        (6, 1),
        (12, 2),
        (24, 3),
        (1024, 10),
        (np.int64(48), 4),
    ],
)
def test_num_two_factors(x, expected):
    assert librosa.core.constantq.__num_two_factors(x) == expected


def test_constantq_return_types():
    sr = 22050
    y32 = np.sin(2 * np.pi * 440 * np.arange(sr) / sr).astype(np.float32)
    y64 = y32.astype(np.float64)
    y16 = y32.astype(np.float16)

    C32 = librosa.cqt(y32, sr=sr)
    C64 = librosa.cqt(y64, sr=sr)
    C16 = librosa.cqt(y16, sr=sr, res_type="scipy")
    C_128 = librosa.cqt(y32, sr=sr, dtype=np.complex128)
    C_str = librosa.cqt(y32, sr=sr, dtype="complex128")
    assert_type(C32, npt.NDArray[np.complex64])
    assert_type(C64, npt.NDArray[np.complex128])
    assert_type(C16, npt.NDArray[np.complex64])
    assert_type(C_128, npt.NDArray[np.complex128])
    assert_type(C_str, np.ndarray)
    assert C32.dtype == np.complex64
    assert C64.dtype == np.complex128
    assert C16.dtype == np.complex64
    assert C_128.dtype == np.complex128
    assert C_str.dtype == np.complex128

    V32 = librosa.vqt(y32, sr=sr)
    V64 = librosa.vqt(y64, sr=sr)
    V_128 = librosa.vqt(y32, sr=sr, dtype=np.complex128)
    assert_type(V32, npt.NDArray[np.complex64])
    assert_type(V64, npt.NDArray[np.complex128])
    assert_type(V_128, npt.NDArray[np.complex128])
    assert V32.dtype == np.complex64
    assert V64.dtype == np.complex128

    with pytest.warns(FutureWarning, match="hybrid_cqt"):
        H32 = librosa.hybrid_cqt(y32, sr=sr)
        H64 = librosa.hybrid_cqt(y64, sr=sr)
        H_c128 = librosa.hybrid_cqt(y32, sr=sr, dtype=np.complex128)
        H16 = librosa.hybrid_cqt(y16, sr=sr, res_type="scipy")
    assert_type(H32, np.ndarray)
    assert_type(H64, np.ndarray)
    assert_type(H_c128, np.ndarray)
    assert_type(H16, np.ndarray)
    assert H32.dtype == np.float32
    assert H64.dtype == np.float64
    assert H_c128.dtype == np.float64
    assert H16.dtype == np.float32

    with pytest.warns(FutureWarning, match="pseudo_cqt"):
        P32 = librosa.pseudo_cqt(y32, sr=sr)
        P64 = librosa.pseudo_cqt(y64, sr=sr)
        P_c128 = librosa.pseudo_cqt(y32, sr=sr, dtype=np.complex128)
        P16 = librosa.pseudo_cqt(y16, sr=sr)
    assert_type(P32, np.ndarray)
    assert_type(P64, np.ndarray)
    assert_type(P_c128, np.ndarray)
    assert_type(P16, np.ndarray)
    assert P32.dtype == np.float32
    assert P64.dtype == np.float64
    assert P_c128.dtype == np.float64
    assert P16.dtype == np.float32

    ic_def32 = librosa.icqt(C32, sr=sr)
    ic_def64 = librosa.icqt(C64, sr=sr)
    ic_f32 = librosa.icqt(C64, sr=sr, dtype=np.float32)
    ic_f64 = librosa.icqt(C32, sr=sr, dtype=np.float64)
    assert_type(ic_def32, npt.NDArray[np.float32])
    assert_type(ic_def64, npt.NDArray[np.float64])
    assert_type(ic_f32, npt.NDArray[np.float32])
    assert_type(ic_f64, npt.NDArray[np.float64])
    assert ic_def32.dtype == np.float32
    assert ic_def64.dtype == np.float64
    assert ic_f32.dtype == np.float32
    assert ic_f64.dtype == np.float64

    C32_mag = np.abs(C32).astype(np.float32)
    C64_mag = np.abs(C64).astype(np.float64)
    gl_def32 = librosa.griffinlim_cqt(C32_mag, sr=sr, n_iter=2)
    gl_def64 = librosa.griffinlim_cqt(C64_mag, sr=sr, n_iter=2)
    gl_f32 = librosa.griffinlim_cqt(C64_mag, sr=sr, n_iter=2, dtype=np.float32)
    assert_type(gl_def32, npt.NDArray[np.float32])
    assert_type(gl_def64, npt.NDArray[np.float64])
    assert_type(gl_f32, npt.NDArray[np.float32])
    assert gl_def32.dtype == np.float32
    assert gl_def64.dtype == np.float64
    assert gl_f32.dtype == np.float32

    iv_def32 = librosa.ivqt(V32, sr=sr)
    iv_def64 = librosa.ivqt(V64, sr=sr)
    iv_f32 = librosa.ivqt(V64, sr=sr, dtype=np.float32)
    iv_f64 = librosa.ivqt(V32, sr=sr, dtype=np.float64)
    assert_type(iv_def32, npt.NDArray[np.float32])
    assert_type(iv_def64, npt.NDArray[np.float64])
    assert_type(iv_f32, npt.NDArray[np.float32])
    assert_type(iv_f64, npt.NDArray[np.float64])
    assert iv_def32.dtype == np.float32
    assert iv_def64.dtype == np.float64
    assert iv_f32.dtype == np.float32
    assert iv_f64.dtype == np.float64

    V32_mag = np.abs(V32).astype(np.float32)
    V64_mag = np.abs(V64).astype(np.float64)
    glv_def32 = librosa.griffinlim_vqt(V32_mag, sr=sr, n_iter=2)
    glv_def64 = librosa.griffinlim_vqt(V64_mag, sr=sr, n_iter=2)
    glv_f32 = librosa.griffinlim_vqt(V64_mag, sr=sr, n_iter=2, dtype=np.float32)
    assert_type(glv_def32, npt.NDArray[np.float32])
    assert_type(glv_def64, npt.NDArray[np.float64])
    assert_type(glv_f32, npt.NDArray[np.float32])
    assert glv_def32.dtype == np.float32
    assert glv_def64.dtype == np.float64
    assert glv_f32.dtype == np.float32

    bad_cqt: npt.NDArray[np.complex128] = C32  # type: ignore[assignment]
    bad_icqt: npt.NDArray[np.float64] = ic_def32  # type: ignore[assignment]
    bad_ivqt: npt.NDArray[np.float64] = iv_def32  # type: ignore[assignment]
    assert bad_cqt.dtype == np.complex64
    assert bad_icqt.dtype == np.float32
    assert bad_ivqt.dtype == np.float32


@pytest.mark.parametrize("gamma", [None, 10.0])
@pytest.mark.parametrize("over_sample", [1, 3])
@pytest.mark.parametrize("scale", [False, True])
@pytest.mark.parametrize("hop_length", [256, 512])
@pytest.mark.parametrize("res_type", ["soxr_lq", "polyphase"])
@pytest.mark.filterwarnings("ignore:n_fft=.*is too large")
def test_ivqt(y_icqt, sr_icqt, gamma, over_sample, scale, hop_length, res_type):
    bins_per_octave = over_sample * 12
    n_bins = 7 * bins_per_octave

    V = librosa.vqt(
        y_icqt,
        sr=sr_icqt,
        n_bins=n_bins,
        bins_per_octave=bins_per_octave,
        gamma=gamma,
        scale=scale,
        hop_length=hop_length,
        res_type=res_type,
    )

    yinv = librosa.ivqt(
        V,
        sr=sr_icqt,
        gamma=gamma,
        scale=scale,
        hop_length=hop_length,
        bins_per_octave=bins_per_octave,
        length=len(y_icqt),
        res_type=res_type,
    )

    assert len(yinv) == len(y_icqt)

    sl = slice(sr_icqt // 2, -sr_icqt // 2)
    resnorm = np.sqrt(np.mean((y_icqt[sl] - yinv[sl]) ** 2))
    if hop_length == 256 or over_sample == 3:
        tol = 0.02
    elif sr_icqt == 22050:
        tol = 0.06
    else:
        tol = 0.11
    assert resnorm <= tol, resnorm

    # Verify matched ivqt strictly beats mismatched icqt(gamma=0) on ERB VQT
    if gamma is None:
        y_icqt0 = librosa.icqt(
            V,
            sr=sr_icqt,
            scale=scale,
            hop_length=hop_length,
            bins_per_octave=bins_per_octave,
            length=len(y_icqt),
            res_type=res_type,
        )
        resnorm_cqt = np.sqrt(np.mean((y_icqt[sl] - y_icqt0[sl]) ** 2))
        assert resnorm < resnorm_cqt


def test_icqt_ivqt_equivalence(y_icqt, sr_icqt):
    C = librosa.cqt(y_icqt, sr=sr_icqt, hop_length=256, res_type="polyphase")
    yc = librosa.icqt(C, sr=sr_icqt, hop_length=256, length=len(y_icqt), res_type="polyphase")
    yv = librosa.ivqt(
        C, sr=sr_icqt, hop_length=256, gamma=0, intervals="equal", length=len(y_icqt), res_type="polyphase"
    )
    assert np.array_equal(yc, yv)

    glc = librosa.griffinlim_cqt(
        np.abs(C), n_iter=2, sr=sr_icqt, hop_length=256, length=len(y_icqt), res_type="polyphase", rng=0
    )
    glv = librosa.griffinlim_vqt(
        np.abs(C),
        n_iter=2,
        sr=sr_icqt,
        hop_length=256,
        gamma=0,
        intervals="equal",
        length=len(y_icqt),
        res_type="polyphase",
        rng=0,
    )
    assert np.array_equal(glc, glv)


@pytest.mark.parametrize("gamma", [0, None])
@pytest.mark.parametrize("filter_scale", [0.5, 1.0, 1.5, 2.0])
def test_ivqt_filter_scale(gamma, filter_scale):
    sr = 22050
    hop_length = 256
    y = make_signal(sr, 1.5, fmin="C2", fmax="C4")

    V = librosa.vqt(
        y,
        sr=sr,
        hop_length=hop_length,
        gamma=gamma,
        filter_scale=filter_scale,
        res_type="polyphase",
    )
    yinv = librosa.ivqt(
        V,
        sr=sr,
        hop_length=hop_length,
        gamma=gamma,
        filter_scale=filter_scale,
        length=len(y),
        res_type="polyphase",
    )

    sl = slice(sr // 2, -sr // 2)
    gain = np.dot(y[sl], yinv[sl]) / np.dot(y[sl], y[sl])
    rel_err = np.linalg.norm(y[sl] - yinv[sl]) / np.linalg.norm(y[sl])

    # Unit passband gain across all filter_scale values via frequency-spacing normalization
    assert np.isclose(gain, 1.0, atol=0.05), gain
    # Note: CQT with filter_scale=2.0 is undersampled in frequency (notches between bins)
    max_err = 0.30 if (gamma == 0 and filter_scale == 2.0) else 0.16
    assert rel_err < max_err, rel_err


@pytest.mark.parametrize(
    "intervals",
    ["ji3", "ji5", "pythagorean", 2.0 ** (np.arange(12) / 12.0)],
)
def test_ivqt_intervals(intervals):
    sr = 22050
    hop_length = 256
    y = make_signal(sr, 1.5, fmin="C2", fmax="C4")

    V = librosa.vqt(
        y,
        sr=sr,
        hop_length=hop_length,
        intervals=intervals,
        res_type="polyphase",
    )
    yinv = librosa.ivqt(
        V,
        sr=sr,
        hop_length=hop_length,
        intervals=intervals,
        length=len(y),
        res_type="polyphase",
    )

    sl = slice(sr // 2, -sr // 2)
    rel_err = np.linalg.norm(y[sl] - yinv[sl]) / np.linalg.norm(y[sl])
    assert rel_err < 0.045, rel_err


@pytest.mark.parametrize("gamma", [0, None])
def test_ivqt_partial_octave_nyquist(gamma):
    # Regression test: top-down octave slicing prevents Nyquist aliasing when
    # n_bins % bins_per_octave != 0 and fmax approaches Nyquist.
    sr = 22050
    fmin = 400.0
    n_bins = 49
    # Bin 11 (~755 Hz) previously landed in octave 0 with my_sr=1378 Hz (Nyquist=689 Hz)
    f_tone = fmin * 2.0 ** (11 / 12.0)
    y = librosa.tone(f_tone, sr=sr, duration=1.0)

    V = librosa.vqt(
        y,
        sr=sr,
        fmin=fmin,
        n_bins=n_bins,
        hop_length=128,
        gamma=gamma,
        res_type="polyphase",
    )
    yinv = librosa.ivqt(
        V,
        sr=sr,
        fmin=fmin,
        hop_length=128,
        gamma=gamma,
        length=len(y),
        res_type="polyphase",
    )

    sl = slice(sr // 4, -sr // 4)
    rel_err = np.linalg.norm(y[sl] - yinv[sl]) / np.linalg.norm(y[sl])
    assert rel_err < 0.02, rel_err


def test_ivqt_high_freq_gain_and_cola():
    # Regression test: win_length = k * hop_length fixes gain drop when filter length < hop_length
    # (e.g. C7 at sr=22050, hop_length=512 where old icqt dropped gain to ~0.59) and eliminates
    # window_sumsquare modulation for non-power-of-2 hop lengths (e.g. 384, 500).
    sr = 22050
    sl = slice(sr // 2, -sr // 2)

    for note in ["C4", "C7"]:
        y = librosa.tone(float(librosa.note_to_hz(note)), sr=sr, duration=1.5)
        V = librosa.vqt(y, sr=sr, hop_length=512, res_type="polyphase")
        yinv = librosa.ivqt(V, sr=sr, hop_length=512, length=len(y), res_type="polyphase")
        gain = np.dot(y[sl], yinv[sl]) / np.dot(y[sl], y[sl])
        assert np.isclose(gain, 1.0, atol=0.05), (note, gain)

    # Non-power-of-2 hop lengths (384, 500): previously suffered ~23 dB degradation from
    # non-constant window_sumsquare("ones", n_fft, hop_length).
    y_mid = make_signal(sr, 1.5, fmin="C2", fmax="C4")
    for hl in [384, 500]:
        C = librosa.cqt(y_mid, sr=sr, hop_length=hl, res_type="polyphase")
        yc = librosa.icqt(C, sr=sr, hop_length=hl, length=len(y_mid), res_type="polyphase")
        rel_c = np.linalg.norm(y_mid[sl] - yc[sl]) / np.linalg.norm(y_mid[sl])
        assert rel_c < 0.01, (hl, rel_c)

        V = librosa.vqt(y_mid, sr=sr, hop_length=hl, res_type="polyphase")
        yv = librosa.ivqt(V, sr=sr, hop_length=hl, length=len(y_mid), res_type="polyphase")
        gain_v = np.dot(y_mid[sl], yv[sl]) / np.dot(y_mid[sl], y_mid[sl])
        assert np.isclose(gain_v, 1.0, atol=0.02), (hl, gain_v)


@pytest.mark.parametrize("window", ["hann", "hamming", "blackman"])
@pytest.mark.parametrize("norm", [1, 2, None])
def test_ivqt_window_and_norm(window, norm):
    sr = 22050
    hop_length = 256
    y = make_signal(sr, 1.5, fmin="C2", fmax="C4")

    V = librosa.vqt(y, sr=sr, hop_length=hop_length, window=window, norm=norm, res_type="polyphase")
    yinv = librosa.ivqt(V, sr=sr, hop_length=hop_length, window=window, norm=norm, length=len(y), res_type="polyphase")

    sl = slice(sr // 2, -sr // 2)
    rel_err = np.linalg.norm(y[sl] - yinv[sl]) / np.linalg.norm(y[sl])
    assert rel_err < 0.025, rel_err


@pytest.mark.parametrize("norm", [1, 2, np.inf, None])
@pytest.mark.parametrize("scale", [False, True])
def test_ivqt_early_downsample_norm(norm, scale):
    # Regression test: when vqt triggers early downsampling (e.g. n_bins=36 at sr=22050),
    # ivqt must match vqt's downsampling factor so norm != 1 keeps unit passband gain.
    sr = 22050
    y = make_signal(sr, 1.5, fmin="C2", fmax="C3")
    V = librosa.vqt(
        y,
        sr=sr,
        n_bins=36,
        hop_length=512,
        norm=norm,
        scale=scale,
        res_type="polyphase",
    )
    yinv = librosa.ivqt(
        V,
        sr=sr,
        hop_length=512,
        norm=norm,
        scale=scale,
        length=len(y),
        res_type="polyphase",
    )
    sl = slice(sr // 2, -sr // 2)
    gain = np.dot(y[sl], yinv[sl]) / np.dot(y[sl], y[sl])
    assert np.isclose(gain, 1.0, atol=0.05), (norm, scale, gain)


@pytest.mark.filterwarnings("ignore:n_fft=.*is too large")
def test_ivqt_edge_cases(y_cqt_110, sr_cqt):
    # n_bins == 1 recovers the 110 Hz tone
    V1 = librosa.vqt(y_cqt_110, sr=sr_cqt, fmin=110.0, n_bins=1, hop_length=256, res_type="polyphase")
    y1 = librosa.ivqt(V1, sr=sr_cqt, fmin=110.0, hop_length=256, length=len(y_cqt_110), res_type="polyphase")
    assert len(y1) == len(y_cqt_110)
    sl = slice(sr_cqt // 4, -sr_cqt // 4)
    assert np.linalg.norm(y1[sl]) > 0.1 * np.linalg.norm(y_cqt_110[sl])

    # Single partial octave (1 < n_bins < bins_per_octave)
    V5 = librosa.vqt(y_cqt_110, sr=sr_cqt, fmin=80.0, n_bins=5, hop_length=256, res_type="polyphase")
    y5 = librosa.ivqt(V5, sr=sr_cqt, fmin=80.0, hop_length=256, length=len(y_cqt_110), res_type="polyphase")
    assert len(y5) == len(y_cqt_110)
    assert np.all(np.isfinite(y5))

    # length=None accuracy on standard hop
    V_std = librosa.vqt(y_cqt_110, sr=sr_cqt, n_bins=48, hop_length=256, res_type="polyphase")
    y_nol = librosa.util.fix_length(
        librosa.ivqt(V_std, sr=sr_cqt, hop_length=256, res_type="polyphase"), size=len(y_cqt_110)
    )
    rel_nol = np.linalg.norm(y_cqt_110[sl] - y_nol[sl]) / np.linalg.norm(y_cqt_110[sl])
    assert rel_nol < 0.08, rel_nol

    # length=None, odd hop, tuning, sparsity=0
    V = librosa.vqt(y_cqt_110, sr=sr_cqt, hop_length=1001, tuning=0.25, sparsity=0.0, res_type="polyphase")
    y_odd = librosa.ivqt(V, sr=sr_cqt, hop_length=1001, tuning=0.25, sparsity=0.0, res_type="polyphase")
    assert np.all(np.isfinite(y_odd))

    # length=0 and empty frames
    y_zero = librosa.ivqt(V_std, sr=sr_cqt, hop_length=256, length=0, res_type="polyphase")
    assert y_zero.shape == (0,)
    assert y_zero.dtype == librosa.util.dtype_c2r(V_std.dtype)
    y_empty = librosa.ivqt(V_std[:, :0], sr=sr_cqt, hop_length=256, res_type="polyphase")
    assert y_empty.shape == (0,)

    # 1-frame VQT with explicit length returns non-zero reconstruction
    y_short = y_cqt_110[:200]
    V_1f = librosa.vqt(y_short, sr=sr_cqt, n_bins=36, hop_length=512, res_type="polyphase")
    assert V_1f.shape[-1] == 1
    y_1f = librosa.ivqt(V_1f, sr=sr_cqt, hop_length=512, length=len(y_short), res_type="polyphase")
    assert len(y_1f) == len(y_short)
    assert np.all(np.isfinite(y_1f))
    assert np.linalg.norm(y_1f) > 0

    # Integer-dtype callable window
    def int_win(n):
        return np.ones(n, dtype=int)

    V_iw = librosa.vqt(y_cqt_110, sr=sr_cqt, n_bins=36, hop_length=256, window=int_win, res_type="polyphase")
    y_iw = librosa.ivqt(V_iw, sr=sr_cqt, hop_length=256, window=int_win, length=len(y_cqt_110), res_type="polyphase")
    assert np.all(np.isfinite(y_iw))

    # Input validation
    with pytest.raises(librosa.ParameterValueError):
        librosa.ivqt(V, sr=sr_cqt, hop_length=0)
    with pytest.raises(librosa.ParameterValueError):
        librosa.ivqt(V, sr=0)
    with pytest.raises(librosa.ParameterValueError):
        librosa.ivqt(V, sr=sr_cqt, length=-5)
    with pytest.raises(librosa.ParameterValueError):
        librosa.ivqt(V, sr=sr_cqt, bins_per_octave=0)
    with pytest.raises(librosa.ParameterValueError):
        librosa.ivqt(V, sr=sr_cqt, intervals=[])
    with pytest.raises(librosa.ParameterValueError):
        librosa.ivqt(V, sr=sr_cqt, fmin=sr_cqt / 2)
    with pytest.raises(librosa.ParameterValueError):
        librosa.ivqt(np.zeros((120, 4), dtype=np.complex64), sr=sr_cqt)
    with pytest.raises(librosa.ParameterShapeError):
        librosa.ivqt(np.zeros((4,), dtype=np.complex64), sr=sr_cqt)
    with pytest.raises(librosa.ParameterShapeError):
        librosa.ivqt(np.zeros((0, 4), dtype=np.complex64), sr=sr_cqt)


def test_vqt_filter_fft_centered_padding():
    # Regression test: expanding n_fft for hop_length in __vqt_filter_fft must center-pad
    # so filter phase is invariant to n_fft.
    sr = 22050
    f = float(librosa.note_to_hz("C7"))
    y = librosa.tone(f, sr=sr, duration=0.5)
    freqs = librosa.cqt_frequencies(n_bins=12, fmin=f)
    alpha = librosa.filters._relative_bandwidth(freqs=freqs)  # type: ignore[attr-defined]

    F_small, n1, _ = librosa.core.constantq.__vqt_filter_fft(  # type: ignore[attr-defined]
        sr, freqs, 1.0, 1, 0.01, hop_length=None, window="hann", gamma=None, alpha=alpha
    )
    F_large, n2, _ = librosa.core.constantq.__vqt_filter_fft(  # type: ignore[attr-defined]
        sr, freqs, 1.0, 1, 0.01, hop_length=512, window="hann", gamma=None, alpha=alpha
    )
    assert n2 > n1

    D1 = librosa.stft(y, n_fft=n1, hop_length=512, window="ones")
    D2 = librosa.stft(y, n_fft=n2, hop_length=512, window="ones")
    c1 = F_small.dot(D1)[0, 5]
    c2 = F_large.dot(D2)[0, 5]
    assert np.isclose(c1, c2, rtol=1e-2)


@pytest.mark.parametrize("gamma", [None, 0, 10.0])
@pytest.mark.parametrize("intervals", ["equal", "ji5", 2.0 ** (np.arange(12) / 12.0)])
@pytest.mark.parametrize("init", [None, "random"])
@pytest.mark.filterwarnings("ignore:n_fft=.*is too large")
def test_griffinlim_vqt(gamma, intervals, init):
    sr = 22050
    y = librosa.chirp(fmin=110.0, fmax=440.0, length=sr // 2, sr=sr)
    V = librosa.vqt(
        y,
        sr=sr,
        hop_length=256,
        fmin=65.0,
        n_bins=5 * 12,
        gamma=gamma,
        intervals=intervals,
        res_type="polyphase",
    )
    V_mag = np.abs(V)
    y_rec = librosa.griffinlim_vqt(
        V_mag,
        n_iter=8,
        sr=sr,
        hop_length=256,
        fmin=65.0,
        gamma=gamma,
        intervals=intervals,
        length=len(y),
        res_type="polyphase",
        init=init,
        rng=0,
    )
    assert len(y_rec) == len(y)
    assert np.all(np.isfinite(y_rec))

    # Verify phase recovery improves spectral magnitude consistency vs magnitude-only ivqt
    V_rec = np.abs(
        librosa.vqt(
            y_rec,
            sr=sr,
            hop_length=256,
            fmin=65.0,
            n_bins=5 * 12,
            gamma=gamma,
            intervals=intervals,
            res_type="polyphase",
        )
    )
    y_naive = librosa.ivqt(
        V_mag,
        sr=sr,
        hop_length=256,
        fmin=65.0,
        gamma=gamma,
        intervals=intervals,
        length=len(y),
        res_type="polyphase",
    )
    V_naive = np.abs(
        librosa.vqt(
            y_naive,
            sr=sr,
            hop_length=256,
            fmin=65.0,
            n_bins=5 * 12,
            gamma=gamma,
            intervals=intervals,
            res_type="polyphase",
        )
    )
    assert np.linalg.norm(V_mag - V_rec) < np.linalg.norm(V_mag - V_naive)


@pytest.mark.filterwarnings("ignore:n_fft=.*is too large")
def test_griffinlim_vqt_options(y_chirp):
    sr = 22050
    V = librosa.vqt(y_chirp, sr=sr, hop_length=256, fmin=40.0, n_bins=6 * 12, res_type="polyphase")

    # init=None with complex V should preserve true phase rather than re-multiplying it each iter
    y_cx = librosa.griffinlim_vqt(
        V, n_iter=3, sr=sr, hop_length=256, fmin=40.0, length=len(y_chirp), init=None, res_type="polyphase"
    )
    y_ivqt = librosa.ivqt(V, sr=sr, hop_length=256, fmin=40.0, length=len(y_chirp), res_type="polyphase")
    assert np.linalg.norm(y_cx - y_ivqt) / np.linalg.norm(y_ivqt) < 0.25

    # rng determinism, scale=False, length=None, momentum=0
    y_r1 = librosa.griffinlim_vqt(np.abs(V), n_iter=2, sr=sr, hop_length=256, fmin=40.0, rng=0, res_type="polyphase")
    y_r2 = librosa.griffinlim_vqt(np.abs(V), n_iter=2, sr=sr, hop_length=256, fmin=40.0, rng=0, res_type="polyphase")
    assert np.allclose(y_r1, y_r2)

    V_unscaled = librosa.vqt(
        y_chirp, sr=sr, hop_length=256, fmin=40.0, n_bins=6 * 12, scale=False, res_type="polyphase"
    )
    y_u = librosa.griffinlim_vqt(
        np.abs(V_unscaled),
        n_iter=2,
        sr=sr,
        hop_length=256,
        fmin=40.0,
        scale=False,
        momentum=0.0,
        rng=0,
        res_type="polyphase",
    )
    assert np.all(np.isfinite(y_u))


def test_griffinlim_vqt_validation():
    x = np.zeros((33, 3))
    with pytest.raises(librosa.ParameterValueError):
        librosa.griffinlim_vqt(x, init="garbage")
    with pytest.raises(librosa.ParameterValueError):
        librosa.griffinlim_vqt(x, momentum=-1)
    with pytest.raises(librosa.ParameterValueError):
        librosa.griffinlim_vqt(x, n_iter=-1)
    with pytest.raises(librosa.ParameterValueError):
        librosa.griffinlim_vqt(x, sr=0)
    with pytest.raises(librosa.ParameterValueError):
        librosa.griffinlim_vqt(x, hop_length=0)
    with pytest.raises(librosa.ParameterValueError):
        librosa.griffinlim_vqt(x, length=-1)
    with pytest.raises(librosa.ParameterValueError):
        librosa.griffinlim_vqt(x, bins_per_octave=0)
    with pytest.raises(librosa.ParameterValueError):
        librosa.griffinlim_vqt(x, intervals=[])
    with pytest.raises(librosa.ParameterValueError):
        librosa.griffinlim_vqt(x, fmin=12000, sr=22050)
    with pytest.raises(librosa.ParameterValueError):
        librosa.griffinlim_vqt(np.zeros((120, 4), dtype=np.float32), sr=22050)
    with pytest.raises(librosa.ParameterShapeError):
        librosa.griffinlim_vqt(np.zeros((4,)))
    with pytest.raises(librosa.ParameterShapeError):
        librosa.griffinlim_vqt(np.zeros((0, 4)))
    with pytest.raises(TypeError):
        librosa.griffinlim_vqt(x, rng="garbage")  # type: ignore
    with pytest.warns(UserWarning):
        librosa.griffinlim_vqt(x, momentum=2, n_iter=1, res_type="polyphase")


def test_vqt_validation_and_early_downsample_error(y_cqt, sr_cqt):
    with pytest.raises(librosa.ParameterValueError):
        librosa.vqt(y_cqt, sr=0)
    with pytest.raises(librosa.ParameterValueError):
        librosa.vqt(y_cqt, sr=sr_cqt, hop_length=0)
    with pytest.raises(librosa.ParameterValueError):
        librosa.vqt(y_cqt, sr=sr_cqt, bins_per_octave=0)
    with pytest.raises(librosa.ParameterValueError):
        librosa.vqt(y_cqt, sr=sr_cqt, intervals=[])
    with pytest.raises(librosa.ParameterValueError):
        librosa.vqt(y_cqt, sr=sr_cqt, n_bins=0)

    # Multichannel short-signal error should report sample length (axis=-1), not channel count
    y_stereo_short = np.zeros((2, 3), dtype=np.float32)
    with pytest.raises(librosa.ParameterShapeError, match="length=3"):
        librosa.vqt(y_stereo_short, sr=22050, hop_length=512, n_bins=12, fmin="C1")


def test_vqt_ivqt_cache_mmap_readonly(tmp_path, monkeypatch):
    # Regression test: vqt/ivqt must not mutate cached read-only memmapped filter bases
    sr = 22050
    y = librosa.tone(440.0, sr=sr, duration=0.5)
    cm = librosa._cache.CacheManager(str(tmp_path), mmap_mode="r", verbose=0, level=10)

    monkeypatch.setattr(
        librosa.core.constantq,
        "__vqt_filter_fft",
        cm(level=10)(librosa.core.constantq.__vqt_filter_fft),  # type: ignore[attr-defined]
    )
    monkeypatch.setattr(
        librosa.core.constantq,
        "__vqt_inv_filter_fft",
        cm(level=10)(librosa.core.constantq.__vqt_inv_filter_fft),  # type: ignore[attr-defined]
    )

    # First call populates cache; second call loads read-only memmapped sparse arrays
    V1 = librosa.vqt(y, sr=sr, hop_length=256, n_bins=48, res_type="polyphase")
    V2 = librosa.vqt(y, sr=sr, hop_length=256, n_bins=48, res_type="polyphase")
    assert np.allclose(V1, V2)

    y1 = librosa.ivqt(V1, sr=sr, hop_length=256, length=len(y), res_type="polyphase")
    y2 = librosa.ivqt(V2, sr=sr, hop_length=256, length=len(y), res_type="polyphase")
    assert np.allclose(y1, y2)


def test_vqt_filter_fft_complex128_precision():
    # Regression test: __vqt_filter_fft must preserve full complex128 precision in filters.wavelet
    sr = 22050
    freqs = librosa.cqt_frequencies(12, fmin=librosa.note_to_hz("C6"), bins_per_octave=12)
    alpha = librosa.filters._relative_bandwidth(freqs=freqs)  # type: ignore[attr-defined]

    fft_basis, n_fft, _ = librosa.core.constantq.__vqt_filter_fft(  # type: ignore[attr-defined]
        sr,
        freqs,
        filter_scale=1,
        norm=1,
        sparsity=0.0,
        window="hann",
        gamma=0,
        dtype=np.complex128,
        alpha=alpha,
    )
    basis_ref, lengths_ref = librosa.filters.wavelet(
        freqs=freqs,
        sr=sr,
        filter_scale=1,
        norm=1,
        pad_fft=True,
        window="hann",
        gamma=0,
        alpha=alpha,
        dtype=np.complex128,
    )
    basis_ref *= lengths_ref[:, np.newaxis] / float(n_fft)
    fft_ref = np.fft.fft(basis_ref, n=n_fft, axis=1)[:, : (n_fft // 2) + 1]

    rel_err = np.linalg.norm(fft_basis.toarray() - fft_ref) / np.linalg.norm(fft_ref)
    assert fft_basis.dtype == np.complex128
    assert rel_err < 1e-14


@pytest.mark.parametrize("gamma", [500.0, 1000.0])
def test_vqt_ivqt_large_gamma_nyquist_safe(gamma):
    # Regression test: large gamma must not over-downsample past filter cutoff or crash vqt
    sr = 22050
    y = librosa.chirp(fmin=110.0, fmax=880.0, length=sr // 2, sr=sr)
    V = librosa.vqt(
        y,
        sr=sr,
        hop_length=256,
        fmin=librosa.note_to_hz("C1"),
        n_bins=84,
        gamma=gamma,
        res_type="polyphase",
    )
    assert V.shape[0] == 84
    assert np.all(np.isfinite(V))

    y_rec = librosa.ivqt(
        V,
        sr=sr,
        hop_length=256,
        fmin=librosa.note_to_hz("C1"),
        gamma=gamma,
        length=len(y),
        res_type="polyphase",
    )
    assert len(y_rec) == len(y)
    assert np.all(np.isfinite(y_rec))


def test_vqt_inv_filter_fft_sparse_and_edge_cases():
    sr = 22050
    freqs = librosa.cqt_frequencies(12, fmin=librosa.note_to_hz("C6"), bins_per_octave=12)
    alpha = librosa.filters._relative_bandwidth(freqs=freqs)  # type: ignore[attr-defined]
    inv_basis, _, cross_ip = librosa.core.constantq.__vqt_inv_filter_fft(  # type: ignore[attr-defined]
        sr, freqs, 256, 1, 1, 0.01, window="hann", gamma=0, dtype=np.complex128, alpha=alpha
    )
    assert isinstance(inv_basis, scipy.sparse.csr_array)
    assert np.all(cross_ip > 0)

    # Single-frame input with length=None (y_oct has length 0) should not crash recursive upsampling
    V_single = np.ones((24, 1), dtype=np.complex64)
    y_single = librosa.ivqt(V_single, sr=sr, hop_length=512, res_type="polyphase")
    assert y_single.shape == (0,)
    assert y_single.dtype == np.float32

    # Explicit odd length with early_ds > 0 and sparsity=0.0
    y = librosa.tone(220.0, sr=sr, length=11023)
    V_low = librosa.vqt(y, sr=sr, hop_length=512, fmin="C1", n_bins=24, sparsity=0.0, res_type="polyphase")
    y_rec = librosa.ivqt(V_low, sr=sr, hop_length=512, fmin="C1", sparsity=0.0, length=len(y), res_type="polyphase")
    assert len(y_rec) == len(y)
    assert np.all(np.isfinite(y_rec))


def test_griffinlim_vqt_zero_iter_and_empty(y_chirp):
    sr = 22050
    V = librosa.vqt(y_chirp, sr=sr, hop_length=256, fmin=40.0, n_bins=6 * 12, res_type="polyphase")

    # n_iter=0 with init=None should match ivqt directly
    y_gl0 = librosa.griffinlim_vqt(
        V, n_iter=0, sr=sr, hop_length=256, fmin=40.0, length=len(y_chirp), init=None, res_type="polyphase"
    )
    y_inv = librosa.ivqt(V, sr=sr, hop_length=256, fmin=40.0, length=len(y_chirp), res_type="polyphase")
    assert np.allclose(y_gl0, y_inv)

    # Empty time axis or length=0 returns empty/zero output cleanly
    y_empty = librosa.griffinlim_vqt(np.zeros((24, 0), dtype=np.complex64), sr=sr, n_iter=2)
    assert y_empty.shape == (0,)
    assert y_empty.dtype == np.float32

    y_len0 = librosa.griffinlim_vqt(V, sr=sr, n_iter=2, length=0)
    assert y_len0.shape == (0,)

    # Single-bin (n_bins=1) VQT magnitude reconstruction
    y_1bin = librosa.griffinlim_vqt(
        np.ones((1, 8), dtype=np.float32), sr=sr, hop_length=256, fmin="C4", n_iter=1, res_type="polyphase", rng=0
    )
    assert np.all(np.isfinite(y_1bin))
    assert y_1bin.dtype == np.float32


@pytest.mark.parametrize(
    "fmin,n_bins,window,filter_scale,gamma",
    [
        (32.0, 88, "flattop", 1.0, 200.0),
        (32.0, 88, "hann", 0.5, 200.0),
        (33.0, 87, "flattop", 0.5, None),
    ],
)
def test_vqt_scaled_gamma_nyquist_guard(y_cqt, sr_cqt, fmin, n_bins, window, filter_scale, gamma):
    # Cases where the unscaled cutoff falls below sr/2 while the true upper half-ENBW
    # cutoff exceeds sr/2 must raise ParameterError.
    freqs = librosa.cqt_frequencies(n_bins=n_bins, fmin=fmin, bins_per_octave=12)
    alpha = librosa.filters._relative_bandwidth(freqs=freqs)  # type: ignore[attr-defined]
    gamma_ = alpha * 24.7 / 0.108 if gamma is None else gamma
    bw = librosa.filters.window_bandwidth(window)
    Q = float(filter_scale) / alpha
    unscaled_cutoff = max(freqs * (1 + 0.5 * bw / Q) + 0.5 * gamma_)
    assert unscaled_cutoff < sr_cqt / 2.0

    _, f_cutoff = librosa.filters.wavelet_lengths(
        freqs=freqs,
        sr=sr_cqt,
        window=window,
        filter_scale=filter_scale,
        gamma=gamma,
        alpha=alpha,
    )
    assert f_cutoff > sr_cqt / 2.0

    with pytest.raises(librosa.ParameterError):
        librosa.vqt(
            y=y_cqt,
            sr=sr_cqt,
            fmin=fmin,
            n_bins=n_bins,
            bins_per_octave=12,
            window=window,
            filter_scale=filter_scale,
            gamma=gamma,
        )

    # Auto-clipping (n_bins=None) must agree with wavelet_lengths' scaled cutoff
    V = librosa.vqt(
        y=y_cqt,
        sr=sr_cqt,
        fmin=fmin,
        n_bins=None,
        bins_per_octave=12,
        window=window,
        filter_scale=filter_scale,
        gamma=gamma,
    )
    assert V.shape[-2] < n_bins
    with pytest.raises(librosa.ParameterError):
        librosa.vqt(
            y=y_cqt,
            sr=sr_cqt,
            fmin=fmin,
            n_bins=V.shape[-2] + 1,
            bins_per_octave=12,
            window=window,
            filter_scale=filter_scale,
            gamma=gamma,
        )


@pytest.mark.parametrize(
    "window,filter_scale,gamma,hop_length",
    [
        ("hann", 1.0, 500.0, 256),
        ("flattop", 0.5, 50.0, 32),
        ("flattop", 1.5, 20.0, 128),
        ("flattop", 0.5, None, 64),
        ("flattop", 1.5, None, 128),
    ],
)
def test_vqt_scaled_gamma_octave_schedule_and_roundtrip(window, filter_scale, gamma, hop_length):
    sr = 22050
    fmin = float(librosa.note_to_hz("C1"))
    n_bins = 84
    freqs = librosa.cqt_frequencies(n_bins=n_bins, fmin=fmin, bins_per_octave=12)
    alpha = librosa.filters._relative_bandwidth(freqs=freqs)  # type: ignore[attr-defined]
    _, f_cutoff = librosa.filters.wavelet_lengths(
        freqs=freqs,
        sr=sr,
        window=window,
        filter_scale=filter_scale,
        gamma=gamma,
        alpha=alpha,
    )

    octaves = librosa.core.constantq.__vqt_octave_schedule(  # type: ignore[attr-defined]
        sr=sr,
        freqs=freqs,
        alpha=alpha,
        hop_length=hop_length,
        bins_per_octave=12,
        window=window,
        filter_scale=filter_scale,
        gamma=gamma,
        filter_cutoff=f_cutoff,
    )

    # Every scheduled octave must keep its true scaled cutoff within my_sr / 2
    for sl, my_sr, _, _ in octaves:
        _, fc_oct = librosa.filters.wavelet_lengths(
            freqs=freqs[sl],
            sr=my_sr,
            window=window,
            filter_scale=filter_scale,
            gamma=gamma,
            alpha=alpha[sl],
        )
        assert fc_oct <= my_sr / 2.0

    # Verify downsampling is delayed when scaled gamma pushes fc_next > my_sr / 4
    if gamma == 500.0 and window == "hann" and filter_scale == 1.0:
        assert [ds for _, _, _, ds in octaves] == [1, 2, 4, 8, 16, 16, 16]

    y = make_signal(sr, 1.5, fmin="C2", fmax="C4")
    V = librosa.vqt(
        y,
        sr=sr,
        hop_length=hop_length,
        fmin=fmin,
        n_bins=n_bins,
        window=window,
        filter_scale=filter_scale,
        gamma=gamma,
        res_type="polyphase",
    )
    y_rec = librosa.ivqt(
        V,
        sr=sr,
        hop_length=hop_length,
        fmin=fmin,
        window=window,
        filter_scale=filter_scale,
        gamma=gamma,
        length=len(y),
        res_type="polyphase",
    )
    assert len(y_rec) == len(y)
    assert np.all(np.isfinite(y_rec))
    if gamma != 500.0:
        sl_mid = slice(sr // 2, -sr // 2)
        rel_err = np.linalg.norm(y[sl_mid] - y_rec[sl_mid]) / np.linalg.norm(y[sl_mid])
        assert rel_err < 0.25, rel_err


@pytest.mark.parametrize("window", ["hann", "flattop"])
@pytest.mark.parametrize("filter_scale", [0.5, 1.0, 2.0])
def test_cqt_gamma_zero_bit_identity(window, filter_scale):
    sr = 22050
    freqs = librosa.cqt_frequencies(n_bins=84, fmin=librosa.note_to_hz("C1"), bins_per_octave=12)
    alpha = librosa.filters._relative_bandwidth(freqs=freqs)  # type: ignore[attr-defined]
    bw = librosa.filters.window_bandwidth(window)
    Q = float(filter_scale) / alpha

    expected_cutoff = max(freqs * (1 + 0.5 * bw / Q) + 0.5 * 0)
    _, f_cutoff = librosa.filters.wavelet_lengths(
        freqs=freqs,
        sr=sr,
        window=window,
        filter_scale=filter_scale,
        gamma=0,
        alpha=alpha,
    )
    assert f_cutoff == expected_cutoff
    assert type(f_cutoff) is type(expected_cutoff)

    if filter_scale == 1.0:
        y = make_signal(sr, 1.0, fmin="C2", fmax="C4")
        C = librosa.cqt(y, sr=sr, hop_length=256, window=window, filter_scale=filter_scale, res_type="polyphase")
        V = librosa.vqt(
            y,
            sr=sr,
            hop_length=256,
            window=window,
            filter_scale=filter_scale,
            gamma=0,
            intervals="equal",
            res_type="polyphase",
        )
        assert np.array_equal(C, V)

        yc = librosa.icqt(
            C, sr=sr, hop_length=256, window=window, filter_scale=filter_scale, length=len(y), res_type="polyphase"
        )
        yv = librosa.ivqt(
            V,
            sr=sr,
            hop_length=256,
            window=window,
            filter_scale=filter_scale,
            gamma=0,
            intervals="equal",
            length=len(y),
            res_type="polyphase",
        )
        assert np.array_equal(yc, yv)


@pytest.mark.parametrize(
    "window,expect_pre_larger",
    [
        (("asym_hann", 0.2), True),
        (("asym_hann", 0.8), False),
        (("gamma", 4.0, 15.0, False), True),
        (("gamma", 4.0, 15.0, True), False),
    ],
)
def test_vqt_stft_asymmetric_orientation_parity(window, expect_pre_larger):
    sr = 22050
    hop_length = 64
    t0 = 8192
    y = np.zeros(16384, dtype=np.float64)
    y[t0] = 1.0
    frame0 = t0 // hop_length

    S = np.abs(librosa.stft(y, n_fft=512, hop_length=hop_length, window=window))
    V = np.abs(
        librosa.vqt(
            y,
            sr=sr,
            hop_length=hop_length,
            fmin=220.0,
            n_bins=36,
            bins_per_octave=12,
            window=window,
            res_type="polyphase",
        )
    )

    stft_pre = float(S[:, :frame0].sum())
    stft_post = float(S[:, frame0 + 1 :].sum())
    vqt_pre = float(V[:, :frame0].sum())
    vqt_post = float(V[:, frame0 + 1 :].sum())

    if expect_pre_larger:
        assert stft_pre > stft_post
        assert vqt_pre > vqt_post
    else:
        assert stft_post > stft_pre
        assert vqt_post > vqt_pre


@pytest.mark.parametrize(
    "window,gamma,min_snr_db",
    [
        (("asym_hann", 0.25), 0, 35.0),
        (("asym_hann", 0.25), 20.0, 32.0),
        (("asym_hann", 0.25), None, 35.0),
        (("gamma", 4.0, 15.0), 0, 22.0),
        (("gamma", 4.0, 15.0), 20.0, 14.0),
        (("gamma", 4.0, 15.0), None, 22.0),
    ],
)
def test_ivqt_asymmetric_roundtrip_and_complex128(window, gamma, min_snr_db):
    sr = 22050
    hop_length = 128
    bpo = 36
    n_bins = 5 * bpo
    t = np.arange(sr, dtype=np.float64) / sr
    y = (
        0.5 * np.sin(2 * np.pi * 440.0 * t)
        + 0.3 * np.sin(2 * np.pi * 880.0 * t)
        + 0.2 * np.sin(2 * np.pi * 1760.0 * t)
    )

    V = librosa.vqt(
        y,
        sr=sr,
        hop_length=hop_length,
        fmin=110.0,
        n_bins=n_bins,
        bins_per_octave=bpo,
        gamma=gamma,
        window=window,
        res_type="polyphase",
        dtype=np.complex128,
    )
    assert V.dtype == np.complex128

    y_hat = librosa.ivqt(
        V,
        sr=sr,
        hop_length=hop_length,
        fmin=110.0,
        bins_per_octave=bpo,
        gamma=gamma,
        window=window,
        length=len(y),
        res_type="polyphase",
        dtype=np.float64,
    )
    assert y_hat.dtype == np.float64

    sl = slice(4096, len(y) - 4096)
    snr_db = 10.0 * np.log10(np.sum(y[sl] ** 2) / (np.sum((y[sl] - y_hat[sl]) ** 2) + 1e-30))
    assert snr_db > min_snr_db


@pytest.mark.parametrize(
    "window",
    [
        ("asym_hann", 0.25),
        ("asym_hann", 0.75),
        ("gamma", 4.0, 15.0, False),
        ("gamma", 4.0, 15.0, True),
    ],
)
def test_ivqt_asymmetric_impulse_peak_alignment(window):
    sr = 22050
    hop_length = 128
    bpo = 36
    t0 = 8192
    y_imp = np.zeros(16384, dtype=np.float64)
    y_imp[t0] = 1.0

    V = librosa.vqt(
        y_imp,
        sr=sr,
        hop_length=hop_length,
        fmin=110.0,
        n_bins=5 * bpo,
        bins_per_octave=bpo,
        gamma=None,
        window=window,
        res_type="polyphase",
        dtype=np.complex128,
    )
    y_hat = librosa.ivqt(
        V,
        sr=sr,
        hop_length=hop_length,
        fmin=110.0,
        bins_per_octave=bpo,
        gamma=None,
        window=window,
        length=len(y_imp),
        res_type="polyphase",
        dtype=np.float64,
    )
    assert int(np.argmax(np.abs(y_hat))) == t0


@pytest.mark.parametrize("window", [("asym_hann", 0.25), ("gamma", 4.0, 15.0)])
def test_griffinlim_vqt_asymmetric(window, rng):
    sr = 22050
    hop_length = 128
    bpo = 36
    n_bins = 4 * bpo
    t = np.arange(sr // 2, dtype=np.float64) / sr
    y = 0.6 * np.sin(2 * np.pi * 440.0 * t) + 0.4 * np.sin(2 * np.pi * 880.0 * t)

    V = librosa.vqt(
        y,
        sr=sr,
        hop_length=hop_length,
        fmin=110.0,
        n_bins=n_bins,
        bins_per_octave=bpo,
        gamma=None,
        window=window,
        res_type="polyphase",
        dtype=np.complex128,
    )
    V_mag = np.abs(V)
    y_gl = librosa.griffinlim_vqt(
        V_mag,
        n_iter=12,
        sr=sr,
        hop_length=hop_length,
        fmin=110.0,
        bins_per_octave=bpo,
        gamma=None,
        window=window,
        length=len(y),
        res_type="polyphase",
        dtype=np.float64,
        rng=rng,
    )
    assert y_gl.dtype == np.float64
    assert np.all(np.isfinite(y_gl))

    V_gl = np.abs(
        librosa.vqt(
            y_gl,
            sr=sr,
            hop_length=hop_length,
            fmin=110.0,
            n_bins=n_bins,
            bins_per_octave=bpo,
            gamma=None,
            window=window,
            res_type="polyphase",
            dtype=np.complex128,
        )
    )
    # Interior spectral convergence check
    margin = 16
    rel_err = np.linalg.norm(V_mag[:, margin:-margin] - V_gl[:, margin:-margin]) / np.linalg.norm(
        V_mag[:, margin:-margin]
    )
    assert rel_err < 0.18


@pytest.mark.parametrize("window", ["hann", "hamming", "blackmanharris"])
def test_symmetric_windows_unchanged_wavelet_vqt_ivqt(window):
    sr = 22050
    freqs = librosa.cqt_frequencies(24, fmin=110.0, bins_per_octave=12)
    basis, lengths = librosa.filters.wavelet(freqs=freqs, sr=sr, window=window, dtype=np.complex128)

    # Verify each wavelet filter envelope is unchanged relative to unreversed periodic window
    max_len = basis.shape[1]
    for i, (ilen, freq) in enumerate(zip(lengths, freqs, strict=True)):
        sig = np.asarray(librosa.util.phasor(np.arange(-ilen // 2, ilen // 2, dtype=float) * 2 * np.pi * freq / sr))
        sig *= librosa.filters.get_window(window, len(sig))
        sig = librosa.util.normalize(sig, norm=1)
        expected = librosa.util.pad_center(sig, size=max_len)
        assert np.allclose(basis[i], expected, atol=1e-14, rtol=1e-14)

    t = np.arange(sr // 2, dtype=np.float64) / sr
    y = np.sin(2 * np.pi * 440.0 * t)
    V = librosa.vqt(
        y, sr=sr, hop_length=128, fmin=110.0, n_bins=3 * 36, bins_per_octave=36, window=window, res_type="polyphase"
    )
    y_rec = librosa.ivqt(
        V,
        sr=sr,
        hop_length=128,
        fmin=110.0,
        bins_per_octave=36,
        window=window,
        length=len(y),
        res_type="polyphase",
    )
    sl = slice(2048, len(y) - 2048)
    snr_db = 10.0 * np.log10(np.sum(y[sl] ** 2) / (np.sum((y[sl] - y_rec[sl]) ** 2) + 1e-30))
    assert snr_db > 35.0


@pytest.mark.parametrize("window", [("asym_hann", 0.25), ("gamma", 4.0, 15.0)])
def test_asymmetric_vqt_ivqt_cache_mmap_readonly(tmp_path, monkeypatch, window):
    sr = 22050
    y = librosa.tone(440.0, sr=sr, duration=0.5)
    cm = librosa._cache.CacheManager(str(tmp_path), mmap_mode="r", verbose=0, level=10)

    monkeypatch.setattr(librosa.filters, "get_window", cm(level=10)(librosa.filters.get_window))
    monkeypatch.setattr(librosa.filters, "wavelet", cm(level=10)(librosa.filters.wavelet))
    monkeypatch.setattr(
        librosa.core.constantq,
        "__vqt_filter_fft",
        cm(level=10)(librosa.core.constantq.__vqt_filter_fft),  # type: ignore[attr-defined]
    )
    monkeypatch.setattr(
        librosa.core.constantq,
        "__vqt_inv_filter_fft",
        cm(level=10)(librosa.core.constantq.__vqt_inv_filter_fft),  # type: ignore[attr-defined]
    )

    V1 = librosa.vqt(y, sr=sr, hop_length=256, n_bins=48, window=window, res_type="polyphase")
    V2 = librosa.vqt(y, sr=sr, hop_length=256, n_bins=48, window=window, res_type="polyphase")
    assert np.allclose(V1, V2)

    y1 = librosa.ivqt(V1, sr=sr, hop_length=256, window=window, length=len(y), res_type="polyphase")
    y2 = librosa.ivqt(V2, sr=sr, hop_length=256, window=window, length=len(y), res_type="polyphase")
    assert np.allclose(y1, y2)
