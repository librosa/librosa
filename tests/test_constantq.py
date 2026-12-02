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

import librosa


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
    # We'll tolerate 6% RMSE
    # error is lower on more recent numpy/scipy builds

    resnorm = np.sqrt(np.mean(residual**2))
    assert resnorm <= 0.06, resnorm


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
    assert resnorm <= 0.06, resnorm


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


@pytest.mark.filterwarnings("ignore:n_fft=.*is too large")
def test_griffinlim_cqt_deprecated_randomstate(y_chirp):
    # Test that the deprecated random_state argument raises a warning
    C = librosa.cqt(y=y_chirp, sr=22050, res_type="polyphase")
    with pytest.warns(FutureWarning, match="renamed to 'rng'"):
        y1 = librosa.griffinlim_cqt(
            np.abs(C),
            sr=22050,
            n_iter=2,
            random_state=5,
            res_type="polyphase",
        )
    # And verify that it produces the same output as the new rng argument
    y2 = librosa.griffinlim_cqt(
        np.abs(C),
        sr=22050,
        n_iter=2,
        rng=5,
        res_type="polyphase",
    )
    assert np.allclose(y1, y2)


def test_griffinlim_cqt_oldrng():
    x = np.zeros((33, 3))
    # We can't have both parameters set
    with pytest.raises(librosa.ParameterValueError):
        librosa.griffinlim_cqt(x, rng=0, random_state=0)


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
    assert_type(H32, npt.NDArray[np.float32])
    assert_type(H64, npt.NDArray[np.float64])
    assert_type(H_c128, npt.NDArray[np.float64])
    assert_type(H16, npt.NDArray[np.float32])
    assert H32.dtype == np.float32
    assert H64.dtype == np.float64
    assert H_c128.dtype == np.float64
    assert H16.dtype == np.float32

    with pytest.warns(FutureWarning, match="pseudo_cqt"):
        P32 = librosa.pseudo_cqt(y32, sr=sr)
        P64 = librosa.pseudo_cqt(y64, sr=sr)
        P_c128 = librosa.pseudo_cqt(y32, sr=sr, dtype=np.complex128)
        P16 = librosa.pseudo_cqt(y16, sr=sr)
    assert_type(P32, npt.NDArray[np.float32])
    assert_type(P64, npt.NDArray[np.float64])
    assert_type(P_c128, npt.NDArray[np.float64])
    assert_type(P16, npt.NDArray[np.float32])
    assert P32.dtype == np.float32
    assert P64.dtype == np.float64
    assert P_c128.dtype == np.float64
    assert P16.dtype == np.float32

    ic_def = librosa.icqt(C32, sr=sr)
    ic_f32 = librosa.icqt(C32, sr=sr, dtype=np.float32)
    assert_type(ic_def, npt.NDArray[np.float64])
    assert_type(ic_f32, npt.NDArray[np.float32])
    assert ic_def.dtype == np.float64
    assert ic_f32.dtype == np.float32

    gl_def = librosa.griffinlim_cqt(np.abs(C32), sr=sr, n_iter=2)
    gl_f32 = librosa.griffinlim_cqt(np.abs(C32), sr=sr, n_iter=2, dtype=np.float32)
    assert_type(gl_def, npt.NDArray[np.float64])
    assert_type(gl_f32, npt.NDArray[np.float32])
    assert gl_def.dtype == np.float64
    assert gl_f32.dtype == np.float32

    bad_cqt: npt.NDArray[np.complex128] = C32  # type: ignore[assignment]
    bad_icqt: npt.NDArray[np.float32] = ic_def  # type: ignore[assignment]
    assert bad_cqt.dtype == np.complex64
    assert bad_icqt.dtype == np.float64
