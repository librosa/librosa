#!/usr/bin/env python
# CREATED:2013-03-08 15:25:18 by Brian McFee <brm2132@columbia.edu>
#  unit tests for librosa core (__init__.py)
#


import contextlib

# Disable cache
import os

with contextlib.suppress(KeyError):
    os.environ.pop("LIBROSA_CACHE_DIR")

import sys
import warnings
from typing import assert_type, cast
from unittest import mock

import numpy as np
import numpy.typing as npt
import pytest
import scipy.io
import scipy.signal
import soundfile

import librosa
import librosa.core
import librosa.core.spectrum


def test_load_soundfile():

    fname = os.path.join("tests", "test_audio.ogg")
    # Load from filename
    y, sr = librosa.load(fname, sr=None, mono=False)

    # Load from soundfile object

    sfo = soundfile.SoundFile(fname)
    y2, sr2 = librosa.load(sfo, sr=None, mono=False)

    assert np.allclose(y, y2)
    assert np.isclose(sr, sr2)


@pytest.mark.parametrize("offset", [0.5, 0.7, 1.0, 1.1, 2.0])
@pytest.mark.parametrize("duration", [None, 0.5, 1.0])
@pytest.mark.parametrize(
    "fmt",
    [
        "flac",
        pytest.param("ogg", marks=pytest.mark.xfail(reason="ogg vorbis has problems seeking sometimes", strict=False)),
    ],
)
def test_load_negative_offset(offset, duration, fmt):
    fname = os.path.join("tests", "test_audio." + fmt)
    # Load the entire recording
    y, sr = librosa.load(fname, sr=None, mono=False)

    # Load the last `offset` seconds of the recording using a negative offset
    y_end, sr = librosa.load(fname, sr=None, mono=False, offset=-offset, duration=duration)

    if duration is None or duration >= offset:
        assert y_end.shape[-1] == int(sr * offset)
        assert np.allclose(y_end.T, y[..., -y_end.shape[-1] :].T)
    else:
        assert y_end.shape[-1] == int(sr * duration)
        assert np.allclose(y_end, y[..., -int(abs(offset) * sr) : -int(abs(offset) * sr) + int(sr * duration)])


@pytest.mark.parametrize("res_type", ["soxr_qq", "soxr_hq", "scipy"])
def test_load_resample(res_type):

    sr_target = 16000
    fn = os.path.join("tests", "test_audio.ogg")

    y_native, sr = librosa.load(fn, sr=None, res_type=res_type)

    y2 = librosa.resample(y_native, orig_sr=sr, target_sr=sr_target, res_type=res_type)

    y, _ = librosa.load(fn, sr=sr_target, res_type=res_type)

    assert np.allclose(y2, y)


def test_segment_load():

    sample_len = 2003
    fs = 44100
    test_file = os.path.join("tests", "test_audio.ogg")
    y, _sr = librosa.load(test_file, sr=None, mono=False, offset=0.0, duration=sample_len / float(fs))

    assert y.shape[-1] == sample_len

    y2, _sr = librosa.load(test_file, sr=None, mono=False)
    assert np.allclose(y, y2[:, :sample_len])

    sample_offset = 2048
    y, _sr = librosa.load(test_file, sr=None, mono=False, offset=sample_offset / float(fs), duration=1.0)

    assert y.shape[-1] == fs

    y2, _sr = librosa.load(test_file, sr=None, mono=False)
    assert np.allclose(y, y2[:, sample_offset : sample_offset + fs])


@pytest.fixture(scope="module", params=[22050, 44100])
def resample_audio(request):
    sr = request.param
    # Make a tone
    y = librosa.tone(frequency=882.0, sr=sr, duration=2.0)
    # Make stereo
    y = np.vstack([y, y])
    return (y, sr)


@pytest.fixture(scope="module")
def resample_mono(resample_audio):
    y, sr = resample_audio
    y = librosa.to_mono(y)
    return (y, sr)


@pytest.mark.parametrize("sr_out", [8000, 22050])
@pytest.mark.parametrize(
    "res_type",
    [
        "kaiser_best",
        "kaiser_fast",
        "scipy",
        "fft",
        "polyphase",
        "linear",
        "sinc_best",
        "sinc_fastest",
        "sinc_medium",
        "zero_order_hold",
        "soxr_qq",
        "soxr_lq",
        "soxr_mq",
        "soxr_hq",
        "soxr_vhq",
    ],
)
@pytest.mark.parametrize("fix", [False, True])
def test_resample_mono(resample_mono, sr_out, res_type, fix):
    if res_type in ("linear", "zero_order_hold", "sinc_best", "sinc_fastest", "sinc_medium"):
        pytest.importorskip("samplerate")

    y, sr_in = resample_mono
    y = librosa.to_mono(y)

    y2 = librosa.resample(y, orig_sr=sr_in, target_sr=sr_out, res_type=res_type, fix=fix)

    # First, check that the audio is valid
    librosa.util.valid_audio(y2)

    # If it's a no-op, make sure the signal is untouched
    if sr_out == sr_in:
        assert np.allclose(y, y2)

    # Check buffer contiguity
    assert y2.flags["C_CONTIGUOUS"] == y.flags["C_CONTIGUOUS"]
    assert y2.flags["F_CONTIGUOUS"] == y.flags["F_CONTIGUOUS"]

    # Check that we're within one sample of the target length
    target_length = y.shape[-1] * sr_out // sr_in
    assert np.abs(y2.shape[-1] - target_length) <= 1


@pytest.mark.parametrize("sr_out", [8000, 22050])
@pytest.mark.parametrize(
    "res_type",
    [
        "kaiser_best",
        "kaiser_fast",
        "scipy",
        "fft",
        "polyphase",
        "linear",
        "sinc_best",
        "sinc_fastest",
        "sinc_medium",
        "zero_order_hold",
        "soxr_qq",
        "soxr_lq",
        "soxr_mq",
        "soxr_hq",
        "soxr_vhq",
    ],
)
@pytest.mark.parametrize("fix", [False, True])
def test_resample_stereo(resample_audio, sr_out, res_type, fix):
    if res_type in ("linear", "zero_order_hold", "sinc_best", "sinc_fastest", "sinc_medium"):
        pytest.importorskip("samplerate")

    y, sr_in = resample_audio

    y2 = librosa.resample(y, orig_sr=sr_in, target_sr=sr_out, res_type=res_type, fix=fix)

    # First, check that the audio is valid
    librosa.util.valid_audio(y2)

    assert y2.ndim == y.ndim

    # If it's a no-op, make sure the signal is untouched
    if sr_out == sr_in:
        assert np.allclose(y, y2)

    # Check that we're within one sample of target_length = y.shape[-1] * sr_out // sr_in
    target_length = y.shape[-1] * sr_out // sr_in
    assert np.abs(y2.shape[-1] - target_length) <= 1


@pytest.mark.parametrize(
    "res_type",
    [
        "fft",
        "kaiser_best",
        "kaiser_fast",
        # "polyphase",  # skip this one due to low precision
        "sinc_best",
        "sinc_fastest",
        "sinc_medium",
        "soxr_lq",
        "soxr_mq",
        "soxr_hq",
        "soxr_vhq",
    ],
)
@pytest.mark.parametrize("sr_out", [11025, 22050, 44100])
def test_resample_scale(resample_mono, res_type, sr_out):
    if res_type in ("linear", "zero_order_hold", "sinc_best", "sinc_fastest", "sinc_medium"):
        pytest.importorskip("samplerate")

    y, sr_in = resample_mono

    y2 = librosa.resample(y, orig_sr=sr_in, target_sr=sr_out, res_type=res_type, scale=True)

    # First, check that the audio is valid
    librosa.util.valid_audio(y2)

    n_orig = np.sqrt(np.sum(np.abs(y) ** 2))
    n_res = np.sqrt(np.sum(np.abs(y2) ** 2))

    # If it's a no-op, make sure the signal is untouched
    assert np.allclose(n_orig, n_res, atol=1e-2), (n_orig, n_res)


@pytest.mark.parametrize("sr_in, sr_out", [(100, 100.1), (100.1, 100)])
def test_resample_poly_float(sr_in, sr_out):
    y = np.zeros(128)
    with pytest.raises(librosa.ParameterValueError):
        librosa.resample(y, orig_sr=sr_in, target_sr=sr_out, res_type="polyphase")


@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize("n_fft", [256, 501])
@pytest.mark.parametrize("window", ["hann", "ones"])
@pytest.mark.parametrize("hop_length", [None, 128])
def test_stft(y_22050, n_fft, window, hop_length, center):

    D = librosa.stft(y_22050, n_fft=n_fft, window=window, hop_length=hop_length, center=center)
    assert D.ndim == 2

    assert D.shape[0] == (n_fft // 2 + 1)
    if hop_length is None:
        hop_length = n_fft // 4
    if not center:
        assert D.shape[-1] == 1 + (len(y_22050) - n_fft) // hop_length
    else:
        assert D.shape[-1] == 1 + len(y_22050) // hop_length

    # This is essentially implementing all the STFT computation again, but
    # much less efficiently than librosa's version
    window = librosa.filters.get_window(window, n_fft, fftbins=True)

    if center:
        y_frames = librosa.util.frame(
            np.pad(y_22050, n_fft // 2, mode="constant"),
            frame_length=n_fft,
            hop_length=hop_length,
        )
    else:
        y_frames = librosa.util.frame(y_22050, frame_length=n_fft, hop_length=hop_length)

    D_direct = scipy.fft.rfft(y_frames * window[:, np.newaxis], axis=0)

    assert np.allclose(D_direct, D)


def test_stft_toolong_left():
    y = np.zeros((128,))
    with pytest.raises(librosa.ParameterShapeError):
        librosa.stft(y, n_fft=2048, center=False)


def test_stft_toolong_center():
    y = np.zeros((128,))
    with pytest.warns(UserWarning):
        librosa.stft(y, n_fft=2048, center=True)


def test_stft_winsizes():
    # Test for issue #1095
    x = np.zeros(1000000)

    for power in range(12, 17):
        N = 2**power
        H = N // 2
        librosa.stft(x, n_fft=N, hop_length=H, win_length=N)


@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize(
    "n_fft, hop_length",
    [(1023, 128), (1023, 129), (1023, 256), (2048, 512), (2048, 2048)],
)
@pytest.mark.parametrize("N", [1024, 2048, 8192])
def test_stft_preallocate(center, n_fft, hop_length, N, rng):

    # Work in stereo by default
    y = rng.standard_normal(size=(2, max(N, n_fft)))

    D1 = librosa.stft(y, center=center, n_fft=n_fft, hop_length=hop_length)
    out = np.empty_like(D1)
    D2 = librosa.stft(y, center=center, n_fft=n_fft, hop_length=hop_length, out=out)
    assert D2 is out
    assert np.allclose(D1, D2)


@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize(
    "n_fft, hop_length",
    [(1023, 128), (1023, 129), (1023, 256), (2048, 512), (2048, 2048)],
)
@pytest.mark.parametrize("N", [2048])
def test_stft_preallocate_oversize(center, n_fft, hop_length, N, rng):

    # Work in stereo by default
    y = rng.standard_normal(size=(2, max(N, n_fft)))

    D1 = librosa.stft(y, center=center, n_fft=n_fft, hop_length=hop_length)
    shape = list(D1.shape)
    shape[-1] *= 2
    out = np.empty_like(D1, shape=shape)
    D2 = librosa.stft(y, center=center, n_fft=n_fft, hop_length=hop_length, out=out)
    assert np.allclose(D1, D2)
    assert np.allclose(D1, out[..., : D2.shape[-1]])


@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize(
    "n_fft, hop_length",
    [(1023, 128), (1023, 129), (1023, 256), (2048, 512), (2048, 2048)],
)
@pytest.mark.parametrize("N", [2048])
def test_stft_preallocate_undersize(center, n_fft, hop_length, N, rng):

    # Work in stereo by default
    y = rng.standard_normal(size=(2, max(N, n_fft)))

    D1 = librosa.stft(y, center=center, n_fft=n_fft, hop_length=hop_length)
    shape = list(D1.shape)
    shape[-1] //= 2
    out = np.empty_like(D1, shape=shape)
    with pytest.raises(librosa.ParameterShapeError):
        librosa.stft(y, center=center, n_fft=n_fft, hop_length=hop_length, out=out)


@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize(
    "n_fft, hop_length",
    [(1023, 128), (1023, 129), (1023, 256), (2048, 512), (2048, 2048)],
)
@pytest.mark.parametrize("N", [1024, 2048, 8192])
def test_istft_preallocate(center, n_fft, hop_length, N, rng):
    y = rng.standard_normal(size=(2, max(N, n_fft)))

    D = librosa.stft(y, center=center, n_fft=n_fft, hop_length=hop_length)

    y1 = librosa.istft(D, center=center, n_fft=n_fft, hop_length=hop_length)
    y2 = np.empty_like(y1)
    y3 = librosa.istft(D, center=center, n_fft=n_fft, hop_length=hop_length, out=y2)

    assert y3 is y2
    assert np.allclose(y1, y2)


# results for FFT bins containing multiple components will be unstable, as when
# using higher sampling rates or shorter windows with this test signal
@pytest.mark.parametrize("center", [False])
@pytest.mark.parametrize("sr", [256, 512, 2000, 2048])
@pytest.mark.parametrize("n_fft", [128, 255, 256, 512, 1280])
def test___reassign_frequencies(sr, n_fft, center):
    x = np.linspace(0, 5, 5 * sr, endpoint=False)
    y = np.sin(17 * x * 2 * np.pi) + np.sin(103 * x * 2 * np.pi)
    freqs, S = librosa.core.spectrum.__reassign_frequencies(y=y, sr=sr, n_fft=n_fft, hop_length=n_fft, center=center)

    S_db = librosa.amplitude_to_db(np.abs(S), ref=np.max)

    # frequencies should be reassigned to the closest component within 3 Hz
    # ignore reassigned estimates with low support
    lower = freqs[(freqs > 0) & (freqs < 60) & (S_db > -30)]
    assert np.allclose(lower, 17, atol=3)

    upper = freqs[(freqs >= 60) & (freqs < sr // 2) & (S_db > -30)]
    assert np.allclose(upper, 103, atol=3)


# results for longer windows containing multiple impulses will be unstable
@pytest.mark.parametrize("sr", [1, 512, 2048, 22050])
@pytest.mark.parametrize("n_fft", [128, 256, 1024, 2099])
def test___reassign_times(sr, n_fft):
    y = np.zeros(4096)
    y[[263, 2633]] = 1

    # frames with no energy will have all NaN time reassignments
    expected_frames = librosa.util.frame(y, frame_length=n_fft, hop_length=n_fft)
    expected = np.full((n_fft // 2 + 1, expected_frames.shape[1]), np.nan)

    # find the impulses again; needed if the signal is truncated by framing
    impulse_indices = np.nonzero(expected_frames.ravel("F"))[0]

    # find the frames that the impulses should be placed into
    expected_bins = librosa.samples_to_frames(impulse_indices, hop_length=n_fft)

    # in each frame that contains an impulse, the energy in every frequency bin
    # should be reassigned to the original sample time
    expected_times = librosa.samples_to_time(impulse_indices, sr=sr)
    expected[:, expected_bins] = np.tile(expected_times, (n_fft // 2 + 1, 1))

    times, _S = librosa.core.spectrum.__reassign_times(y=y, sr=sr, n_fft=n_fft, hop_length=n_fft, center=False)

    # times should be reassigned within 0.5% of the window duration
    assert np.allclose(times, expected, atol=0.005 * n_fft / sr, equal_nan=True)


def test___reassign_times_center():
    y = np.zeros(4096)
    y[2049] = 1

    sr = 4000
    n_fft = 2048

    times, _S = librosa.core.spectrum.__reassign_times(y=y, sr=sr, hop_length=n_fft, win_length=n_fft, center=True)

    expected = np.full_like(times, np.nan)
    expected[:, 1] = 2049 / float(sr)

    assert np.allclose(times, expected, atol=0.005 * n_fft / sr, equal_nan=True)


@pytest.mark.parametrize("clip", [False, True])
@mock.patch("librosa.core.spectrum.__reassign_times")
@mock.patch("librosa.core.spectrum.__reassign_frequencies")
def test_reassigned_spectrogram_clip(mock_reassign_frequencies, mock_reassign_times, clip):
    mock_freqs = np.ones((5, 17))
    mock_freqs[0, 0] = -1
    mock_freqs[0, 1] = 33

    mock_times = np.ones((5, 17))
    mock_times[1, 0] = -1
    mock_times[1, 1] = 3

    mock_mags = np.ones((5, 17))

    mock_reassign_frequencies.return_value = mock_freqs, mock_mags
    mock_reassign_times.return_value = mock_times, mock_mags

    freqs, times, _mags = librosa.reassigned_spectrogram(y=np.zeros(128), sr=64, n_fft=8, hop_length=8, clip=clip)

    # freqs and times outside the spectrogram bounds
    if clip:
        assert freqs[0, 0] == 0
        assert freqs[0, 1] == 32
        assert times[1, 0] == 0
        assert times[1, 1] == 2

    else:
        assert freqs[0, 0] == -1
        assert freqs[0, 1] == 33
        assert times[1, 0] == -1
        assert times[1, 1] == 3

    assert freqs[2, 0] == 1
    assert times[2, 1] == 1


@pytest.mark.parametrize("ref_power", [0.0, 1e-6, np.max])
@mock.patch("librosa.core.spectrum.__reassign_times")
@mock.patch("librosa.core.spectrum.__reassign_frequencies")
def test_reassigned_spectrogram_ref_power(mock_reassign_frequencies, mock_reassign_times, ref_power):
    mock_freqs = np.ones((5, 17))
    mock_times = np.ones((5, 17))

    mock_mags = np.ones((5, 17))
    mock_mags[2, 0] = 0
    mock_mags[2, 1] = 0.1

    mock_reassign_frequencies.return_value = mock_freqs, mock_mags
    mock_reassign_times.return_value = mock_times, mock_mags

    freqs, times, _mags = librosa.reassigned_spectrogram(
        y=np.zeros(128), sr=64, n_fft=8, hop_length=8, ref_power=ref_power
    )

    if ref_power is np.max:
        assert np.isnan(freqs[2, 0])
        assert np.isnan(freqs[2, 1])
        assert np.isnan(times[2, 0])
        assert np.isnan(times[2, 1])

    elif ref_power == 1e-6:
        assert np.isnan(freqs[2, 0])
        assert freqs[2, 1] == 1
        assert np.isnan(times[2, 0])
        assert times[2, 1] == 1

    elif ref_power == 0:
        assert freqs[2, 0] == 1
        assert freqs[2, 1] == 1
        assert times[2, 0] == 1
        assert times[2, 1] == 1

    assert freqs[2, 2] == 1
    assert times[2, 2] == 1


@pytest.mark.parametrize("fill_nan", [False, True])
@mock.patch("librosa.core.spectrum.__reassign_times")
@mock.patch("librosa.core.spectrum.__reassign_frequencies")
def test_reassigned_spectrogram_fill_nan(mock_reassign_frequencies, mock_reassign_times, fill_nan):
    mock_freqs = np.ones((5, 17))
    mock_times = np.ones((5, 17))

    # mock divide by zero
    mock_freqs[3, 0] = np.nan
    mock_times[3, 0] = np.nan

    # mock below default ref_power threshold (<1e-6)
    mock_mags = np.ones((5, 17))
    mock_mags[3, 1] = 0

    mock_reassign_frequencies.return_value = mock_freqs, mock_mags
    mock_reassign_times.return_value = mock_times, mock_mags

    freqs, times, mags = librosa.reassigned_spectrogram(
        y=np.zeros(128), sr=64, n_fft=8, hop_length=8, center=False, fill_nan=fill_nan
    )

    if fill_nan:
        # originally NaN due to divide-by-zero
        assert freqs[3, 0] == 24
        assert times[3, 0] == 0.0625

        # originally NaN due to low power
        assert freqs[3, 1] == 24
        assert times[3, 1] == 0.1875

    else:
        assert np.isnan(freqs[3, 0])
        assert np.isnan(times[3, 0])

        assert np.isnan(freqs[3, 1])
        assert np.isnan(times[3, 1])

    assert mags[3, 1] == 0

    assert freqs[3, 2] == 1
    assert times[3, 2] == 1


@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize("reassign_times", [False, True])
@pytest.mark.parametrize("reassign_frequencies", [False, True])
def test_reassigned_spectrogram_flags(reassign_frequencies, reassign_times, center):

    if not reassign_frequencies and not reassign_times:
        return

    freqs, times, _mags = librosa.reassigned_spectrogram(
        y=np.zeros(2048),
        center=center,
        reassign_frequencies=reassign_frequencies,
        reassign_times=reassign_times,
    )

    if reassign_frequencies:
        assert np.all(np.isnan(freqs))

    else:
        bin_freqs = librosa.fft_frequencies()
        assert np.array_equiv(freqs, bin_freqs[:, np.newaxis])

    if reassign_times:
        assert np.all(np.isnan(times))

    else:
        frame_times = librosa.frames_to_time(np.arange(freqs.shape[1]))

        if not center:
            frame_times = frame_times + (2048.0 / 22050.0 / 2.0)

        assert np.array_equiv(times, frame_times[np.newaxis, :])


def test_reassigned_spectrogram_parameters():
    with pytest.raises(librosa.ParameterValueError):
        _freqs, _times, _mags = librosa.reassigned_spectrogram(y=np.zeros(2048), ref_power=-1)

    with pytest.raises(librosa.ParameterValueError):
        _freqs, _times, _mags = librosa.reassigned_spectrogram(
            y=np.zeros(2048), reassign_frequencies=False, reassign_times=False
        )


def test_salience_basecase(y_22050):
    sr = 22050
    S = np.abs(librosa.stft(y_22050))
    freqs = librosa.core.fft_frequencies(sr=sr)
    harms = [1]
    weights = [1.0]
    S_sal = librosa.core.salience(
        S,
        freqs=freqs,
        harmonics=harms,
        weights=weights,
        filter_peaks=False,
        kind="quadratic",
    )
    assert np.allclose(S_sal, S)


def test_salience_basecase2(y_22050):
    sr = 22050
    S = np.abs(librosa.stft(y_22050))
    freqs = librosa.core.fft_frequencies(sr=sr)
    harms = [1, 0.5, 2.0]
    weights = [1.0, 0.0, 0.0]
    S_sal = librosa.core.salience(
        S,
        freqs=freqs,
        harmonics=harms,
        weights=weights,
        filter_peaks=False,
        kind="quadratic",
    )
    assert np.allclose(S_sal, S)


def test_salience_defaults():
    S = np.array([[0.1, 0.5, 0.0], [0.2, 1.2, 1.2], [0.0, 0.7, 0.3], [1.3, 3.2, 0.8]])
    freqs = np.array([50.0, 100.0, 200.0, 400.0])
    harms = [0.5, 1, 2]
    actual = librosa.core.salience(S, freqs=freqs, harmonics=harms, kind="quadratic", fill_value=0.0)

    expected = np.array([[0.0, 0.0, 0.0], [0.3, 2.4, 1.5], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]) / 3.0
    assert np.allclose(expected, actual)


def test_salience_weights():
    S = np.array([[0.1, 0.5, 0.0], [0.2, 1.2, 1.2], [0.0, 0.7, 0.3], [1.3, 3.2, 0.8]])
    freqs = np.array([50.0, 100.0, 200.0, 400.0])
    harms = [0.5, 1, 2]
    weights = [1.0, 1.0, 1.0]
    actual = librosa.core.salience(
        S,
        freqs=freqs,
        harmonics=harms,
        weights=weights,
        kind="quadratic",
        fill_value=0.0,
    )

    expected = np.array([[0.0, 0.0, 0.0], [0.3, 2.4, 1.5], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]) / 3.0
    assert np.allclose(expected, actual)


def test_salience_no_peak_filter():
    S = np.array([[0.1, 0.5, 0.0], [0.2, 1.2, 1.2], [0.0, 0.7, 0.3], [1.3, 3.2, 0.8]])
    freqs = np.array([50.0, 100.0, 200.0, 400.0])
    harms = [0.5, 1, 2]
    weights = [1.0, 1.0, 1.0]
    actual = librosa.core.salience(
        S,
        freqs=freqs,
        harmonics=harms,
        weights=weights,
        filter_peaks=False,
        kind="quadratic",
    )

    expected = np.array([[0.3, 1.7, 1.2], [0.3, 2.4, 1.5], [1.5, 5.1, 2.3], [1.3, 3.9, 1.1]]) / 3.0
    assert np.allclose(expected, actual)


def test_salience_aggregate():
    S = np.array([[0.1, 0.5, 0.0], [0.2, 1.2, 1.2], [0.0, 0.7, 0.3], [1.3, 3.2, 0.8]])
    freqs = np.array([50.0, 100.0, 200.0, 400.0])
    harms = [0.5, 1, 2]
    weights = [1.0, 1.0, 1.0]
    actual = librosa.core.salience(
        S,
        freqs=freqs,
        harmonics=harms,
        weights=weights,
        aggregate=np.max,
        kind="quadratic",
        fill_value=0.0,
    )

    expected = np.array([[0.0, 0.0, 0.0], [0.2, 1.2, 1.2], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    assert np.allclose(expected, actual)


@pytest.fixture(scope="module")
def y_22050():
    sr = 22050
    y = librosa.chirp(fmin=55, fmax=55 * 2**7, sr=sr, duration=4.0)
    return y


def test_magphase(y_22050):

    D = librosa.stft(y_22050)

    S, P = librosa.magphase(D)

    assert S.dtype is y_22050.dtype  # float
    assert P.dtype is D.dtype  # complex
    assert np.allclose(np.abs(P), 1.0)
    assert np.allclose(S * P, D)


def test_magphase_zero():

    D = np.zeros((128, 128), dtype=np.complex64)
    S, P = librosa.magphase(D)

    assert S.dtype is np.dtype("float32")
    assert P.dtype is np.dtype("complex64")
    assert np.allclose(S, 0)
    assert np.allclose(P, 1 + 0j)


def test_magphase_denormalized():

    D = 1.0e-42j * np.ones((128, 128), dtype=np.complex64)
    S, P = librosa.magphase(D)

    assert S.dtype is np.dtype("float32")
    assert P.dtype is np.dtype("complex64")
    assert np.allclose(S, 1.0e-42)
    assert np.allclose(P, 0 + 1j)


def test_magphase_real():

    D = np.array([[-1.0, -0.0], [0.0, 1.0]], dtype=np.float64)
    S, P = librosa.magphase(D)

    assert S.dtype is np.dtype("float64")
    assert P.dtype is np.dtype("complex128")
    assert np.allclose(S, np.array([[1.0, 0.0], [0.0, 1.0]]))
    assert np.allclose(
        [
            [P[0, 0], P[0, 1] ** 2],  # negative zero can have phase +1 or -1
            [P[1, 0], P[1, 1]],
        ],
        np.array([[-1 + 0j, 1 + 0j], [1 + 0j, 1 + 0j]]),
    )


@pytest.fixture(scope="module", params=[22050, 44100])
def y_chirp_istft(request):
    sr = request.param
    return (librosa.chirp(fmin=32, fmax=8192, sr=sr, duration=2.0), sr)


@pytest.mark.parametrize("n_fft", [1024, 1025, 2048, 4096])
@pytest.mark.parametrize("window", ["hann", "blackmanharris"])
@pytest.mark.parametrize("hop_length", [128, 256, 512])
def test_istft_reconstruction(y_chirp_istft, n_fft, hop_length, window):

    x, _sr = y_chirp_istft
    S = librosa.core.stft(x, n_fft=n_fft, hop_length=hop_length, window=window)
    x_reconstructed = librosa.core.istft(S, hop_length=hop_length, window=window, n_fft=n_fft, length=len(x))

    # NaN/Inf/-Inf should not happen
    assert np.all(np.isfinite(x_reconstructed))

    # should be almost approximately reconstructed
    assert np.allclose(x, x_reconstructed, atol=1e-6)


@pytest.mark.parametrize("offset", [0, 1, 2])
@pytest.mark.parametrize("duration", [None, 0, 0.5, 1, 2])
@pytest.mark.parametrize("mono", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("filename", [os.path.join("tests", "test_audio.ogg")])
def test_load_options(filename, offset, duration, mono, dtype):
    y, sr = librosa.load(filename, mono=mono, offset=offset, duration=duration, dtype=dtype)

    if duration is not None:
        assert np.allclose(y.shape[-1], int(sr * duration))

    if mono:
        assert y.ndim == 1
    else:
        # This test file is stereo, so y.ndim should be 2
        assert y.ndim == 2

    # Check the dtype
    assert np.issubdtype(y.dtype, dtype)
    assert np.issubdtype(dtype, y.dtype)


@pytest.mark.parametrize("key", ["trumpet"])
@pytest.mark.parametrize("sr", [8000, 22050, 44100])
@pytest.mark.parametrize("mono", [False, True])
@pytest.mark.network
def test_loadx(key, sr, mono):
    y, sr_loaded = librosa.loadx(key, sr=sr, mono=mono)

    if sr is not None:
        assert sr_loaded == sr

    if mono:
        assert y.ndim == 1
    else:
        assert y.ndim == 2

    # Load the same file using the old way
    hq = True
    if mono and (sr is not None and sr <= 22050):
        hq = False
    y_old, sr_old = librosa.load(librosa.ex(key, hq=hq), sr=sr, mono=mono)
    assert sr_loaded == sr_old
    assert np.allclose(y_old, y)


def test_loadx_fail():
    with pytest.raises(librosa.ParameterKeyError):
        librosa.loadx("not an example.ogg")


@pytest.mark.parametrize("sr", [8000, 11025])
@pytest.mark.parametrize("dur", [0.25, 1.0])
def test_get_duration_buffer(sr, dur):
    y = np.zeros(int(sr * dur))
    dur_est = librosa.get_duration(y=y, sr=sr)
    assert np.isclose(dur_est, dur, atol=1e-4)


@pytest.mark.parametrize("sr", [8000, 11025])
@pytest.mark.parametrize("dur", [0.25, 1.0])
@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize("n_fft", [512, 2048])
@pytest.mark.parametrize("hop_length", [256, 512])
def test_get_duration_specgram(sr, dur, n_fft, hop_length, center):
    z = np.zeros(int(sr * dur))
    S = librosa.util.frame(z, frame_length=(n_fft // 2 + 1), hop_length=hop_length)

    dur_est = librosa.get_duration(S=S, sr=sr, n_fft=n_fft, hop_length=hop_length, center=center)

    if center:
        # If we're assuming centering, estimated samples lose 2 * int(n_fft//2)
        assert np.abs(dur_est + 2 * int(n_fft // 2) / sr - dur) <= n_fft / sr
    else:
        # If we're not assuming centering, then duration should be off by at most n_fft
        assert np.abs(dur_est - dur) <= n_fft / sr


def test_get_duration_ogg():
    filename = os.path.join("tests", "test_audio.ogg")
    true_duration = 5.19

    duration_fn = librosa.get_duration(path=filename)
    y, sr = librosa.load(filename, sr=None)
    duration_y = librosa.get_duration(y=y, sr=sr)
    # mp3 duration at low sampling rate isn't too reliable
    assert np.allclose(duration_fn, duration_y, atol=1e-1)
    assert np.allclose(duration_fn, true_duration, atol=1e-1)


def test_get_duration_fail():
    with pytest.raises(librosa.ParameterValueError):
        librosa.get_duration(y=None, S=None, path=None)


@pytest.mark.parametrize("real", [True, False])
@pytest.mark.parametrize("axis", [0, 1, -1])
@pytest.mark.parametrize("max_size", [None, 128, 256, 512])
def test_autocorrelate(real, axis, max_size, rng):

    y = rng.standard_normal(size=(256, 2))
    if not real:
        y = np.exp(1.0j * y)

    truth = [
        np.asarray([scipy.signal.fftconvolve(yi, yi[::-1].conj(), mode="full")[len(yi) - 1 :] for yi in y.T]).T,
        np.asarray([scipy.signal.fftconvolve(yi, yi[::-1].conj(), mode="full")[len(yi) - 1 :] for yi in y]),
    ]

    ac = librosa.autocorrelate(y, max_size=max_size, axis=axis)

    my_slice = [slice(None)] * truth[axis].ndim
    if max_size is not None and max_size <= y.shape[axis]:
        my_slice[axis] = slice(min(max_size, y.shape[axis]))

    if not np.iscomplexobj(y):
        assert not np.iscomplexobj(ac)

    assert np.allclose(ac, truth[axis][tuple(my_slice)])


@pytest.fixture(scope="module")
def y_chirp_lpc():

    y = librosa.chirp(fmin=50, fmax=500, sr=22050, duration=2.0).astype(np.float64)
    return y


@pytest.mark.parametrize("order", [4, 8, 12])
def test_lpc_order(y_chirp_lpc, order):

    # Test LPC predictions by using them as feed-forward filter coefficients
    # Use high-precision float to avoid numerical issues
    a = librosa.lpc(y_chirp_lpc, order=order)
    b = np.hstack([[0], -1 * a[1:]])
    y_hat = scipy.signal.lfilter(b, [1], y_chirp_lpc)

    assert np.allclose(y_hat[order:], y_chirp_lpc[order:], atol=1e-3)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_lpc_simple(dtype, rng):

    n = 5000
    est_a = np.zeros((n, 6), dtype=dtype)
    truth_a = np.array([1, 0.5, 0.4, 0.3, 0.2, 0.1], dtype=dtype)
    for i in range(n):
        noise = rng.standard_normal(size=1000).astype(dtype)
        filtered = scipy.signal.lfilter(dtype([1]), truth_a, noise)
        est_a[i, :] = librosa.lpc(filtered, order=5)
    assert dtype == est_a.dtype
    assert np.allclose(truth_a, np.mean(est_a, axis=0), rtol=0, atol=1e-2)


@pytest.mark.parametrize(
    "y",
    [np.arange(5.0), np.ones((2, 5), dtype=float), np.ones((3, 5), dtype=float)],
    ids=["mono", "stereo", "multi"],
)
def test_to_mono(y):

    y_mono = librosa.to_mono(y)

    assert y_mono.ndim == 1
    assert len(y_mono) == y.shape[-1]

    if y.ndim == 1:
        assert np.allclose(y, y_mono)


@pytest.mark.parametrize("norm", [False, True])
@pytest.mark.parametrize("nchannels", [1, 2, 3])
def test_to_mono_norm(norm, nchannels):
    y = np.ones((nchannels, 5))
    y_mono = librosa.to_mono(y, norm=norm)

    assert y_mono.ndim == 1
    assert len(y_mono) == y.shape[-1]

    if norm:
        assert np.allclose(y_mono, 1)
    else:
        assert np.allclose(y_mono, nchannels)


def test_to_mono_empty():
    with pytest.raises(librosa.ParameterShapeError):
        librosa.to_mono()


def test_to_mono_args(rng):
    y = rng.standard_normal(size=(3, 10))

    y_mono1 = librosa.to_mono(y)
    y_mono2 = librosa.to_mono(y[0], y[1], y[2])
    assert np.allclose(y_mono1, y_mono2)


@pytest.mark.parametrize(
    "y",
    [np.ones((2, 10)), np.ones((2, 3, 10)), np.ones((2, 3, 4, 10))],
    ids=["2d", "3d", "4d"],
)
@pytest.mark.parametrize(
    "norm",
    [False, True],
)
def test_to_mono_multi(y, norm):
    y_mono = librosa.to_mono(y, norm=norm)

    assert y_mono.ndim == 1
    assert len(y_mono) == y.shape[-1]

    if norm:
        # If we normalize, then everything should be 1
        assert np.allclose(y_mono, 1)
    else:
        # If we don't normalize, then the sum will be the product
        # of the number of leading channels
        assert np.allclose(y_mono, np.prod(y.shape[:-1]))


@pytest.mark.parametrize("pad", [False, True])
def test_to_mono_pad(pad):
    y1 = np.ones((2, 10))
    y2 = np.zeros(
        5,
    )

    y_mono = librosa.to_mono(y1, y2, pad=pad)

    if pad:
        assert y_mono.shape == (10,)
    else:
        assert y_mono.shape == (5,)


def test_to_stereo_fail():
    with pytest.raises(librosa.ParameterValueError):
        librosa.to_stereo(left=None, right=None)


@pytest.mark.parametrize("downmix", [False, True])
def test_to_stereo_single(downmix):
    y = np.ones((10,))
    y_stereo = librosa.to_stereo(left=y, right=None, downmix=downmix)

    assert y_stereo.shape == (2, 10)

    # Both channels should be the same
    assert np.allclose(y_stereo[0], y)
    assert np.allclose(y_stereo[1], 0)

    y_stereo = librosa.to_stereo(left=None, right=y, downmix=downmix)

    assert y_stereo.shape == (2, 10)

    # Both channels should be the same
    assert np.allclose(y_stereo[0], 0)
    assert np.allclose(y_stereo[1], y)


@pytest.mark.parametrize("downmix", [False, True])
@pytest.mark.parametrize("norm", [False, True])
def test_to_stereo_downmix(downmix, norm):
    y = np.ones((2, 10))
    y[1] *= -1

    y_stereo = librosa.to_stereo(left=y, right=y, downmix=downmix, norm=norm)

    assert y_stereo.shape == (2, 10)

    if downmix:
        # If downmixing, then both channels should cancel out
        assert np.allclose(y_stereo[0], 0)
        assert np.allclose(y_stereo[1], 0)
    else:
        # If not downmixing, then both signals are mixed but channels stay separate
        if norm:
            assert np.allclose(y_stereo[0], y[0])
            assert np.allclose(y_stereo[1], y[1])
        else:
            assert np.allclose(y_stereo[0], 2 * y[0])
            assert np.allclose(y_stereo[1], 2 * y[1])


def test_to_stereo_mixed():
    y1 = np.ones((10,))
    y2 = np.zeros((2, 10))

    y_stereo = librosa.to_stereo(left=y1, right=y2)

    assert y_stereo.shape == (2, 10)

    # Left channel should be y1, right channel should be y2
    assert np.allclose(y_stereo[0], y1)
    assert np.allclose(y_stereo[1], y2)

    # Now try it in reverse
    y_stereo = librosa.to_stereo(left=y2, right=y1)

    assert y_stereo.shape == (2, 10)

    # Left channel should be y1, right channel should be y2
    assert np.allclose(y_stereo[0], y2)
    assert np.allclose(y_stereo[1], y1)


def test_to_stereo_downmix_mismatch():
    y1 = np.ones((3, 10))
    y2 = np.ones((2, 10))

    with pytest.raises(librosa.ParameterShapeError):
        librosa.to_stereo(left=y1, right=y2, downmix=False)

    with pytest.raises(librosa.ParameterShapeError):
        librosa.to_stereo(left=y2, right=y1, downmix=False)


@pytest.mark.parametrize("pad", [False, True])
def test_to_stereo_pad(pad):
    y1 = np.ones((10,))
    y2 = np.zeros((5,))

    y_stereo = librosa.to_stereo(left=y1, right=y2, pad=pad)

    if pad:
        assert y_stereo.shape == (2, 10)
    else:
        assert y_stereo.shape == (2, 5)


def test_to_multi_noinput():
    with pytest.raises(librosa.ParameterValueError):
        librosa.to_multi()


def test_to_multi_mismatch():
    y1 = np.ones((3, 10))
    y2 = np.ones((2, 10))

    with pytest.raises(librosa.ParameterShapeError):
        librosa.to_multi(y1, y2, downmix=False)


@pytest.mark.parametrize("pad", [False, True])
def test_to_multi_pad(pad):
    y1 = np.ones(5)
    y2 = np.zeros(10)
    y3 = np.ones(15)

    y_multi = librosa.to_multi(y1, y2, y3, pad=pad)
    if pad:
        assert y_multi.shape == (3, 15)
    else:
        assert y_multi.shape == (3, 5)
        assert np.allclose(y_multi[0], y1)
        assert np.allclose(y_multi[1], y2[:5])
        assert np.allclose(y_multi[2], y3[:5])


@pytest.mark.parametrize("downmix", [False, True])
@pytest.mark.parametrize("norm", [False, True])
def test_to_multi_layout(downmix, norm):
    y = np.ones((2, 4, 10))

    y_multi = librosa.to_multi(y, 2 * y, 3 * y, downmix=downmix, norm=norm)

    if downmix:
        # Three inputs that are each downmixed and stacked
        assert y_multi.shape == (3, 10)
        if norm:
            assert np.allclose(y_multi[0], 1)
            assert np.allclose(y_multi[1], 2)
            assert np.allclose(y_multi[2], 3)
        else:
            assert np.allclose(y_multi[0], 8)
            assert np.allclose(y_multi[1], 16)
            assert np.allclose(y_multi[2], 24)
    else:
        # Three inputs, but we're not downmixing, so they all get combined
        assert y_multi.shape == (2, 4, 10)
        if norm:
            # averaged values: (1 + 2 + 3)/3 = 6/3 = 2
            assert np.allclose(y_multi, 2)
        else:
            # summed values: 1 + 2 + 3 = 6
            assert np.allclose(y_multi, 6)


@pytest.mark.parametrize("norm", [False, True])
@pytest.mark.parametrize(
    "signals",
    [(np.ones((2, 10)),), (np.arange(10.0),), (np.ones(10), np.zeros(10))],
    ids=["multichannel", "mono", "two-signals"],
)
def test_to_mono_out(signals, norm):
    expected = librosa.to_mono(*signals, norm=norm)

    # np.empty (not zeros) verifies the buffer is zero-filled before accumulation
    out = np.empty(expected.shape, dtype=expected.dtype)
    y_mono = librosa.to_mono(*signals, norm=norm, out=out)

    assert y_mono is out
    assert np.allclose(y_mono, expected)


@pytest.mark.parametrize("downmix", [False, True])
def test_to_stereo_out(downmix):
    left = np.ones((10,))
    right = np.zeros((10,))
    expected = librosa.to_stereo(left=left, right=right, downmix=downmix)

    out = np.empty(expected.shape, dtype=expected.dtype)
    y_stereo = librosa.to_stereo(left=left, right=right, downmix=downmix, out=out)

    assert y_stereo is out
    assert np.allclose(y_stereo, expected)


@pytest.mark.parametrize("downmix", [False, True])
def test_to_multi_out(downmix):
    y = np.ones((2, 10))
    expected = librosa.to_multi(y, 2 * y, downmix=downmix)

    out = np.empty(expected.shape, dtype=expected.dtype)
    y_multi = librosa.to_multi(y, 2 * y, downmix=downmix, out=out)

    assert y_multi is out
    assert np.allclose(y_multi, expected)


@pytest.mark.parametrize(
    "out",
    [np.empty(11), np.empty((2, 10)), np.empty(10, dtype=np.float32)],
    ids=["bad-length", "bad-ndim", "bad-dtype"],
)
def test_to_mono_out_invalid(out):
    # y is float64 with length 10, so out must be shape (10,) and at least
    # as precise as float64 (float32 is too narrow and is rejected)
    y = np.ones((2, 10))
    with pytest.raises((librosa.ParameterShapeError, librosa.ParameterTypeError)):
        librosa.to_mono(y, out=out)


def test_to_mono_out_wider_dtype():
    # A higher-precision out= buffer is accepted: the caller's explicit
    # precision takes precedence over the dtype inferred from the input
    y = np.ones(10, dtype=np.float32)
    out = np.empty(10, dtype=np.float64)

    result = librosa.to_mono(y, out=out)

    assert result is out
    assert result.dtype == np.float64
    assert np.allclose(result, 1.0)


@pytest.mark.parametrize("combiner", ["stereo", "multi"])
def test_to_downmix_out_mixed_dtype(combiner):
    # Inputs with differing dtypes promote to a wider output dtype; the
    # downmix pass-through must still fill an out= buffer of that dtype
    # without a dtype mismatch (regression guard for the internal to_mono
    # calls in to_stereo/to_multi).
    a = np.ones(10, dtype=np.float32)
    b = np.ones(10, dtype=np.float64)

    if combiner == "stereo":
        expected = librosa.to_stereo(left=a, right=b, downmix=True)
        out = np.empty(expected.shape, dtype=expected.dtype)
        result = librosa.to_stereo(left=a, right=b, downmix=True, out=out)
    else:
        expected = librosa.to_multi(a, b, downmix=True)
        out = np.empty(expected.shape, dtype=expected.dtype)
        result = librosa.to_multi(a, b, downmix=True, out=out)

    assert result is out
    assert np.allclose(result, expected)


@pytest.mark.parametrize("data", [np.cos(np.arange(32))])
@pytest.mark.parametrize("threshold", [0, 1e-10])
@pytest.mark.parametrize("ref_magnitude", [None, 0.1, np.max])
@pytest.mark.parametrize("pad", [False, True])
@pytest.mark.parametrize("zp", [False, True])
def test_zero_crossings(data, threshold, ref_magnitude, pad, zp):

    zc = librosa.zero_crossings(y=data, threshold=threshold, ref_magnitude=ref_magnitude, pad=pad, zero_pos=zp)

    idx = np.flatnonzero(zc)

    if pad:
        idx = idx[1:]

    for i in idx:
        assert np.sign(data[i]) != np.sign(data[i - 1])


@pytest.mark.parametrize("kind", ["max", "min", "max_abs", "median", "percentile"])
@pytest.mark.parametrize("center", [True, False])
@pytest.mark.parametrize("axis", [-1, 0])
def test_envelope(kind, center, axis):
    y = np.sin(np.linspace(0, 4 * np.pi, 100))
    if axis == 0:
        y = y[:, np.newaxis]

    frame_length = 16
    hop_length = 4

    env = librosa.envelope(
        y,
        frame_length=frame_length,
        hop_length=hop_length,
        kind=kind,
        center=center,
        axis=axis,
    )

    expected_len = int(np.ceil(y.shape[axis] / hop_length))
    assert env.shape[axis] == expected_len


def test_envelope_invalid():
    y = np.ones(100)

    with pytest.raises(librosa.ParameterValueError):
        librosa.envelope(y, kind="invalid_kind")  # type: ignore[arg-type]

    with pytest.raises(librosa.ParameterValueError):
        librosa.envelope(y, frame_length=0)

    with pytest.raises(librosa.ParameterValueError):
        librosa.envelope(y, hop_length=-1)

    with pytest.raises(librosa.ParameterValueError):
        librosa.envelope(y, kind="percentile", percentile=120)

    with pytest.raises(librosa.ParameterShapeError):
        librosa.envelope(y, axis=5)

    with pytest.raises(librosa.ParameterTypeError):
        librosa.envelope(np.ones(100, dtype=int))


@pytest.mark.parametrize("resolution", [1e-2, 1e-3])
@pytest.mark.parametrize("tuning", [-0.5, -0.375, -0.25, 0.0, 0.25, 0.375])
@pytest.mark.parametrize("bins_per_octave", [12])
def test_pitch_tuning(resolution, bins_per_octave, tuning):

    hz = librosa.midi_to_hz(tuning + np.arange(128))
    est_tuning = librosa.pitch_tuning(hz, resolution=resolution, bins_per_octave=bins_per_octave)

    assert np.abs(tuning - est_tuning) <= resolution


@pytest.fixture(params=[2048, 4096], scope="module")
def pip_nfft(request):
    return request.param


@pytest.fixture(params=[None, 4, 2], scope="module")
def pip_hop(request, pip_nfft):
    if request.param is None:
        return None
    else:
        return pip_nfft // request.param


@pytest.fixture(scope="module")
def pip_spec(y_22050, pip_nfft, pip_hop):
    return np.abs(librosa.stft(y_22050, n_fft=pip_nfft, hop_length=pip_hop))


@pytest.mark.parametrize("fmin", [0, 100])
@pytest.mark.parametrize("fmax", [4000, 8000, 11025])
@pytest.mark.parametrize("threshold", [0.1, 0.2, 0.5])
@pytest.mark.parametrize("ref", [None, 1.0, np.max])
def test_piptrack_properties(pip_spec, pip_nfft, pip_hop, fmin, fmax, threshold, ref):

    n_fft = pip_nfft
    hop_length = pip_hop
    S = pip_spec

    pitches, mags = librosa.core.piptrack(
        S=S,
        n_fft=n_fft,
        hop_length=hop_length,
        fmin=fmin,
        fmax=fmax,
        threshold=threshold,
        ref=ref,
    )

    # Shape tests
    assert S.shape == pitches.shape
    assert S.shape == mags.shape

    # Make sure all magnitudes are positive
    assert np.all(mags >= 0)

    # Check the frequency estimates for bins with non-zero magnitude
    idx = mags > 0
    assert np.all(pitches[idx] >= fmin)
    assert np.all(pitches[idx] <= fmax)

    # And everywhere else, pitch should be 0
    assert np.all(pitches[~idx] == 0)


def test_piptrack_errors():
    np.seterr(divide="raise")

    _pitches, _mags = librosa.piptrack(
        y=None,
        sr=22050,
        S=np.asarray([[1.0, 0.0, 0.0]]).T,
        n_fft=4096,
        hop_length=None,
        fmin=150,
        fmax=4000,
        threshold=0.1,
    )


@pytest.mark.parametrize("freq", [110, 220, 440, 880])
def test_yin_tone(freq):
    y = librosa.tone(freq, duration=1.0)
    f0 = librosa.yin(y, fmin=110, fmax=880, center=False)
    assert np.allclose(np.log2(f0), np.log2(freq), rtol=0, atol=1e-2)


def test_yin_chirp():
    # test yin on a chirp, using output from the vamp plugin as ground truth
    y = librosa.chirp(fmin=220, fmax=640, duration=1.0)
    f0 = librosa.yin(y, fmin=110, fmax=880, center=False, frame_length=1024, hop_length=512)

    # adjust frames to the removal of win_length from yin
    f0 = f0[:-2]

    target_f0 = np.load(os.path.join("tests", "pitch-yin.npy"))
    assert np.allclose(np.log2(f0), np.log2(target_f0), rtol=0, atol=1e-2)


def test_yin_chirp_instant():
    # test yin on a chirp, using frame-wise instantaneous frequency as ground truth
    sr = 22050
    chirp_min, chirp_max = 220, 640

    t = np.arange(sr) / sr
    f = chirp_min * (chirp_max / chirp_min) ** t

    fl = 2048
    hl = 512

    y = librosa.chirp(fmin=chirp_min, fmax=chirp_max, sr=sr, duration=1.0, linear=False)
    target_f0 = librosa.util.frame(f, frame_length=fl, hop_length=hl).mean(axis=0)

    f0 = librosa.yin(y, fmin=110, fmax=880, sr=sr, frame_length=fl, hop_length=hl, center=False)
    assert np.allclose(np.log2(f0), np.log2(target_f0), rtol=0, atol=1e-2)


@pytest.mark.parametrize(
    "fmin,fmax,frame_length",
    [
        (None, None, 2048),  # neither
        (110, None, 2048),  # no fmax
        (None, 880, 2048),  # no fmin
        (-1, 440, 2048),  # Negative fmin
        (440, 220, 2048),  # fmin > fmax
        (440, 16000, 2048),  # fmax > nyquist
        (10, 21, 2048),  # sr / fmin >= frame_length - 1
    ],
)
def test_yin_fail(fmin, fmax, frame_length):
    y = librosa.tone(110, duration=1.0)
    with pytest.raises(librosa.ParameterValueError):
        librosa.yin(y, fmin=fmin, fmax=fmax, frame_length=frame_length)


def test_yin_warn():
    y = librosa.tone(110, duration=1.0)

    # sr / fmin >= frame_length // 2
    with pytest.warns(UserWarning, match="two periods"):
        librosa.yin(y, fmin=20, fmax=1000)


@pytest.mark.parametrize("freq", [110, 220, 440, 880])
def test_pyin_tone(freq):
    y = librosa.tone(freq, duration=1.0)
    f0, _, _ = librosa.pyin(y, fmin=110, fmax=1000, center=False)
    assert np.allclose(np.log2(f0), np.log2(freq), rtol=0, atol=1e-2)


def test_pyin_multi():
    y = np.stack([librosa.tone(440, duration=1.0), librosa.tone(560, duration=1.0)])

    # Taper the signal
    h = librosa.filters.get_window("triangle", y.shape[-1])

    # Filter it
    y = y * h[np.newaxis, :]

    # Disable nans so we can use allclose checks
    fall, vall, vpall = librosa.pyin(y, fmin=100, fmax=1000, center=False, fill_na=-1)
    f0, v0, vp0 = librosa.pyin(y[0], fmin=100, fmax=1000, center=False, fill_na=-1)
    f1, v1, vp1 = librosa.pyin(y[1], fmin=100, fmax=1000, center=False, fill_na=-1)

    assert np.allclose(fall[0], f0)
    assert np.allclose(fall[1], f1)
    assert np.allclose(vall[0], v0)
    assert np.allclose(vall[1], v1)
    assert np.allclose(vpall[0], vp0)
    assert np.allclose(vpall[1], vp1)


@pytest.mark.skipif(sys.platform == "darwin", reason="Skip on OSX due to openblas issue")
def test_pyin_multi_center():
    # Note: this test has issues on OSX with libopenblas 0.3.26,
    # so we disable it for now.  We may re-enable it some time in the future.
    y = np.stack([librosa.tone(440, duration=1.0), librosa.tone(560, duration=1.0)])

    # Taper the signal
    h = librosa.filters.get_window("triangle", y.shape[-1])

    # Filter it
    y = y * h[np.newaxis, :]

    fleft, vleft, vpleft = librosa.pyin(y, fmin=100, fmax=1000, center=False)
    fc, vc, vpc = librosa.pyin(y, fmin=100, fmax=1000, center=True)

    # Centering will pad by half a frame on either side
    # hop length is one quarter frame
    # ==> match on 2:-2

    # Loosening tolerances here to account for platform differences
    assert np.allclose(vpleft, vpc[..., 2:-2])
    assert np.allclose(vleft, vc[..., 2:-2])
    assert np.allclose(fleft, fc[..., 2:-2], equal_nan=True), np.max(np.abs(fleft - fc[..., 2:-2]))


def test_pyin_chirp():
    # test yin on a chirp, using output from the vamp plugin as ground truth
    y = librosa.chirp(fmin=220, fmax=640, duration=1.0)
    y = np.pad(y, (22050,))

    # default values as set in https://code.soundsoftware.ac.uk/projects/pyin/repository/
    f0, voiced_flag, _ = librosa.pyin(
        y,
        fmin=60,
        fmax=900,
        center=False,
        frame_length=1024,
        hop_length=512,
        resolution=0.2,
    )

    # adjust frames to the removal of win_length from yin
    f0 = f0[:-2]
    voiced_flag = voiced_flag[:-2]

    target_f0 = np.load(os.path.join("tests", "pitch-pyin.npy"))
    # test if correct frames are voiced
    assert np.array_equal(voiced_flag, target_f0 > 0)
    # test voiced frames are within one cent of the target
    assert np.allclose(np.log2(f0[voiced_flag]), np.log2(target_f0[target_f0 > 0]), rtol=0, atol=1e-2)


def test_pyin_chirp_instant():
    # test pyin on a chirp, using frame-wise instantaneous frequency as ground truth
    sr = 22050
    chirp_min, chirp_max = 220, 640

    t = np.arange(sr) / sr
    f = chirp_min * (chirp_max / chirp_min) ** t
    f = np.pad(f, (sr,))

    fl = 2048
    hl = 512

    # Note: this raises warnings on the empty frames
    target_f0 = librosa.util.frame(f, frame_length=fl, hop_length=hl)
    with pytest.warns(RuntimeWarning):
        target_f0 = target_f0.mean(axis=0, where=target_f0 > 0)

    y = librosa.chirp(fmin=chirp_min, fmax=chirp_max, sr=sr, duration=1.0, linear=False)
    y = np.pad(y, (sr,))

    f0, voiced_flag, _ = librosa.pyin(y, fmin=110, fmax=880, frame_length=fl, hop_length=hl, center=False)

    # test if correct frames are voiced
    assert np.array_equal(voiced_flag, target_f0 > 0)

    # test voiced frames are within one cent of the target
    cents = np.log2(f0[voiced_flag])
    target_cents = np.log2(target_f0[target_f0 > 0])

    assert np.allclose(np.log2(cents[1:-1]), np.log2(target_cents[1:-1]), rtol=0, atol=1e-2)

    # higher tolerance for the first and last frames, accounting for abrupt start / end
    assert np.abs(cents[0] - target_cents[0]) <= 1e-1
    assert np.abs(cents[-1] - target_cents[-1]) <= 1e-1


@pytest.mark.parametrize(
    "fmin,fmax,frame_length",
    [
        (None, None, 2048),
        (110, None, 2048),
        (None, 880, 2048),
    ],
)
def test_pyin_fail(fmin, fmax, frame_length):
    y = librosa.tone(110, duration=1.0)
    with pytest.raises(librosa.ParameterValueError):
        librosa.pyin(y, fmin=fmin, fmax=fmax, frame_length=frame_length)


@pytest.mark.parametrize("freq", [110, 220, 440, 880])
@pytest.mark.parametrize("n_fft", [1024, 2048, 4096])
def test_piptrack(freq, n_fft):

    y = librosa.tone(freq, sr=22050, duration=0.2)
    S = np.abs(librosa.stft(y, n_fft=n_fft, center=False))

    pitches, mags = librosa.piptrack(S=S, fmin=100)

    idx = mags > 0

    assert len(idx) > 0

    recovered_pitches = pitches[idx]

    # We should be within one cent of the target
    assert np.all(np.abs(np.log2(recovered_pitches) - np.log2(freq)) <= 1e-2)


@pytest.mark.parametrize("n_fft", [1024, 2048])
def test_piptrack_magnitude_equivalence(n_fft):
    # piptrack rectifies its input to magnitudes internally. That rectification
    # is skipped for a real, non-negative spectrogram (to avoid a redundant
    # full-size copy), so a non-negative magnitude spectrogram, its complex
    # counterpart, and its sign-flipped version must all yield identical output.
    y = librosa.tone(440, sr=22050, duration=0.2)
    D = librosa.stft(y, n_fft=n_fft, center=False)
    S = np.abs(D)

    # Non-negative real input: the copy-skipping fast path.
    pitches_mag, mags_mag = librosa.piptrack(S=S, fmin=100)
    # Complex input: must be converted to magnitude.
    pitches_cplx, mags_cplx = librosa.piptrack(S=D, fmin=100)
    # Negative real input: must be rectified.
    pitches_neg, mags_neg = librosa.piptrack(S=-S, fmin=100)

    assert np.allclose(pitches_mag, pitches_cplx)
    assert np.allclose(mags_mag, mags_cplx)
    assert np.allclose(pitches_mag, pitches_neg)
    assert np.allclose(mags_mag, mags_neg)


@pytest.mark.parametrize("center_note", [69, 84, 108])
@pytest.mark.parametrize("tuning", np.linspace(-0.5, 0.5, 5, endpoint=False))
@pytest.mark.parametrize("bins_per_octave", [12])
@pytest.mark.parametrize("resolution", [1e-2])
@pytest.mark.parametrize("sr", [11025, 22050])
def test_estimate_tuning(sr, center_note: int, tuning: float, bins_per_octave, resolution):

    target_hz = librosa.midi_to_hz(center_note + tuning)

    y = librosa.tone(target_hz, duration=0.5, sr=sr)

    tuning_est = librosa.estimate_tuning(
        resolution=resolution,
        bins_per_octave=bins_per_octave,
        y=y,
        sr=sr,
        n_fft=2048,
        fmin=librosa.note_to_hz("C4"),
        fmax=librosa.note_to_hz("G#9"),
    )

    # Round to the proper number of decimals
    deviation = np.around(tuning - tuning_est, int(-np.log10(resolution)))

    # Take the minimum floating point for positive and negative deviations
    max_dev = np.min([np.mod(deviation, 1.0), np.mod(-deviation, 1.0)])

    # We'll accept an answer within three bins of the resolution
    assert max_dev <= 3 * resolution


@pytest.mark.parametrize("y", [np.zeros(4000)])
@pytest.mark.parametrize("sr", [11025, 22050])
@pytest.mark.parametrize("resolution", [1e-2])
@pytest.mark.parametrize("bins_per_octave", [12])
def test_estimate_tuning_null(y, sr, resolution, bins_per_octave):
    with pytest.warns(UserWarning, match="Trying to estimate tuning"):
        tuning_est = librosa.estimate_tuning(resolution=resolution, bins_per_octave=bins_per_octave, y=y, sr=sr)
        assert np.allclose(tuning_est, 0)


@pytest.mark.parametrize("n_fft", [1024, 755, 2048, 2049])
@pytest.mark.parametrize("hop_length", [None, 512])
@pytest.mark.parametrize("power", [1, 2])
def test__spectrogram(y_22050, n_fft, hop_length, power):

    y = y_22050
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length)) ** power

    S_, n_fft_ = librosa.core.spectrum._spectrogram(y=y, S=S, n_fft=n_fft, hop_length=hop_length, power=power)

    # First check with all parameters
    assert np.allclose(S, S_)
    assert np.allclose(n_fft, n_fft_)

    # Then check with only the audio
    S_, n_fft_ = librosa.core.spectrum._spectrogram(y=y, n_fft=n_fft, hop_length=hop_length, power=power)
    assert np.allclose(S, S_)
    assert np.allclose(n_fft, n_fft_)

    # And only the spectrogram
    S_, n_fft_ = librosa.core.spectrum._spectrogram(S=S, n_fft=n_fft, hop_length=hop_length, power=power)
    assert np.allclose(S, S_)
    assert np.allclose(n_fft, n_fft_)

    # And only the spectrogram with no shape parameters
    S_, n_fft_ = librosa.core.spectrum._spectrogram(S=S, power=power)
    assert np.allclose(S, S_)
    if n_fft % 2 == 0:
        # Inference will be wrong if the frame length was odd
        assert np.allclose(n_fft, n_fft_)

    # And only the spectrogram but with incorrect n_fft
    S_, n_fft_ = librosa.core.spectrum._spectrogram(S=S, n_fft=2 * n_fft, power=power)
    assert np.allclose(S, S_)

    assert np.allclose(2 * (S.shape[-2] - 1), n_fft_)


def test__spectrogram_no_nfft():
    with pytest.raises(librosa.ParameterValueError):
        librosa.core.spectrum._spectrogram(S=None, n_fft=None)


@pytest.mark.parametrize("x", [np.linspace(0, 2e5, num=10), np.linspace(0, 2e5, num=10) * np.exp(1.0j)])
@pytest.mark.parametrize("ref", [1.0, np.max])
@pytest.mark.parametrize("amin", [1e-10, 1e3])
@pytest.mark.parametrize("top_db", [None, 0, 40, 80])
def test_power_to_db(x, ref, amin, top_db):

    if np.iscomplexobj(x):
        with pytest.warns(UserWarning, match="power_to_db was called on complex input"):
            y = librosa.power_to_db(x, ref=ref, amin=amin, top_db=top_db)
    else:
        y = librosa.power_to_db(x, ref=ref, amin=amin, top_db=top_db)

    assert np.isrealobj(y)
    assert y.shape == x.shape

    if top_db is not None:
        assert y.min() >= y.max() - top_db


@pytest.mark.parametrize("x", [np.ones(10)])
@pytest.mark.parametrize("top_db,amin", [(20, -1), (20, 0), (-5, 1e-10)])
def test_power_to_db_fail(x, top_db, amin):
    with pytest.raises(librosa.ParameterValueError):
        librosa.power_to_db(x, amin=amin, top_db=top_db)


@pytest.mark.parametrize("erp", range(-5, 6))
@pytest.mark.parametrize("k", range(-5, 6))
def test_power_to_db_inv(erp, k):

    y_true = (k - erp) * 10
    x = 10.0**k
    rp = 10.0**erp
    y = librosa.power_to_db(x, ref=rp, top_db=None)

    assert np.isclose(y, y_true)


def test_amplitude_to_db(rng):

    NOISE_FLOOR = 1e-6

    # Make some noise
    x = np.abs(rng.standard_normal(size=1000)) + NOISE_FLOOR

    db1 = librosa.amplitude_to_db(x, top_db=None)
    db2 = librosa.power_to_db(x**2, top_db=None)

    assert np.allclose(db1, db2)


def test_amplitude_to_db_complex(rng):

    NOISE_FLOOR = 1e-6

    # Make some noise
    x = np.abs(rng.standard_normal(size=1000)) + NOISE_FLOOR

    with pytest.warns(UserWarning, match="amplitude_to_db was called on complex input"):
        db1 = librosa.amplitude_to_db(x.astype(complex), top_db=None)

    db2 = librosa.power_to_db(x**2, top_db=None)

    assert np.allclose(db1, db2)


def test_amplitude_to_db_scalar():
    assert np.isclose(librosa.amplitude_to_db(1), 0)
    assert np.isclose(librosa.amplitude_to_db(2), 6.0206)


def test_power_to_db_scalar():
    assert np.isclose(librosa.power_to_db(1), 0)
    assert np.isclose(librosa.power_to_db(2), 3.0103)


def test_power_to_db_bad_reducer():
    x = np.ones((10, 10))

    def mymax(z, axis=None):
        # A bad reducer that does not support keepdims
        return np.max(z, axis=axis)

    with pytest.raises(librosa.ParameterTypeError):
        librosa.power_to_db(x, ref=mymax)


def test_amplitude_to_db_bad_reducer():
    x = np.ones((10, 10))

    def mymax(z, axis=None):
        # A bad reducer that does not support keepdims
        return np.max(z, axis=axis)

    with pytest.raises(librosa.ParameterTypeError):
        librosa.amplitude_to_db(x, ref=mymax)


def test_db_to_amplitude_scalar():
    assert np.isclose(librosa.db_to_amplitude(0), 1)
    assert np.isclose(librosa.db_to_amplitude(6.0206), 2)


def test_db_to_power_scalar():
    assert np.isclose(librosa.db_to_power(0), 1)
    assert np.isclose(librosa.db_to_power(3.0103), 2)


@pytest.mark.parametrize("ref_p", range(-3, 4))
@pytest.mark.parametrize("xp", [np.arange(1e-5, 500, 0.5) ** 2])
def test_db_to_power_inv(ref_p, xp):

    ref = 10.0**ref_p
    db = librosa.power_to_db(xp, ref=ref, top_db=None)
    xp2 = librosa.db_to_power(db, ref=ref)

    assert np.allclose(xp, xp2)


@pytest.mark.parametrize("erp", range(-5, 6))
@pytest.mark.parametrize("db", range(-100, 101, 10))
def test_db_to_power(erp, db):

    y = db
    rp = 10.0**erp
    x_true = 10.0**erp * (10.0 ** (0.1 * db))

    x = librosa.db_to_power(y, ref=rp)

    assert np.isclose(x, x_true), (x, x_true, y, rp)


@pytest.mark.parametrize("ref_p", range(-3, 4))
@pytest.mark.parametrize("xp", [np.arange(1e-5, 500, 0.5)])
def test_db_to_amplitude_inv(xp, ref_p):

    ref = 10.0**ref_p
    db = librosa.amplitude_to_db(xp, ref=ref, top_db=None)
    xp2 = librosa.db_to_amplitude(db, ref=ref)

    assert np.allclose(xp, xp2)


def test_db_to_amplitude(rng):

    NOISE_FLOOR = 1e-6

    # Make some noise
    x = np.abs(rng.standard_normal(size=1000)) + NOISE_FLOOR

    db = librosa.amplitude_to_db(x, top_db=None)
    x2 = librosa.db_to_amplitude(db)

    assert np.allclose(x, x2)


@pytest.mark.parametrize("times", [np.linspace(0, 10.0, num=5)])
@pytest.mark.parametrize("sr", [11025, 22050])
@pytest.mark.parametrize("hop_length", [512, 1024])
@pytest.mark.parametrize("click", [None, np.ones(1000)])
@pytest.mark.parametrize("use_frames", [False, True])
@pytest.mark.parametrize("click_freq", [1000])
@pytest.mark.parametrize("click_duration", [0.1])
@pytest.mark.parametrize("length", [None, 5 * 22050])
def test_clicks(times, sr, hop_length, click_freq, click_duration, click, length, use_frames):
    if use_frames:
        frames = librosa.time_to_frames(times, sr=sr, hop_length=hop_length)
        times = None
    else:
        frames = None

    y = librosa.clicks(
        times=times,
        frames=frames,
        sr=sr,
        hop_length=hop_length,
        click_freq=click_freq,
        click_duration=click_duration,
        click=click,
        length=length,
    )

    if times is not None:
        nmax = librosa.time_to_samples(times, sr=sr).max()
    else:
        assert frames is not None
        nmax = librosa.frames_to_samples(frames, hop_length=hop_length).max()

    if length is not None:
        assert len(y) == length
    elif click is not None:
        assert len(y) == nmax + len(click)


@pytest.mark.parametrize(
    "times,click_freq,click_duration,click,length",
    [
        (None, 1000, 0.1, None, None),
        ([0, 2, 4, 8], 1000, 0.1, None, 0),
        ([0, 2, 4, 8], 0, 0.1, None, None),
        ([0, 2, 4, 8], 1000, 0, None, None),
    ],
)
def test_clicks_fail(times, click_freq, click_duration, click, length):
    with pytest.raises(librosa.ParameterValueError):
        librosa.clicks(
            times=times,
            frames=None,
            sr=22050,
            hop_length=512,
            click_freq=click_freq,
            click_duration=click_duration,
            click=click,
            length=length,
        )


@pytest.mark.parametrize("frequency", [440])
@pytest.mark.parametrize("sr", [11025, 22050, 44100])
@pytest.mark.parametrize("length,duration", [(None, 0.5), (1740, None), (22050, None), (1740, 0.5)])
@pytest.mark.parametrize("phi", [None, np.pi])
@pytest.mark.parametrize("taper", [False, True])
def test_tone(frequency, sr, length, duration, phi, taper):

    y = librosa.tone(frequency=frequency, sr=sr, length=length, duration=duration, phi=phi, taper=taper)

    expected_len = length if length is not None else int(duration * sr)
    assert len(y) == expected_len

    if taper and expected_len > 0:
        # Tapered signal should start and end at 0 (or very close to 0)
        assert np.allclose(y[0], 0.0, atol=1e-5)
        assert np.allclose(y[-1], 0.0, atol=1e-5)


@pytest.mark.parametrize("frequency,length,duration", [(None, 22050, 1), (440, None, None)])
def test_tone_fail(frequency, length, duration):
    with pytest.raises(librosa.ParameterValueError):
        librosa.tone(frequency=frequency, sr=22050, length=length, duration=duration)


def test_tone_taper_fail():
    with pytest.raises(librosa.ParameterValueError):
        librosa.tone(0, duration=1, taper=True)


@pytest.mark.parametrize("fmin,fmax", [(440, 880), (880, 440)])
@pytest.mark.parametrize("sr", [11025, 22050])
@pytest.mark.parametrize("length,duration", [(None, 0.5), (11025, None), (11025, 0.5)])
@pytest.mark.parametrize("phi", [None, np.pi / 2])
@pytest.mark.parametrize("linear", [False, True])
@pytest.mark.parametrize("weighting", [None, "A"])
def test_chirp(fmin, fmax, sr, length, duration, linear, phi, weighting):

    y = librosa.chirp(
        fmin=fmin,
        fmax=fmax,
        sr=sr,
        length=length,
        duration=duration,
        linear=linear,
        phi=phi,
        weighting=weighting,
    )

    if length is not None:
        assert len(y) == length
    else:
        assert len(y) == int(duration * sr)


@pytest.mark.parametrize(
    "fmin,fmax,length,duration",
    [
        (None, None, 22050, 1),
        (440, None, 22050, 1),
        (None, 880, 22050, 1),
        (440, 880, None, None),
        (-10, 100, 22050, 1),
        (0, 100, 22050, 1),
        (11025, 12000, 22050, 1),
        (12000, 11025, 22050, 1),
        (12000, 15000, 22050, 1),
    ],
)
def test_chirp_fail(fmin, fmax, length, duration):
    with pytest.raises(librosa.ParameterValueError):
        librosa.chirp(fmin=fmin, fmax=fmax, sr=22050, length=length, duration=duration)


@pytest.fixture(scope="module", params=[1, 2, 3])
def OVER_SAMPLE(request):
    return request.param


@pytest.fixture(scope="module", params=[1, 2, 3.0 / 2, 5.0 / 4, 9.0 / 8])
def SCALE(request):
    return request.param


@pytest.fixture(scope="module")
def y_res(SCALE):
    y = np.sin(2 * np.pi * np.linspace(0, 1, num=int(SCALE * 256), endpoint=False))
    y /= np.sqrt(SCALE)
    return y


@pytest.fixture(scope="module")
def y_orig():
    return np.sin(2 * np.pi * np.linspace(0, 1, num=256, endpoint=False))


@pytest.mark.parametrize("kind,atol", [("linear", 1e-4), ("quadratic", 1e-5), ("cubic", 1e-6)])
@pytest.mark.parametrize("n_fmt", [None, 64, 128, 256, 512])
def test_fmt_scale(y_orig, y_res, n_fmt, kind, atol, SCALE, OVER_SAMPLE):

    # Make sure our signals preserve energy
    assert np.allclose(np.sum(y_orig**2), np.sum(y_res**2))

    # Scale-transform the original
    f_orig = librosa.fmt(y_orig, t_min=0.5, n_fmt=n_fmt, over_sample=OVER_SAMPLE, kind=kind)

    # Force to the same length
    n_fmt_res = 2 * len(f_orig) - 2

    # Scale-transform the new signal to match
    f_res = librosa.fmt(y_res, t_min=SCALE * 0.5, n_fmt=n_fmt_res, over_sample=OVER_SAMPLE, kind=kind)

    # Due to sampling alignment, we'll get some phase deviation here
    # The shape of the spectrum should be approximately preserved though.
    assert np.allclose(np.abs(f_orig), np.abs(f_res), atol=atol, rtol=1e-7)


@pytest.mark.parametrize("y", [np.ones(128)])
@pytest.mark.parametrize(
    "t_min,n_fmt,over_sample",
    [
        (-1, None, 2),
        (0, None, 2),
        (1, -1, 2),
        (1, 0, 2),
        (1, 1, 2),
        (1, 2, 2),
        (1, None, -1),
        (1, None, 0),
        (1, None, 0.5),
    ],
)
def test_fmt_fail(y, t_min, n_fmt, over_sample):
    with pytest.raises(librosa.ParameterValueError):
        librosa.fmt(y, t_min=t_min, n_fmt=n_fmt, over_sample=over_sample)


@pytest.mark.parametrize("y", [np.inf + np.ones(128), np.ones(2)], ids=["inf", "short"])
def test_fmt_fail_badinput(y):
    with pytest.raises(librosa.ParameterValueError):
        librosa.fmt(y, t_min=1, n_fmt=128, over_sample=1)


def test_fmt_axis(rng):

    y = rng.standard_normal(size=(32, 32))

    f1 = librosa.fmt(y, axis=-1)
    f2 = librosa.fmt(y.T, axis=0).T

    assert np.allclose(f1, f2)


def test_harmonics_1d():

    x = np.arange(16)
    y = np.linspace(-8, 8, num=len(x), endpoint=False) ** 2

    h = [0.25, 0.5, 1, 2, 4]

    yh = librosa.interp_harmonics(y, freqs=x, harmonics=h, axis=0)

    assert yh.shape[1:] == y.shape
    assert yh.shape[0] == len(h)
    for i in range(len(h)):
        if h[i] <= 1:
            # Check that subharmonics match
            step = int(1.0 / h[i])
            vals = yh[i, ::step]
            assert np.allclose(vals, y[: len(vals)])
        else:
            # Else check that harmonics match
            step = cast("int", h[i])
            vals = y[::step]
            assert np.allclose(vals, yh[i, : len(vals)])


def test_harmonics_2d():

    x = np.arange(16)
    y = np.linspace(-8, 8, num=len(x), endpoint=False) ** 2
    y = np.tile(y, (5, 1)).T
    h = [0.25, 0.5, 1, 2, 4]

    yh = librosa.interp_harmonics(y, freqs=x, harmonics=h, axis=0)

    assert yh.shape[1:] == y.shape
    assert yh.shape[0] == len(h)
    for i in range(len(h)):
        if h[i] <= 1:
            # Check that subharmonics match
            step = int(1.0 / h[i])
            vals = yh[i, ::step]
            assert np.allclose(vals, y[: len(vals)])
        else:
            # Else check that harmonics match
            step = cast("int", h[i])
            vals = y[::step]
            assert np.allclose(vals, yh[i, : len(vals)])


def test_harmonics_1d_nonunique():
    x = np.arange(-8, 8) ** 2
    y = np.linspace(-8, 8, num=len(x), endpoint=False) ** 2

    h = [0.25, 0.5, 1, 2, 4]

    with pytest.warns(UserWarning):
        librosa.interp_harmonics(y, freqs=x, harmonics=h, axis=0)


def test_harmonics_badshape_1d():
    freqs = np.zeros(100)
    obs = np.zeros((5, 10))
    with pytest.raises(librosa.ParameterShapeError):
        librosa.interp_harmonics(obs, freqs=freqs, harmonics=[1])


def test_harmonics_badshape_2d():
    freqs = np.arange(25, dtype=float).reshape((5, 5)) + 1
    obs = np.zeros((5, 10))
    with pytest.raises(librosa.ParameterShapeError):
        librosa.interp_harmonics(obs, freqs=freqs, harmonics=[1])


def test_harmonics_2d_varying():

    x = np.arange(16)
    y = np.linspace(-8, 8, num=len(x), endpoint=False) ** 2
    x = np.tile(x, (5, 1)).T
    y = np.tile(y, (5, 1)).T
    h = [0.25, 0.5, 1, 2, 4]

    yh = librosa.interp_harmonics(y, freqs=x, harmonics=h, axis=-2)

    assert yh.shape[1:] == y.shape
    assert yh.shape[0] == len(h)
    for i in range(len(h)):
        if h[i] <= 1:
            # Check that subharmonics match
            step = int(1.0 / h[i])
            vals = yh[i, ::step]
            assert np.allclose(vals, y[: len(vals)])
        else:
            # Else check that harmonics match
            step = cast("int", h[i])
            vals = y[::step]
            assert np.allclose(vals, yh[i, : len(vals)])


def test_harmonics_2d_varying_nonunique():

    x = np.arange(-8, 8) ** 2
    y = np.linspace(-8, 8, num=len(x), endpoint=False) ** 2
    x = np.tile(x, (5, 1)).T
    y = np.tile(y, (5, 1)).T
    h = [0.25, 0.5, 1, 2, 4]

    with pytest.warns(UserWarning):
        librosa.interp_harmonics(y, freqs=x, harmonics=h, axis=-2)


def test_show_versions():
    # Nothing to test here, except that everything passes.
    librosa.show_versions()


@pytest.mark.parametrize("flayout", ["ba", "sos"])
@pytest.mark.parametrize("center", [True, False])
@pytest.mark.parametrize("hop_length", [None, 1024])
def test_iirt(y_22050, flayout, center, hop_length):
    sr = 22050
    if flayout == "ba":
        with pytest.warns(FutureWarning, match="flayout='ba'") as record:
            T = librosa.iirt(y_22050, sr=sr, hop_length=hop_length, flayout=flayout, center=center)
        assert len(record) == 1
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            T = librosa.iirt(y_22050, sr=sr, hop_length=hop_length, flayout=flayout, center=center)
    if hop_length is None:
        real_hop_length = 512
    else:
        real_hop_length = hop_length

    # Verify the shape
    assert T.shape[0] == 85

    # Expected number of frames without centering is (y.shape[-1] - win_length) // hop_length + 1
    n_frames = (y_22050.shape[-1] - 2048) // real_hop_length + 1
    if center:
        assert T.shape[1] == y_22050.shape[-1] // real_hop_length + 1
    else:
        assert T.shape[1] == n_frames

    # Verify that it's all real and non-negative
    assert np.isrealobj(T)
    assert np.all(T >= 0)

    # TODO: further verify this one?  I guess?


def test_interp_slinear_deprecated(y_orig):
    with pytest.warns(FutureWarning, match="slinear") as record:
        librosa.fmt(y_orig, n_fmt=64, kind="slinear")
    assert len(record) == 1

    D = librosa.stft(y_orig, n_fft=64)
    with pytest.warns(FutureWarning, match="slinear") as record:
        librosa.phase_vocoder(D, rate=1.2, kind="slinear")
    assert len(record) == 1

    S = np.abs(D)
    freqs = librosa.fft_frequencies(n_fft=64)
    with pytest.warns(FutureWarning, match="slinear") as record:
        librosa.interp_harmonics(S, freqs=freqs, harmonics=[1, 2], kind="slinear")
    assert len(record) == 1


@pytest.mark.parametrize("frequency", [440.0])
@pytest.mark.parametrize("sr", [11025, 22050])
@pytest.mark.parametrize("duration", [0.5])
@pytest.mark.parametrize("weighting", ["A", "B", "C", "D", "Z", None])
@pytest.mark.parametrize("taper", [False, True])
def test_shepard_tone(frequency, sr, duration, weighting, taper):
    y = librosa.shepard_tone(frequency, sr=sr, duration=duration, weighting=weighting, taper=taper)
    assert len(y) == int(duration * sr)
    assert np.all(np.isfinite(y))


def test_shepard_tone_bounds_filtering():
    # Test frequency bounds filtering (freq_k >= nyquist or freq_k < 30)
    # Using low and high base frequencies relative to sr
    y_low = librosa.shepard_tone(20.0, sr=1000.0, length=100, weighting=None)
    assert len(y_low) == 100
    assert np.all(np.isfinite(y_low))


@pytest.mark.parametrize(
    "frequency",
    [None, 0, -100, 11025, 12000],
)
def test_shepard_tone_frequency_bounds_fail(frequency):
    with pytest.raises(librosa.ParameterValueError):
        librosa.shepard_tone(frequency, sr=22050, duration=0.5)


def test_shepard_tone_no_length_or_duration():
    with pytest.raises(librosa.ParameterValueError):
        librosa.shepard_tone(440.0, sr=22050, length=None, duration=None)


@pytest.mark.parametrize("f", [110.0])
@pytest.mark.parametrize("sr", [11025, 22050])
@pytest.mark.parametrize("duration", [1.0])
@pytest.mark.parametrize("n_steps", [12, -12])
@pytest.mark.parametrize("intervals", ["equal", [1.0, 1.5]])
@pytest.mark.parametrize("weighting", ["A", None])
def test_shepard_scale(f, sr, duration, n_steps, intervals, weighting):
    y = librosa.shepard_scale(f, sr=sr, duration=duration, n_steps=n_steps, intervals=intervals, weighting=weighting)
    assert len(y) == int(duration * sr)
    assert np.all(np.isfinite(y))


def test_shepard_scale_zero_step_len():
    # Test step_len <= 0 branch in shepard_scale loop by requesting more steps than output samples
    y = librosa.shepard_scale(frequency=110.0, sr=22050, length=5, n_steps=10)
    assert len(y) == 5
    assert np.all(np.isfinite(y))


def test_shepard_scale_cross_nyquist():
    # Test multi-octave scale crossing Nyquist
    y = librosa.shepard_scale(8000.0, sr=22050, duration=1.0, n_steps=24)
    assert len(y) == 22050
    assert np.all(np.isfinite(y))


def test_shepard_scale_empty_intervals():
    with pytest.raises(librosa.ParameterValueError):
        librosa.shepard_scale(110.0, sr=22050, duration=1.0, intervals=[])


def test_shepard_scale_zero_steps():
    with pytest.raises(librosa.ParameterValueError):
        librosa.shepard_scale(110.0, sr=22050, duration=1.0, n_steps=0)


@pytest.mark.parametrize(
    "f",
    [None, 0, -100, 11025, 12000],
)
def test_shepard_scale_frequency_bounds_fail(f):
    with pytest.raises(librosa.ParameterValueError):
        librosa.shepard_scale(f, sr=22050, duration=0.5)


def test_shepard_scale_no_length_or_duration():
    with pytest.raises(librosa.ParameterValueError):
        librosa.shepard_scale(110.0, sr=22050, length=None, duration=None)


@pytest.mark.parametrize("f", [220.0])
@pytest.mark.parametrize("sr", [11025, 22050])
@pytest.mark.parametrize("duration", [1.0])
@pytest.mark.parametrize("n_octaves", [1.0, -1.0])
@pytest.mark.parametrize("weighting", ["A", None])
def test_shepard_risset_glissando(f, sr, duration, n_octaves, weighting):
    y = librosa.shepard_risset_glissando(f, sr=sr, duration=duration, n_octaves=n_octaves, weighting=weighting)
    assert len(y) == int(duration * sr)
    assert np.all(np.isfinite(y))


@pytest.mark.parametrize(
    "f",
    [None, 0, -100, 11025, 12000],
)
def test_shepard_risset_glissando_frequency_bounds_fail(f):
    with pytest.raises(librosa.ParameterValueError):
        librosa.shepard_risset_glissando(f, sr=22050, duration=0.5)


def test_shepard_risset_glissando_no_length_or_duration():
    with pytest.raises(librosa.ParameterValueError):
        librosa.shepard_risset_glissando(110.0, sr=22050, length=None, duration=None)


@pytest.mark.parametrize("fmin,fmax", [(5000, 15000), (15000, 5000)])
def test_chirp_cross_nyquist(fmin, fmax):
    sr = 22050
    duration = 1.0
    y = librosa.chirp(fmin=fmin, fmax=fmax, sr=sr, duration=duration, linear=True)
    assert len(y) == int(sr * duration)
    assert np.all(np.isfinite(y))

    # Calculate where instantaneous frequency exceeds Nyquist
    t = np.arange(len(y)) / sr
    freqs = fmin + (fmax - fmin) * (t / duration)
    above_nyq = freqs >= (sr / 2.0)

    # Samples above Nyquist must be zeroed out
    assert np.all(y[above_nyq] == 0.0)
    # At least some samples below Nyquist must be non-zero
    assert np.any(y[~above_nyq] != 0.0)


def test_chirp_low_frequency_weighting():
    sr = 22050
    duration = 1.0
    # Sweeping 10 Hz to 15000 Hz (crosses both 30 Hz and Nyquist)
    y_unweighted = librosa.chirp(fmin=10, fmax=15000, sr=sr, duration=duration, linear=True)
    t = np.arange(len(y_unweighted)) / sr
    freqs = 10 + (15000 - 10) * (t / duration)
    below_30 = freqs < 30.0

    # Unweighted chirp should NOT mute below 30 Hz
    assert np.any(y_unweighted[below_30] != 0.0)

    # Weighted chirp SHOULD mute below 30 Hz
    y_weighted = librosa.chirp(fmin=10, fmax=15000, sr=sr, duration=duration, linear=True, weighting="A")
    assert np.all(y_weighted[below_30] == 0.0)


@pytest.mark.parametrize("n_octaves", [-2.0, 2.0])
def test_shepard_risset_glissando_cross_nyquist(n_octaves):
    sr = 22050
    duration = 1.0
    # Starting frequency near Nyquist: 8000 Hz
    y = librosa.shepard_risset_glissando(8000.0, sr=sr, duration=duration, n_octaves=n_octaves)
    assert len(y) == int(sr * duration)
    assert np.all(np.isfinite(y))
    assert np.any(y != 0.0)


def test_shepard_risset_glissando_length():
    sr = 22050
    target_length = 22050
    y = librosa.shepard_risset_glissando(frequency=110.0, sr=sr, length=target_length)
    assert len(y) == target_length
    assert np.all(np.isfinite(y))
    assert np.any(y != 0.0)


def test_iirt_flayout1(y_22050):
    with pytest.raises(librosa.ParameterValueError):
        librosa.iirt(y_22050, hop_length=1102, win_length=2205, flayout="foo")  # type: ignore[arg-type]


def test_iirt_peaks():
    # Test for PR #1157

    Fs = 4000
    length = 180
    click_times = [10, 50, 90, 130, 170]

    x = np.zeros(length * Fs)
    for click in click_times:
        x[click * Fs] = 1

    win_length = 200
    hop_length = 50
    center_freqs = librosa.midi_to_hz(np.arange(40, 95))
    sample_rates = np.asarray(
        len(np.arange(40, 46))
        * [
            1000.0,
        ]
        + len(np.arange(46, 80))
        * [
            1750.0,
        ]
        + len(np.arange(80, 95))
        * [
            4000.0,
        ]
    )

    X = librosa.iirt(
        x,
        center_freqs=center_freqs,
        sample_rates=sample_rates,
        win_length=win_length,
        hop_length=hop_length,
    )

    for cur_band in X:
        cur_peaks = scipy.signal.find_peaks(cur_band, height=np.mean(cur_band), distance=1000)[0]
        assert len(cur_peaks) == 5

        cur_peak_times = cur_peaks * hop_length / Fs
        assert all(abs(cur_peak_times - click_times) < (2 * win_length / Fs))


def test_iirt_padding():
    Fs = 22050
    x = np.zeros(Fs)
    H = 512
    num_frames = np.empty(5)

    for i in range(1, 6):
        N = i * H
        X = librosa.iirt(x, sr=Fs, hop_length=H, win_length=N, center=True)
        num_frames[i - 1] = X.shape[1]

    assert np.all(num_frames == num_frames[0])


@pytest.fixture(scope="module")
def S_pcen(rng_mod):
    return np.abs(rng_mod.standard_normal(size=(9, 30)))


@pytest.mark.parametrize(
    "gain,bias,power,b,time_constant,eps,ms",
    [
        (-1, 1, 1, 0.5, 0.5, 1e-6, 1),  # gain < 0
        (1, -1, 1, 0.5, 0.5, 1e-6, 1),  # bias < 0
        (1, 1, -0.1, 0.5, 0.5, 1e-6, 1),  # power < 0
        (1, 1, 1, -2, 0.5, 1e-6, 1),  # b < 0
        (1, 1, 1, 2, 0.5, 1e-6, 1),  # b > 1
        (1, 1, 1, 0.5, -2, 1e-6, 1),  # time_constant <= 0
        (1, 1, 1, 0.5, 0.5, 0, 1),  # eps <= 0
        (1, 1, 1, 0.5, 0.5, 1e-6, 1.5),
        (1, 1, 1, 0.5, 0.5, 1e-6, 0),  # max_size not int, < 1
    ],
)
def test_pcen_failures(gain, bias, power, b, time_constant, eps, ms, S_pcen):
    with pytest.raises(librosa.ParameterValueError):
        librosa.pcen(
            S_pcen,
            gain=gain,
            bias=bias,
            power=power,
            time_constant=time_constant,
            eps=eps,
            b=b,
            max_size=ms,
        )


@pytest.mark.parametrize("p", [0.5, 1, 2])
def test_pcen_power(S_pcen, p):
    # when b=1, gain=0, bias=0, all filtering is disabled;
    # this test just checks that power calculations work as expected
    P = librosa.pcen(S_pcen, gain=0, bias=0, power=p, b=1, time_constant=0.5, eps=1e-6, max_size=1)
    assert np.allclose(P, S_pcen**p)


def test_pcen_ones(S_pcen):
    # when gain=1, bias=0, power=1, b=1, eps=1e-20, we should get all ones
    P = librosa.pcen(S_pcen, gain=1, bias=0, power=1, b=1, time_constant=0.5, eps=1e-20, max_size=1)
    assert np.allclose(P, np.ones_like(S_pcen))


@pytest.mark.parametrize("power", [0, 1e-3])
@pytest.mark.parametrize("bias", [0, 1])
def test_pcen_drc(S_pcen, bias, power):
    P = librosa.pcen(S_pcen, gain=0.0, bias=bias, power=power, eps=1e-20)
    if power == 0:
        ref = np.expm1(P)
    else:
        if bias == 0:
            ref = np.exp(1.0 / power * np.log(P))
        else:
            ref = np.expm1(1.0 / power * np.log1p(P))

    assert np.allclose(S_pcen, ref)


def test_pcen_complex():
    S = np.ones((9, 30), dtype=complex)
    Pexp = np.ones((9, 30))

    with warnings.catch_warnings(record=True) as out:
        P = librosa.pcen(S, gain=1, bias=0, power=1, time_constant=0.5, eps=1e-20, b=1, max_size=1)

        if np.issubdtype(S.dtype, np.complexfloating):
            assert len(out) > 0
            assert "complex" in str(out[0].message).lower()

    assert P.shape == S.shape
    assert np.all(P >= 0)
    assert np.all(np.isfinite(P))

    if Pexp is not None:
        assert np.allclose(P, Pexp)


@pytest.mark.parametrize("max_size", [1, 3])
@pytest.mark.parametrize("bias, power", [(2.0, 0.5), (0.0, 0.5), (2.0, 0.0)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_pcen_dtype(max_size, bias, power, dtype, rng):
    S = np.abs(rng.standard_normal((9, 30))).astype(dtype)

    P, zf = librosa.pcen(S, max_size=max_size, bias=bias, power=power, return_zf=True)
    assert P.dtype == dtype
    assert zf.dtype == dtype

    # Values match the float64 computation within float32 tolerance
    P64 = librosa.pcen(S.astype(np.float64), max_size=max_size, bias=bias, power=power)
    assert np.allclose(P, P64, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("max_size", [1, 3])
@pytest.mark.parametrize("Z", [np.zeros((9, 30))])
def test_pcen_zeros(max_size, Z):
    P = librosa.pcen(
        Z,
        gain=0.98,
        bias=2.0,
        power=0.5,
        b=None,
        time_constant=0.395,
        eps=1e-6,
        max_size=max_size,
    )

    # PCEN should map zeros to zeros
    assert np.allclose(P, Z)


def test_pcen_axes(rng):

    # Make a power spectrogram
    X = rng.standard_normal(size=(3, 100, 50)) ** 2

    # First, test that axis setting works
    P1 = librosa.pcen(X[0])
    P1a = librosa.pcen(X[0], axis=-1)
    P2 = librosa.pcen(X[0].T, axis=0).T

    assert np.allclose(P1, P2)
    assert np.allclose(P1, P1a)

    # Test that it works with max-filtering
    P1 = librosa.pcen(X[0], max_size=3)
    P1a = librosa.pcen(X[0], axis=-1, max_size=3)
    P2 = librosa.pcen(X[0].T, axis=0, max_size=3).T

    assert np.allclose(P1, P2)
    assert np.allclose(P1, P1a)

    # Test that it works with multi-dimensional input, no filtering
    P0 = librosa.pcen(X[0])
    P1 = librosa.pcen(X[1])
    P2 = librosa.pcen(X[2])
    Pa = librosa.pcen(X)

    assert np.allclose(P0, Pa[0])
    assert np.allclose(P1, Pa[1])
    assert np.allclose(P2, Pa[2])

    # Test that it works with multi-dimensional input, max-filtering
    P0 = librosa.pcen(X[0], max_size=3)
    P1 = librosa.pcen(X[1], max_size=3)
    P2 = librosa.pcen(X[2], max_size=3)
    Pa = librosa.pcen(X, max_size=3, max_axis=1)

    assert np.allclose(P0, Pa[0])
    assert np.allclose(P1, Pa[1])
    assert np.allclose(P2, Pa[2])


def test_pcen_axes_nomax(rng):

    # Make a power spectrogram
    X = rng.standard_normal(size=(3, 100, 50)) ** 2

    with pytest.raises(librosa.ParameterShapeError):
        librosa.pcen(X, max_size=3)


def test_pcen_max1():

    with pytest.raises(librosa.ParameterShapeError):
        librosa.pcen(np.arange(100), max_size=3)


def test_pcen_ref(rng):

    # Make a power spectrogram
    X = rng.standard_normal(size=(100, 50)) ** 2

    # Edge cases:
    #   gain=1, bias=0, power=1, b=1 => ones
    ones = np.ones_like(X)

    Y = librosa.pcen(X, gain=1, bias=0, power=1, b=1, eps=1e-20)
    assert np.allclose(Y, ones)

    # with S_ref=ones, we should get X / (eps + ones) == X
    Y2 = librosa.pcen(X, gain=1, bias=0, power=1, b=1, S_ref=ones, eps=1e-20)
    assert np.allclose(Y2, X)


def test_pcen_deprecated_ref(rng):
    X = rng.standard_normal(size=(100, 50)) ** 2
    ones = np.ones_like(X)

    with pytest.warns(
        FutureWarning,
        match=r"(?s)pcen\(\) keyword argument 'ref' has been renamed to 'S_ref' in version 1\.1\.0.*1\.2\.0",
    ) as record:
        Y_old = librosa.pcen(X, gain=1, bias=0, power=1, b=1, ref=ones, eps=1e-20)
    assert len(record) == 1

    Y_new = librosa.pcen(X, gain=1, bias=0, power=1, b=1, S_ref=ones, eps=1e-20)
    assert np.allclose(Y_old, Y_new)

    with pytest.warns(
        FutureWarning,
        match=r"(?s)pcen\(\) keyword argument 'ref' has been renamed to 'S_ref' in version 1\.1\.0.*1\.2\.0",
    ) as record_none:
        Y_old_none = librosa.pcen(X, gain=1, bias=0, power=1, b=1, ref=None, eps=1e-20)
    assert len(record_none) == 1

    Y_default = librosa.pcen(X, gain=1, bias=0, power=1, b=1, eps=1e-20)
    assert np.allclose(Y_old_none, Y_default)


def test_pcen_ref_conflict(rng):
    X = rng.standard_normal(size=(10, 10)) ** 2
    ones = np.ones_like(X)

    with pytest.raises(librosa.ParameterValueError):
        librosa.pcen(X, S_ref=ones, ref=ones)

    with pytest.raises(librosa.ParameterValueError):
        librosa.pcen(X, S_ref=ones, ref=None)


@pytest.mark.parametrize("x", [np.arange(100), np.arange(100).reshape((10, 10))])
def test_pcen_stream(x):

    if x.ndim == 1:
        x1 = x[:20]
        x2 = x[20:]
    else:
        x1 = x[:, :20]
        x2 = x[:, 20:]

    p1, zf1 = librosa.pcen(x1, return_zf=True)
    p2, _zf2 = librosa.pcen(x2, zi=zf1, return_zf=True)

    pfull = librosa.pcen(x)

    assert np.allclose(pfull, np.hstack([p1, p2]))


@pytest.mark.parametrize("axis", [0, 1, 2, -2, -1])
def test_pcen_stream_multi(axis, rng):

    # Generate a random power spectrum
    x = rng.standard_normal(size=(20, 50, 60)) ** 2

    # Make slices along the target axis
    slice1 = [slice(None)] * x.ndim
    slice1[axis] = slice(0, 10)
    slice2 = [slice(None)] * x.ndim
    slice2[axis] = slice(10, None)

    slice1 = tuple(slice1)
    slice2 = tuple(slice2)
    # Compute pcen piecewise
    p1, zf1 = librosa.pcen(x[slice1], return_zf=True, axis=axis)
    p2, _zf2 = librosa.pcen(x[slice2], zi=zf1, return_zf=True, axis=axis)

    # And the full pcen
    pfull = librosa.pcen(x, axis=axis)

    # Compare full to concatenated results
    assert np.allclose(pfull, np.concatenate([p1, p2], axis=axis))


@pytest.fixture(scope="module")
def y_chirp():
    sr = 22050
    y = librosa.chirp(fmin=55, fmax=55 * 2**7, length=sr // 8, sr=sr)
    return y


@pytest.mark.parametrize("hop_length", [None, 1024])
@pytest.mark.parametrize("win_length", [None, 1024])
@pytest.mark.parametrize("n_fft", [2048, 2049])
@pytest.mark.parametrize("window", ["hann", "rect"])
@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize("use_length", [False, True])
@pytest.mark.parametrize("pad_mode", ["constant", "reflect"])
@pytest.mark.parametrize("init", [None, "random"])
def test_griffinlim(
    y_chirp,
    hop_length,
    win_length,
    n_fft,
    window,
    center,
    use_length,
    pad_mode,
    init,
):

    if use_length:
        length = len(y_chirp)
    else:
        length = None

    D = librosa.stft(
        y_chirp,
        hop_length=hop_length,
        win_length=win_length,
        n_fft=n_fft,
        window=window,
        center=center,
        pad_mode=pad_mode,
    )

    S = np.abs(D)

    y_rec = librosa.griffinlim(
        S,
        hop_length=hop_length,
        win_length=win_length,
        n_fft=n_fft,
        window=window,
        center=center,
        length=length,
        pad_mode=pad_mode,
        n_iter=1,
        init=init,
    )

    # check length
    if use_length:
        assert len(y_rec) == length

    # Verify that the reconstruction is real-valued
    assert np.isrealobj(y_rec)
    assert np.all(np.isfinite(y_rec))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_griffinlim_dtype(y_chirp, dtype):

    D = librosa.stft(y_chirp)
    y_rec = librosa.griffinlim(np.abs(D), dtype=dtype, n_iter=1)
    assert y_rec.dtype == dtype


@pytest.mark.parametrize("momentum", [0, 0.99])
def test_griffinlim_momentum(y_chirp, momentum):
    D = librosa.stft(y_chirp)
    librosa.griffinlim(np.abs(D), momentum=momentum, n_iter=1)
    # No value tests here, just ensuring that it passes cleanly


@pytest.mark.parametrize("rng", [None, 0, np.random.RandomState()])
def test_griffinlim_state(y_chirp, rng):
    D = librosa.stft(y_chirp)
    y_rec = librosa.griffinlim(np.abs(D), rng=rng, n_iter=1)

    y_rec2 = librosa.griffinlim(np.abs(D), rng=rng, n_iter=1)

    # Ensure that seeding with a constant gives us consistent values
    if not isinstance(rng, np.random.RandomState) and rng is not None:
        assert np.allclose(y_rec, y_rec2)


def test_griffinlim_badinit():
    x = np.zeros((33, 3))
    with pytest.raises(librosa.ParameterValueError):
        librosa.griffinlim(x, init="garbage")


def test_griffinlim_badrng():
    x = np.zeros((33, 3))
    with pytest.raises(TypeError):
        librosa.griffinlim(x, rng="garbage")  # type: ignore


def test_griffinlim_oldrng():
    x = np.zeros((33, 3))
    # We can't have both parameters set
    with pytest.raises(librosa.ParameterValueError):
        librosa.griffinlim(x, rng=0, random_state=0)


def test_griffinlim_deprecated_randomstate(y_chirp):
    # Test that the deprecated random_state argument raises a warning
    D = librosa.stft(y=y_chirp)
    with pytest.warns(FutureWarning, match="renamed to 'rng'"):
        y1 = librosa.griffinlim(
            np.abs(D),
            n_iter=2,
            random_state=5,
        )
    # And verify that it produces the same output as the new rng argument
    y2 = librosa.griffinlim(np.abs(D), n_iter=2, rng=5)
    assert np.allclose(y1, y2)


def test_griffinlim_badmomentum():
    x = np.zeros((33, 3))
    with pytest.raises(librosa.ParameterValueError):
        librosa.griffinlim(x, momentum=-1)


def test_griffinlim_momentum_warn():
    x = np.zeros((33, 3))
    with pytest.warns(UserWarning):
        librosa.griffinlim(x, momentum=2)


@pytest.mark.skip(reason="This test is not valid anymore")
@pytest.mark.parametrize("ext", ["wav", "mp3"])
def test_get_samplerate(ext):

    path = os.path.join("tests", "data", os.path.extsep.join(["test1_22050", ext]))

    sr = librosa.get_samplerate(path)
    assert sr == 22050


def test_get_samplerate_soundfile():

    path = os.path.join("tests", "test_audio.ogg")

    sfo = soundfile.SoundFile(path)

    sr2 = librosa.get_samplerate(sfo)

    assert sr2 == 44100


@pytest.fixture(params=["as_file", "as_string", "as_sfo"])
def path(request):

    # test data is stereo, int 16
    path = os.path.join("tests", "test_audio.ogg")

    if request.param == "as_string":
        yield path
    elif request.param == "as_file":
        with open(path, "rb") as f:
            yield f
    elif request.param == "as_sfo":
        with soundfile.SoundFile(path) as f:
            yield f


@pytest.mark.parametrize(
    "block_length,frame_length,hop_length",
    [(0, 1024, 512), (10, 0, 512), (10, 1024, 0)],
)
def test_stream_badparam(path, block_length, frame_length, hop_length):
    with pytest.raises(librosa.ParameterValueError):
        next(
            librosa.stream(
                path,
                block_length=block_length,
                frame_length=frame_length,
                hop_length=hop_length,
                sr=None,
            )
        )


def test_stream_bad_sr(path):
    with pytest.raises(librosa.ParameterValueError):
        next(librosa.stream(path, block_length=10, frame_length=2048, hop_length=512, sr=-1))


def test_stream_bad_res_type(path):
    with pytest.raises(librosa.ParameterValueError):
        next(librosa.stream(path, block_length=10, frame_length=2048, hop_length=512, sr=16000, res_type="foo"))


def test_stream_bad_hop(path):
    # Fail if our hop length would not be integer-valued at the native
    # sampling rate
    with pytest.raises(librosa.ParameterValueError):
        next(librosa.stream(path, block_length=3, frame_length=2048, hop_length=513, sr=16000))


def _verify_stream_parity(
    path,
    block_length=10,
    frame_length=1024,
    hop_length=512,
    mono=True,
    offset=0.0,
    duration=None,
    fill_value=None,
    dtype=np.float32,
    sr=None,
    res_type="soxr_hq",
):
    stream = librosa.stream(
        path,
        sr=sr,
        block_length=block_length,
        frame_length=frame_length,
        hop_length=hop_length,
        dtype=dtype,
        mono=mono,
        offset=offset,
        duration=duration,
        fill_value=fill_value,
        res_type=res_type,
    )

    y_frame_stream = []
    target_length = frame_length + (block_length - 1) * hop_length

    for y_block in stream:
        assert y_block.dtype == dtype
        if mono:
            assert y_block.ndim == 1
        else:
            assert y_block.ndim == 2
            assert y_block.shape[0] == 2

        if fill_value is None:
            assert y_block.shape[-1] <= target_length
        else:
            assert y_block.shape[-1] == target_length

        y_b_mono = librosa.to_mono(y_block)
        if len(y_b_mono) >= frame_length:
            y_b_frame = librosa.util.frame(y_b_mono, frame_length=frame_length, hop_length=hop_length)
            y_frame_stream.append(y_b_frame)

    y_frame_stream = np.concatenate(y_frame_stream, axis=1)

    if hasattr(path, "seek"):
        path.seek(0)

    y_full, _ = librosa.load(path, sr=sr, dtype=dtype, mono=True, offset=offset, duration=duration, res_type=res_type)

    y_frame = librosa.util.frame(y_full, frame_length=frame_length, hop_length=hop_length)
    n = y_frame.shape[1]

    assert np.allclose(y_frame[:, :n], y_frame_stream[:, :n])


@pytest.mark.parametrize("block_length", [10, np.int64(30)])
@pytest.mark.parametrize("frame_length", [1024, np.int64(2048)])
@pytest.mark.parametrize("hop_length", [512, np.int64(1024)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mono", [False, True])
def test_stream_geometry_and_types(path, block_length, frame_length, hop_length, dtype, mono):
    _verify_stream_parity(
        path, block_length=block_length, frame_length=frame_length, hop_length=hop_length, dtype=dtype, mono=mono
    )


@pytest.mark.parametrize("sr", [None, 11025, 11025.0])
@pytest.mark.parametrize("res_type", ["soxr_qq", "soxr_hq"])
def test_stream_resampling(path, sr, res_type):
    _verify_stream_parity(path, sr=sr, res_type=res_type)


@pytest.mark.parametrize("offset", [0.0, 2.0, -2.0])
@pytest.mark.parametrize("duration", [None, 1.0])
def test_stream_time_bounds(path, offset, duration):
    _verify_stream_parity(path, offset=offset, duration=duration)


@pytest.mark.parametrize("fill_value", [0.0, 999.0])
def test_stream_padding(path, fill_value):
    _verify_stream_parity(path, fill_value=fill_value)


@pytest.mark.parametrize("mu", [15, 31, 255])
@pytest.mark.parametrize("quantize", [False, True])
def test_mu_compress(mu, quantize):

    x = np.linspace(-1, 1, num=5, endpoint=True)
    y = librosa.mu_compress(x, mu=mu, quantize=quantize)

    # Do we preserve sign?
    assert np.all(np.sign(y) == np.sign(x))

    if quantize:
        # Check that y is between -(mu+1) and mu
        assert np.all(y >= -(mu + 1)) and np.all(y <= mu)
        assert np.issubdtype(y.dtype, np.integer)
    else:
        assert np.all(y >= -1) and np.all(y <= 1)


def test_mu_compress_badmu():
    x = np.linspace(-1, 1, num=5)
    with pytest.raises(librosa.ParameterValueError):
        librosa.mu_compress(x, mu=-1)


@pytest.mark.parametrize(
    "x",
    [
        np.linspace(-2, 1, num=5, endpoint=True),
        np.linspace(-1, 2, num=5, endpoint=True),
    ],
)
def test_mu_compress_badx(x):
    with pytest.raises(librosa.ParameterValueError):
        librosa.mu_compress(x)


@pytest.mark.parametrize("mu", [15, 31, 255])
@pytest.mark.parametrize("quantize", [False, True])
def test_mu_expand(mu, quantize):
    # Really this is an integration test for companding. YOLO

    x = np.linspace(-1, 1, num=5, endpoint=True)
    y = librosa.mu_compress(x, mu=mu, quantize=quantize)

    z = librosa.mu_expand(y, mu=mu, quantize=quantize)

    assert isinstance(z, np.ndarray)
    assert np.all(z <= 1) and np.all(z >= -1)
    assert np.all(np.sign(z) == np.sign(x))

    if not quantize:
        # Without quantization, companding should be exact
        assert np.allclose(x, z)


@pytest.mark.parametrize("mu", [15, 255])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_mu_compress_dtype(mu, dtype):
    # Without quantization, companding preserves the input precision
    x = np.linspace(-1, 1, num=5, endpoint=True, dtype=dtype)
    y = librosa.mu_compress(x, mu=mu, quantize=False)
    assert y.dtype == dtype

    z = librosa.mu_expand(y, mu=mu, quantize=False)
    assert z.dtype == dtype


def test_mu_expand_badmu():
    x = np.linspace(-1, 1, num=5)
    with pytest.raises(librosa.ParameterValueError):
        librosa.mu_expand(x, mu=-1)


@pytest.mark.parametrize(
    "x",
    [
        np.linspace(-2, 1, num=5, endpoint=True),
        np.linspace(-1, 2, num=5, endpoint=True),
    ],
)
def test_mu_expand_badx(x):
    with pytest.raises(librosa.ParameterValueError):
        librosa.mu_expand(x, quantize=False)


def test_stft_bad_prealloc_shape():
    y = np.zeros(22050)

    # Output shape here is incorrect, and should trigger a failure
    with pytest.raises(librosa.ParameterShapeError):
        librosa.stft(y, n_fft=512, hop_length=128, out=np.zeros((100, 10), dtype=complex))


def test_stft_bad_prealloc_dtype():
    y = np.zeros(22050)
    D = librosa.stft(y)

    Dbad = np.zeros(D.shape, dtype=np.float32)
    with pytest.raises(librosa.ParameterTypeError):
        librosa.stft(y, out=Dbad)


def test_istft_bad_prealloc_shape():
    D = np.zeros((1025, 5), dtype=np.complex64)
    with pytest.raises(librosa.ParameterShapeError):
        librosa.istft(D, out=np.zeros(100))


def test_f0_harmonics_static():

    freqs = np.arange(8)

    data = np.multiply.outer(freqs, np.arange(2, 5))
    # array([[ 0,  0,  0],
    #        [ 2,  3,  4],
    #        [ 4,  6,  8],
    #        [ 6,  9, 12],
    #        [ 8, 12, 16],
    #        [10, 15, 20],
    #        [12, 18, 24],
    #        [14, 21, 28]])

    f0 = np.array([1, 2, 0])
    harmonics = [0.5, 1, 3]

    yh = librosa.f0_harmonics(data, f0=f0, freqs=freqs, harmonics=harmonics)

    assert yh.shape[0] == len(harmonics)
    assert yh.shape[1:] == data.shape[1:]

    # The 1 here comes from linear interpolation of the 0.5 subharmonic
    # All else are data[1,2,3]
    assert np.allclose(yh[:, 0], [1, 2, 6])
    # Values here come from f0 = 2
    assert np.allclose(yh[:, 1], [3, 6, 18])
    # Last frame has f0 = 0, so all harmonics will evaluate to 0
    assert np.allclose(yh[:, 2], [0, 0, 0])


def test_f0_harmonics_dynamic():

    # Cook up a dynamic frequency grid
    freqs = np.add.outer(np.arange(8), np.arange(3))
    # array([[0, 1, 2],
    #        [1, 2, 3],
    #        [2, 3, 4],
    #        [3, 4, 5],
    #        [4, 5, 6],
    #        [5, 6, 7],
    #        [6, 7, 8],
    #        [7, 8, 9]])

    # Broadcast multiply to make some measurements
    data = freqs * np.arange(2, 5)
    # array([[ 0,  3,  8],
    #        [ 2,  6, 12],
    #        [ 4,  9, 16],
    #        [ 6, 12, 20],
    #        [ 8, 15, 24],
    #        [10, 18, 28],
    #        [12, 21, 32],
    #        [14, 24, 36]])

    # f0 at each frame
    f0 = np.array([2, 4, 5])

    # Harmonics
    harmonics = [0.5, 1, 2]

    # Interpolate
    yh = librosa.f0_harmonics(data, f0=f0, freqs=freqs, harmonics=harmonics)

    assert yh.shape[0] == len(harmonics)
    assert yh.shape[1:] == data.shape[1:]

    # f0 in frame 0 = 2, f0 * h => [1, 2, 4]
    # data[f0 * h] = [2, 4, 8]
    assert np.allclose(yh[:, 0], [2, 4, 8])
    # f0 in frame 1 = 4, f0 * h => [2, 4, 8]
    # data[f0 * h] = [6, 12, 24]
    assert np.allclose(yh[:, 1], [6, 12, 24])
    # f0 in frame 2 = 5, f0 * h = [2.5, 5, 10]
    # interpolation happens here
    # last frequency falls off the edge of the frequency grid, filled as 0
    assert np.allclose(yh[:, 2], [10, 20, 0])


def test_f0_harmonics_1d_nonunique():
    freqs = np.arange(-8, 8) ** 2
    data = np.multiply.outer(freqs, np.arange(5))

    h = [1, 2, 3]
    f0 = np.ones(data.shape[-1])
    with pytest.warns(UserWarning):
        librosa.f0_harmonics(data, freqs=freqs, harmonics=h, f0=f0)


def test_f0_harmonics_2d_nonunique():
    freqs = np.add.outer(np.arange(-8, 8) ** 2, np.arange(5))

    data = freqs * np.arange(5)

    h = [1, 2, 3]
    f0 = np.ones(data.shape[-1])
    with pytest.warns(UserWarning):
        librosa.f0_harmonics(data, freqs=freqs, harmonics=h, f0=f0)


def test_f0_harmonics_incompat():

    # Freq axis does not match data shape
    freqs = np.arange(5)
    data = np.zeros((6, 7))
    f0 = np.arange(7)
    harmonics = np.arange(1, 3)

    with pytest.raises(librosa.ParameterShapeError):
        librosa.f0_harmonics(data, freqs=freqs, harmonics=harmonics, f0=f0)


@pytest.mark.parametrize("rate", [0.5, 1, 3])
def test_phase_vocoder_fixed_rate(rate, rng):
    # Make a random complex spectrogram
    D = rng.standard_normal(size=(257, 12)) + 1j * rng.standard_normal(size=(257, 12))
    D_stretch = librosa.phase_vocoder(D, rate=rate)

    # Check that the output has the correct shape
    assert D_stretch.shape == (D.shape[0], int(np.ceil(D.shape[1] / rate)))

    # Check that D interpolates the values properly
    if rate >= 1:
        assert np.allclose(np.abs(D[:, ::rate]), np.abs(D_stretch))
    else:
        assert np.allclose(np.abs(D), np.abs(D_stretch[:, :: int(1 / rate)]))


def test_phase_vocoder_variable_rate(rng):
    # Make a random complex spectrogram
    D = rng.standard_normal(size=(257, 12)) + 1j * rng.standard_normal(size=(257, 12))

    rate = 0.5

    # We'll make constant rate vector, but it won't cover the whole input duration
    # This is enough to verify the precomputed t_out code path
    t_out = np.arange(0, D.shape[1] - 2, rate)

    D_stretch = librosa.phase_vocoder(D, t_out=t_out)

    assert D_stretch.shape == (D.shape[0], len(t_out))
    assert np.allclose(np.abs(D[:, :-2]), np.abs(D_stretch[:, :: int(1 / rate)]))


def test_phase_vocoder_bad_inputs():
    D = np.zeros((257, 12), dtype=np.complex64)

    # Can only specify one of rate or t_out
    with pytest.raises(librosa.ParameterValueError):
        librosa.phase_vocoder(D, rate=1.0, t_out=np.arange(6))


def test_phase_vocoder_bad_t_out():
    D = np.zeros((257, 12), dtype=np.complex64)

    t_out = np.arange(14)
    with pytest.raises(librosa.ParameterValueError):
        librosa.phase_vocoder(D, t_out=t_out)


def test_phase_vocoder_nonmonotone():
    D = np.zeros((257, 12), dtype=np.complex64)

    t_out = np.array([1, 0, 1, 2, 3])

    with pytest.warns(UserWarning, match="t_out is not monotonic"):
        librosa.phase_vocoder(D, t_out=t_out)


@pytest.mark.parametrize("rate", [0, -1])
def test_phase_vocoder_negative_rate(rate):

    D = np.zeros((3, 2), dtype=np.complex64)
    with pytest.raises(librosa.ParameterValueError):
        librosa.phase_vocoder(D, rate=rate)


def test_stft_bad_pad_mode():
    with pytest.raises(librosa.ParameterValueError, match=r"is not supported by librosa\.stft"):
        librosa.stft(np.zeros(22050), pad_mode="wrap")  # type: ignore[call-overload]


def test_power_to_db_librosa_error_in_ref():
    x = np.ones((10, 10))

    def my_ref(z, axis=None, keepdims=True):  # noqa: ARG001
        raise librosa.ParameterTypeError("custom type error")

    with pytest.raises(librosa.ParameterTypeError, match="custom type error"):
        librosa.power_to_db(x, ref=my_ref)


def test_amplitude_to_db_librosa_error_in_ref():
    x = np.ones((10, 10))

    def my_ref(z, axis=None, keepdims=True):  # noqa: ARG001
        raise librosa.ParameterTypeError("custom type error")

    with pytest.raises(librosa.ParameterTypeError, match="custom type error"):
        librosa.amplitude_to_db(x, ref=my_ref)


def test_fmt_redundant_samples(monkeypatch):
    y = np.arange(10, dtype=float)
    monkeypatch.setattr(np, "unique", lambda _arr: np.array([0.0]))
    with pytest.raises(librosa.ParameterValueError, match="Redundant sample positions"):
        librosa.fmt(y)


def test_spectrogram_no_y():
    from librosa.core.spectrum import _spectrogram

    with pytest.raises(librosa.ParameterValueError, match="Input signal must be provided"):
        _spectrogram(y=None, S=None, n_fft=2048)


@pytest.mark.parametrize("order", [0, -1, 1.5, "invalid"])
def test_lpc_bad_order(y_chirp_lpc, order):
    with pytest.raises(librosa.ParameterValueError, match="must be an integer > 0"):
        librosa.lpc(y_chirp_lpc, order=order)


@pytest.mark.parametrize("order", [1, 2, 5])
def test_lpc_order_too_long(order):
    with pytest.raises(librosa.ParameterValueError, match="must be less than the number of samples"):
        librosa.lpc(np.zeros(order, dtype=np.float32), order=order)


@pytest.mark.parametrize("axis", [0, -1])
def test_lpc_order_too_long_multi(axis):
    with pytest.raises(librosa.ParameterValueError, match="must be less than the number of samples"):
        librosa.lpc(np.zeros((2, 4), dtype=np.float32), order=4, axis=axis)


def test_lpc_order_max(y_chirp_lpc):
    y = y_chirp_lpc[:64]
    a = librosa.lpc(y, order=len(y) - 1)
    assert a.shape == (len(y),)
    assert np.all(np.isfinite(a))


def test_piptrack_missing_fmin_fmax():
    y = np.zeros(22050)
    with pytest.raises(librosa.ParameterValueError, match='both "fmin" and "fmax" must be provided'):
        librosa.piptrack(y=y, fmin=None, fmax=4000)  # type: ignore[call-overload]
    with pytest.raises(librosa.ParameterValueError, match='both "fmin" and "fmax" must be provided'):
        librosa.piptrack(y=y, fmin=150, fmax=None)  # type: ignore[call-overload]


def test_f0_harmonics_bad_freqs_shape():
    x = np.ones((8, 10))
    f0 = np.ones(10)
    harmonics = np.array([1, 2])
    bad_freqs = np.ones((5, 5))
    with pytest.raises(librosa.ParameterShapeError, match=r"freqs\.shape="):
        librosa.f0_harmonics(x, f0=f0, harmonics=harmonics, freqs=bad_freqs)


def test_harmonic_and_salience_dtype_preservation():
    sr = 22050
    y32 = np.sin(2 * np.pi * 440 * np.arange(sr // 4) / sr).astype(np.float32)
    S32 = np.abs(librosa.stft(y32, n_fft=512))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=512)
    f0 = np.full(S32.shape[1], 220.0, dtype=np.float32)

    for dtype, expected in (
        (np.float32, np.float32),
        (np.float64, np.float64),
        (np.complex64, np.complex64),
        (np.int32, np.float64),
    ):
        arr = S32.astype(dtype)
        assert librosa.interp_harmonics(arr, freqs=freqs, harmonics=[1, 2]).dtype == expected
        assert librosa.f0_harmonics(arr, f0=f0, freqs=freqs, harmonics=[1, 2]).dtype == expected
        with warnings.catch_warnings():
            warnings.simplefilter("error", np.exceptions.ComplexWarning)
            assert librosa.salience(arr, freqs=freqs, harmonics=[1, 2], filter_peaks=True).dtype == expected
            assert librosa.salience(arr, freqs=freqs, harmonics=[1, 2], filter_peaks=False).dtype == expected

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        sal_idx_nan = librosa.salience(S32, freqs=freqs, harmonics=[1, 2], aggregate=np.argmax, filter_peaks=True)
        assert sal_idx_nan.dtype == np.float64
        assert np.isnan(sal_idx_nan).any()
        sal_idx_zero = librosa.salience(
            S32, freqs=freqs, harmonics=[1, 2], aggregate=np.argmax, filter_peaks=True, fill_value=0
        )
        assert np.issubdtype(sal_idx_zero.dtype, np.integer)


def test_core_phase3_return_types():
    sr = 22050
    y32 = np.sin(2 * np.pi * 440 * np.arange(sr // 2) / sr).astype(np.float32)
    y64 = y32.astype(np.float64)
    y16 = y32.astype(np.float16)

    # audio.py: load & loadx
    fname = os.path.join("tests", "test_audio.ogg")
    yl_def, sr_def = librosa.load(fname, duration=0.1)
    yl_64, _ = librosa.load(fname, duration=0.1, dtype=np.float64)
    yl_str, _ = librosa.load(fname, duration=0.1, dtype="float64")
    assert_type(yl_def, npt.NDArray[np.float32])
    assert_type(yl_64, npt.NDArray[np.float64])
    assert_type(yl_str, np.ndarray)
    assert_type(sr_def, int | float)
    assert yl_def.dtype == np.float32
    assert yl_64.dtype == np.float64
    assert yl_str.dtype == np.float64

    ylx_def, _ = librosa.loadx("trumpet", duration=0.1)
    ylx_64, _ = librosa.loadx("trumpet", duration=0.1, dtype=np.float64)
    ylx_str, _ = librosa.loadx("trumpet", duration=0.1, dtype="float64")
    d_bool = {"hq": False}
    ylx_kw, _ = librosa.loadx("trumpet", duration=0.1, **d_bool)
    assert_type(ylx_def, npt.NDArray[np.float32])
    assert_type(ylx_64, npt.NDArray[np.float64])
    assert_type(ylx_str, np.ndarray)
    assert_type(ylx_kw, np.ndarray)
    assert ylx_def.dtype == np.float32
    assert ylx_64.dtype == np.float64
    assert ylx_kw.dtype == np.float32

    # audio.py: channel combiners
    y_st32 = np.stack([y32, y32])
    out64 = np.empty_like(y64)
    out64_2 = np.empty((2, len(y64)), dtype=np.float64)
    mono_32 = librosa.to_mono(y_st32)
    mono_mix = librosa.to_mono(y32, y64)
    mono_out = librosa.to_mono(y_st32, out=out64)
    assert_type(mono_32, npt.NDArray[np.float32])
    assert_type(mono_mix, np.ndarray)
    assert_type(mono_out, npt.NDArray[np.float64])
    assert mono_32.dtype == np.float32
    assert mono_mix.dtype == np.float64
    assert mono_out.dtype == np.float64

    st_l = librosa.to_stereo(left=y32, right=None)
    st_r = librosa.to_stereo(left=None, right=y64)
    st_32 = librosa.to_stereo(left=y32, right=y32)
    st_64 = librosa.to_stereo(left=y64, right=y64)
    st_mix = librosa.to_stereo(left=y32, right=y64)
    st_out = librosa.to_stereo(left=y32, right=y32, out=out64_2)
    assert_type(st_l, npt.NDArray[np.float32])
    assert_type(st_r, npt.NDArray[np.float64])
    assert_type(st_32, npt.NDArray[np.float32])
    assert_type(st_64, npt.NDArray[np.float64])
    assert_type(st_mix, np.ndarray)
    assert_type(st_out, npt.NDArray[np.float64])
    assert st_l.dtype == np.float32
    assert st_r.dtype == np.float64
    assert st_32.dtype == np.float32
    assert st_mix.dtype == np.float64
    assert st_out.dtype == np.float64

    mt_32 = librosa.to_multi(y32)
    mt_mix = librosa.to_multi(y32, y64)
    mt_out = librosa.to_multi(y32, y32, out=out64_2)
    assert_type(mt_32, npt.NDArray[np.float32])
    assert_type(mt_mix, np.ndarray)
    assert_type(mt_out, npt.NDArray[np.float64])
    assert mt_32.dtype == np.float32
    assert mt_out.dtype == np.float64

    # audio.py: resample, autocorrelate, lpc, envelope, mu_compress, mu_expand
    rs32 = librosa.resample(y32, orig_sr=sr, target_sr=16000)
    assert_type(rs32, npt.NDArray[np.float32])
    assert rs32.dtype == np.float32

    ac32 = librosa.autocorrelate(y32[:64])
    ac_c64 = librosa.autocorrelate(np.ones(16, dtype=np.complex64))
    ac_i32 = librosa.autocorrelate(np.array([1, 2, 3, 4], dtype=np.int32))
    ac_16 = librosa.autocorrelate(y16[:64])
    assert_type(ac32, npt.NDArray[np.float32])
    assert_type(ac_c64, npt.NDArray[np.complex64])
    assert_type(ac_i32, npt.NDArray[np.float64])
    assert_type(ac_16, npt.NDArray[np.float32])
    assert ac32.dtype == np.float32
    assert ac_c64.dtype == np.complex64
    assert ac_i32.dtype == np.float64
    assert ac_16.dtype == np.float32

    lpc32 = librosa.lpc(y32[:256], order=4)
    assert_type(lpc32, npt.NDArray[np.float32])
    assert lpc32.dtype == np.float32

    env32 = librosa.envelope(y32)
    assert_type(env32, npt.NDArray[np.float32])
    assert env32.dtype == np.float32

    mc_q = librosa.mu_compress(y32, quantize=True)
    mc_nq = librosa.mu_compress(y32, quantize=False)
    dyn_q: bool = True
    mc_dyn = librosa.mu_compress(y32, quantize=dyn_q)
    mc_s_q = librosa.mu_compress(0.5, quantize=True)
    mc_s_nq = librosa.mu_compress(0.5, quantize=False)
    assert_type(mc_q, npt.NDArray[np.int_])
    assert_type(mc_nq, npt.NDArray[np.float32])
    assert_type(mc_dyn, npt.NDArray[np.float32] | npt.NDArray[np.int_])
    assert_type(mc_s_q, np.int_)
    assert_type(mc_s_nq, np.float64)
    assert mc_q.dtype == np.int_
    assert mc_nq.dtype == np.float32

    me32 = librosa.mu_expand(np.array([0.5, -0.5], dtype=np.float32), quantize=False)
    me_i32 = librosa.mu_expand(np.array([1, -1], dtype=np.int32))
    me_s32 = librosa.mu_expand(np.float32(0.5), quantize=False)
    me_si = librosa.mu_expand(1)
    assert_type(me32, npt.NDArray[np.float32])
    assert_type(me_i32, npt.NDArray[np.float64])
    assert_type(me_s32, np.float32)
    assert_type(me_si, np.float64)
    assert me32.dtype == np.float32
    assert me_i32.dtype == np.float64

    # spectrum.py
    D32 = librosa.stft(y32)
    D64 = librosa.stft(y64)
    D16 = librosa.stft(y16)
    stft_inline = librosa.stft(np.ones(2048, dtype=np.float64))
    D_128 = librosa.stft(y32, dtype=np.complex128)
    D_out = librosa.stft(y32, out=np.empty_like(D64))
    assert_type(D32, npt.NDArray[np.complex64])
    assert_type(D64, npt.NDArray[np.complex128])
    assert_type(D16, npt.NDArray[np.complex64])
    assert_type(stft_inline, npt.NDArray[np.complex128])
    assert_type(D_128, npt.NDArray[np.complex128])
    assert_type(D_out, npt.NDArray[np.complex128])
    assert D32.dtype == np.complex64
    assert D64.dtype == np.complex128
    assert D16.dtype == np.complex64
    assert stft_inline.dtype == np.complex128
    assert D_128.dtype == np.complex128

    iy32 = librosa.istft(D32)
    iy64 = librosa.istft(D64)
    iy_d64 = librosa.istft(D32, dtype=np.float64)
    iy_out = librosa.istft(D32, length=len(y32), out=np.empty_like(y64))
    assert_type(iy32, npt.NDArray[np.float32])
    assert_type(iy64, npt.NDArray[np.float64])
    assert_type(iy_d64, npt.NDArray[np.float64])
    assert_type(iy_out, npt.NDArray[np.float64])
    assert iy32.dtype == np.float32
    assert iy64.dtype == np.float64
    assert iy_d64.dtype == np.float64

    rf32, rt32, rm32 = librosa.reassigned_spectrogram(y32, sr=sr)
    _, _, rm_s64 = librosa.reassigned_spectrogram(y32, S=D64, sr=sr)
    _, _, rm_d128 = librosa.reassigned_spectrogram(y32, sr=sr, dtype=np.complex128)
    _, _, rm_sd_prec = librosa.reassigned_spectrogram(y32, S=D32, sr=sr, dtype=np.complex128)
    _, _, rm_16 = librosa.reassigned_spectrogram(y16, sr=sr)
    assert_type(rf32, npt.NDArray[np.float64])
    assert_type(rt32, npt.NDArray[np.float64])
    assert_type(rm32, npt.NDArray[np.float32])
    assert_type(rm_s64, npt.NDArray[np.float64])
    assert_type(rm_d128, np.ndarray)
    assert_type(rm_sd_prec, npt.NDArray[np.float32])
    assert_type(rm_16, npt.NDArray[np.float32])
    assert rm32.dtype == np.float32
    assert rm_s64.dtype == np.float64
    assert rm_d128.dtype == np.float64
    assert rm_sd_prec.dtype == np.float32
    assert rm_16.dtype == np.float32

    S32, P32 = librosa.magphase(D32)
    S64, P64 = librosa.magphase(D64)
    assert_type(S32, npt.NDArray[np.float32])
    assert_type(P32, npt.NDArray[np.complex64])
    assert_type(S64, npt.NDArray[np.float64])
    assert_type(P64, npt.NDArray[np.complex128])
    assert S32.dtype == np.float32
    assert P32.dtype == np.complex64

    pv32 = librosa.phase_vocoder(D32, rate=1.5)
    pv64 = librosa.phase_vocoder(D64, rate=1.5)
    assert_type(pv32, npt.NDArray[np.complex64])
    assert_type(pv64, npt.NDArray[np.complex128])
    assert pv32.dtype == np.complex64

    i32_arr = librosa.iirt(y32, sr=sr)
    assert_type(i32_arr, npt.NDArray[np.float32])
    assert i32_arr.dtype == np.float32

    pdb32 = librosa.power_to_db(S32)
    pdb64 = librosa.power_to_db(S64)
    pdb_i = librosa.power_to_db(np.array([1, 2], dtype=np.int32))
    pdb_s32 = librosa.power_to_db(np.float32(1.0))
    adb32 = librosa.amplitude_to_db(S32)
    assert_type(pdb32, npt.NDArray[np.float32])
    assert_type(pdb64, npt.NDArray[np.float64])
    assert_type(pdb_i, npt.NDArray[np.float64])
    assert_type(pdb_s32, np.float32)
    assert_type(adb32, npt.NDArray[np.float32])
    assert pdb32.dtype == np.float32
    assert pdb_i.dtype == np.float64

    dp32 = librosa.db_to_power(pdb32)
    da64 = librosa.db_to_amplitude(pdb64)
    assert_type(dp32, npt.NDArray[np.float32])
    assert_type(da64, npt.NDArray[np.float64])
    assert dp32.dtype == np.float32

    pw = librosa.perceptual_weighting(S32, librosa.fft_frequencies(sr=sr, dtype=np.float32))
    fm = librosa.fmt(y32[:256])
    pc = librosa.pcen(S32)
    pc_z, zf = librosa.pcen(S32, return_zf=True)
    S16 = S32.astype(np.float16)
    gl32 = librosa.griffinlim(S32, n_iter=2)
    gl64 = librosa.griffinlim(S32, n_iter=2, dtype=np.float64)
    gl16 = librosa.griffinlim(S16, n_iter=2)
    spec_s, spec_nfft = librosa.core.spectrum._spectrogram(y=y32, S=D64)
    spec_y, _ = librosa.core.spectrum._spectrogram(y=y32)
    spec_16, _ = librosa.core.spectrum._spectrogram(y=y16)
    assert_type(pw, npt.NDArray[np.float64])
    assert_type(fm, npt.NDArray[np.complex128])
    assert_type(pc, npt.NDArray[np.float32])
    assert_type(pc_z, npt.NDArray[np.float32])
    assert_type(zf, npt.NDArray[np.float32])
    assert_type(gl32, npt.NDArray[np.float32])
    assert_type(gl64, npt.NDArray[np.float64])
    assert_type(gl16, npt.NDArray[np.float32])
    assert_type(spec_s, np.ndarray)
    assert_type(spec_nfft, int)
    assert_type(spec_y, np.ndarray)
    assert_type(spec_16, np.ndarray)
    assert pw.dtype == np.float64
    assert fm.dtype == np.complex128
    assert pc.dtype == np.float32
    assert gl32.dtype == np.float32
    assert gl64.dtype == np.float64
    assert gl16.dtype == np.float32
    assert spec_16.dtype == np.float32

    # pitch.py
    p32, m32 = librosa.piptrack(S=S32, sr=sr)
    p64, m64 = librosa.piptrack(y=y32, S=S64, sr=sr)
    py32, my32 = librosa.piptrack(y=y32, sr=sr)
    py16, my16 = librosa.piptrack(y=y16, sr=sr)
    yn = librosa.yin(y32, fmin=80, fmax=800, sr=sr)
    f0, voiced, prob = librosa.pyin(y32, fmin=80, fmax=800, sr=sr)
    assert_type(p32, npt.NDArray[np.float32])
    assert_type(m32, npt.NDArray[np.float32])
    assert_type(p64, npt.NDArray[np.float64])
    assert_type(m64, npt.NDArray[np.float64])
    assert_type(py32, npt.NDArray[np.float32])
    assert_type(my32, npt.NDArray[np.float32])
    assert_type(py16, npt.NDArray[np.float32])
    assert_type(my16, npt.NDArray[np.float32])
    assert_type(yn, npt.NDArray[np.float64])
    assert_type(f0, npt.NDArray[np.float64])
    assert_type(voiced, npt.NDArray[np.bool])
    assert_type(prob, npt.NDArray[np.float64])
    assert p32.dtype == np.float32
    assert p64.dtype == np.float64
    assert py16.dtype == np.float32
    assert my16.dtype == np.float32
    assert yn.dtype == np.float64
    assert f0.dtype == np.float64
    assert voiced.dtype == np.bool_

    # Negative checks
    bad_y: npt.NDArray[np.float64] = yl_def  # type: ignore[assignment]
    bad_stft: npt.NDArray[np.complex128] = D32  # type: ignore[assignment]
    bad_istft: npt.NDArray[np.float64] = iy32  # type: ignore[assignment]
    bad_pip: npt.NDArray[np.float64] = p32  # type: ignore[assignment]
    assert bad_y.dtype == np.float32
    assert bad_stft.dtype == np.complex64
    assert bad_istft.dtype == np.float32
    assert bad_pip.dtype == np.float32


def test_core_phase4_return_types():
    sr = 22050
    y32 = np.sin(2 * np.pi * 440 * np.arange(sr // 4) / sr).astype(np.float32)
    D32 = librosa.stft(y32, n_fft=512)
    S32, _ = librosa.magphase(D32)
    S64 = S32.astype(np.float64)
    D64 = librosa.stft(y32.astype(np.float64), n_fft=512)
    freqs32 = librosa.fft_frequencies(sr=sr, n_fft=512).astype(np.float32)
    freqs64 = librosa.fft_frequencies(sr=sr, n_fft=512)
    f0_32 = np.full(S32.shape[1], 220.0, dtype=np.float32)
    arr_any: np.ndarray = S32

    sal_def = librosa.salience(S32, freqs=freqs32, harmonics=[1, 2])
    sal_nfp = librosa.salience(S32, freqs=freqs32, harmonics=[1, 2], filter_peaks=False)
    sal_c64 = librosa.salience(D32, freqs=freqs32, harmonics=[1, 2], filter_peaks=False)
    sal_cust = librosa.salience(
        S32,
        freqs=freqs32,
        harmonics=np.array([1.0, 2.0], dtype=np.float32),
        filter_peaks=False,
        aggregate=np.max,
    )
    assert_type(sal_def, npt.NDArray[np.float32])
    assert_type(sal_nfp, npt.NDArray[np.float32])
    assert_type(sal_c64, npt.NDArray[np.complex64])
    assert_type(sal_cust, np.ndarray)
    assert sal_def.dtype == np.float32
    assert sal_nfp.dtype == np.float32
    assert sal_c64.dtype == np.complex64
    assert sal_cust.dtype == np.float32

    ih32 = librosa.interp_harmonics(S32, freqs=freqs32, harmonics=[1, 2])
    ih64 = librosa.interp_harmonics(S64, freqs=freqs64, harmonics=[1, 2])
    ih_c128 = librosa.interp_harmonics(D64, freqs=freqs64, harmonics=[1, 2])
    ih_any = librosa.interp_harmonics(arr_any, freqs=freqs32, harmonics=[1, 2])
    assert_type(ih32, npt.NDArray[np.float32])
    assert_type(ih64, npt.NDArray[np.float64])
    assert_type(ih_c128, npt.NDArray[np.complex128])
    ih_any_chk: np.ndarray = ih_any
    assert ih_any_chk.dtype == np.float32
    assert ih32.dtype == np.float32
    assert ih64.dtype == np.float64
    assert ih_c128.dtype == np.complex128

    fh32 = librosa.f0_harmonics(S32, f0=f0_32, freqs=freqs32, harmonics=[1, 2])
    fh64 = librosa.f0_harmonics(S64, f0=f0_32, freqs=freqs64, harmonics=[1, 2])
    fh_c128 = librosa.f0_harmonics(D64, f0=f0_32, freqs=freqs64, harmonics=[1, 2])
    assert_type(fh32, npt.NDArray[np.float32])
    assert_type(fh64, npt.NDArray[np.float64])
    assert_type(fh_c128, npt.NDArray[np.complex128])
    assert fh64.dtype == np.float64
    assert fh_c128.dtype == np.complex128

    bad_ih: npt.NDArray[np.float32] = ih64  # type: ignore[assignment]
    assert bad_ih.dtype == np.float64
