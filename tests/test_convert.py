#!/usr/bin/env python
# CREATED:2015-02-14 19:13:49 by Brian McFee <brian.mcfee@nyu.edu>
"""Unit tests for time and frequency conversion"""

import contextlib
import os

with contextlib.suppress(KeyError):
    os.environ.pop("LIBROSA_CACHE_DIR")

import warnings
from typing import assert_type

import numpy as np
import numpy.typing as npt
import pytest

import librosa


@pytest.mark.parametrize("frames", [100, np.arange(10.0), np.ones((3, 3))], ids=["0d", "1d", "2d"])
@pytest.mark.parametrize("hop_length", [512, 1024])
@pytest.mark.parametrize("n_fft", [None, 1024])
def test_frames_to_samples(frames, hop_length, n_fft):

    samples = librosa.frames_to_samples(frames, hop_length=hop_length, n_fft=n_fft)
    frames = np.asanyarray(frames)
    assert frames.shape == samples.shape
    assert frames.ndim == samples.ndim
    if n_fft is None:
        assert np.allclose(samples, frames * hop_length)
    else:
        assert np.allclose((samples - n_fft // 2) // hop_length, frames)


@pytest.mark.parametrize(
    "samples",
    [1024 * 100, 1024 * np.arange(10.0), 1024 * np.ones((3, 3))],
    ids=["0d", "1d", "2d"],
)
@pytest.mark.parametrize("hop_length", [512, 1024])
@pytest.mark.parametrize("n_fft", [None, 1024])
def test_samples_to_frames(samples, hop_length, n_fft):

    frames = librosa.samples_to_frames(samples, hop_length=hop_length, n_fft=n_fft)
    samples = np.asanyarray(samples)
    assert frames.shape == samples.shape
    assert frames.ndim == samples.ndim
    if n_fft is None:
        assert np.allclose(samples, frames * hop_length)
    else:
        assert np.allclose((samples - n_fft // 2) // hop_length, frames)


@pytest.mark.parametrize("sr", [22050, 44100])
@pytest.mark.parametrize("hop_length", [256, 512])
@pytest.mark.parametrize("n_fft", [None, 2048])
def test_frames_to_time(sr, hop_length, n_fft):

    # Generate frames at times 0s, 1s, 2s
    frames = np.arange(3) * sr // hop_length

    if n_fft:
        frames -= n_fft // (2 * hop_length)

    times = librosa.frames_to_time(frames, sr=sr, hop_length=hop_length, n_fft=n_fft)

    # we need to be within one frame
    assert np.all(np.abs(times - np.asarray([0, 1, 2])) * sr < hop_length)


@pytest.mark.parametrize("sr", [22050, 44100])
def test_time_to_samples(sr):

    assert np.allclose(librosa.time_to_samples([0, 1, 2], sr=sr), [0, sr, 2 * sr])


@pytest.mark.parametrize("sr", [22050, 44100])
def test_samples_to_time(sr):

    assert np.allclose(librosa.samples_to_time([0, sr, 2 * sr], sr=sr), [0, 1, 2])


@pytest.mark.parametrize("sr", [22050, 44100])
@pytest.mark.parametrize("hop_length", [256, 512])
@pytest.mark.parametrize("n_fft", [None, 2048])
def test_time_to_frames(sr, hop_length, n_fft):

    # Generate frames at times 0s, 1s, 2s
    times = np.arange(3)

    frames = librosa.time_to_frames(times, sr=sr, hop_length=hop_length, n_fft=n_fft)

    if n_fft:
        frames -= n_fft // (2 * hop_length)

    # we need to be within one frame
    assert np.all(np.abs(times - np.asarray([0, 1, 2])) * sr < hop_length)


@pytest.mark.parametrize("tuning", [0.0, -0.2, 0.1])
@pytest.mark.parametrize("bins_per_octave", [12, 24, 36])
def test_octs_to_hz(tuning, bins_per_octave):
    freq = np.asarray([55, 110, 220, 440]) * (2.0 ** (tuning / bins_per_octave))
    freq_out = librosa.octs_to_hz([1, 2, 3, 4], tuning=tuning, bins_per_octave=bins_per_octave)

    assert np.allclose(freq, freq_out)


@pytest.mark.parametrize("tuning", [0.0, -0.2, 0.1])
@pytest.mark.parametrize("bins_per_octave", [12, 24, 36])
def test_hz_to_octs(tuning, bins_per_octave):
    freq = np.asarray([55, 110, 220, 440]) * (2.0 ** (tuning / bins_per_octave))
    octs = [1, 2, 3, 4]
    oct_out = librosa.hz_to_octs(freq, tuning=tuning, bins_per_octave=bins_per_octave)

    assert np.allclose(octs, oct_out)


@pytest.mark.parametrize(
    "A4,bins_per_octave,tuning",
    [
        (440.0, 12, 0.0),
        ([440.0, 444.0], 24, [0.0, 0.31335]),
        ([432.0], 12, [-0.317667]),
        (432.0, 36, -0.953),
    ],
)
def test_A4_to_tuning(A4, bins_per_octave, tuning):
    tuning_out = librosa.A4_to_tuning(A4=A4, bins_per_octave=bins_per_octave)
    assert np.allclose(np.asarray(tuning), tuning_out)


@pytest.mark.parametrize(
    "tuning,bins_per_octave,A4",
    [
        (0.0, 12, 440.0),
        ([-0.2], 24, [437.466]),
        ([0.1, 0.9], 36, [440.848, 447.691]),
        (0.0, 24, 440.0),
    ],
)
def test_tuning_to_A4(tuning, bins_per_octave, A4):
    A4_out = librosa.tuning_to_A4(tuning=tuning, bins_per_octave=bins_per_octave)
    assert np.allclose(np.asarray(A4), A4_out)


@pytest.mark.parametrize(
    "tuning,octave",
    [
        (None, None),
        (None, 1),
        (None, 2),
        (None, 3),
        (-25, 1),
        (-25, 2),
        (-25, 3),
        (0, 1),
        (0, 2),
        (0, 3),
    ],
)
@pytest.mark.parametrize("accidental", ["", "#", "b", "!"])
@pytest.mark.parametrize("round_midi", [False, True])
def test_note_to_midi(tuning, accidental, octave, round_midi: bool):

    note = f"C{accidental:s}"

    if octave is not None:
        note = f"{note:s}{octave:d}"
    else:
        octave = 0

    if tuning is not None:
        note = f"{note:s}{tuning:+d}"
    else:
        tuning = 0

    midi_true = 12 * (octave + 1) + tuning * 0.01

    if accidental == "#":
        midi_true += 1
    elif accidental in list("b!"):
        midi_true -= 1

    midi = librosa.note_to_midi(note, round_midi=round_midi)
    if round_midi:
        midi_true = np.round(midi_true)
    assert midi == midi_true

    midi = librosa.note_to_midi([note], round_midi=round_midi)
    assert midi[0] == midi_true


def test_note_to_midi_badnote():
    with pytest.raises(librosa.ParameterValueError):
        librosa.note_to_midi("does not pass")


@pytest.mark.parametrize(
    "tuning,octave",
    [
        (None, None),
        (None, 1),
        (None, 2),
        (None, 3),
        (-25, 1),
        (-25, 2),
        (-25, 3),
        (0, 1),
        (0, 2),
        (0, 3),
    ],
)
@pytest.mark.parametrize("accidental", ["", "#", "b", "!"])
@pytest.mark.parametrize("round_midi", [False, True])
def test_note_to_hz(tuning, octave, accidental, round_midi: bool):

    note = f"A{accidental:s}"

    if octave is not None:
        note = f"{note:s}{octave:d}"
    else:
        octave = 0

    if tuning is not None:
        note = f"{note:s}{tuning:+d}"
    else:
        tuning = 0

    if round_midi:
        tuning = np.around(tuning, -2)

    hz_true = 440.0 * (2.0 ** (tuning * 0.01 / 12)) * (2.0 ** (octave - 4))

    if accidental == "#":
        hz_true *= 2.0 ** (1.0 / 12)
    elif accidental in list("b!"):
        hz_true /= 2.0 ** (1.0 / 12)

    hz = librosa.note_to_hz(note, round_midi=round_midi)
    assert np.allclose(hz, hz_true)

    hz = librosa.note_to_hz([note], round_midi=round_midi)
    assert np.allclose(hz[0], hz_true)


def test_note_to_hz_badnote():
    with pytest.raises(librosa.ParameterValueError):
        librosa.note_to_hz("does not pass")


def test_note_to_hz_default():
    hz = librosa.note_to_hz("C2-30", round_midi=False)
    assert np.isclose(hz, librosa.note_to_hz("C2-30"))


@pytest.mark.parametrize(
    "midi_num,note,octave,cents",
    [
        (24.25, "C", False, False),
        (24.25, "C1", True, False),
        (24.25, "C1+25", True, True),
        ([24.25], ["C"], False, False),
    ],
)
def test_midi_to_note(midi_num, note, octave, cents):

    note_out = librosa.midi_to_note(midi_num, octave=octave, cents=cents)
    assert note_out == note


def test_midi_to_note_cents_nooctave():
    with pytest.raises(librosa.ParameterValueError):
        librosa.midi_to_note(24.25, octave=False, cents=True)


def test_midi_to_hz():

    assert np.allclose(librosa.midi_to_hz([33, 45, 57, 69]), [55, 110, 220, 440])


def test_hz_to_midi():
    assert np.allclose(librosa.hz_to_midi(55), 33)
    assert np.allclose(librosa.hz_to_midi([55, 110, 220, 440]), [33, 45, 57, 69])


@pytest.mark.parametrize(
    "hz,note,octave,cents",
    [
        (440, "A", False, False),
        (440, "A4", True, False),
        (440, "A4+0", True, True),
        ([440, 880], ["A4+0", "A5+0"], True, True),
    ],
)
def test_hz_to_note(hz, note, octave, cents):
    note_out = librosa.hz_to_note(hz, octave=octave, cents=cents)
    if np.isscalar(hz):
        assert note_out == note
    else:
        assert np.all(note_out == note)


def test_hz_to_note_cents_nooctave():
    with pytest.raises(librosa.ParameterValueError):
        librosa.hz_to_note(440, octave=False, cents=True)


@pytest.mark.parametrize("sr", [8000, 22050])
@pytest.mark.parametrize("n_fft", [1024, 2048])
def test_fft_frequencies(sr, n_fft):
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    # DC
    assert freqs[0] == 0

    # Nyquist, positive here for more convenient display purposes
    assert freqs[-1] == sr / 2.0

    # Ensure that the frequencies increase linearly
    dels = np.diff(freqs)
    assert np.allclose(dels, dels[0])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "constructor",
    [
        lambda dtype: librosa.fft_frequencies(sr=22050, n_fft=1024, dtype=dtype),
        lambda dtype: librosa.cqt_frequencies(24, fmin=32.7, dtype=dtype),
        lambda dtype: librosa.mel_frequencies(40, dtype=dtype),
        lambda dtype: librosa.tempo_frequencies(128, dtype=dtype),
        lambda dtype: librosa.fourier_tempo_frequencies(dtype=dtype),
    ],
)
def test_frequency_constructor_dtype(constructor, dtype):
    # The frequency-grid constructors allocate at the requested precision.
    # See https://github.com/librosa/librosa/issues/2099
    assert constructor(dtype).dtype == dtype


def test_fft_frequencies_dtype_values_unchanged():
    # The default (float64) grid must stay bit-for-bit identical to rfftfreq.
    ref = np.fft.rfftfreq(n=2048, d=1.0 / 22050)
    assert np.array_equal(librosa.fft_frequencies(sr=22050, n_fft=2048), ref)


@pytest.mark.parametrize("n_bins", [12, 24, 36])
@pytest.mark.parametrize("fmin", [440.0])
@pytest.mark.parametrize("bins_per_octave", [12, 24, 36])
@pytest.mark.parametrize("tuning", [-0.25, 0.0, 0.25])
def test_cqt_frequencies(n_bins, fmin, bins_per_octave, tuning):

    freqs = librosa.cqt_frequencies(n_bins, fmin=fmin, bins_per_octave=bins_per_octave, tuning=tuning)

    # Make sure we get the right number of bins
    assert len(freqs) == n_bins

    # And that the first bin matches fmin by tuning
    assert np.allclose(freqs[0], fmin * 2.0 ** (float(tuning) / bins_per_octave))

    # And that we have constant Q
    Q = np.diff(np.log2(freqs))
    assert np.allclose(Q, 1.0 / bins_per_octave)


@pytest.mark.parametrize("n_bins", [1, 16, 128])
@pytest.mark.parametrize("hop_length", [256, 512])
@pytest.mark.parametrize("sr", [11025, 22050])
def test_tempo_frequencies(n_bins, hop_length, sr):

    freqs = librosa.tempo_frequencies(n_bins, hop_length=hop_length, sr=sr)

    # Verify the length
    assert len(freqs) == n_bins

    # 0-bin should be infinite
    assert not np.isfinite(freqs[0])

    # remaining bins should be spaced by 1/hop_length
    if n_bins > 1:
        invdiff = (freqs[1:] ** -1) * (60.0 * sr)
        assert np.allclose(invdiff[0], hop_length)
        assert np.allclose(np.diff(invdiff), np.asarray(hop_length)), np.diff(invdiff)


@pytest.mark.parametrize("sr", [8000, 22050])
@pytest.mark.parametrize("hop_length", [256, 512])
@pytest.mark.parametrize("win_length", [192, 384])
def test_fourier_tempo_frequencies(sr, hop_length, win_length):
    freqs = librosa.fourier_tempo_frequencies(sr=sr, hop_length=hop_length, win_length=win_length)

    # DC
    assert freqs[0] == 0

    # Nyquist, positive here for more convenient display purposes
    assert freqs[-1] == sr * 60 / 2.0 / hop_length

    # Ensure that the frequencies increase linearly
    dels = np.diff(freqs)
    assert np.allclose(dels, dels[0])


@pytest.mark.parametrize("min_db", [None, -40, -80])
def test_A_weighting(min_db):

    # Check that 1KHz is around 0dB
    a_khz = librosa.A_weighting(1000.0, min_db=min_db)
    assert np.allclose(a_khz, 0, atol=1e-3)

    a_range = librosa.A_weighting(np.linspace(2e1, 2e4), min_db=min_db)
    # Check that the db cap works
    if min_db is not None:
        assert not np.any(a_range < min_db)


@pytest.mark.parametrize("min_db", [None, -40, -80])
def test_B_weighting(min_db):

    # Check that 1KHz is around 0dB
    b_khz = librosa.B_weighting(1000.0, min_db=min_db)
    assert np.allclose(b_khz, 0, atol=1e-3)

    b_range = librosa.B_weighting(np.linspace(2e1, 2e4), min_db=min_db)
    # Check that the db cap works
    if min_db is not None:
        assert not np.any(b_range < min_db)


@pytest.mark.parametrize("min_db", [None, -40, -80])
def test_C_weighting(min_db):

    # Check that 1KHz is around 0dB
    c_khz = librosa.C_weighting(1000.0, min_db=min_db)
    assert np.allclose(c_khz, 0, atol=1e-3)

    c_range = librosa.B_weighting(np.linspace(2e1, 2e4), min_db=min_db)
    # Check that the db cap works
    if min_db is not None:
        assert not np.any(c_range < min_db)


@pytest.mark.parametrize("min_db", [None, -40, -80])
def test_D_weighting(min_db):

    # Check that 1KHz is around 0dB
    d_khz = librosa.D_weighting(1000.0, min_db=min_db)
    assert np.allclose(d_khz, 0, atol=1e-3)

    d_range = librosa.D_weighting(np.linspace(2e1, 2e4), min_db=min_db)
    # Check that the db cap works
    if min_db is not None:
        assert not np.any(d_range < min_db)


@pytest.mark.parametrize("min_db", [None, -40, -80])
def test_Z_weighting(min_db):
    # Check that scalar input returns a numpy floating scalar
    z_scalar = librosa.Z_weighting(1000.0, min_db=min_db)
    assert isinstance(z_scalar, np.floating)
    assert np.allclose(z_scalar, 0, atol=1e-3)

    # Check that array input returns an ndarray
    z_range = librosa.Z_weighting(np.linspace(2e1, 2e4), min_db=min_db)
    assert isinstance(z_range, np.ndarray)
    assert np.allclose(z_range, 0, atol=1e-3)


@pytest.mark.parametrize("kind", ["A", "B", "C", "D", "Z", None])
def test_frequency_weighting(kind):
    freq = np.linspace(2e1, 2e4)
    assert np.allclose(
        librosa.frequency_weighting(freq, kind=kind),
        librosa.core.convert.WEIGHTING_FUNCTIONS[kind](freq),
        0,
        atol=1e-3,
    )


@pytest.mark.parametrize("kinds", ["AZC", ["A", "Z", "C"]])
def test_multi_frequency_weighting(kinds):
    freq = np.linspace(2e1, 2e4)
    assert np.allclose(
        librosa.multi_frequency_weighting(freq, kinds=kinds),
        np.stack(
            [
                librosa.A_weighting(freq),
                librosa.Z_weighting(freq),
                librosa.C_weighting(freq),
            ]
        ),
        0,
        atol=1e-3,
    )


def test_frequency_weighting_underflow_warning():

    # Ensure that four warnings are issued for the following call
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        librosa.multi_frequency_weighting(np.arange(3), kinds="ABCD", min_db=None)
        assert len(w) == 4
        # Ensure that all warnings are about non-finite values
        for warn in w:
            assert issubclass(warn.category, UserWarning)
            assert "non-finite" in str(warn.message)

    # Now ensure that no warnings are issued when min_db is set
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        librosa.multi_frequency_weighting(np.arange(3), kinds="ABCD", min_db=-100)
        assert len(w) == 0, "No warnings should be issued with min_db set"


def test_samples_like():

    X = np.ones((3, 4, 5))
    hop_length = 512

    for axis in (0, 1, 2, -1):
        samples = librosa.samples_like(X, hop_length=hop_length, axis=axis)

        expected_samples = np.arange(X.shape[axis]) * hop_length

        assert np.allclose(samples, expected_samples)


def test_samples_like_scalar():

    X = 7
    hop_length = 512

    samples = librosa.samples_like(X, hop_length=hop_length)

    expected_samples = np.arange(7) * hop_length

    assert np.allclose(samples, expected_samples)


def test_times_like():

    X = np.ones((3, 4, 5))
    sr = 22050
    hop_length = 512

    for axis in (0, 1, 2, -1):
        times = librosa.times_like(X, sr=sr, hop_length=hop_length, axis=axis)

        expected_times = np.arange(X.shape[axis]) * hop_length / float(sr)

        assert np.allclose(times, expected_times)


def test_times_like_scalar():

    X = 7
    sr = 22050
    hop_length = 512

    times = librosa.times_like(X, sr=sr, hop_length=hop_length)

    expected_times = np.arange(7) * hop_length / float(sr)

    assert np.allclose(times, expected_times)


@pytest.mark.parametrize("blocks", [0, 1, [10, 20]])
@pytest.mark.parametrize("block_length", [1, 4, 8])
def test_blocks_to_frames(blocks, block_length):
    frames = librosa.blocks_to_frames(blocks, block_length=block_length)

    # Check shape
    assert frames.ndim == np.asarray(blocks).ndim
    assert frames.size == np.asarray(blocks).size

    # Check values
    assert np.allclose(frames, block_length * np.asanyarray(blocks))

    # Check dtype
    assert np.issubdtype(frames.dtype, int)


@pytest.mark.parametrize("blocks", [0, 1, [10, 20]])
@pytest.mark.parametrize("block_length", [1, 4, 8])
@pytest.mark.parametrize("hop_length", [1, 512])
def test_blocks_to_samples(blocks, block_length, hop_length):
    samples = librosa.blocks_to_samples(blocks, block_length=block_length, hop_length=hop_length)

    # Check shape
    assert samples.ndim == np.asarray(blocks).ndim
    assert samples.size == np.asarray(blocks).size

    # Check values
    assert np.allclose(samples, np.asanyarray(blocks) * hop_length * block_length)

    # Check dtype
    assert np.issubdtype(samples.dtype, int)


@pytest.mark.parametrize("blocks", [0, 1, [10, 20]])
@pytest.mark.parametrize("block_length", [1, 4, 8])
@pytest.mark.parametrize("hop_length", [1, 512])
@pytest.mark.parametrize("sr", [22050, 44100])
def test_blocks_to_time(blocks, block_length, hop_length, sr):
    times = librosa.blocks_to_time(blocks, block_length=block_length, hop_length=hop_length, sr=sr)

    # Check shape
    assert times.ndim == np.asarray(blocks).ndim
    assert times.size == np.asarray(blocks).size

    # Check values
    assert np.allclose(times, np.asanyarray(blocks) * hop_length * block_length / float(sr))

    # Check dtype
    assert np.issubdtype(times.dtype, float)


@pytest.mark.parametrize("abbr", [False, True])
@pytest.mark.parametrize("octave", [False, True])
@pytest.mark.parametrize("unicode", [False, True])
@pytest.mark.parametrize("midi", [list(range(36))])
@pytest.mark.parametrize("Sa", [12])
def test_midi_to_svara_h(midi, Sa, abbr, octave, unicode):

    svara = librosa.midi_to_svara_h(midi, Sa=Sa, abbr=abbr, octave=octave, unicode=unicode)

    svara = np.asarray(svara)
    assert len(svara) == len(midi)

    if abbr:
        assert svara[Sa] == "S"
    else:
        assert svara[Sa] == "Sa"

    if not unicode:
        for s in svara:
            assert s.isascii()

    if not abbr:
        for s in svara:
            assert 0 < len(s) < 5
    else:
        for s in svara:
            assert 0 < len(s) < 3

    # Octave decorations should separate out per octave
    if octave:
        assert not np.all(svara[:12] == svara[12:24])
        assert not np.all(svara[12:24] == svara[24:])
    else:
        assert np.all(svara[:12] == svara[12:24])
        assert np.all(svara[:12] == svara[24:])


@pytest.mark.parametrize(
    "f,Sa,abbr,octave,unicode,result",
    [
        (440, 440, False, False, True, "Sa"),
        (880, 440, False, False, True, "Sa"),
        (880, 440, True, False, True, "S"),
        (880, 440, True, True, False, "S'"),
        (880, 440, True, True, True, "Ṡ"),
        (880, 440, False, True, True, "Ṡa"),
        (220, 440, False, True, True, "Ṣa"),
        (660, 440, True, True, True, "P"),
    ],
)
def test_hz_to_svara_h(f, Sa, abbr, octave, unicode, result):
    s = librosa.hz_to_svara_h(f, Sa=Sa, abbr=abbr, octave=octave, unicode=unicode)
    assert s == result


@pytest.mark.parametrize(
    "note,Sa,abbr,octave,unicode,result",
    [
        ("A4", "A4", False, False, True, "Sa"),
        ("A5", "A4", False, False, True, "Sa"),
        ("A5", "A4", True, False, True, "S"),
        ("A5", "A4", True, True, False, "S'"),
        ("A5", "A4", True, True, True, "Ṡ"),
        ("A5", "A4", False, True, True, "Ṡa"),
        ("A3", "A4", False, True, True, "Ṣa"),
        ("E5", "A4", True, True, True, "P"),
    ],
)
def test_note_to_svara_h(note, Sa, abbr, octave, unicode, result):
    s = librosa.note_to_svara_h(note, Sa=Sa, abbr=abbr, octave=octave, unicode=unicode)
    assert s == result


@pytest.mark.parametrize("abbr", [False, True])
@pytest.mark.parametrize("octave", [False, True])
@pytest.mark.parametrize("unicode", [False, True])
@pytest.mark.parametrize("midi", [list(range(36))])
@pytest.mark.parametrize("Sa", [12])
@pytest.mark.parametrize("mela", range(1, 72, 7))
def test_midi_to_svara_c(midi, Sa, mela, abbr, octave, unicode):

    svara = librosa.midi_to_svara_c(midi, Sa=Sa, mela=mela, abbr=abbr, octave=octave, unicode=unicode)

    svara = np.asarray(svara)
    assert len(svara) == len(midi)

    if abbr:
        assert svara[Sa] == "S"
    else:
        assert svara[Sa] == "Sa"

    if not unicode:
        for s in svara:
            assert s.isascii()

    if not abbr:
        for s in svara:
            # Lengths for unicode can get lengthy, eg
            # Dha2'
            assert 0 < len(s) < 6
    else:
        for s in svara:
            assert 0 < len(s) < 4

    # Octave decorations should separate out per octave
    if octave:
        assert not np.all(svara[:12] == svara[12:24])
        assert not np.all(svara[12:24] == svara[24:])
    else:
        assert np.all(svara[:12] == svara[12:24])
        assert np.all(svara[:12] == svara[24:])


@pytest.mark.parametrize(
    "freq,Sa,mela,abbr,octave,unicode,result",
    [
        (440, 440, 1, False, False, True, "Sa"),
        (466, 440, 1, False, False, True, "Ri₁"),
        (493, 440, 1, False, False, True, "Ga₁"),
        (880, 440, 1, True, False, True, "S"),
        (880, 440, 1, True, True, False, "S'"),
        (880, 440, 1, True, True, True, "Ṡ"),
        (880, 440, 1, False, True, True, "Ṡa"),
        (220, 440, 1, False, True, True, "Ṣa"),
        (740, 440, 1, True, True, True, "N₁"),
        (740, 440, 2, True, True, True, "D₂"),
    ],
)
def test_hz_to_svara_c(freq, Sa, mela, abbr, octave, unicode, result):
    s = librosa.hz_to_svara_c(freq, Sa=Sa, mela=mela, abbr=abbr, octave=octave, unicode=unicode)
    assert s == result


@pytest.mark.parametrize(
    "note,Sa,mela,abbr,octave,unicode,result",
    [
        ("C4", "C4", 1, False, False, True, "Sa"),
        ("C#4", "C4", 1, False, False, True, "Ri₁"),
        ("D4", "C4", 1, False, False, True, "Ga₁"),
        ("C5", "C4", 1, True, False, True, "S"),
        ("C5", "C4", 1, True, True, False, "S'"),
        ("C5", "C4", 1, True, True, True, "Ṡ"),
        ("C5", "C4", 1, False, True, True, "Ṡa"),
        ("C3", "C4", 1, False, True, True, "Ṣa"),
        ("A4", "C4", 1, True, True, True, "N₁"),
        ("A4", "C4", 2, True, True, True, "D₂"),
    ],
)
def test_note_to_svara_c(note, Sa, mela, abbr, octave, unicode, result):
    s = librosa.note_to_svara_c(note, Sa=Sa, mela=mela, abbr=abbr, octave=octave, unicode=unicode)
    assert s == result


@pytest.mark.parametrize("value", [np.inf, -np.inf, np.nan])
def test_midi_to_note_empty(value):
    assert librosa.midi_to_note(value) == ""


@pytest.mark.parametrize("value", [np.inf, -np.inf, np.nan])
def test_midi_to_svara_h_empty(value):
    assert librosa.midi_to_svara_h(value, Sa=60) == ""


@pytest.mark.parametrize("value", [np.inf, -np.inf, np.nan])
def test_midi_to_svara_c_empty(value):
    assert librosa.midi_to_svara_c(value, Sa=60, mela=22) == ""


def test_note_to_midi_empty():
    assert np.isnan(librosa.note_to_midi(""))


def test_blocks_to_frames_return_types():
    f_int = librosa.blocks_to_frames(5, block_length=16)
    assert_type(f_int, np.int_)
    assert isinstance(f_int, np.int_)
    assert f_int == 80

    f_i32 = librosa.blocks_to_frames(np.int32(5), block_length=16)
    assert_type(f_i32, np.int32)
    assert isinstance(f_i32, np.int32)
    assert f_i32 == 80

    f_i64 = librosa.blocks_to_frames(np.int64(5), block_length=16)
    assert_type(f_i64, np.int64)
    assert isinstance(f_i64, np.int64)

    arr32 = np.array([1, 2], dtype=np.int32)
    f_arr32 = librosa.blocks_to_frames(arr32, block_length=16)
    assert_type(f_arr32, npt.NDArray[np.int32])
    assert f_arr32.dtype == np.int32

    arr64 = np.array([1, 2], dtype=np.int64)
    f_arr64 = librosa.blocks_to_frames(arr64, block_length=16)
    assert_type(f_arr64, npt.NDArray[np.int64])
    assert f_arr64.dtype == np.int64

    f_list = librosa.blocks_to_frames([1, 2], block_length=16)
    assert_type(f_list, npt.NDArray[np.int_])
    assert f_list.dtype == np.int_

    arr_bool = np.array([True, False], dtype=np.bool)
    f_bool = librosa.blocks_to_frames(arr_bool, block_length=16)
    assert_type(f_bool, npt.NDArray[np.int_])
    assert f_bool.dtype == np.int_

    f_seq32 = librosa.blocks_to_frames([np.int32(1), np.int32(2)], block_length=16)
    assert_type(f_seq32, npt.NDArray[np.int32])
    assert f_seq32.dtype == np.int32

    f_mixed = librosa.blocks_to_frames([1, np.int32(2)], block_length=16)
    assert_type(f_mixed, np.ndarray)
    assert f_mixed.dtype == np.int_

    def _check_untyped(arr_any: np.ndarray) -> None:
        f_any: np.ndarray = librosa.blocks_to_frames(arr_any, block_length=16)
        assert f_any.dtype == arr_any.dtype

    _check_untyped(arr32)

    # Negative checks
    bad_arr: npt.NDArray[np.int64] = f_arr32  # type: ignore[assignment]
    bad_scalar: np.int64 = f_i32  # type: ignore[assignment]
    assert bad_arr.dtype == np.int32
    assert isinstance(bad_scalar, np.int32)


def test_convert_phase2_return_types():
    # 5 dtype=np.float64 frequency grid generators
    for fn, call_def, call_32, call_str in [
        (
            "fft_frequencies",
            librosa.fft_frequencies(sr=22050, n_fft=2048),
            librosa.fft_frequencies(sr=22050, n_fft=2048, dtype=np.float32),
            librosa.fft_frequencies(sr=22050, n_fft=2048, dtype="float32"),
        ),
        (
            "cqt_frequencies",
            librosa.cqt_frequencies(12, fmin=32.7),
            librosa.cqt_frequencies(12, fmin=32.7, dtype=np.float32),
            librosa.cqt_frequencies(12, fmin=32.7, dtype="float32"),
        ),
        (
            "mel_frequencies",
            librosa.mel_frequencies(n_mels=40),
            librosa.mel_frequencies(n_mels=40, dtype=np.float32),
            librosa.mel_frequencies(n_mels=40, dtype="float32"),
        ),
        (
            "tempo_frequencies",
            librosa.tempo_frequencies(100),
            librosa.tempo_frequencies(100, dtype=np.float32),
            librosa.tempo_frequencies(100, dtype="float32"),
        ),
        (
            "fourier_tempo_frequencies",
            librosa.fourier_tempo_frequencies(sr=22050),
            librosa.fourier_tempo_frequencies(sr=22050, dtype=np.float32),
            librosa.fourier_tempo_frequencies(sr=22050, dtype="float32"),
        ),
    ]:
        assert_type(call_def, npt.NDArray[np.float64])
        assert_type(call_32, npt.NDArray[np.float32])
        assert_type(call_str, np.ndarray)
        assert call_def.dtype == np.float64, fn
        assert call_32.dtype == np.float32, fn
        assert call_str.dtype == np.float32, fn

    # Explicit concrete array generators
    x32 = np.zeros((4, 10), dtype=np.float32)
    sl = librosa.samples_like(x32)
    assert_type(sl, npt.NDArray[np.int_])
    assert sl.dtype == np.int_

    tl = librosa.times_like(x32)
    assert_type(tl, npt.NDArray[np.float64])
    assert tl.dtype == np.float64

    f32 = np.array([100.0, 1000.0], dtype=np.float32)
    mw = librosa.multi_frequency_weighting(f32)
    assert_type(mw, npt.NDArray[np.float64])
    assert mw.dtype == np.float64

    # Group A: always float64
    for a_scalar, a_seq, a_arr in [
        (
            librosa.hz_to_midi(np.float32(440.0)),
            librosa.hz_to_midi([440.0, 880.0]),
            librosa.hz_to_midi(f32),
        ),
        (
            librosa.A4_to_tuning(np.float32(440.0)),
            librosa.A4_to_tuning([440.0, 442.0]),
            librosa.A4_to_tuning(f32),
        ),
        (
            librosa.A_weighting(np.float32(440.0)),
            librosa.A_weighting([440.0, 880.0]),
            librosa.A_weighting(f32),
        ),
        (
            librosa.B_weighting(np.float32(440.0)),
            librosa.B_weighting([440.0, 880.0]),
            librosa.B_weighting(f32),
        ),
        (
            librosa.C_weighting(np.float32(440.0)),
            librosa.C_weighting([440.0, 880.0]),
            librosa.C_weighting(f32),
        ),
        (
            librosa.D_weighting(np.float32(440.0)),
            librosa.D_weighting([440.0, 880.0]),
            librosa.D_weighting(f32),
        ),
        (
            librosa.Z_weighting(np.float32(440.0)),
            librosa.Z_weighting([440.0, 880.0]),
            librosa.Z_weighting(f32),
        ),
        (
            librosa.frequency_weighting(np.float32(440.0)),
            librosa.frequency_weighting([440.0, 880.0]),
            librosa.frequency_weighting(f32),
        ),
    ]:
        assert_type(a_scalar, np.float64)
        assert_type(a_seq, np.ndarray[tuple[int], np.dtype[np.float64]])
        assert_type(a_arr, npt.NDArray[np.float64])
        assert isinstance(a_scalar, np.float64)
        assert a_seq.dtype == np.float64
        assert a_arr.dtype == np.float64

    # Group B: FloatT preserved on numpy floats; Python/int/bool -> float64
    i32 = np.array([60, 72], dtype=np.int32)
    b_s_f32 = librosa.midi_to_hz(np.float32(69.0))
    assert_type(b_s_f32, np.float32)
    assert isinstance(b_s_f32, np.float32)
    assert_type(librosa.midi_to_hz(69.0), np.float64)
    assert_type(librosa.midi_to_hz(np.array([69.0], dtype=np.float32)), npt.NDArray[np.float32])
    assert_type(librosa.midi_to_hz(i32), npt.NDArray[np.float64])
    assert_type(librosa.midi_to_hz([60.0, 72.0]), np.ndarray[tuple[int], np.dtype[np.float64]])
    assert librosa.midi_to_hz(np.array([69.0], dtype=np.float32)).dtype == np.float32
    assert librosa.midi_to_hz(i32).dtype == np.float64

    assert_type(librosa.hz_to_octs(np.float32(440.0)), np.float32)
    assert_type(librosa.hz_to_octs(f32), npt.NDArray[np.float32])
    assert_type(librosa.octs_to_hz(np.float32(4.0)), np.float32)
    assert_type(librosa.octs_to_hz(np.array([4.0], dtype=np.float32)), npt.NDArray[np.float32])
    assert_type(librosa.tuning_to_A4(np.float32(0.1)), np.float32)
    assert_type(librosa.tuning_to_A4(np.array([0.1], dtype=np.float32)), npt.NDArray[np.float32])

    # Group C: hz_to_mel / mel_to_hz
    assert_type(librosa.hz_to_mel(np.float32(440.0), htk=True), np.float32)
    assert_type(librosa.hz_to_mel(np.float32(440.0), htk=False), np.floating)
    assert_type(librosa.hz_to_mel(440.0), np.float64)
    assert_type(librosa.hz_to_mel(f32), npt.NDArray[np.float32])
    assert_type(librosa.hz_to_mel(i32), npt.NDArray[np.float64])
    assert librosa.hz_to_mel(f32).dtype == np.float32
    assert librosa.hz_to_mel(f32, htk=True).dtype == np.float32

    assert_type(librosa.mel_to_hz(np.float32(10.0), htk=True), np.float32)
    assert_type(librosa.mel_to_hz(np.float32(10.0), htk=False), np.floating)
    assert_type(librosa.mel_to_hz(10.0), np.float64)
    assert_type(librosa.mel_to_hz(np.array([10.0], dtype=np.float32)), npt.NDArray[np.float32])
    assert librosa.mel_to_hz(np.array([10.0], dtype=np.float32)).dtype == np.float32

    # Negative checks
    bad_fft: npt.NDArray[np.float32] = librosa.fft_frequencies()  # type: ignore[assignment]
    bad_wt: npt.NDArray[np.float32] = librosa.A_weighting(f32)  # type: ignore[assignment]
    hz_f32 = librosa.midi_to_hz(np.array([69.0], dtype=np.float32))
    bad_hz: npt.NDArray[np.float64] = hz_f32  # type: ignore[assignment]
    assert bad_fft.dtype == np.float64
    assert bad_wt.dtype == np.float64
    assert bad_hz.dtype == np.float32
