#!/usr/bin/env python
"""Unit tests for librosa.resample_2x and kaiser2x resampling integration."""

from __future__ import annotations

import warnings
from typing import Literal

import numpy as np
import pytest
import scipy.signal

import librosa
from librosa.core import resampling

_REF_HALF_TAPS = 112
_REF_CUTOFF_TARGET_NYQ = 0.95
_REF_BETA = 16.0


def _reference_full_taps() -> np.ndarray:
    """Compute the 447-tap Kaiser anti-aliasing impulse response independently via SciPy."""
    half_len = 2 * _REF_HALF_TAPS - 1
    offsets = np.arange(-half_len, half_len + 1, dtype=np.float64)
    cutoff_in_nyq = 0.5 * _REF_CUTOFF_TARGET_NYQ
    ideal = cutoff_in_nyq * np.sinc(cutoff_in_nyq * offsets)
    win = np.asarray(scipy.signal.windows.kaiser(4 * _REF_HALF_TAPS - 1, beta=_REF_BETA), dtype=np.float64)
    full = ideal * win
    # Normalize even and odd polyphase sub-filters individually to 0.5
    odd = full[0::2]
    even = full[1::2]
    full[0::2] = odd * (0.5 / np.sum(odd))
    full[1::2] = even * (0.5 / np.sum(even))
    return full


def _reference_downsample_2x(y: np.ndarray, pad_mode: Literal["reflect", "constant"]) -> np.ndarray:
    """Direct full-rate FIR + decimate-by-2 reference matching 2x downsampling."""
    h = _reference_full_taps()
    half_len = len(h) // 2
    n = y.shape[-1]
    if n == 0:
        return np.empty_like(y)
    y64 = np.asarray(y, dtype=np.float64)
    if n == 1:
        if pad_mode == "reflect":
            return y.copy()
        return np.asarray(h[half_len] * y64, dtype=y.dtype)

    y_pad = np.pad(y64, half_len, mode=pad_mode)
    y_filt = np.convolve(y_pad, h, mode="valid")
    return y_filt[0::2].astype(y.dtype)


def _reference_upsample_2x(y: np.ndarray, pad_mode: Literal["reflect", "constant"]) -> np.ndarray:
    """Direct 2-branch polyphase 2x upsample reference matching 2x upsampling."""
    h = _reference_full_taps()
    g_odd = 2.0 * h[0::2]
    g_even = 2.0 * h[1::2]
    n = y.shape[-1]
    if n == 0:
        return np.empty_like(y)
    y64 = np.asarray(y, dtype=np.float64)
    if n == 1 and pad_mode == "reflect":
        return np.repeat(y, 2)
    y_pad_even = np.pad(y64, (_REF_HALF_TAPS - 1, _REF_HALF_TAPS - 1), mode=pad_mode)
    y_pad_odd = np.pad(y64, (_REF_HALF_TAPS - 1, _REF_HALF_TAPS), mode=pad_mode)
    out = np.empty(2 * n, dtype=np.float64)
    out[0::2] = np.convolve(y_pad_even, g_even, mode="valid")
    out[1::2] = np.convolve(y_pad_odd, g_odd, mode="valid")
    return out.astype(y.dtype)


def test_design_kaiser2x_impulse_matches_scipy_and_strict_stopband_specs():
    # Extract the actual 447-tap impulse response from 2x upsampling on a centered unit impulse
    imp = np.zeros(512, dtype=np.float64)
    imp[256] = 1.0
    half_len = 2 * _REF_HALF_TAPS - 1
    h_actual = (
        0.5
        * librosa.resample_2x(imp, orig_sr=1, target_sr=2, pad_mode="constant")[512 - half_len : 512 + half_len + 1]
    )
    h_ref = _reference_full_taps()

    assert h_actual.shape == (447,)
    assert np.allclose(h_actual, h_actual[::-1], rtol=0.0, atol=1e-14)
    assert np.isclose(np.sum(h_actual), 1.0, rtol=0.0, atol=1e-14)
    assert np.isclose(np.sum(h_actual[0::2]), 0.5, rtol=0.0, atol=1e-14)
    assert np.isclose(np.sum(h_actual[1::2]), 0.5, rtol=0.0, atol=1e-14)
    assert np.allclose(h_actual, h_ref, rtol=1e-13, atol=1e-14)

    # Verify frequency response: flat <= 0.90 * target_nyq AND >150 dB stopband RIGHT AT 1.00 * target_nyq!
    w, H = scipy.signal.freqz(h_actual, worN=65536, fs=2.0)  # target_nyq = 0.5
    mag = np.abs(H)
    pb_ripple_db = np.max(np.abs(20.0 * np.log10(np.maximum(mag[w <= 0.5 * 0.90], 1e-18))))
    sb_at_nyq_db = -20.0 * np.log10(np.max(mag[w >= 0.5 * 1.00]) + 1e-18)
    assert pb_ripple_db < 1e-4
    assert sb_at_nyq_db > 150.0


@pytest.mark.parametrize("pad_mode", ["reflect", "constant"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n_samples", [0, 1, 2, 3, 4, 5, 17, 112, 223, 224, 225, 448, 1025, 4096, 70000])
def test_downsample_2x_matches_reference(rng, pad_mode, dtype, n_samples):
    y = rng.standard_normal(n_samples).astype(dtype)
    got = librosa.resample_2x(y, orig_sr=2, target_sr=1, pad_mode=pad_mode)
    ref = _reference_downsample_2x(y, pad_mode=pad_mode)

    assert got.dtype == dtype
    assert got.shape == ref.shape
    tol = 1e-5 if dtype == np.float32 else 1e-12
    assert np.allclose(got, ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("pad_mode", ["reflect", "constant"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n_samples", [0, 1, 2, 3, 4, 5, 17, 112, 223, 224, 225, 448, 1025, 4096, 70000])
def test_upsample_2x_matches_reference(rng, pad_mode, dtype, n_samples):
    y = rng.standard_normal(n_samples).astype(dtype)
    got = librosa.resample_2x(y, orig_sr=1, target_sr=2, pad_mode=pad_mode)
    ref = _reference_upsample_2x(y, pad_mode=pad_mode)

    assert got.dtype == dtype
    assert got.shape == ref.shape
    tol = 1e-5 if dtype == np.float32 else 1e-12
    assert np.allclose(got, ref, rtol=tol, atol=tol)


def test_extract_padded_window_overhang_parity(rng):
    # Verify pure-index reflection and constant padding match np.pad even for overhang-only windows
    for n_samples in [1, 2, 5, 20]:
        x = rng.standard_normal((2, n_samples))
        pad_left = 25
        pad_right = 25
        for pad_mode in ("reflect", "constant"):
            full_ref = np.pad(x, [(0, 0), (pad_left, pad_right)], mode=pad_mode)
            for start_logical, width in [(0, 10), (0, 30), (15, 20), (pad_left + n_samples + 3, 12), (0, 50)]:
                got = resampling._extract_padded_window(  # type: ignore[attr-defined]
                    x, start_logical, width, pad_left, pad_mode
                )
                ref = full_ref[..., start_logical : start_logical + width]
                assert got.shape == ref.shape
                assert np.array_equal(got, ref)


def test_exact_length_contracts_all_small_n():
    for n_samples in range(121):
        y = np.ones(n_samples, dtype=np.float64)
        for orig_sr, target_sr in [(2, 1), (4, 1), (8, 1), (1, 2), (1, 4), (1, 8)]:
            y_hat = librosa.resample_2x(y, orig_sr=orig_sr, target_sr=target_sr, fix=False)
            expected = int(np.ceil(n_samples * target_sr / orig_sr))
            assert y_hat.shape == (expected,)


@pytest.mark.parametrize("n_samples", [1, 2, 3, 17, 224, 225, 1001])
def test_reflect_preserves_constant_signals(n_samples):
    y = np.full(n_samples, 3.25, dtype=np.float64)
    y_down = librosa.resample_2x(y, orig_sr=2, target_sr=1, pad_mode="reflect")
    y_up = librosa.resample_2x(y, orig_sr=1, target_sr=2, pad_mode="reflect")
    assert np.allclose(y_down, 3.25, atol=1e-12)
    assert np.allclose(y_up, 3.25, atol=1e-12)


def test_constant_pad_exact_linear_adjoint(rng):
    # With zero padding and even length 2*M, <down2(x), y> == 0.5 * <x, up2(y)> identically.
    m = 512
    x = rng.standard_normal(2 * m)
    y = rng.standard_normal(m)
    lhs = float(np.dot(librosa.resample_2x(x, orig_sr=2, target_sr=1, pad_mode="constant"), y))
    rhs = 0.5 * float(np.dot(x, librosa.resample_2x(y, orig_sr=1, target_sr=2, pad_mode="constant")))
    assert np.isclose(lhs, rhs, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("imp_idx", [1000, 1001])
def test_zero_group_delay_impulse_centroid(imp_idx):
    imp = np.zeros(2048, dtype=np.float64)
    imp[imp_idx] = 1.0
    y_down = librosa.resample_2x(imp, orig_sr=2, target_sr=1, pad_mode="constant")
    indices = np.arange(len(y_down), dtype=np.float64)
    centroid = float(np.sum(indices * y_down**2) / np.sum(y_down**2))
    assert abs(centroid - imp_idx / 2.0) < 1e-12


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_passband_and_nyquist_stopband_accuracy(dtype):
    n = 16384
    margin = 512
    t_in = np.arange(n, dtype=np.float64)
    t_out = np.arange(n // 2, dtype=np.float64)

    # Passband tones up through 0.90 * target_nyquist
    for pb_frac in [0.10, 0.50, 0.85, 0.90]:
        f_pb = 0.25 * pb_frac
        x_pb = np.cos(2.0 * np.pi * f_pb * t_in).astype(dtype)
        ref_pb = np.cos(2.0 * np.pi * (2.0 * f_pb) * t_out)
        y_pb = librosa.resample_2x(x_pb, orig_sr=2, target_sr=1)
        sig = float(np.sum(ref_pb[margin:-margin] ** 2))
        err = float(np.sum((ref_pb[margin:-margin] - y_pb[margin:-margin].astype(np.float64)) ** 2))
        snr = 10.0 * np.log10(sig / err)
        # Native float32 FFT rounding floor sits around ~133-135 dB (exceeding soxr_hq's ~130 dB)
        assert snr > (130.0 if dtype == np.float32 else 150.0)

    # Stopband tones starting RIGHT AT 1.001 * target_nyquist (no aliasing above Nyquist!)
    for sb_frac in [1.001, 1.01, 1.05, 1.15, 1.50]:
        f_sb = 0.25 * sb_frac
        x_sb = np.cos(2.0 * np.pi * f_sb * t_in).astype(dtype)
        y_sb = librosa.resample_2x(x_sb, orig_sr=2, target_sr=1)
        rms_out = float(np.sqrt(np.mean(y_sb[margin:-margin].astype(np.float64) ** 2)))
        atten = -20.0 * np.log10(rms_out / np.sqrt(0.5))
        assert atten > (135.0 if dtype == np.float32 else 150.0), f"sb_frac={sb_frac}: {atten:.2f} dB"


@pytest.mark.parametrize("shape,axis", [((3, 1001), -1), ((1001, 3), 0), ((2, 513, 4), 1), ((2, 4, 513), -1)])
@pytest.mark.parametrize("ratio", [(2, 1), (1, 2), (8, 1), (1, 4)])
def test_multidimensional_axes_and_order(rng, shape, axis, ratio):
    x = rng.standard_normal(shape).astype(np.float32)
    y_got = librosa.resample_2x(x, orig_sr=ratio[0], target_sr=ratio[1], axis=axis)
    y_ref = np.apply_along_axis(
        lambda v: librosa.resample_2x(v, orig_sr=ratio[0], target_sr=ratio[1]),
        axis=axis,
        arr=x,
    )
    assert y_got.dtype == x.dtype
    assert y_got.shape == y_ref.shape
    assert np.allclose(y_got, y_ref, rtol=1e-5, atol=1e-5)

    # Fortran-ordered / non-contiguous input produces identical values
    x_fortran = np.asfortranarray(x)
    y_fortran = librosa.resample_2x(x_fortran, orig_sr=ratio[0], target_sr=ratio[1], axis=axis)
    assert np.allclose(y_fortran, y_got, rtol=1e-6, atol=1e-6)


def test_readonly_and_dtypes_and_zero_leading_dim_and_noop(rng):
    # Read-only buffer must not be mutated
    x = rng.standard_normal(1024).astype(np.float32)
    x_copy = x.copy()
    x.setflags(write=False)
    y_down = librosa.resample_2x(x, orig_sr=2, target_sr=1)
    y_up = librosa.resample_2x(x, orig_sr=1, target_sr=2)
    assert np.array_equal(x, x_copy)
    assert y_down.shape == (512,)
    assert y_up.shape == (2048,)

    # float16 dtype preservation including scale=True
    x16 = rng.standard_normal(256).astype(np.float16)
    assert librosa.resample_2x(x16, orig_sr=2, target_sr=1, scale=True).dtype == np.float16
    assert librosa.resample_2x(x16, orig_sr=1, target_sr=2, scale=True).dtype == np.float16

    # Zero-sized leading dimension
    x_empty_ch = np.zeros((0, 1000), dtype=np.float32)
    assert librosa.resample_2x(x_empty_ch, orig_sr=2, target_sr=1).shape == (0, 500)
    assert librosa.resample_2x(x_empty_ch, orig_sr=1, target_sr=2).shape == (0, 2000)

    # No-op when orig_sr == target_sr
    assert librosa.resample_2x(x, orig_sr=22050, target_sr=22050) is x


def test_validation_errors(rng):
    x = rng.standard_normal((2, 128)).astype(np.float32)

    with pytest.raises(librosa.ParameterValueError, match="Unsupported pad_mode"):
        librosa.resample_2x(x, orig_sr=2, target_sr=1, pad_mode="edge")  # type: ignore[arg-type]

    with pytest.raises(librosa.ParameterValueError, match="out of bounds"):
        librosa.resample_2x(x, orig_sr=2, target_sr=1, axis=2)

    with pytest.raises(librosa.ParameterValueError, match="out of bounds"):
        librosa.resample_2x(x, orig_sr=1, target_sr=2, axis=-3)

    with pytest.raises(librosa.ParameterTypeError, match="axis must be an integer"):
        librosa.resample_2x(x, orig_sr=2, target_sr=1, axis=True)

    with pytest.raises(librosa.ParameterTypeError, match="must be a real number"):
        librosa.resample_2x(x, orig_sr=True, target_sr=2)

    with pytest.raises(librosa.ParameterTypeError, match="must be a real number"):
        librosa.resample_2x(x, orig_sr="22050", target_sr=11025)  # type: ignore[arg-type]

    with pytest.raises(librosa.ParameterTypeError, match="must be a real number"):
        librosa.resample_2x(x, orig_sr=2 + 0j, target_sr=1)  # type: ignore[arg-type]

    with pytest.raises(librosa.ParameterValueError, match="overflows"):
        librosa.resample_2x(x, orig_sr=2**1100, target_sr=1)

    with pytest.raises(librosa.ParameterValueError, match="power-of-2"):
        librosa.resample_2x(x, orig_sr=1e308, target_sr=1e-308)

    with pytest.raises(librosa.ParameterValueError, match="power-of-2"):
        librosa.resample_2x(x, orig_sr=44100, target_sr=16000)

    with pytest.raises(librosa.ParameterValueError, match="power-of-2"):
        librosa.resample_2x(x, orig_sr=3, target_sr=1)

    with pytest.raises(librosa.ParameterValueError, match="finite and positive"):
        librosa.resample_2x(x, orig_sr=0, target_sr=22050)

    with pytest.raises(librosa.ParameterValueError, match="finite and positive"):
        librosa.resample_2x(x, orig_sr=22050, target_sr=np.nan)

    with pytest.raises(librosa.ParameterValueError, match="finite and positive"):
        librosa.resample_2x(x, orig_sr=np.inf, target_sr=22050)


def test_public_export_and_librosa_resample_kaiser2x_dispatch(rng):
    # resample_2x is exposed directly on librosa and librosa.core; the submodule is not in core.__all__
    assert librosa.resample_2x is librosa.core.resample_2x
    assert librosa.resample_2x is resampling.resample_2x
    assert "resample_2x" in librosa.__all__  # type: ignore[attr-defined]
    assert "resample_2x" in librosa.core.__all__  # type: ignore[attr-defined]
    assert "resampling" not in librosa.core.__all__  # type: ignore[attr-defined]

    x = rng.standard_normal(4096).astype(np.float32)
    y_k2 = librosa.resample(x, orig_sr=44100, target_sr=22050, res_type="kaiser2x", scale=True)
    y_k2_direct = librosa.resample_2x(x, orig_sr=44100, target_sr=22050, scale=True, pad_mode="reflect")
    assert np.allclose(y_k2, y_k2_direct, rtol=1e-6, atol=1e-6)

    y_k2z = librosa.resample(x, orig_sr=44100, target_sr=22050, res_type="kaiser2x_zero", scale=True)
    y_k2z_direct = librosa.resample_2x(x, orig_sr=44100, target_sr=22050, scale=True, pad_mode="constant")
    assert np.allclose(y_k2z, y_k2z_direct, rtol=1e-6, atol=1e-6)
    assert not np.allclose(y_k2[:8], y_k2z[:8])

    with pytest.raises(librosa.ParameterValueError, match="power-of-2"):
        librosa.resample(x, orig_sr=44100, target_sr=16000, res_type="kaiser2x")

    # librosa.resample itself should NOT emit a res_type FutureWarning
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        librosa.resample(x, orig_sr=44100, target_sr=22050)


@pytest.mark.parametrize("res_type", ["kaiser2x", "kaiser2x_zero"])
def test_cqt_vqt_roundtrip_with_kaiser2x(res_type):
    y, sr = librosa.load(librosa.ex("trumpet"), sr=22050, duration=1.5, dtype=np.float32)

    C_ref = librosa.cqt(y, sr=sr, hop_length=256, n_bins=72, res_type="soxr_hq")
    C_k2 = librosa.cqt(y, sr=sr, hop_length=256, n_bins=72, res_type=res_type)
    assert C_k2.dtype == C_ref.dtype
    assert C_k2.shape == C_ref.shape

    y_icqt_ref = librosa.icqt(C_ref, sr=sr, hop_length=256, length=len(y), res_type="soxr_hq")
    y_icqt_k2 = librosa.icqt(C_k2, sr=sr, hop_length=256, length=len(y), res_type=res_type)
    snr_ref = 10.0 * np.log10(np.sum(y**2) / np.sum((y - y_icqt_ref) ** 2))
    snr_k2 = 10.0 * np.log10(np.sum(y**2) / np.sum((y - y_icqt_k2) ** 2))
    assert abs(snr_k2 - snr_ref) < 0.1

    V_k2 = librosa.vqt(y, sr=sr, hop_length=256, n_bins=72, gamma=20.0, res_type=res_type)
    y_ivqt_k2 = librosa.ivqt(V_k2, sr=sr, hop_length=256, gamma=20.0, length=len(y), res_type=res_type)
    assert y_ivqt_k2.dtype == y.dtype
    assert y_ivqt_k2.shape == y.shape
    assert np.all(np.isfinite(y_ivqt_k2))


@pytest.mark.filterwarnings("ignore:n_fft=.*is too large")
def test_constantq_future_default_warnings(rng):
    sr = 22050
    y = rng.standard_normal(sr).astype(np.float32)
    pattern = r"default value of 'res_type' will change from 'soxr_hq' to 'kaiser2x' in librosa version 2\.0\.0"

    # Each constantq/vqt entrypoint should emit exactly one FutureWarning when res_type is omitted
    with pytest.warns(FutureWarning, match=pattern) as rec:
        C = librosa.cqt(y, sr=sr, hop_length=512, n_bins=48)
    assert len(rec) == 1

    with pytest.warns(FutureWarning, match=pattern) as rec:
        V = librosa.vqt(y, sr=sr, hop_length=512, n_bins=48, gamma=20.0)
    assert len(rec) == 1

    with pytest.warns(FutureWarning, match=pattern) as rec:
        librosa.icqt(C, sr=sr, hop_length=512, length=len(y))
    assert len(rec) == 1

    with pytest.warns(FutureWarning, match=pattern) as rec:
        librosa.ivqt(V, sr=sr, hop_length=512, gamma=20.0, length=len(y))
    assert len(rec) == 1

    with pytest.warns(FutureWarning, match=pattern) as rec:
        librosa.griffinlim_cqt(np.abs(C), sr=sr, hop_length=512, n_iter=2, rng=rng)
    assert len(rec) == 1

    with pytest.warns(FutureWarning, match=pattern) as rec:
        librosa.griffinlim_vqt(np.abs(V), sr=sr, hop_length=512, gamma=20.0, n_iter=2, rng=rng)
    assert len(rec) == 1

    # Passing res_type explicitly suppresses FutureWarning completely
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        C2 = librosa.cqt(y, sr=sr, hop_length=512, n_bins=48, res_type="soxr_hq")
        V2 = librosa.vqt(y, sr=sr, hop_length=512, n_bins=48, gamma=20.0, res_type="kaiser2x")
        librosa.icqt(C2, sr=sr, hop_length=512, length=len(y), res_type="soxr_hq")
        librosa.ivqt(V2, sr=sr, hop_length=512, gamma=20.0, length=len(y), res_type="kaiser2x")
        librosa.griffinlim_cqt(np.abs(C2), sr=sr, hop_length=512, n_iter=2, res_type="kaiser2x", rng=rng)
        librosa.griffinlim_vqt(np.abs(V2), sr=sr, hop_length=512, gamma=20.0, n_iter=2, res_type="kaiser2x", rng=rng)

        # Chroma wrappers that do not expose res_type must not leak FutureWarning
        librosa.feature.chroma_cqt(y=y, sr=sr)
        librosa.feature.chroma_vqt(y=y, sr=sr, intervals="equal")
        librosa.feature.chroma_cens(y=y, sr=sr)
