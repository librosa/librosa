#!/usr/bin/env python
"""Factor-2 zero-phase anti-aliasing sample rate conversion utilities."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import TYPE_CHECKING, Literal

import numpy as np
import scipy.fft

from .. import util
from ..exceptions import ParameterTypeError, ParameterValueError

if TYPE_CHECKING:
    from numpy.typing import NDArray

    type _ResamplePadMode = Literal["reflect", "constant"]

__all__ = [
    "resample_2x",
]

# 447-tap symmetric Type-I Kaiser-windowed anti-aliasing low-pass FIR filter:
# length L = 4 * _HALF_TAPS - 1 = 447 (half-length = 223).
# Cutoff fc = 0.95 * target_nyquist (0.475 * input_nyquist) with beta = 16.0
# places the entire transition band inside [0.90, 1.00] * target_nyquist:
#   - flat passband (< 1e-5 dB ripple) through 0.90 * target_nyquist
#   - >154 dB stopband rejection in float64 (>136 dB in float32) at 1.00 * target_nyquist
#   - exact 0.0-sample group delay (Type-I linear phase)
_HALF_TAPS: int = 112
_FILTER_LEN: int = 4 * _HALF_TAPS - 1
_FILTER_HALF_LEN: int = 2 * _HALF_TAPS - 1
_CUTOFF_TARGET_NYQ: float = 0.95
_KAISER_BETA: float = 16.0
_MIN_FFT_SIZE: int = 2048
_MAX_BLOCKS_PER_BATCH: int = 32


def _normalize_axis(axis: int, ndim: int) -> int:
    """Validate and normalize an axis index for an array of dimensionality ``ndim``.

    Parameters
    ----------
    axis : int
        Axis index along which resampling is performed.
    ndim : int
        Number of dimensions of the input array.

    Returns
    -------
    axis_norm : int
        Normalized non-negative axis index in ``[0, ndim)``.

    Raises
    ------
    ParameterTypeError
        If ``axis`` is not an integer.
    ParameterValueError
        If ``axis`` is outside ``[-ndim, ndim)``.
    """
    if isinstance(axis, (bool, np.bool_)) or not isinstance(axis, (int, np.integer)):
        raise ParameterTypeError(f"axis must be an integer, got {type(axis).__name__}")
    axis_int = int(axis)
    if axis_int < -ndim or axis_int >= ndim:
        raise ParameterValueError(f"axis={axis_int} is out of bounds for array of dimension {ndim}")
    return axis_int % ndim


def _validate_pad_mode(pad_mode: str) -> _ResamplePadMode:
    """Validate the factor-2 boundary padding mode.

    Parameters
    ----------
    pad_mode : str
        Requested boundary padding mode. Supported values are ``'reflect'``
        and ``'constant'``.

    Returns
    -------
    validated_mode : {'reflect', 'constant'}
        Validated padding mode string.

    Raises
    ------
    ParameterValueError
        If ``pad_mode`` is not ``'reflect'`` or ``'constant'``.
    """
    if not isinstance(pad_mode, str) or pad_mode not in ("reflect", "constant"):
        raise ParameterValueError(f"Unsupported pad_mode={pad_mode!r}; expected 'reflect' or 'constant'.")
    return pad_mode  # type: ignore[return-value]


def _validate_sample_rate(sr: object, name: str) -> float:
    """Validate that a sample rate is a finite positive real scalar.

    Parameters
    ----------
    sr : object
        Candidate sample rate value.
    name : str
        Parameter name for error messages.

    Returns
    -------
    sr_float : float
        Validated finite positive ``float``.

    Raises
    ------
    ParameterTypeError
        If ``sr`` is a boolean or not a real scalar number.
    ParameterValueError
        If ``sr`` overflows ``float``, is non-finite, or is not strictly positive.
    """
    if isinstance(sr, (bool, np.bool_)) or not isinstance(sr, (int, float, np.integer, np.floating)):
        raise ParameterTypeError(f"{name} must be a real number, got {type(sr).__name__}")
    try:
        sr_float = float(sr)
    except OverflowError as exc:
        raise ParameterValueError(f"{name}={sr} overflows float representation.") from exc
    if not math.isfinite(sr_float) or sr_float <= 0.0:
        raise ParameterValueError(f"{name} must be finite and positive, got {sr}.")
    return sr_float


def _power_of_two_exponent(orig_sr: float, target_sr: float) -> tuple[int, int]:
    """Decompose a power-of-2 sample-rate ratio into direction and octave count.

    Parameters
    ----------
    orig_sr : float > 0
        Original sampling rate.
    target_sr : float > 0
        Target sampling rate.

    Returns
    -------
    direction : int
        ``-1`` for downsampling (``orig_sr > target_sr``), ``+1`` for upsampling
        (``target_sr > orig_sr``), or ``0`` when ``orig_sr == target_sr``.
    stages : int
        Non-negative integer exponent ``k`` such that the rate ratio is ``2**k``
        or ``2**(-k)``.

    Raises
    ------
    ParameterTypeError
        If either sample rate is not a real scalar number.
    ParameterValueError
        If either sample rate is non-positive/non-finite or if the ratio is not
        an exact power of 2.
    """
    orig_val = _validate_sample_rate(orig_sr, "orig_sr")
    target_val = _validate_sample_rate(target_sr, "target_sr")
    if orig_val == target_val:
        return 0, 0

    if orig_val > target_val:
        ratio = orig_val / target_val
        direction = -1
    else:
        ratio = target_val / orig_val
        direction = 1

    if not math.isfinite(ratio):
        raise ParameterValueError(
            "Factor-2 resampling requires a power-of-2 sample-rate ratio, "
            f"got orig_sr={orig_sr}, target_sr={target_sr}."
        )
    ratio_int = round(ratio)
    if (
        ratio_int < 2
        or not math.isclose(ratio, ratio_int, rel_tol=1e-12, abs_tol=0.0)
        or (ratio_int & (ratio_int - 1)) != 0
    ):
        raise ParameterValueError(
            "Factor-2 resampling requires a power-of-2 sample-rate ratio, "
            f"got orig_sr={orig_sr}, target_sr={target_sr}."
        )
    return direction, ratio_int.bit_length() - 1


@lru_cache(maxsize=1)
def _design_full_taps() -> NDArray[np.float64]:
    """Design the 447-tap symmetric Type-I Kaiser-windowed anti-aliasing low-pass FIR.

    Computes ``fc * sinc(fc * k)`` with ``fc = 0.5 * 0.95`` (relative to input
    Nyquist) weighted by a Kaiser window (``beta = 16.0``), and normalizes the
    even- and odd-offset polyphase sub-filters individually to sum to ``0.5``
    (enforcing exact unity DC gain ``H(0) == 1`` and exact zero Nyquist gain
    ``H(pi) == 0`` for ripple-free constant-signal upsampling).

    Returns
    -------
    full_taps : np.ndarray [shape=(447,), dtype=float64]
        Symmetric unit-DC-gain impulse response.
    """
    # Array API note: this constant 447-tap host vector is designed once in NumPy
    # (np.i0 is not in the Array API Standard) and converted via xp.asarray in v2.0.
    offsets = np.arange(-_FILTER_HALF_LEN, _FILTER_HALF_LEN + 1, dtype=np.float64)
    cutoff_in_nyq = 0.5 * _CUTOFF_TARGET_NYQ

    ideal_response = cutoff_in_nyq * np.sinc(cutoff_in_nyq * offsets)
    normalized_pos = offsets / float(_FILTER_HALF_LEN)
    kaiser_window = np.i0(_KAISER_BETA * np.sqrt(np.maximum(0.0, 1.0 - normalized_pos * normalized_pos))) / np.i0(
        _KAISER_BETA
    )
    full_taps = ideal_response * kaiser_window

    # Normalize odd-offset (0::2) and even-offset (1::2) sub-filters individually to 0.5
    odd_taps = full_taps[0::2]
    odd_taps = 0.5 * (odd_taps + odd_taps[::-1])
    odd_taps = odd_taps * (0.5 / np.sum(odd_taps))

    even_taps = full_taps[1::2]
    even_taps = 0.5 * (even_taps + even_taps[::-1])
    even_taps = even_taps * (0.5 / np.sum(even_taps))

    normalized = np.empty_like(full_taps)
    normalized[0::2] = odd_taps
    normalized[1::2] = even_taps
    return np.ascontiguousarray(normalized, dtype=np.float64)


@lru_cache(maxsize=32)
def _downsample_fold_spectra(
    fft_size_out: int,
    dtype: np.dtype[np.floating],
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute folded low- and high-band spectra for single-FFT 2x decimation.

    For an input-rate real FFT of size ``2 * fft_size_out``, time-domain
    decimation by 2 corresponds in frequency domain to
    ``Y_half[k] = X[k] * H_lo[k] + conj(X[N - k]) * H_hi[k]`` for
    ``k = 0 .. fft_size_out // 2``.

    Parameters
    ----------
    fft_size_out : int
        Output-rate power-of-2 inverse FFT length (input FFT is ``2 * fft_size_out``).
    dtype : np.dtype
        Real floating compute dtype (``float32`` or ``float64``).

    Returns
    -------
    spectrum_lo : np.ndarray [shape=(fft_size_out // 2 + 1,)]
        Pre-scaled lower-half filter spectrum ``0.5 * H[:N/2 + 1]``.
    spectrum_hi : np.ndarray [shape=(fft_size_out // 2 + 1,)]
        Pre-scaled conjugate-reversed upper-half filter spectrum
        ``0.5 * conj(H[N : N/2 - 1 : -1])``.
    """
    fft_in = 2 * fft_size_out
    padded_taps = np.zeros(fft_in, dtype=dtype)
    padded_taps[:_FILTER_LEN] = _design_full_taps().astype(dtype, copy=False)
    full_spectrum = np.asarray(scipy.fft.rfft(padded_taps))

    half_bins = fft_size_out // 2
    half_scalar = np.asarray(0.5, dtype=dtype)
    spectrum_lo = np.ascontiguousarray(half_scalar * full_spectrum[: half_bins + 1])
    spectrum_hi = np.ascontiguousarray(half_scalar * np.conj(full_spectrum[fft_size_out : half_bins - 1 : -1]))
    return spectrum_lo, spectrum_hi


@lru_cache(maxsize=32)
def _upsample_polyphase_spectra(
    fft_size: int,
    dtype: np.dtype[np.floating],
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute aligned real-FFT spectra of both polyphase branches for 2x upsampling.

    Places ``2 * even_taps`` at indices ``[1 : 2*M]`` (with a single leading zero)
    and ``2 * odd_taps`` at ``[0 : 2*M]`` so both branches share a single forward
    FFT of the input and produce aligned valid outputs starting at index ``2*M - 1``.

    Parameters
    ----------
    fft_size : int
        Power-of-2 FFT block length (must be at least ``2 * _HALF_TAPS``).
    dtype : np.dtype
        Real floating compute dtype (``float32`` or ``float64``).

    Returns
    -------
    even_spectrum : np.ndarray [shape=(fft_size // 2 + 1,)]
        Real-FFT frequency response of the aligned even-output sub-filter.
    odd_spectrum : np.ndarray [shape=(fft_size // 2 + 1,)]
        Real-FFT frequency response of the odd-output sub-filter.
    """
    full_taps = _design_full_taps()
    even_scaled = (2.0 * full_taps[1::2]).astype(dtype, copy=False)
    odd_scaled = (2.0 * full_taps[0::2]).astype(dtype, copy=False)

    padded_even = np.zeros(fft_size, dtype=dtype)
    padded_even[1 : 1 + even_scaled.shape[0]] = even_scaled

    padded_odd = np.zeros(fft_size, dtype=dtype)
    padded_odd[: odd_scaled.shape[0]] = odd_scaled

    return np.asarray(scipy.fft.rfft(padded_even)), np.asarray(scipy.fft.rfft(padded_odd))


def _reflect_range(array: np.ndarray, raw_start: int, raw_end: int) -> np.ndarray:
    """Gather samples over ``[raw_start, raw_end)`` using whole-sample mirror reflection.

    Matches ``np.pad(..., mode='reflect')`` (``d c b | a b c d | c b a``) for any
    range, including ranges extending multiple periods beyond the signal edges,
    using only Array API-compatible indexing operations (no ``np.pad``).

    Parameters
    ----------
    array : np.ndarray [shape=(..., n)]
        Unpadded input array with ``n >= 1``.
    raw_start : int
        Inclusive start index in raw (unpadded) coordinates.
    raw_end : int
        Exclusive end index in raw (unpadded) coordinates (``raw_end > raw_start``).

    Returns
    -------
    gathered : np.ndarray [shape=(..., raw_end - raw_start)]
        Reflected samples along the trailing axis.
    """
    n_samples = array.shape[-1]
    width = raw_end - raw_start
    if n_samples == 1:
        return np.broadcast_to(array, (*array.shape[:-1], width)).copy()

    # Fast slice-and-flip when the overhang fits strictly inside one reflection period
    if raw_end <= 0 and -raw_start < n_samples:
        return np.flip(array[..., -raw_end + 1 : -raw_start + 1], axis=-1)
    if raw_start >= n_samples and raw_end - n_samples < n_samples:
        return np.flip(array[..., 2 * n_samples - 1 - raw_end : 2 * n_samples - 1 - raw_start], axis=-1)

    period = 2 * (n_samples - 1)
    idx = np.mod(np.arange(raw_start, raw_end), period)
    idx = np.where(idx < n_samples, idx, period - idx)
    return np.asarray(np.take(array, idx, axis=-1))


def _extract_padded_window(
    array: np.ndarray,
    start_logical: int,
    window_length: int,
    pad_left: int,
    pad_mode: _ResamplePadMode,
) -> np.ndarray:
    """Extract a slice from a logically padded array without copying the full signal.

    Logical index ``p`` corresponds to raw index ``p - pad_left``. Any interior
    window lying strictly within ``[0, array.shape[-1]]`` is returned as a
    zero-copy view, keeping peak memory bounded to a single super-chunk.

    Parameters
    ----------
    array : np.ndarray [shape=(..., n)]
        Unpadded input array.
    start_logical : int
        Starting index in the logically padded coordinate system.
    window_length : int
        Number of samples to extract.
    pad_left : int
        Left-padding offset of the logically padded coordinate system.
    pad_mode : {'reflect', 'constant'}
        Boundary extension mode used only when the window overhangs either edge.

    Returns
    -------
    window : np.ndarray [shape=(..., window_length)]
        Extracted slice (view when interior, newly allocated only at boundaries).
    """
    n_samples = array.shape[-1]
    raw_start = start_logical - pad_left
    raw_end = raw_start + window_length
    if raw_start >= 0 and raw_end <= n_samples:
        return array[..., raw_start:raw_end]

    # Window lies entirely outside [0, n_samples)
    if raw_end <= 0 or raw_start >= n_samples:
        if pad_mode == "constant":
            return np.zeros((*array.shape[:-1], window_length), dtype=array.dtype)
        return _reflect_range(array, raw_start, raw_end)

    parts: list[np.ndarray] = []
    if raw_start < 0:
        if pad_mode == "constant":
            parts.append(np.zeros((*array.shape[:-1], -raw_start), dtype=array.dtype))
        else:
            parts.append(_reflect_range(array, raw_start, 0))

    parts.append(array[..., max(0, raw_start) : min(n_samples, raw_end)])

    if raw_end > n_samples:
        if pad_mode == "constant":
            parts.append(np.zeros((*array.shape[:-1], raw_end - n_samples), dtype=array.dtype))
        else:
            parts.append(_reflect_range(array, n_samples, raw_end))

    return np.concat(parts, axis=-1)


def _choose_fft_size(total_padded_length: int, min_fft: int, max_fft: int) -> int:
    """Select an L2-cache-friendly power-of-2 FFT block size for overlap-save.

    Parameters
    ----------
    total_padded_length : int
        Total logically padded input length.
    min_fft : int
        Minimum allowable power-of-2 FFT length strictly exceeding the filter length.
    max_fft : int
        Target power-of-2 FFT length for long signals.

    Returns
    -------
    fft_size : int
        Power-of-2 FFT block size in ``[min_fft, max_fft]``.
    """
    if total_padded_length <= max_fft // 2:
        small_fft = min_fft
        while small_fft < total_padded_length and small_fft < max_fft:
            small_fft *= 2
        return small_fft
    return max_fft


def _prepare_chunk_blocks(
    source: np.ndarray,
    start_logical: int,
    needed_samples: int,
    pad_left: int,
    pad_mode: _ResamplePadMode,
    *,
    n_blocks: int,
    fft_size: int,
    block_step: int,
    leading_shape: tuple[int, ...],
    compute_dtype: np.dtype[np.floating],
) -> np.ndarray:
    """Extract and frame one super-chunk from a logically padded source array.

    Parameters
    ----------
    source : np.ndarray [shape=(..., n_src)]
        Source sequence along the trailing axis.
    start_logical : int
        Logical start index in the padded source coordinate system.
    needed_samples : int
        Minimum number of logically padded source samples needed to produce
        all valid outputs in this super-chunk.
    pad_left : int
        Logical left-padding offset.
    pad_mode : {'reflect', 'constant'}
        Boundary extension mode.
    n_blocks : int
        Number of FFT blocks in this super-chunk.
    fft_size : int
        FFT block length.
    block_step : int
        Hop between adjacent FFT blocks.
    leading_shape : tuple of int
        Leading batch/channel dimensions.
    compute_dtype : np.dtype
        Real floating compute dtype.

    Returns
    -------
    blocks : np.ndarray [shape=(..., n_blocks, fft_size)]
        Framed super-chunk ready for ``scipy.fft.rfft(..., axis=-1)``.
    """
    frame_span = (n_blocks - 1) * block_step + fft_size
    available_length = min(frame_span, needed_samples)
    super_window = _extract_padded_window(source, start_logical, available_length, pad_left, pad_mode)
    if super_window.dtype != compute_dtype:
        super_window = super_window.astype(compute_dtype, copy=False)
    if available_length < frame_span:
        pad_tail = np.zeros((*leading_shape, frame_span - available_length), dtype=compute_dtype)
        super_window = np.concat([super_window, pad_tail], axis=-1)

    super_window = np.ascontiguousarray(super_window)
    if n_blocks == 1:
        return super_window[..., np.newaxis, :]
    return util.frame(super_window, frame_length=fft_size, hop_length=block_step, axis=super_window.ndim - 1)


def _fused_downsample_into(
    source: np.ndarray,
    n_out: int,
    output_target: np.ndarray,
    *,
    compute_dtype: np.dtype[np.floating],
    pad_mode: _ResamplePadMode,
) -> None:
    """Perform 2x anti-aliasing decimation via single-FFT spectral folding in bounded super-chunks.

    Frames contiguous ``source`` directly (zero stride-2 input copies), computes
    one input-rate ``rfft`` of length ``2 * fft_size_out``, applies exact spectral
    folding ``0.5 * (X[k]*H[k] + conj(X[N-k]*H[N-k]))``, and runs one half-rate
    ``irfft`` of length ``fft_size_out`` directly into ``output_target``.

    Parameters
    ----------
    source : np.ndarray [shape=(..., n)]
        Unpadded input sequence along the trailing axis.
    n_out : int
        Number of decimated output samples ``(n + 1) // 2``.
    output_target : np.ndarray [shape=(..., n_out)]
        Pre-allocated writable output buffer.
    compute_dtype : np.dtype
        Real floating compute dtype (``float32`` or ``float64``).
    pad_mode : {'reflect', 'constant'}
        Boundary extension mode applied to ``source``.
    """
    total_in_needed = 2 * (n_out - 1) + _FILTER_LEN
    fft_in = _choose_fft_size(total_in_needed, min_fft=512, max_fft=2 * _MIN_FFT_SIZE)
    fft_size_out = fft_in // 2
    half_bins = fft_size_out // 2

    step_out = fft_size_out - _FILTER_HALF_LEN
    step_in = 2 * step_out
    spectrum_lo, spectrum_hi = _downsample_fold_spectra(fft_size_out, compute_dtype)

    leading_shape = source.shape[:-1]
    leading_elements = int(np.prod(leading_shape)) if leading_shape else 1
    blocks_per_batch = max(
        1,
        min(
            _MAX_BLOCKS_PER_BATCH,
            (2 * util.MAX_MEM_BLOCK) // (fft_in * compute_dtype.itemsize * max(1, leading_elements)),
        ),
    )
    super_step_out = blocks_per_batch * step_out

    for super_start in range(0, n_out, super_step_out):
        super_end = min(super_start + super_step_out, n_out)
        super_width = super_end - super_start
        n_blocks = (super_width + step_out - 1) // step_out
        needed_in = 2 * (super_width - 1) + _FILTER_LEN

        blocks = _prepare_chunk_blocks(
            source,
            start_logical=2 * super_start,
            needed_samples=needed_in,
            pad_left=_FILTER_HALF_LEN,
            pad_mode=pad_mode,
            n_blocks=n_blocks,
            fft_size=fft_in,
            block_step=step_in,
            leading_shape=leading_shape,
            compute_dtype=compute_dtype,
        )

        # Single full-rate rfft -> exact frequency-domain 2x decimation fold -> single half-rate irfft
        # Array API note: dispatch to xp.fft on non-NumPy backends in v2.0.
        input_spec = np.asarray(scipy.fft.rfft(blocks, axis=-1))
        folded_spec = (
            input_spec[..., : half_bins + 1] * spectrum_lo
            + np.conj(input_spec[..., fft_size_out : half_bins - 1 : -1]) * spectrum_hi
        )
        decimated = np.asarray(scipy.fft.irfft(folded_spec, n=fft_size_out, axis=-1))

        valid = decimated[..., _FILTER_HALF_LEN:].reshape((*leading_shape, n_blocks * step_out))[..., :super_width]
        # Array API note: pre-allocated chunk assignment keeps peak memory at ~0.51x on NumPy;
        # on immutable backends in v2.0, collect chunks and concatenate functionally.
        output_target[..., super_start:super_end] = valid


def _fused_upsample_into(
    source: np.ndarray,
    pad_left: int,
    n_out_per_branch: int,
    output_even: np.ndarray,
    output_odd: np.ndarray,
    *,
    compute_dtype: np.dtype[np.floating],
    pad_mode: _ResamplePadMode,
) -> None:
    """Compute both polyphase branches of 2x upsampling sharing a single forward FFT per super-chunk.

    Computes ``X = rfft(source)`` once per super-chunk and writes
    ``irfft(X * 2*H_even)`` into ``output_even`` and ``irfft(X * 2*H_odd)`` into
    ``output_odd``.

    Parameters
    ----------
    source : np.ndarray [shape=(..., n)]
        Input sequence along the trailing axis.
    pad_left : int
        Logical left-padding offset (``_HALF_TAPS - 1``).
    n_out_per_branch : int
        Number of output samples per polyphase branch (equals ``n``).
    output_even : np.ndarray [shape=(..., n)]
        Writable strided view ``out[..., 0::2]`` for even output samples.
    output_odd : np.ndarray [shape=(..., n)]
        Writable strided view ``out[..., 1::2]`` for odd output samples.
    compute_dtype : np.dtype
        Real floating compute dtype (``float32`` or ``float64``).
    pad_mode : {'reflect', 'constant'}
        Logical boundary extension mode applied to ``source``.
    """
    kernel_length = 2 * _HALF_TAPS
    total_padded_length = n_out_per_branch + kernel_length - 1
    fft_size = _choose_fft_size(total_padded_length, min_fft=256, max_fft=_MIN_FFT_SIZE)
    block_step = fft_size - kernel_length + 1
    even_spectrum, odd_spectrum = _upsample_polyphase_spectra(fft_size, compute_dtype)

    leading_shape = source.shape[:-1]
    leading_elements = int(np.prod(leading_shape)) if leading_shape else 1
    blocks_per_batch = max(
        1,
        min(
            _MAX_BLOCKS_PER_BATCH,
            util.MAX_MEM_BLOCK // (fft_size * compute_dtype.itemsize * max(1, leading_elements)),
        ),
    )
    super_step = blocks_per_batch * block_step

    for super_start in range(0, n_out_per_branch, super_step):
        super_end = min(super_start + super_step, n_out_per_branch)
        super_width = super_end - super_start
        n_blocks = (super_width + block_step - 1) // block_step
        needed_samples = super_width + kernel_length - 1

        blocks = _prepare_chunk_blocks(
            source,
            start_logical=super_start,
            needed_samples=needed_samples,
            pad_left=pad_left,
            pad_mode=pad_mode,
            n_blocks=n_blocks,
            fft_size=fft_size,
            block_step=block_step,
            leading_shape=leading_shape,
            compute_dtype=compute_dtype,
        )

        # Forward FFT computed once and shared across both even and odd polyphase branches
        # Array API note: dispatch to xp.fft on non-NumPy backends in v2.0.
        source_spec = np.asarray(scipy.fft.rfft(blocks, axis=-1))
        even_fft = np.asarray(scipy.fft.irfft(source_spec * even_spectrum, n=fft_size, axis=-1))
        odd_fft = np.asarray(scipy.fft.irfft(source_spec * odd_spectrum, n=fft_size, axis=-1))

        valid_even = even_fft[..., kernel_length - 1 :].reshape((*leading_shape, n_blocks * block_step))[
            ..., :super_width
        ]
        valid_odd = odd_fft[..., kernel_length - 1 :].reshape((*leading_shape, n_blocks * block_step))[
            ..., :super_width
        ]

        # Array API note: writing directly into pre-allocated interleaved slices keeps peak
        # memory bounded on NumPy; on immutable backends in v2.0, interleave functionally
        # via xp.reshape(xp.stack([y_even, y_odd], axis=-1), (*leading_shape, 2 * n)).
        output_even[..., super_start:super_end] = valid_even
        output_odd[..., super_start:super_end] = valid_odd


def _downsample_2x[FloatT: np.floating](
    y: NDArray[FloatT],
    *,
    axis_norm: int,
    pad_mode: _ResamplePadMode,
) -> NDArray[FloatT]:
    """Run one 2x downsampling stage assuming inputs are already validated.

    Parameters
    ----------
    y : np.ndarray [shape=(..., n, ...)]
        Validated real-valued audio time series.
    axis_norm : int
        Normalized non-negative axis index.
    pad_mode : {'reflect', 'constant'}
        Validated boundary extension mode.

    Returns
    -------
    y_down : np.ndarray [shape=(..., ceil(n / 2), ...)]
        2x-downsampled signal with the same dtype as ``y``.
    """
    work = np.moveaxis(y, axis_norm, -1) if axis_norm != y.ndim - 1 else y
    n_samples = work.shape[-1]
    if n_samples == 0:
        out: np.ndarray = np.empty_like(work)
        return np.moveaxis(out, -1, axis_norm) if axis_norm != y.ndim - 1 else out

    compute_dtype = np.result_type(y.dtype, np.float32)

    if n_samples == 1:
        # Length-1 input: reflect extends constantly (unity DC gain);
        # constant zero-padding scales the single sample by center tap h[0].
        if pad_mode == "reflect":
            out = work.copy()
        else:
            center_tap = np.asarray(_design_full_taps()[_FILTER_HALF_LEN], dtype=compute_dtype)
            out = (center_tap * work).astype(y.dtype, copy=False)
    else:
        n_out = (n_samples + 1) // 2
        out_compute = np.empty((*work.shape[:-1], n_out), dtype=compute_dtype)
        _fused_downsample_into(
            work,
            n_out=n_out,
            output_target=out_compute,
            compute_dtype=compute_dtype,
            pad_mode=pad_mode,
        )
        out = out_compute.astype(y.dtype, copy=False)

    if axis_norm != y.ndim - 1:
        out = np.moveaxis(out, -1, axis_norm)
    return out


def _upsample_2x[FloatT: np.floating](
    y: NDArray[FloatT],
    *,
    axis_norm: int,
    pad_mode: _ResamplePadMode,
) -> NDArray[FloatT]:
    """Run one 2x upsampling stage assuming inputs are already validated.

    Parameters
    ----------
    y : np.ndarray [shape=(..., n, ...)]
        Validated real-valued audio time series.
    axis_norm : int
        Normalized non-negative axis index.
    pad_mode : {'reflect', 'constant'}
        Validated boundary extension mode.

    Returns
    -------
    y_up : np.ndarray [shape=(..., 2 * n, ...)]
        2x-upsampled signal with the same dtype as ``y``.
    """
    work = np.moveaxis(y, axis_norm, -1) if axis_norm != y.ndim - 1 else y
    n_samples = work.shape[-1]
    if n_samples == 0:
        out: np.ndarray = np.empty_like(work)
        return np.moveaxis(out, -1, axis_norm) if axis_norm != y.ndim - 1 else out

    compute_dtype = np.result_type(y.dtype, np.float32)

    if n_samples == 1:
        if pad_mode == "reflect":
            out = np.concat([work, work], axis=-1)
        else:
            full_taps = _design_full_taps()
            even_tap = np.asarray(2.0 * full_taps[_FILTER_HALF_LEN], dtype=compute_dtype)
            odd_tap = np.asarray(2.0 * full_taps[_FILTER_HALF_LEN + 1], dtype=compute_dtype)
            out = np.concat([(even_tap * work), (odd_tap * work)], axis=-1).astype(y.dtype, copy=False)
    else:
        out_compute = np.empty((*work.shape[:-1], 2 * n_samples), dtype=compute_dtype)
        _fused_upsample_into(
            work,
            pad_left=_HALF_TAPS - 1,
            n_out_per_branch=n_samples,
            output_even=out_compute[..., 0::2],
            output_odd=out_compute[..., 1::2],
            compute_dtype=compute_dtype,
            pad_mode=pad_mode,
        )
        out = out_compute.astype(y.dtype, copy=False)

    if axis_norm != y.ndim - 1:
        out = np.moveaxis(out, -1, axis_norm)
    return out


def _resample_2x_validated[FloatT: np.floating](
    y: NDArray[FloatT],
    *,
    orig_sr: float,
    target_sr: float,
    fix: bool = True,
    scale: bool = False,
    axis: int = -1,
    pad_mode: _ResamplePadMode = "reflect",
) -> NDArray[FloatT]:
    """Run chained power-of-2 resampling assuming ``y`` already passed `util.valid_audio`.

    Parameters
    ----------
    y : np.ndarray [shape=(..., n, ...)]
        Validated real-valued audio time series.
    orig_sr : float > 0
        Original sampling rate.
    target_sr : float > 0
        Target sampling rate.
    fix : bool, default=True
        Verify output length matches ``ceil(target_sr * n / orig_sr)``.
    scale : bool, default=False
        Scale by ``1 / sqrt(target_sr / orig_sr)`` for energy preservation.
    axis : int, default=-1
        Target axis along which to resample.
    pad_mode : {'reflect', 'constant'}, default='reflect'
        Boundary extension mode passed to each factor-2 stage.

    Returns
    -------
    y_hat : np.ndarray [shape=(..., ceil(n * target_sr / orig_sr), ...)]
        Resampled signal with the same dtype as ``y``.
    """
    axis_norm = _normalize_axis(axis, y.ndim)
    validated_pad = _validate_pad_mode(pad_mode)
    direction, stages = _power_of_two_exponent(orig_sr, target_sr)

    if direction == 0:
        return y

    out: NDArray[FloatT] = y
    if direction < 0:
        for _ in range(stages):
            out = _downsample_2x(out, axis_norm=axis_norm, pad_mode=validated_pad)
    else:
        for _ in range(stages):
            out = _upsample_2x(out, axis_norm=axis_norm, pad_mode=validated_pad)

    ratio = float(target_sr) / float(orig_sr)
    if fix:
        expected_length = int(np.ceil(y.shape[axis_norm] * ratio))
        out = util.fix_length(out, size=expected_length, axis=axis_norm)

    if scale:
        # out is always freshly allocated when direction != 0, so in-place scaling avoids an extra copy
        # Array API note: use functional division on immutable backends in v2.0.
        out /= np.asarray(np.sqrt(ratio), dtype=out.dtype)

    return out


def resample_2x[FloatT: np.floating](
    y: NDArray[FloatT],
    *,
    orig_sr: float,
    target_sr: float,
    fix: bool = True,
    scale: bool = False,
    axis: int = -1,
    pad_mode: _ResamplePadMode = "reflect",
) -> NDArray[FloatT]:
    """Resample a signal by a power-of-2 ratio using chained zero-phase anti-aliasing stages.

    Applies ``k`` chained factor-2 stages (for ``orig_sr / target_sr == 2**k``
    or ``target_sr / orig_sr == 2**k``), each using a 447-tap symmetric Type-I
    Kaiser-windowed anti-aliasing low-pass FIR [#]_ [#]_
    (``fc = 0.95 * target_nyquist``, ``beta = 16.0``) evaluated via streaming
    overlap-save FFT [#]_.

    .. [#] Kaiser, J. F. "Nonrecursive digital filter design using the
        I_0-sinh window function." In Proc. IEEE International Symposium on
        Circuits and Systems (ISCAS), pp. 20-23, 1974.
    .. [#] Smith, J. O. "Digital Audio Resampling Home Page."
        Center for Computer Research in Music and Acoustics (CCRMA),
        Stanford University, 2020.
        https://ccrma.stanford.edu/~jos/resample/
    .. [#] Oppenheim, A. V., and Schafer, R. W. *Discrete-Time Signal
        Processing*, 3rd ed. Prentice Hall, 2009.

    Parameters
    ----------
    y : np.ndarray [shape=(..., n, ...)]
        Real-valued audio time series. Multi-channel and N-D inputs are supported.
    orig_sr : float > 0
        Original sampling rate of ``y``.
    target_sr : float > 0
        Target sampling rate. The ratio ``orig_sr / target_sr`` or
        ``target_sr / orig_sr`` must be an exact power of 2 (or 1).
    fix : bool, default=True
        If ``True``, verify output length matches ``ceil(target_sr * n / orig_sr)``
        (which holds identically for all power-of-2 ratios).
    scale : bool, default=False
        If ``True``, scale the resampled signal by ``1 / sqrt(target_sr / orig_sr)``
        so that ``y`` and ``y_hat`` have approximately equal total energy.
    axis : int, default=-1
        Target axis along which to resample.
    pad_mode : {'reflect', 'constant'}, default='reflect'
        Boundary extension mode passed to each factor-2 stage:

        - ``'reflect'``: reflects ``y`` around its boundary samples for reduced
          edge transients.
        - ``'constant'``: zero-pads outside the signal boundaries, matching
          ``soxr`` boundary conventions and preserving the exact linear adjoint
          relationship between 2x downsampling and 2x upsampling.

    Returns
    -------
    y_hat : np.ndarray [shape=(..., ceil(n * target_sr / orig_sr), ...)]
        Resampled signal with the same dtype as ``y``.

    Raises
    ------
    ParameterTypeError
        If ``y`` is not a floating-point array, ``axis`` is not an integer, or
        either sample rate is not a real number.
    ParameterValueError
        If ``y`` contains non-finite values, ``axis`` is out of bounds,
        ``pad_mode`` is invalid, sample rates are non-positive/non-finite, or
        the rate ratio is not a power of 2.

    See Also
    --------
    resample
    librosa.util.fix_length

    Notes
    -----
    The filter places its entire transition band below Nyquist
    (``[0.90, 1.00] * target_nyquist``), achieving flat passband response
    (< 1e-5 dB ripple) up to ``0.90 * target_nyquist`` and >154 dB stopband
    attenuation in ``float64`` (>136 dB in ``float32``) starting right at
    ``1.00 * target_nyquist``, with exact zero group delay.

    Examples
    --------
    Downsample a signal by a factor of 2 (44.1 kHz to 22.05 kHz)

    >>> y, sr = librosa.loadx("trumpet", sr=44100)
    >>> y_22k = librosa.resample_2x(y, orig_sr=sr, target_sr=22050)
    >>> y.shape, y_22k.shape
    ((235201,), (117601,))
    """
    util.valid_audio(y)
    return _resample_2x_validated(
        y,
        orig_sr=orig_sr,
        target_sr=target_sr,
        fix=fix,
        scale=scale,
        axis=axis,
        pad_mode=pad_mode,
    )
