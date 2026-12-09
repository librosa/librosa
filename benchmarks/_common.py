"""Shared helpers and deterministic signal generators for benchmarks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

import librosa

if TYPE_CHECKING:
    from collections.abc import Callable

SR: int = 22050


def make_signal(
    duration: float = 30.0,
    sr: int = SR,
    seed: int = 42,
    mono: bool = True,
) -> np.ndarray:
    """Generate a deterministic synthetic harmonic + percussive audio signal.

    Parameters
    ----------
    duration : float
        Signal duration in seconds.
    sr : int
        Sample rate in Hz.
    seed : int
        Random seed passed to ``np.random.default_rng``.
    mono : bool
        If ``True``, return a 1-D mono array; otherwise return a 2-channel
        stereo array with shape ``(2, n_samples)``.

    Returns
    -------
    y : np.ndarray
        Synthetic audio time series (float32).
    """
    rng = np.random.default_rng(seed)
    n_samples = int(sr * duration)
    t = np.arange(n_samples, dtype=np.float64) / sr

    # Harmonic component: fundamental + overtones with gentle vibrato
    f0 = 220.0 + 5.0 * np.sin(2.0 * np.pi * 0.5 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / sr
    harmonic = (
        0.5 * np.sin(phase) + 0.25 * np.sin(2.0 * phase) + 0.15 * np.sin(3.0 * phase) + 0.1 * np.sin(4.0 * phase)
    )

    # Percussive component: periodic damped transients at 120 BPM (0.5 s)
    beat_period = int(0.5 * sr)
    percussive = np.zeros(n_samples, dtype=np.float64)
    click_len = min(int(0.04 * sr), beat_period)
    click_env = np.exp(-np.linspace(0.0, 8.0, click_len))
    click = rng.standard_normal(click_len) * click_env
    for onset in range(0, n_samples - click_len, beat_period):
        percussive[onset : onset + click_len] += 0.6 * click

    noise = 0.02 * rng.standard_normal(n_samples)
    y = (0.5 * harmonic + 0.5 * percussive + noise).astype(np.float32)

    if mono:
        return y

    y_right = np.roll(y, sr // 200) + (0.01 * rng.standard_normal(n_samples)).astype(np.float32)
    return np.stack([y, y_right], axis=0)


def fetch_example(name: str = "vibeace") -> str:
    """Resolve a librosa example audio file path.

    Honors ``LIBROSA_DATA_DIR`` when pointed at a local checkout of
    ``librosa/data`` (as used in CI) so no network access occurs. Intended to
    be called inside ``setup_cache()`` so path resolution never enters timed
    benchmark methods.
    """
    return librosa.example(name)


def trim_audio(y: np.ndarray, sr: int, seconds: float) -> np.ndarray:
    """Trim an audio signal to at most ``seconds`` duration."""
    n = int(sr * seconds)
    if y.shape[-1] <= n:
        return y
    return y[..., :n]


def warmup(fn: Callable[..., Any], *args: Any, repeats: int = 1, **kwargs: Any) -> None:
    """Invoke ``fn`` in ``setup()`` to exclude Numba JIT compilation overhead."""
    for _ in range(repeats):
        fn(*args, **kwargs)
