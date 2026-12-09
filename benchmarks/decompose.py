"""Spectrogram decomposition benchmarks (HPSS)."""

from __future__ import annotations

import librosa

from ._common import SR, make_signal, warmup


class HPSS:
    """Benchmark ``librosa.decompose.hpss`` (time and peak memory)."""

    params = ([1.0, 2.0],)
    param_names = ("margin",)

    def setup(self, margin: float) -> None:
        """Precompute STFT of a 30 s synthetic signal and warm up ``decompose.hpss``."""
        y = make_signal(duration=30.0, sr=SR)
        self.D = librosa.stft(y)
        warmup(librosa.decompose.hpss, self.D, margin=margin)

    def time_hpss(self, margin: float) -> None:
        """Time ``librosa.decompose.hpss``."""
        librosa.decompose.hpss(self.D, margin=margin)

    def peakmem_hpss(self, margin: float) -> None:
        """Measure peak memory of ``librosa.decompose.hpss``."""
        librosa.decompose.hpss(self.D, margin=margin)
