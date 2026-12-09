"""Time-domain effects benchmarks (HPSS, time-stretch, pitch-shift)."""

from __future__ import annotations

import librosa

from ._common import SR, make_signal, warmup


class EffectsHPSS:
    """Benchmark waveform-level ``librosa.effects.hpss``."""

    def setup(self) -> None:
        """Generate a 30 s synthetic signal and warm up ``effects.hpss``."""
        self.y = make_signal(duration=30.0, sr=SR)
        warmup(librosa.effects.hpss, self.y)

    def time_hpss(self) -> None:
        """Time ``librosa.effects.hpss``."""
        librosa.effects.hpss(self.y)


class TimeStretch:
    """Benchmark ``librosa.effects.time_stretch``."""

    params = ([0.5, 1.5],)
    param_names = ("rate",)

    def setup(self, rate: float) -> None:
        """Generate a 10 s synthetic signal and warm up ``time_stretch``."""
        self.y = make_signal(duration=10.0, sr=SR)
        warmup(librosa.effects.time_stretch, self.y, rate=rate)

    def time_time_stretch(self, rate: float) -> None:
        """Time ``librosa.effects.time_stretch``."""
        librosa.effects.time_stretch(self.y, rate=rate)


class PitchShift:
    """Benchmark ``librosa.effects.pitch_shift``."""

    params = ([-4.0, 4.0],)
    param_names = ("n_steps",)

    def setup(self, n_steps: float) -> None:
        """Generate a 10 s synthetic signal and warm up ``pitch_shift``."""
        self.sr = SR
        self.y = make_signal(duration=10.0, sr=self.sr)
        warmup(librosa.effects.pitch_shift, self.y, sr=self.sr, n_steps=n_steps)

    def time_pitch_shift(self, n_steps: float) -> None:
        """Time ``librosa.effects.pitch_shift``."""
        librosa.effects.pitch_shift(self.y, sr=self.sr, n_steps=n_steps)
