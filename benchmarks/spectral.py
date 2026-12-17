"""Spectral transform benchmarks (STFT, ISTFT, CQT, VQT)."""

from __future__ import annotations

import librosa

from ._common import SR, make_signal, warmup


class STFT:
    """Benchmark Short-Time Fourier Transform (time and peak memory)."""

    params = ([2048, 4096],)
    param_names = ("n_fft",)

    def setup(self, n_fft: int) -> None:
        """Generate a 30 s synthetic signal and warm up ``librosa.stft``."""
        self.y = make_signal(duration=30.0, sr=SR)
        self.hop_length = n_fft // 4
        warmup(librosa.stft, self.y, n_fft=n_fft, hop_length=self.hop_length)

    def time_stft(self, n_fft: int) -> None:
        """Time ``librosa.stft``."""
        librosa.stft(self.y, n_fft=n_fft, hop_length=self.hop_length)

    def peakmem_stft(self, n_fft: int) -> None:
        """Measure peak memory of ``librosa.stft``."""
        librosa.stft(self.y, n_fft=n_fft, hop_length=self.hop_length)


class ISTFT:
    """Benchmark Inverse Short-Time Fourier Transform."""

    params = ([2048],)
    param_names = ("n_fft",)

    def setup(self, n_fft: int) -> None:
        """Precompute STFT of a 15 s synthetic signal and warm up ``librosa.istft``."""
        y = make_signal(duration=15.0, sr=SR)
        self.hop_length = n_fft // 4
        self.D = librosa.stft(y, n_fft=n_fft, hop_length=self.hop_length)
        warmup(librosa.istft, self.D, hop_length=self.hop_length, n_fft=n_fft)

    def time_istft(self, n_fft: int) -> None:
        """Time ``librosa.istft``."""
        librosa.istft(self.D, hop_length=self.hop_length, n_fft=n_fft)


class CQT:
    """Benchmark Constant-Q Transform (time and peak memory)."""

    params = ([12, 24], ["soxr_hq", "kaiser2x"])
    param_names = ("bins_per_octave", "res_type")

    def setup(self, bins_per_octave: int, res_type: str) -> None:
        """Generate a 30 s synthetic signal and warm up ``librosa.cqt``."""
        if res_type == "kaiser2x" and not hasattr(librosa, "resample_2x"):
            raise NotImplementedError("kaiser2x resampling is not available on this revision")
        self.sr = SR
        self.y = make_signal(duration=30.0, sr=self.sr)
        warmup(librosa.cqt, self.y, sr=self.sr, bins_per_octave=bins_per_octave, res_type=res_type)

    def time_cqt(self, bins_per_octave: int, res_type: str) -> None:
        """Time ``librosa.cqt``."""
        librosa.cqt(self.y, sr=self.sr, bins_per_octave=bins_per_octave, res_type=res_type)

    def peakmem_cqt(self, bins_per_octave: int, res_type: str) -> None:
        """Measure peak memory of ``librosa.cqt``."""
        librosa.cqt(self.y, sr=self.sr, bins_per_octave=bins_per_octave, res_type=res_type)


class VQT:
    """Benchmark Variable-Q Transform."""

    params = ([12, 24], ["soxr_hq", "kaiser2x"])
    param_names = ("bins_per_octave", "res_type")

    def setup(self, bins_per_octave: int, res_type: str) -> None:
        """Generate a 30 s synthetic signal and warm up ``librosa.vqt``."""
        if res_type == "kaiser2x" and not hasattr(librosa, "resample_2x"):
            raise NotImplementedError("kaiser2x resampling is not available on this revision")
        self.sr = SR
        self.y = make_signal(duration=30.0, sr=self.sr)
        warmup(librosa.vqt, self.y, sr=self.sr, bins_per_octave=bins_per_octave, res_type=res_type)

    def time_vqt(self, bins_per_octave: int, res_type: str) -> None:
        """Time ``librosa.vqt``."""
        librosa.vqt(self.y, sr=self.sr, bins_per_octave=bins_per_octave, res_type=res_type)
