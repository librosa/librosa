"""Core I/O, resampling, pitch estimation, and cold-import benchmarks."""

from __future__ import annotations

import subprocess
import sys

import librosa

from ._common import SR, fetch_example, make_signal, warmup


class Load:
    """Benchmark audio loading with ``librosa.load``."""

    params = ([None, 22050], [True, False])
    param_names = ("sr", "mono")

    def setup_cache(self) -> str:
        """Pre-fetch example audio file outside timed runs."""
        return fetch_example("vibeace")

    def setup(self, path: str, sr: int | None, mono: bool) -> None:
        """Warm up audio decoding and resampling paths."""
        warmup(librosa.load, path, sr=sr, mono=mono)

    def time_load(self, path: str, sr: int | None, mono: bool) -> None:
        """Time ``librosa.load`` from cached local audio."""
        librosa.load(path, sr=sr, mono=mono)


class Resample:
    """Benchmark audio resampling with ``librosa.resample`` (time and peak memory)."""

    params = (["soxr_hq", "soxr_vhq", "kaiser2x", "polyphase", "fft"], [30.0, 300.0])
    param_names = ("res_type", "duration")

    def setup(self, res_type: str, duration: float) -> None:
        """Generate a 44.1 kHz synthetic signal and warm up resampling."""
        if res_type == "kaiser2x" and not hasattr(librosa, "resample_2x"):
            raise NotImplementedError("kaiser2x resampling is not available on this revision")
        self.orig_sr = 44100
        self.target_sr = SR
        self.y = make_signal(duration=duration, sr=self.orig_sr)
        warmup(
            librosa.resample,
            self.y,
            orig_sr=self.orig_sr,
            target_sr=self.target_sr,
            res_type=res_type,
        )

    def time_resample(self, res_type: str, duration: float) -> None:  # noqa: ARG002
        """Time ``librosa.resample`` from 44.1 kHz to 22.05 kHz."""
        librosa.resample(
            self.y,
            orig_sr=self.orig_sr,
            target_sr=self.target_sr,
            res_type=res_type,
        )

    def peakmem_resample(self, res_type: str, duration: float) -> None:  # noqa: ARG002
        """Measure peak memory of ``librosa.resample`` from 44.1 kHz to 22.05 kHz."""
        librosa.resample(
            self.y,
            orig_sr=self.orig_sr,
            target_sr=self.target_sr,
            res_type=res_type,
        )


class YIN:
    """Benchmark fundamental frequency estimation with ``librosa.yin``."""

    def setup(self) -> None:
        """Generate a 10 s synthetic signal and warm up ``librosa.yin``."""
        self.sr = SR
        self.y = make_signal(duration=10.0, sr=self.sr)
        warmup(librosa.yin, self.y, fmin=65, fmax=2093, sr=self.sr)

    def time_yin(self) -> None:
        """Time ``librosa.yin`` pitch estimation."""
        librosa.yin(self.y, fmin=65, fmax=2093, sr=self.sr)


class ImportTime:
    """Isolated benchmark measuring cold ``import librosa`` latency."""

    number = 1
    repeat = 3
    warmup_time = 0.0

    def time_import(self) -> None:
        """Time a fresh Python subprocess executing ``import librosa``."""
        subprocess.check_call([sys.executable, "-c", "import librosa"])
