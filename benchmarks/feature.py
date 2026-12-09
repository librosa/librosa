"""Feature extraction benchmarks (Mel, MFCC, Chroma, and end-to-end pipelines)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import librosa

from ._common import SR, make_signal, warmup

if TYPE_CHECKING:
    import numpy as np


class MelSpectrogram:
    """Benchmark ``librosa.feature.melspectrogram``."""

    params = ([64, 128],)
    param_names = ("n_mels",)

    def setup(self, n_mels: int) -> None:
        """Generate a 30 s synthetic signal and warm up melspectrogram."""
        self.sr = SR
        self.y = make_signal(duration=30.0, sr=self.sr)
        warmup(librosa.feature.melspectrogram, y=self.y, sr=self.sr, n_mels=n_mels)

    def time_melspectrogram(self, n_mels: int) -> None:
        """Time ``librosa.feature.melspectrogram``."""
        librosa.feature.melspectrogram(y=self.y, sr=self.sr, n_mels=n_mels)


class MFCC:
    """Benchmark ``librosa.feature.mfcc``."""

    params = ([20],)
    param_names = ("n_mfcc",)

    def setup(self, n_mfcc: int) -> None:
        """Generate a 30 s synthetic signal and warm up MFCC."""
        self.sr = SR
        self.y = make_signal(duration=30.0, sr=self.sr)
        warmup(librosa.feature.mfcc, y=self.y, sr=self.sr, n_mfcc=n_mfcc)

    def time_mfcc(self, n_mfcc: int) -> None:
        """Time ``librosa.feature.mfcc``."""
        librosa.feature.mfcc(y=self.y, sr=self.sr, n_mfcc=n_mfcc)


class ChromaSTFT:
    """Benchmark ``librosa.feature.chroma_stft``."""

    params = ([12],)
    param_names = ("n_chroma",)

    def setup(self, n_chroma: int) -> None:
        """Generate a 30 s synthetic signal and warm up ``chroma_stft``."""
        self.sr = SR
        self.y = make_signal(duration=30.0, sr=self.sr)
        warmup(librosa.feature.chroma_stft, y=self.y, sr=self.sr, n_chroma=n_chroma)

    def time_chroma_stft(self, n_chroma: int) -> None:
        """Time ``librosa.feature.chroma_stft``."""
        librosa.feature.chroma_stft(y=self.y, sr=self.sr, n_chroma=n_chroma)


class ChromaCQT:
    """Benchmark ``librosa.feature.chroma_cqt``."""

    params = ([12],)
    param_names = ("n_chroma",)

    def setup(self, n_chroma: int) -> None:
        """Generate a 30 s synthetic signal and warm up ``chroma_cqt``."""
        self.sr = SR
        self.y = make_signal(duration=30.0, sr=self.sr)
        warmup(librosa.feature.chroma_cqt, y=self.y, sr=self.sr, n_chroma=n_chroma)

    def time_chroma_cqt(self, n_chroma: int) -> None:
        """Time ``librosa.feature.chroma_cqt``."""
        librosa.feature.chroma_cqt(y=self.y, sr=self.sr, n_chroma=n_chroma)


class PipelineMelMFCCDelta:
    """Benchmark an end-to-end Mel -> dB -> MFCC -> Delta feature pipeline."""

    @staticmethod
    def _pipeline(y: np.ndarray, sr: int) -> np.ndarray:
        S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        S_db = librosa.power_to_db(S)
        M = librosa.feature.mfcc(S=S_db, n_mfcc=20)
        return librosa.feature.delta(M)

    def setup(self) -> None:
        """Generate a 30 s synthetic signal and warm up the feature pipeline."""
        self.sr = SR
        self.y = make_signal(duration=30.0, sr=self.sr)
        warmup(self._pipeline, self.y, self.sr)

    def time_pipeline(self) -> None:
        """Time the full Mel -> power_to_db -> MFCC -> delta pipeline."""
        self._pipeline(self.y, self.sr)
