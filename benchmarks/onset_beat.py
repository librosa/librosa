"""Onset detection, beat tracking, and tempogram benchmarks."""

from __future__ import annotations

import librosa

from ._common import SR, make_signal, warmup


class OnsetStrength:
    """Benchmark ``librosa.onset.onset_strength``."""

    def setup(self) -> None:
        """Generate a 30 s rhythmic synthetic signal and warm up ``onset_strength``."""
        self.sr = SR
        self.y = make_signal(duration=30.0, sr=self.sr)
        warmup(librosa.onset.onset_strength, y=self.y, sr=self.sr)

    def time_onset_strength(self) -> None:
        """Time ``librosa.onset.onset_strength``."""
        librosa.onset.onset_strength(y=self.y, sr=self.sr)


class OnsetDetect:
    """Benchmark ``librosa.onset.onset_detect``."""

    def setup(self) -> None:
        """Generate a 30 s rhythmic synthetic signal and warm up ``onset_detect``."""
        self.sr = SR
        self.y = make_signal(duration=30.0, sr=self.sr)
        warmup(librosa.onset.onset_detect, y=self.y, sr=self.sr)

    def time_onset_detect(self) -> None:
        """Time ``librosa.onset.onset_detect``."""
        librosa.onset.onset_detect(y=self.y, sr=self.sr)


class BeatTrack:
    """Benchmark ``librosa.beat.beat_track``."""

    def setup(self) -> None:
        """Generate a 30 s rhythmic synthetic signal and warm up ``beat_track``."""
        self.sr = SR
        self.y = make_signal(duration=30.0, sr=self.sr)
        warmup(librosa.beat.beat_track, y=self.y, sr=self.sr)

    def time_beat_track(self) -> None:
        """Time ``librosa.beat.beat_track``."""
        librosa.beat.beat_track(y=self.y, sr=self.sr)


class Tempogram:
    """Benchmark ``librosa.feature.tempogram``."""

    def setup(self) -> None:
        """Generate a 30 s rhythmic synthetic signal and warm up ``tempogram``."""
        self.sr = SR
        self.y = make_signal(duration=30.0, sr=self.sr)
        warmup(librosa.feature.tempogram, y=self.y, sr=self.sr)

    def time_tempogram(self) -> None:
        """Time ``librosa.feature.tempogram``."""
        librosa.feature.tempogram(y=self.y, sr=self.sr)
