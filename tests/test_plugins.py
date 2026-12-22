#!/usr/bin/env python
"""End-to-end integration tests for librosa.plugins.Plugin execution runner."""

from __future__ import annotations

import importlib.metadata
import subprocess
import sys
import types
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, cast

import numpy as np
import pytest

import librosa
import librosa.plugins
from librosa._config import config_context
from librosa.exceptions import (
    ArrayAPIFallbackWarning,
    LibrosaNotImplementedError,
    ParameterError,
    ParameterKeyError,
    ParameterShapeError,
    ParameterTypeError,
    ParameterValueError,
)
from librosa.plugins import (
    ENTRY_POINT_GROUP,
    ArrayOutputSpec,
    BoppOutputSpec,
    Plugin,
    PluginInputSpec,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


# ---------------------------------------------------------------------------
# Entry-point monkeypatching and lightweight fake Array API helpers
# ---------------------------------------------------------------------------


class _MockEntryPoint:
    """Stand-in for ``importlib.metadata.EntryPoint``."""

    def __init__(
        self,
        name: str,
        value: str,
        *,
        loader: Any,
        dist_name: str | None = "demo-plugins",
        dist_version: str | None = "1.2.3",
        group: str = ENTRY_POINT_GROUP,
    ) -> None:
        self.name = name
        self.value = value
        self.group = group
        self._loader = loader
        self.dist = (
            types.SimpleNamespace(name=dist_name, version=dist_version)
            if (dist_name is not None or dist_version is not None)
            else None
        )

    def load(self) -> Any:
        return self._loader


def _patch_entry_points(monkeypatch: pytest.MonkeyPatch, eps: Sequence[_MockEntryPoint]) -> None:
    def _fake_entry_points(*, group: str | None = None) -> list[_MockEntryPoint]:
        if group is None:
            return list(eps)
        return [ep for ep in eps if ep.group == group]

    monkeypatch.setattr(importlib.metadata, "entry_points", _fake_entry_points)


class _FakeDevice:
    def __init__(self, name: str = "cpu") -> None:
        self._name = name

    def __str__(self) -> str:
        return self._name

    def __repr__(self) -> str:
        return f"_FakeDevice({self._name!r})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _FakeDevice) and self._name == other._name


class _FakeArray:
    """Minimal Array API container with canonical namespace ``'array_api'``."""

    def __init__(self, data: np.ndarray[Any, Any], *, device: _FakeDevice | None = None, allow_dlpack: bool = True):
        self._data = np.asarray(data)
        self._device = device if device is not None else _FakeDevice("cpu")
        self._allow_dlpack = allow_dlpack

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(d) for d in self._data.shape)

    @property
    def ndim(self) -> int:
        return self._data.ndim

    @property
    def dtype(self) -> Any:
        return self._data.dtype

    @property
    def device(self) -> _FakeDevice:
        return self._device

    def __array_namespace__(self, api_version: str | None = None) -> Any:
        return _FAKE_XP

    def __getitem__(self, key: Any) -> _FakeArray:
        return _FakeArray(self._data[key], device=self._device, allow_dlpack=self._allow_dlpack)

    def __dlpack__(self, stream: Any = None) -> Any:
        if not self._allow_dlpack or self._device._name != "cpu":
            raise BufferError("DLPack unavailable for fake array.")
        return self._data.__dlpack__(stream=stream)

    def __dlpack_device__(self) -> tuple[int, int]:
        if self._device._name != "cpu":
            return (2, 0)
        return (1, 0)

    def to_device(self, dev: Any, *, stream: Any = None) -> _FakeArray:  # noqa: ARG002
        name = dev._name if isinstance(dev, _FakeDevice) else str(dev)
        return _FakeArray(self._data.copy(), device=_FakeDevice(name), allow_dlpack=self._allow_dlpack)


class _FakeXPNamespace(types.ModuleType):
    float32 = np.float32
    float64 = np.float64

    def __init__(self) -> None:
        super().__init__("_fake_array_api_ns")

    def asarray(self, obj: Any, *, dtype: Any = None, copy: bool | None = None, device: Any = None) -> _FakeArray:
        data = obj._data if isinstance(obj, _FakeArray) else obj
        arr = np.array(data, dtype=dtype, copy=True) if copy else np.asarray(data, dtype=dtype)
        dev = device if isinstance(device, _FakeDevice) else _FakeDevice(str(device) if device is not None else "cpu")
        return _FakeArray(arr, device=dev)

    def from_dlpack(self, obj: Any) -> _FakeArray:
        return _FakeArray(np.from_dlpack(obj), device=_FakeDevice("cpu"))

    def isdtype(self, dtype: Any, kind: Any) -> bool:
        kinds = kind if isinstance(kind, tuple) else (kind,)
        if "real floating" in kinds and np.issubdtype(dtype, np.floating):
            return True
        return bool("complex floating" in kinds and np.issubdtype(dtype, np.complexfloating))

    def astype(self, x: _FakeArray, dtype: Any, *, copy: bool = True) -> _FakeArray:
        return _FakeArray(x._data.astype(dtype, copy=copy), device=x._device, allow_dlpack=x._allow_dlpack)

    def mean(self, x: _FakeArray, *, axis: Any = None) -> _FakeArray:
        return _FakeArray(np.mean(x._data, axis=axis), device=x._device, allow_dlpack=x._allow_dlpack)

    def stack(self, arrays: Sequence[_FakeArray], *, axis: int = 0) -> _FakeArray:
        first = arrays[0]
        return _FakeArray(
            np.stack([a._data for a in arrays], axis=axis),
            device=first._device,
            allow_dlpack=first._allow_dlpack,
        )

    def concat(self, arrays: Sequence[_FakeArray], *, axis: int = 0) -> _FakeArray:
        first = arrays[0]
        return _FakeArray(
            np.concatenate([a._data for a in arrays], axis=axis),
            device=first._device,
            allow_dlpack=first._allow_dlpack,
        )

    def reshape(self, x: _FakeArray, shape: tuple[int, ...]) -> _FakeArray:
        return _FakeArray(x._data.reshape(shape), device=x._device, allow_dlpack=x._allow_dlpack)

    def zeros(self, shape: tuple[int, ...], *, dtype: Any = None, device: Any = None) -> _FakeArray:
        dev = device if isinstance(device, _FakeDevice) else _FakeDevice(str(device) if device is not None else "cpu")
        return _FakeArray(np.zeros(shape, dtype=dtype), device=dev)


_FAKE_XP = _FakeXPNamespace()


# ---------------------------------------------------------------------------
# Reference Mock Plugin Implementations (a, b, c, d)
# ---------------------------------------------------------------------------


class _ChordEstimatorPlugin:
    """(a) Single-output BOPP chord estimator."""

    name: ClassVar[str] = "chord-estimator"
    description: ClassVar[str] = "Chord estimator returning a BOPP chord annotation."
    input_spec: ClassVar[PluginInputSpec] = PluginInputSpec(
        namespaces=frozenset({"numpy"}),
        dtypes=("float32",),
        sr=44100,
        channels=1,
        batchable=False,
        requires_contiguous=True,
    )
    outputs: ClassVar[Mapping[str, BoppOutputSpec | ArrayOutputSpec]] = {
        "chords": BoppOutputSpec(
            description="Predicted chord intervals",
            payload="chord",
            extent="time_interval",
            confidence="likelihood",
            disjoint=True,
            exhaustive=True,
            groupings=frozenset({"section"}),
        )
    }

    def __init__(
        self,
        *,
        threshold: float = 0.5,
        model_path: Path | None = None,
        preset_metadata: bool = False,
        use_get_params: bool = True,
    ) -> None:
        self.threshold = threshold
        self.model_path = model_path
        self.preset_metadata = preset_metadata
        self._use_get_params = use_get_params
        self.last_sr: int | None = None
        self.last_shape: tuple[int, ...] | None = None
        self.last_kwargs: dict[str, Any] = {}

    def get_params(self) -> dict[str, Any]:
        if not self._use_get_params:
            raise AssertionError("get_params should not be called when deleted")
        return {
            "threshold": np.float32(self.threshold),
            "model_path": self.model_path,
            "tags": {"pop", "rock"},
            "non_finite": float("nan"),
        }

    def predict(
        self,
        y: np.ndarray[Any, Any],
        sr: int,
        *,
        outputs: Sequence[str] | None = None,  # noqa: ARG002
        **kwargs: Any,
    ) -> dict[str, Any]:
        bopp = pytest.importorskip("bopp")

        self.last_sr = sr
        self.last_shape = y.shape
        self.last_kwargs = dict(kwargs)
        duration = float(y.shape[-1] / sr)
        grp = bopp.create_grouping("section", ids=[0, 0], disjoint=True, exhaustive=True)
        extra: dict[str, Any] = {}
        if self.preset_metadata:
            extra["metadata"] = bopp.create_metadata(
                "algorithm",
                algorithm_id="custom-chord-model",
                version="9.9.9",
                parameters={"preset": True},
            )
        ann = bopp.create(
            media_id="audio:chord_test",
            payload_type="chord",
            value=["C:maj", "G:maj"],
            extent_type="time_interval",
            time=[0.0, duration / 2.0],
            duration=[duration / 2.0, duration / 2.0],
            disjoint=True,
            exhaustive=True,
            min_time=0.0,
            max_time=duration,
            confidence_type="likelihood",
            confidence=[0.9, 0.85],
            groupings=[grp],
            **extra,
        )
        return {"chords": ann}


class _BeatEstimatorPlugin:
    """(b) Multi-output heterogeneous beat, tempo, and activation plugin with intra-dict parents."""

    name: ClassVar[str] = "beat-estimator"
    description: ClassVar[str] = "Multi-output beat, tempo, and activation estimator."
    input_spec: ClassVar[PluginInputSpec] = PluginInputSpec(
        namespaces=frozenset({"numpy"}),
        dtypes=("float32",),
        sr=22050,
        channels=1,
        batchable=False,
    )
    outputs: ClassVar[Mapping[str, BoppOutputSpec | ArrayOutputSpec]] = {
        "beats": BoppOutputSpec(
            description="Beat timestamps",
            payload="beat",
            extent="time",
            disjoint=True,
            exhaustive=False,
        ),
        "tempo": BoppOutputSpec(
            description="Global tempo derived from beats",
            payload="tempo",
            extent="time",
            disjoint=True,
            exhaustive=False,
        ),
        "activations": ArrayOutputSpec(
            description="Beat/downbeat frame activations at 50 Hz",
            axes=("class", "time"),
            rate=50.0,
        ),
    }

    def __init__(self, *, dbn: bool = True) -> None:
        self.dbn = dbn
        self.last_old_beats_id: str | None = None

    def predict(
        self,
        y: np.ndarray[Any, Any],
        sr: int,
        *,
        outputs: Sequence[str] | None = None,
        **kwargs: Any,  # noqa: ARG002
    ) -> dict[str, Any]:
        bopp = pytest.importorskip("bopp")

        requested = set(self.outputs if outputs is None else outputs)
        duration = float(y.shape[-1] / sr)
        n_frames = max(1, round(duration * 50.0))
        out: dict[str, Any] = {}

        beats_ann = None
        if "beats" in requested or "tempo" in requested:
            beats_ann = bopp.create(
                media_id="audio:beat_test",
                payload_type="beat",
                value=[1, 2, 3, 4],
                extent_type="time",
                time=[0.0, 0.5, 1.0, 1.5],
                disjoint=True,
                exhaustive=False,
                min_time=0.0,
                max_time=max(duration, 1.5),
            )
            self.last_old_beats_id = str(beats_ann.id)

        if "beats" in requested:
            out["beats"] = beats_ann
        if "tempo" in requested:
            assert beats_ann is not None
            out["tempo"] = bopp.create(
                media_id="audio:beat_test",
                payload_type="tempo",
                value=[120.0],
                extent_type="time",
                time=[0.0],
                disjoint=True,
                exhaustive=False,
                min_time=0.0,
                max_time=max(duration, 1.5),
                parents=[str(beats_ann.id)],
            )
        if "activations" in requested:
            out["activations"] = np.linspace(0.0, 1.0, 2 * n_frames, dtype=np.float32).reshape(2, n_frames)
        # Also test ignoring extra unrequested outputs when backend computes everything
        return out


class _StereoSeparatorPlugin:
    """(c) Stereo audio separator: channels=2, rate='input'."""

    name: ClassVar[str] = "stereo-separator"
    description: ClassVar[str] = "4-stem stereo audio source separator."
    input_spec: ClassVar[PluginInputSpec] = PluginInputSpec(
        namespaces=frozenset({"numpy"}),
        dtypes=("float32",),
        sr=44100,
        channels=2,
        batchable=False,
    )
    outputs: ClassVar[Mapping[str, BoppOutputSpec | ArrayOutputSpec]] = {
        "stems": ArrayOutputSpec(
            description="Separated stereo stems (drums, bass, other, vocals)",
            axes=("stem", "channel", "time"),
            rate="input",
        )
    }

    def __init__(self, *, n_stems: int = 4, trim_delta: int = 0) -> None:
        self.n_stems = n_stems
        self.trim_delta = trim_delta
        self.last_input_shape: tuple[int, ...] | None = None
        self.last_sr: int | None = None

    def predict(
        self,
        y: np.ndarray[Any, Any],
        sr: int,
        *,
        outputs: Sequence[str] | None = None,  # noqa: ARG002
        **kwargs: Any,  # noqa: ARG002
    ) -> dict[str, Any]:
        self.last_input_shape = y.shape
        self.last_sr = sr
        # Produce distinct left/right channels per stem to prove no silent mono downmix.
        scales = np.arange(1, self.n_stems + 1, dtype=np.float32)[:, None, None]
        stems = np.broadcast_to(y[None, :, :], (self.n_stems, *y.shape)).copy() * scales
        stems[:, 1, :] *= -1.0
        if self.trim_delta < 0:
            stems = stems[..., : self.trim_delta]
        elif self.trim_delta > 0:
            pad = np.zeros((*stems.shape[:-1], self.trim_delta), dtype=stems.dtype)
            stems = np.concatenate([stems, pad], axis=-1)
        return {"stems": stems}


class _FramedRatePlugin:
    """(d) Parameterized frame-rate plugin overriding ``resolve_output_spec``."""

    name: ClassVar[str] = "framed-extractor"
    description: ClassVar[str] = "Framewise feature extractor with dynamic hop_length rate."
    input_spec: ClassVar[PluginInputSpec] = PluginInputSpec(
        namespaces=frozenset({"array_api"}),
        dtypes=("float32", "float64"),
        sr=16000,
        channels=1,
        batchable=True,
    )
    outputs: ClassVar[Mapping[str, BoppOutputSpec | ArrayOutputSpec]] = {
        "frames": ArrayOutputSpec(
            description="Framewise features",
            axes=("feature", "time"),
            rate=None,
        )
    }

    def __init__(self, *, hop_length: int = 160, n_features: int = 3) -> None:
        self.hop_length = hop_length
        self.n_features = n_features
        self.predict_calls = 0

    def resolve_output_spec(self, output: str) -> ArrayOutputSpec:
        assert output == "frames"
        return ArrayOutputSpec(
            description=f"Framewise features (hop={self.hop_length})",
            axes=("feature", "time"),
            rate=16000.0 / self.hop_length,
        )

    def predict(
        self,
        y: Any,
        sr: int,  # noqa: ARG002
        *,
        outputs: Sequence[str] | None = None,  # noqa: ARG002
        **kwargs: Any,  # noqa: ARG002
    ) -> dict[str, Any]:
        self.predict_calls += 1
        xp = y.__array_namespace__()
        n_frames = max(1, y.shape[-1] // self.hop_length)
        # Keep everything purely inside the caller's Array API namespace.
        if y.ndim == 1:
            trimmed = y[: n_frames * self.hop_length]
            framed = xp.reshape(trimmed, (n_frames, self.hop_length))
            energy = xp.mean(framed, axis=-1)
            out = xp.stack([energy for _ in range(self.n_features)], axis=0)
        else:
            batch = y.shape[0]
            trimmed = y[:, : n_frames * self.hop_length]
            framed = xp.reshape(trimmed, (batch, n_frames, self.hop_length))
            energy = xp.mean(framed, axis=-1)
            out = xp.stack([energy for _ in range(self.n_features)], axis=1)
        return {"frames": out}


# ---------------------------------------------------------------------------
# 1. Single-output BOPP chord estimator: metadata & conditioning parents
# ---------------------------------------------------------------------------


def test_chord_single_bopp_metadata_resampling_and_conditioning_parents(
    monkeypatch: pytest.MonkeyPatch,
    rng: np.random.Generator,
):
    bopp = pytest.importorskip("bopp")
    _patch_entry_points(
        monkeypatch,
        [
            _MockEntryPoint(
                "chord-estimator",
                "chord_pkg:ChordEstimator",
                loader=_ChordEstimatorPlugin,
                dist_name="chord-pkg",
                dist_version="2.0.1",
            )
        ],
    )

    model_path = Path("models/model.pt")
    plugin = librosa.plugins.load("chord-estimator", threshold=0.75, model_path=model_path)

    # Power-of-2 resampling (22050 -> 44100 via kaiser2x) + stereo downmix in channel_mode="mono"
    y_stereo = rng.standard_normal((2, 22050)).astype(np.float32)
    cond = bopp.create(
        media_id="audio:chord_test",
        payload_type="beat",
        value=[1, 2],
        extent_type="time",
        time=[0.0, 0.5],
        disjoint=True,
        exhaustive=False,
    )
    cond_unset_id = bopp.create(
        media_id="audio:chord_test",
        payload_type="tempo",
        value=[120.0],
        extent_type="time",
        time=[0.0],
        disjoint=True,
        exhaustive=False,
        generate_id=False,
    )
    expected_unset_id = bopp.compute_annotation_id(cond_unset_id)

    ann: Any = plugin.annotate(
        y_stereo,
        22050,
        beats=cond,
        extra_conditioning={"priors": [cond_unset_id, cond]},
    )

    assert isinstance(plugin.backend, _ChordEstimatorPlugin)
    assert plugin.backend.last_sr == 44100
    assert plugin.backend.last_shape == (44100,)
    assert bopp.validate(ann)
    assert bopp.validate_annotation_id(ann)
    assert ann.metadata.algorithm_id == "chord-pkg:_ChordEstimatorPlugin"
    assert ann.metadata.version == "2.0.1"
    assert ann.metadata.parameters == {
        "threshold": pytest.approx(0.75),
        "model_path": str(model_path),
        "tags": ["pop", "rock"],
        "non_finite": "nan",
    }
    assert ann.parents == [str(cond.id), expected_unset_id]

    # Echoed conditioning annotation must never become its own parent
    class _EchoBoppPlugin:
        name: ClassVar[str] = "echo"
        description: ClassVar[str] = "Echoes conditioning annotation back."
        input_spec: ClassVar[PluginInputSpec] = PluginInputSpec(sr=None, channels=1)
        outputs: ClassVar[Mapping[str, BoppOutputSpec | ArrayOutputSpec]] = {
            "beats": BoppOutputSpec(description="Echoed beats", payload="beat", extent="time")
        }

        def predict(self, y: Any, sr: int, *, outputs: Sequence[str] | None = None, **kwargs: Any) -> dict[str, Any]:  # noqa: ARG002
            return {"beats": kwargs["prior"]}

    echoed: Any = Plugin(_EchoBoppPlugin()).annotate(np.zeros(64, dtype=np.float32), 22050, prior=cond)
    assert getattr(echoed, "parents", None) is None or str(cond.id) not in (echoed.parents or [])
    assert bopp.validate(echoed) and bopp.validate_annotation_id(echoed)

    # Non-power-of-2 resampling (16000 -> 44100 via soxr_hq) and preserving preset metadata
    plugin_preset = librosa.plugins.load("chord-estimator", preset_metadata=True)
    y_16k = rng.standard_normal(16000).astype(np.float32)
    ann_preset: Any = plugin_preset.annotate(y_16k, 16000)
    assert isinstance(plugin_preset.backend, _ChordEstimatorPlugin)
    assert plugin_preset.backend.last_sr == 44100
    assert ann_preset.metadata.algorithm_id == "custom-chord-model"
    assert ann_preset.metadata.version == "9.9.9"
    assert bopp.validate_annotation_id(ann_preset)

    # Fallback to init_kwargs when backend has no get_params()
    class _NoGetParamsChord(_ChordEstimatorPlugin):
        name: ClassVar[str] = "chord-init"
        get_params = None  # type: ignore[assignment]

    _patch_entry_points(
        monkeypatch,
        [
            _MockEntryPoint(
                "chord-init",
                "chord_pkg:ChordEstimator",
                loader=_NoGetParamsChord,
                dist_name=None,
                dist_version=None,
            )
        ],
    )
    p_init = librosa.plugins.load("chord-init", threshold=0.25)
    ann_init: Any = p_init.annotate(rng.standard_normal(44100).astype(np.float32), 44100)
    assert ann_init.metadata.algorithm_id == _NoGetParamsChord.__qualname__
    assert ann_init.metadata.version == "unknown"
    assert ann_init.metadata.parameters == {"threshold": 0.25}


# ---------------------------------------------------------------------------
# 2. Multi-output heterogeneous beat plugin & intra-dict parents
# ---------------------------------------------------------------------------


def test_beat_multi_output_parents_remapping_and_strict_accessors(
    monkeypatch: pytest.MonkeyPatch,
    rng: np.random.Generator,
):
    bopp = pytest.importorskip("bopp")
    _patch_entry_points(
        monkeypatch,
        [
            _MockEntryPoint(
                "beat-estimator",
                "beat_pkg:BeatEstimator",
                loader=_BeatEstimatorPlugin,
                dist_name="beat-pkg",
                dist_version="0.4.0",
            )
        ],
    )

    plugin = librosa.plugins.load("beat-estimator", dbn=True)
    y = rng.standard_normal(22050 * 2).astype(np.float32)

    # Conditioning annotation forces ID updates AND metadata injection also updates beats.id
    cond = bopp.create(
        media_id="audio:beat_test",
        payload_type="key_mode",
        value=["C:major"],
        extent_type="time",
        time=[0.0],
        disjoint=True,
        exhaustive=False,
    )
    res = plugin.run(y, 22050, key_prior=cond)
    assert set(res) == {"beats", "tempo", "activations"}

    beats_ann = res["beats"]
    tempo_ann = res["tempo"]
    acts = res["activations"]

    # beats.id changed due to metadata injection + conditioning parent; tempo.parents MUST point to new beats.id!
    assert isinstance(plugin.backend, _BeatEstimatorPlugin)
    assert str(beats_ann.id) != plugin.backend.last_old_beats_id
    assert beats_ann.parents == [str(cond.id)]
    assert tempo_ann.parents == [str(beats_ann.id), str(cond.id)]
    assert bopp.validate(beats_ann) and bopp.validate_annotation_id(beats_ann)
    assert bopp.validate(tempo_ann) and bopp.validate_annotation_id(tempo_ann)
    assert isinstance(acts, np.ndarray)
    assert acts.shape == (2, 100)

    # rate() contract
    assert plugin.rate("activations") == 50.0
    with pytest.raises(ParameterError, match="BoppOutputSpec"):
        plugin.rate("beats")
    with pytest.raises(ParameterKeyError, match="Unknown output"):
        plugin.rate("nonexistent")

    # annotate() / extract() strict return-type enforcement
    with pytest.raises(ParameterError, match="multiple BoppOutputSpec"):
        plugin.annotate(y, 22050)
    beats_only: Any = plugin.annotate(y, 22050, output="beats")
    assert beats_only.payload.value == [1, 2, 3, 4]
    with pytest.raises(TypeError, match="ArrayOutputSpec"):
        plugin.annotate(y, 22050, output="activations")

    # Single ArrayOutputSpec resolves output=None automatically
    extracted = plugin.extract(y, 22050)
    assert isinstance(extracted, np.ndarray)
    assert extracted.shape == (2, 100)
    with pytest.raises(TypeError, match="BoppOutputSpec"):
        plugin.extract(y, 22050, output="beats")
    with pytest.raises(ParameterError, match="no ArrayOutputSpec"):
        Plugin(_ChordEstimatorPlugin()).extract(y, 22050)
    with pytest.raises(ParameterError, match="no BoppOutputSpec"):
        Plugin(_StereoSeparatorPlugin()).annotate(rng.standard_normal((2, 1000)).astype(np.float32), 44100)


def test_bopp_three_hop_intra_dict_parent_chain_remapping():
    """Verify multi-hop DAG chains (A -> B -> C) converge cleanly after content-hash updates."""
    bopp = pytest.importorskip("bopp")

    class _ChainPlugin:
        name: ClassVar[str] = "chain"
        description: ClassVar[str] = "Three-hop BOPP parent chain."
        input_spec: ClassVar[PluginInputSpec] = PluginInputSpec(sr=None, channels=1)
        outputs: ClassVar[Mapping[str, BoppOutputSpec | ArrayOutputSpec]] = {
            "a": BoppOutputSpec(description="Stage A", payload="beat", extent="time"),
            "b": BoppOutputSpec(description="Stage B", payload="tempo", extent="time"),
            "c": BoppOutputSpec(description="Stage C", payload="tag", extent="time"),
        }

        def predict(
            self,
            y: Any,  # noqa: ARG002
            sr: int,  # noqa: ARG002
            *,
            outputs: Sequence[str] | None = None,  # noqa: ARG002
            **kwargs: Any,  # noqa: ARG002
        ) -> dict[str, Any]:
            ann_a = bopp.create(
                media_id="audio:chain",
                payload_type="beat",
                value=[1],
                extent_type="time",
                time=[0.5],
                disjoint=True,
                exhaustive=False,
            )
            ann_b = bopp.create(
                media_id="audio:chain",
                payload_type="tempo",
                value=[120.0],
                extent_type="time",
                time=[0.0],
                disjoint=True,
                exhaustive=False,
                parents=[str(ann_a.id)],
            )
            ann_c = bopp.create(
                media_id="audio:chain",
                payload_type="tag",
                value=["steady"],
                extent_type="time",
                time=[0.0],
                disjoint=True,
                exhaustive=False,
                parents=[str(ann_b.id)],
            )
            # Deliberately return in reverse topological order to stress convergence
            return {"c": ann_c, "b": ann_b, "a": ann_a}

    plugin = Plugin(_ChainPlugin())
    res = plugin.run(np.zeros(1024, dtype=np.float32), 22050)
    assert res["b"].parents == [str(res["a"].id)]
    assert res["c"].parents == [str(res["b"].id)]
    for ann in res.values():
        assert bopp.validate(ann) and bopp.validate_annotation_id(ann)


# ---------------------------------------------------------------------------
# 3. Stereo separator: channels=2, rate='input', shape[-1]
# ---------------------------------------------------------------------------


def test_stereo_separator_promotion_no_downmix_and_rate_input_restoration(
    monkeypatch: pytest.MonkeyPatch,
    rng: np.random.Generator,
):
    _patch_entry_points(
        monkeypatch,
        [_MockEntryPoint("stereo-separator", "sep_pkg:StereoSeparator", loader=_StereoSeparatorPlugin)],
    )
    plugin = librosa.plugins.load("stereo-separator", n_stems=4)

    # rate() with rate="input"
    with pytest.raises(ParameterValueError, match="pass sr="):
        plugin.rate("stems")
    assert plugin.rate("stems", sr=22050) == 22050.0
    assert plugin.rate("stems", sr=48000) == 48000.0

    # Mono 1D input at 16 kHz with odd length -> promoted to stereo, resampled to 44.1 kHz,
    # resampled back to 16 kHz, trimmed/padded to exact original length, and stereo NOT downmixed!
    y_mono = rng.standard_normal(1003).astype(np.float32)
    stems = plugin.extract(y_mono, 16000)
    assert isinstance(plugin.backend, _StereoSeparatorPlugin)
    assert plugin.backend.last_sr == 44100
    assert plugin.backend.last_input_shape is not None
    assert plugin.backend.last_input_shape[0] == 2
    assert stems.shape == (4, 2, 1003)
    # Right channel was negated in backend -> proves stereo channels are preserved distinctly
    np.testing.assert_allclose(stems[:, 1, :], -stems[:, 0, :], atol=1e-4)

    # Single-channel (1, N) promoted to stereo (2, N)
    y_1ch = rng.standard_normal((1, 2048)).astype(np.float32)
    stems_1ch = plugin.extract(y_1ch, 44100)
    assert stems_1ch.shape == (4, 2, 2048)

    # Exact stereo (2, N) passes through even with channel_mode="error"
    y_stereo = rng.standard_normal((2, 2048)).astype(np.float32)
    stems_st = plugin.extract(y_stereo, 44100, channel_mode="error")
    assert stems_st.shape == (4, 2, 2048)

    # Padding & trimming on axis -1 when backend shifts output length
    plugin_short = librosa.plugins.load("stereo-separator", n_stems=2, trim_delta=-7)
    out_padded = plugin_short.extract(y_stereo, 44100)
    assert out_padded.shape == (2, 2, 2048)
    np.testing.assert_array_equal(out_padded[..., -7:], 0.0)

    plugin_long = librosa.plugins.load("stereo-separator", n_stems=2, trim_delta=9)
    out_trimmed = plugin_long.extract(y_stereo, 44100)
    assert out_trimmed.shape == (2, 2, 2048)

    # Error modes for channels=2
    with pytest.raises(ParameterError, match="channel_mode='error'"):
        plugin.extract(y_mono, 44100, channel_mode="error")
    with pytest.raises(ParameterError, match="channel_mode='error'"):
        plugin.extract(y_1ch, 44100, channel_mode="error")
    with pytest.raises(ParameterShapeError, match="3 channels"):
        plugin.extract(rng.standard_normal((3, 512)).astype(np.float32), 44100)
    with pytest.raises(ParameterShapeError, match="1D or 2D"):
        plugin.extract(rng.standard_normal((2, 2, 512)).astype(np.float32), 44100)


# ---------------------------------------------------------------------------
# 4. Parameterized frame-rate plugin (resolve_output_spec)
# ---------------------------------------------------------------------------


def test_parameterized_resolve_output_spec_and_rate(
    monkeypatch: pytest.MonkeyPatch,
    rng: np.random.Generator,
):
    _patch_entry_points(
        monkeypatch,
        [_MockEntryPoint("framed-extractor", "framed:Framed", loader=_FramedRatePlugin)],
    )
    p160 = librosa.plugins.load("framed-extractor", hop_length=160)
    p320 = librosa.plugins.load("framed-extractor", hop_length=320)

    static_spec = p160.outputs["frames"]
    resolved_spec = p160.resolve_output_spec("frames")
    assert isinstance(static_spec, ArrayOutputSpec) and static_spec.rate is None  # static class spec
    assert isinstance(resolved_spec, ArrayOutputSpec) and resolved_spec.rate == 100.0
    assert p160.rate("frames") == 100.0
    assert p320.rate("frames") == 50.0

    y = rng.standard_normal(16000).astype(np.float32)
    out = p160.extract(y, 16000)
    assert out.shape == (3, 100)

    # Invalid resolve_output_spec return types rejected
    class _BadResolverPlugin(_FramedRatePlugin):
        def resolve_output_spec(self, output: str) -> Any:  # noqa: ARG002
            return BoppOutputSpec(description="wrong kind", payload="beat")

    with pytest.raises(ParameterTypeError, match="contradicting static"):
        Plugin(_BadResolverPlugin()).resolve_output_spec("frames")

    class _NonSpecResolverPlugin(_FramedRatePlugin):
        def resolve_output_spec(self, output: str) -> Any:  # noqa: ARG002
            return "not-a-spec"

    with pytest.raises(ParameterTypeError, match="must return a BoppOutputSpec or ArrayOutputSpec"):
        Plugin(_NonSpecResolverPlugin()).resolve_output_spec("frames")


# ---------------------------------------------------------------------------
# 5. Channel modes (mono, independent batchable/non-batchable, BOPP concat, error)
# ---------------------------------------------------------------------------


def test_channel_modes_independent_batchable_nonbatchable_and_bopp(
    monkeypatch: pytest.MonkeyPatch,
    rng: np.random.Generator,
):
    # Batchable ArrayOutputSpec plugin: (2, 3, 1600) -> single batched call with (6, 1600) -> (2, 3, 3, 10)
    batch_backend = _FramedRatePlugin(hop_length=160, n_features=3)
    batch_plugin = Plugin(batch_backend)
    y_3d = rng.standard_normal((2, 3, 1600)).astype(np.float32)
    out_batched = batch_plugin.extract(y_3d, 16000, channel_mode="independent")
    assert batch_backend.predict_calls == 1
    assert out_batched.shape == (2, 3, 3, 10)

    # channel_mode="error" rejects 2D+ for channels=1
    with pytest.raises(ParameterError, match="channel_mode='error'"):
        batch_plugin.extract(y_3d, 16000, channel_mode="error")

    # Non-batchable ArrayOutputSpec plugin: iterates per slice and reshapes to (*leading, *core)
    class _NonBatchableFramed(_FramedRatePlugin):
        input_spec: ClassVar[PluginInputSpec] = PluginInputSpec(
            namespaces=frozenset({"array_api"}),
            dtypes=("float32", "float64"),
            sr=16000,
            channels=1,
            batchable=False,
        )

    iter_backend = _NonBatchableFramed(hop_length=160, n_features=3)
    iter_plugin = Plugin(iter_backend)
    out_iter = iter_plugin.extract(y_3d, 16000, channel_mode="independent")
    assert iter_backend.predict_calls == 6
    assert out_iter.shape == (2, 3, 3, 10)
    np.testing.assert_allclose(out_iter, out_batched)

    # Empty channel axis rejected
    with pytest.raises(ParameterShapeError, match="empty channel axis"):
        batch_plugin.extract(np.zeros((0, 1600), dtype=np.float32), 16000, channel_mode="independent")

    # BOPP independent channel_mode checks
    bopp = pytest.importorskip("bopp")
    chord_plugin = Plugin(_ChordEstimatorPlugin())
    y_2d = rng.standard_normal((2, 44100)).astype(np.float32)
    y_3d_bopp = rng.standard_normal((2, 2, 44100)).astype(np.float32)

    with pytest.raises(ParameterError, match="at most 2D"):
        chord_plugin.annotate(y_3d_bopp, 44100, channel_mode="independent")

    if not hasattr(bopp, "concat"):
        with pytest.raises(NotImplementedError, match=r"bopp>=0\.2"):
            chord_plugin.annotate(y_2d, 44100, channel_mode="independent")

    # Simulate bopp>=0.2 with bopp.concat(..., group_key="channel"), including mixed Bopp + Array outputs
    concat_calls: list[tuple[list[Any], str]] = []

    def _fake_concat(anns: list[Any], *, group_key: str) -> Any:
        concat_calls.append((list(anns), group_key))
        return anns[0]

    monkeypatch.setattr(bopp, "concat", _fake_concat, raising=False)
    merged = chord_plugin.annotate(y_2d, 44100, channel_mode="independent")
    assert len(concat_calls) == 1
    anns_passed, gkey = concat_calls[0]
    assert gkey == "channel"
    assert len(anns_passed) == 2
    assert all(bopp.validate(a) and a.metadata.algorithm_id == "_ChordEstimatorPlugin" for a in anns_passed)
    assert merged is anns_passed[0]

    # Mixed Bopp + Array outputs under channel_mode="independent" with bopp.concat
    beat_plugin = Plugin(_BeatEstimatorPlugin())
    mixed_res = beat_plugin.run(rng.standard_normal((2, 22050)).astype(np.float32), 22050, channel_mode="independent")
    assert set(mixed_res) == {"beats", "tempo", "activations"}
    assert mixed_res["activations"].shape == (2, 2, 50)


# ---------------------------------------------------------------------------
# 6. Array API container-in == container-out, strict_array_api & warnings
# ---------------------------------------------------------------------------


@pytest.mark.array_api
def test_fake_array_api_container_roundtrip_strict_and_fallback(rng: np.random.Generator):
    """Exercise generic 'array_api' container-in == container-out, strict mode, and fallback without external deps."""
    # (1) Pure 'array_api' plugin: zero-copy pass-through under strict_array_api=True (mono, stereo, independent)
    framed = Plugin(_FramedRatePlugin(hop_length=160, n_features=2))
    y_fake = _FakeArray(rng.standard_normal((2, 1600)).astype(np.float32))
    with config_context(strict_array_api=True):
        out_mono = framed.extract(y_fake, 16000, channel_mode="mono")
        out_indep = framed.extract(y_fake, 16000, channel_mode="independent")
    assert isinstance(out_mono, _FakeArray)
    assert out_mono.shape == (2, 10)
    assert isinstance(out_indep, _FakeArray)
    assert out_indep.shape == (2, 2, 10)

    # Non-floating non-NumPy mono downmix casts to float32 before mean()
    y_fake_int = _FakeArray(np.ones((2, 1600), dtype=np.int16))
    with config_context(strict_array_api=True):
        out_int = framed.extract(y_fake_int, 16000, channel_mode="mono")
    assert isinstance(out_int, _FakeArray)
    assert out_int.shape == (2, 10)

    # (2) NumPy-only plugin with CPU DLPack-capable _FakeArray at matching sr -> zero warning even in strict mode!
    sep_plugin = Plugin(_StereoSeparatorPlugin(n_stems=2))
    y_fake_44k = _FakeArray(rng.standard_normal(4410).astype(np.float32))
    y_fake_1ch = _FakeArray(rng.standard_normal((1, 4410)).astype(np.float32))
    with config_context(strict_array_api=True):
        stems_fake = sep_plugin.extract(y_fake_44k, 44100)
        stems_1ch = sep_plugin.extract(y_fake_1ch, 44100)
    assert isinstance(stems_fake, _FakeArray)
    assert stems_fake.shape == (2, 2, 4410)
    assert isinstance(stems_1ch, _FakeArray)
    assert stems_1ch.shape == (2, 2, 4410)

    # (3) Resampling non-NumPy input emits ONE ArrayAPIFallbackWarning pointing to caller (no redundant bounce)
    y_fake_22k = _FakeArray(rng.standard_normal(2205).astype(np.float32))
    with config_context(strict_array_api=True), pytest.raises(LibrosaNotImplementedError, match="resampling"):
        sep_plugin.extract(y_fake_22k, 22050)
    with pytest.warns(ArrayAPIFallbackWarning, match="resampling") as rec_extract:
        stems_resampled = sep_plugin.extract(y_fake_22k, 22050)
    assert isinstance(stems_resampled, _FakeArray)
    assert stems_resampled.shape == (2, 2, 2205)
    assert len(rec_extract) == 1
    assert rec_extract[0].filename == __file__

    # Verify warning stacklevel points to caller for run() and channel_mode="independent" too
    with pytest.warns(ArrayAPIFallbackWarning, match="resampling") as rec_run:
        sep_plugin.run(y_fake_22k, 22050)
    assert len(rec_run) == 1
    assert rec_run[0].filename == __file__

    # Non-CPU _FakeArray resampled into CPU NumPy plugin emits only ONE input warning (wrap_output=False)
    y_fake_cuda_22k = _FakeArray(
        rng.standard_normal(2205).astype(np.float32), device=_FakeDevice("cuda:0"), allow_dlpack=False
    )
    with pytest.warns(ArrayAPIFallbackWarning, match="resampling") as rec_single_bounce:
        out_single_bounce = sep_plugin.extract(y_fake_cuda_22k, 22050, xp="numpy")
    assert isinstance(out_single_bounce, np.ndarray)
    assert len(rec_single_bounce) == 1
    assert rec_single_bounce[0].filename == __file__

    # (4) Non-NumPy padding on axis -1 when backend shortens rate='input' output
    class _ShortFakePlugin:
        name: ClassVar[str] = "short-fake"
        description: ClassVar[str] = "Returns slightly shorter rate='input' output."
        input_spec: ClassVar[PluginInputSpec] = PluginInputSpec(
            namespaces=frozenset({"array_api"}), dtypes=("float32",), sr=None, channels=None
        )
        outputs: ClassVar[Mapping[str, BoppOutputSpec | ArrayOutputSpec]] = {
            "y": ArrayOutputSpec(description="Audio", axes=("time",), rate="input")
        }

        def predict(self, y: Any, sr: int, *, outputs: Sequence[str] | None = None, **kwargs: Any) -> dict[str, Any]:  # noqa: ARG002
            return {"y": y[..., :-5]}

    short_fake_out = Plugin(_ShortFakePlugin()).extract(y_fake_44k, 44100)
    assert isinstance(short_fake_out, _FakeArray)
    assert short_fake_out.shape == (4410,)
    np.testing.assert_array_equal(short_fake_out._data[-5:], 0.0)

    # (5) Explicit xp overrides (string "numpy", string "array_api", module _FAKE_XP) & device transfer
    with config_context(strict_array_api=True):
        stems_np = sep_plugin.extract(y_fake_44k, 44100, xp="numpy")
        stems_any = sep_plugin.extract(y_fake_44k, 44100, xp="array_api")
        stems_mod = sep_plugin.extract(rng.standard_normal(4410).astype(np.float32), 44100, xp=_FAKE_XP)
    assert isinstance(stems_np, np.ndarray)
    assert isinstance(stems_any, np.ndarray)
    assert isinstance(stems_mod, _FakeArray)

    # Explicit device= override moves cleanly without fallback warning
    y_fake_dev = _FakeArray(rng.standard_normal(1600).astype(np.float32), device=_FakeDevice("cpu"))
    with config_context(strict_array_api=True):
        moved = framed.extract(y_fake_dev, 16000, device=_FakeDevice("cuda:0"))
    assert moved.device == _FakeDevice("cuda:0")

    # Implicit cross-device bounce when backend returns an output on another device emits warning
    class _DeviceBounceFakePlugin:
        name: ClassVar[str] = "dev-bounce"
        description: ClassVar[str] = "Moves output onto cpu."
        input_spec: ClassVar[PluginInputSpec] = PluginInputSpec(
            namespaces=frozenset({"array_api"}), dtypes=("float32",), sr=None, channels=1
        )
        outputs: ClassVar[Mapping[str, BoppOutputSpec | ArrayOutputSpec]] = {
            "y": ArrayOutputSpec(description="Audio", axes=("time",))
        }

        def predict(self, y: Any, sr: int, *, outputs: Sequence[str] | None = None, **kwargs: Any) -> dict[str, Any]:  # noqa: ARG002
            return {"y": _FakeArray(y._data, device=_FakeDevice("cpu"))}

    y_fake_cuda = _FakeArray(rng.standard_normal(64).astype(np.float32), device=_FakeDevice("cuda:0"))
    with pytest.warns(ArrayAPIFallbackWarning, match="Moving output array") as rec_move:
        bounced = Plugin(_DeviceBounceFakePlugin()).extract(y_fake_cuda, 16000)
    assert bounced.device == _FakeDevice("cuda:0")
    assert rec_move[0].filename == __file__

    # Also verify stacklevel via _run_independent
    y_fake_cuda_2d = _FakeArray(rng.standard_normal((2, 64)).astype(np.float32), device=_FakeDevice("cuda:0"))
    with pytest.warns(ArrayAPIFallbackWarning, match="Moving output array") as rec_indep_move:
        bounced_2d = Plugin(_DeviceBounceFakePlugin()).extract(y_fake_cuda_2d, 16000, channel_mode="independent")
    assert bounced_2d.device == _FakeDevice("cuda:0")
    assert rec_indep_move[0].filename == __file__

    # Non-DLPack fallback back to concrete non-core Array API module
    y_no_dl = _FakeArray(
        rng.standard_normal(4410).astype(np.float32), device=_FakeDevice("cuda:0"), allow_dlpack=False
    )
    with pytest.warns(ArrayAPIFallbackWarning):
        out_no_dl = sep_plugin.extract(y_no_dl, 44100)
    assert isinstance(out_no_dl, _FakeArray)
    assert out_no_dl.device == _FakeDevice("cuda:0")

    # Explicit cross-device placement into concrete non-core Array API skips warning (warn_on_device_transfer=False)
    with config_context(strict_array_api=True):
        out_explicit_dev = sep_plugin.extract(
            rng.standard_normal(4410).astype(np.float32), 44100, xp=_FAKE_XP, device=_FakeDevice("cuda:0")
        )
    assert isinstance(out_explicit_dev, _FakeArray)
    assert out_explicit_dev.device == _FakeDevice("cuda:0")

    # DLPack retry on contiguous copy succeeds without warning, and total DLPack failure falls back with warning
    class _StrictContigFakeXP(_FakeXPNamespace):
        def __init__(self, *, always_fail: bool = False) -> None:
            super().__init__()
            self._always_fail = always_fail

        def from_dlpack(self, obj: Any) -> _FakeArray:
            if self._always_fail or (isinstance(obj, np.ndarray) and not obj.flags.c_contiguous):
                raise BufferError("contiguous buffer required")
            return super().from_dlpack(obj)

    class _NonContigNumpyPlugin:
        name: ClassVar[str] = "noncontig-np"
        description: ClassVar[str] = "Returns reversed NumPy array."
        input_spec: ClassVar[PluginInputSpec] = PluginInputSpec(sr=None, channels=1)
        outputs: ClassVar[Mapping[str, BoppOutputSpec | ArrayOutputSpec]] = {
            "y": ArrayOutputSpec(description="Reversed", axes=("time",))
        }

        def predict(self, y: Any, sr: int, *, outputs: Sequence[str] | None = None, **kwargs: Any) -> dict[str, Any]:  # noqa: ARG002
            return {"y": y[::-1]}

    nc_plugin = Plugin(_NonContigNumpyPlugin())
    y_1d = rng.standard_normal(32).astype(np.float32)
    with config_context(strict_array_api=True):
        out_retried = nc_plugin.extract(y_1d, 22050, xp=_StrictContigFakeXP(always_fail=False))
    assert isinstance(out_retried, _FakeArray)
    np.testing.assert_allclose(out_retried._data, y_1d[::-1])

    with pytest.warns(ArrayAPIFallbackWarning, match="DLPack bridge is unavailable"):
        out_dl_fallback = nc_plugin.extract(y_1d, 22050, xp=_StrictContigFakeXP(always_fail=True))
    assert isinstance(out_dl_fallback, _FakeArray)
    np.testing.assert_allclose(out_dl_fallback._data, y_1d[::-1])

    # _fix_length_axis_last fallback when target namespace zeros() does not accept device= kwarg
    class _NoDevZerosXP(_FakeXPNamespace):
        def zeros(self, shape: tuple[int, ...], *, dtype: Any = None) -> _FakeArray:  # type: ignore[override]
            return _FakeArray(np.zeros(shape, dtype=dtype), device=_FakeDevice("cpu"))

    class _NoDevFakeArray(_FakeArray):
        def __array_namespace__(self, api_version: str | None = None) -> Any:
            return _NO_DEV_XP

        def __getitem__(self, key: Any) -> _NoDevFakeArray:
            return _NoDevFakeArray(self._data[key], device=self._device)

    _NO_DEV_XP = _NoDevZerosXP()
    out_nodev_pad = Plugin(_ShortFakePlugin()).extract(
        _NoDevFakeArray(rng.standard_normal(32).astype(np.float32)), 44100
    )
    assert out_nodev_pad.shape == (32,)


@pytest.mark.array_api
def test_array_api_strict_container_roundtrip_and_strict_mode(rng: np.random.Generator):
    strict_xp = pytest.importorskip("array_api_strict")

    # Pure array_api plugin stays inside array_api_strict with strict_array_api=True
    framed = Plugin(_FramedRatePlugin(hop_length=160, n_features=3))
    y_strict = strict_xp.asarray(rng.standard_normal((2, 1600)).astype(np.float32))
    with config_context(strict_array_api=True):
        out_mono = framed.extract(y_strict, 16000, channel_mode="mono")
        out_indep = framed.extract(y_strict, 16000, channel_mode="independent")
    assert out_mono.__array_namespace__() is strict_xp
    assert out_mono.shape == (3, 10)
    assert out_indep.__array_namespace__() is strict_xp
    assert out_indep.shape == (2, 3, 10)

    # NumPy plugin bridged via DLPack preserves array_api_strict container-in == container-out
    sep_plugin = Plugin(_StereoSeparatorPlugin(n_stems=2))
    y_strict_44k = strict_xp.asarray(rng.standard_normal(4410).astype(np.float32))
    with config_context(strict_array_api=True):
        stems = sep_plugin.extract(y_strict_44k, 44100)
    assert stems.__array_namespace__() is strict_xp
    assert stems.shape == (2, 2, 4410)

    # Resampling array_api_strict triggers ArrayAPIFallbackWarning / strict mode error
    y_strict_22k = strict_xp.asarray(rng.standard_normal(2205).astype(np.float32))
    with config_context(strict_array_api=True), pytest.raises(LibrosaNotImplementedError, match="resampling"):
        sep_plugin.extract(y_strict_22k, 22050)
    with pytest.warns(ArrayAPIFallbackWarning, match="resampling"):
        stems_22k = sep_plugin.extract(y_strict_22k, 22050)
    assert stems_22k.__array_namespace__() is strict_xp
    assert stems_22k.shape == (2, 2, 2205)


# ---------------------------------------------------------------------------
# 7. PyTorch integration: requires_grad, grad_capable, read-only & neg-stride DLPack
# ---------------------------------------------------------------------------


@pytest.mark.array_api
def test_torch_requires_grad_and_dlpack_buffers(rng: np.random.Generator):
    torch = pytest.importorskip("torch")

    class _TorchPlugin:
        name: ClassVar[str] = "torch-gain"
        description: ClassVar[str] = "PyTorch gain plugin."
        input_spec: ClassVar[PluginInputSpec] = PluginInputSpec(
            namespaces=frozenset({"torch"}),
            dtypes=("float32",),
            sr=None,
            channels=1,
            requires_contiguous=True,
        )
        outputs: ClassVar[Mapping[str, BoppOutputSpec | ArrayOutputSpec]] = {
            "audio": ArrayOutputSpec(description="Scaled audio", axes=("time",), rate="input")
        }
        grad_capable: ClassVar[bool] = False

        def __init__(self, *, gain: float = 2.0) -> None:
            self.gain = gain
            self.device = "cpu"
            self.saw_torch: bool = False

        def predict(
            self,
            y: Any,
            sr: int,  # noqa: ARG002
            *,
            outputs: Sequence[str] | None = None,  # noqa: ARG002
            **kwargs: Any,  # noqa: ARG002
        ) -> dict[str, Any]:
            self.saw_torch = isinstance(y, torch.Tensor)
            assert y.is_contiguous()
            return {"audio": y * self.gain}

    class _GradTorchPlugin(_TorchPlugin):
        grad_capable: ClassVar[bool] = True

    # 1. requires_grad=True rejected when grad_capable=False
    nograd_backend = _TorchPlugin()
    plugin_nograd = Plugin(nograd_backend)
    t_grad = torch.tensor(rng.standard_normal(512).astype(np.float32), requires_grad=True)
    with pytest.raises(ParameterTypeError, match="requires_grad=True"):
        plugin_nograd.extract(t_grad, 22050)

    # 2. requires_grad=True preserved when grad_capable=True (including stereo->mono in torch!)
    plugin_grad = Plugin(_GradTorchPlugin(gain=3.0))
    t_stereo_grad = torch.tensor(rng.standard_normal((2, 512)).astype(np.float32), requires_grad=True)
    out_grad = plugin_grad.extract(t_stereo_grad, 22050, channel_mode="mono")
    assert isinstance(out_grad, torch.Tensor)
    assert out_grad.requires_grad
    out_grad.sum().backward()
    assert t_stereo_grad.grad is not None
    assert torch.allclose(t_stereo_grad.grad, torch.full_like(t_stereo_grad, 1.5))

    # 3. Read-only and negatively-strided NumPy buffers bridged cleanly via DLPack with NO warning
    y_ro = rng.standard_normal(512).astype(np.float32)
    y_ro.flags.writeable = False
    y_neg = rng.standard_normal(512).astype(np.float32)[::-1]
    with config_context(strict_array_api=True):
        out_ro = plugin_nograd.extract(y_ro, 22050)
        out_neg = plugin_nograd.extract(y_neg, 22050)
    assert nograd_backend.saw_torch
    assert isinstance(out_ro, np.ndarray)
    assert isinstance(out_neg, np.ndarray)
    np.testing.assert_allclose(out_ro, y_ro * 2.0)
    np.testing.assert_allclose(out_neg, y_neg * 2.0)

    # 4. Multi-namespace {"torch", "numpy"} CPU plugin preserves caller torch.Tensor after resampling
    class _DualNsResamplePlugin:
        name: ClassVar[str] = "dual-ns"
        description: ClassVar[str] = "Accepts torch or numpy at 16 kHz."
        input_spec: ClassVar[PluginInputSpec] = PluginInputSpec(
            namespaces=frozenset({"torch", "numpy"}), dtypes=("float32",), sr=16000, channels=1
        )
        outputs: ClassVar[Mapping[str, BoppOutputSpec | ArrayOutputSpec]] = {
            "audio": ArrayOutputSpec(description="Audio", axes=("time",), rate="input")
        }

        def __init__(self) -> None:
            self.received_type: Any = None

        def predict(self, y: Any, sr: int, *, outputs: Sequence[str] | None = None, **kwargs: Any) -> dict[str, Any]:  # noqa: ARG002
            self.received_type = type(y)
            return {"audio": y}

    dual_backend = _DualNsResamplePlugin()
    t_32k = torch.tensor(rng.standard_normal(640).astype(np.float32))
    with pytest.warns(ArrayAPIFallbackWarning, match="resampling"):
        out_dual = Plugin(dual_backend).extract(t_32k, 32000)
    assert dual_backend.received_type is torch.Tensor
    assert isinstance(out_dual, torch.Tensor)
    assert out_dual.shape == (640,)

    # 5. PyTorch nn.Parameter plugin called from NumPy runs under torch.no_grad() and
    #    rate='input' resampling on CPU PyTorch -> NumPy succeeds cleanly under strict_array_api=True!
    class _TorchNNResamplePlugin:
        name: ClassVar[str] = "torch-nn-sep"
        description: ClassVar[str] = "PyTorch trainable-weight separator at 44.1 kHz."
        input_spec: ClassVar[PluginInputSpec] = PluginInputSpec(
            namespaces=frozenset({"torch"}), dtypes=("float32",), sr=44100, channels=1
        )
        outputs: ClassVar[Mapping[str, BoppOutputSpec | ArrayOutputSpec]] = {
            "audio": ArrayOutputSpec(description="Audio", axes=("time",), rate="input")
        }
        grad_capable: ClassVar[bool] = True

        def __init__(self) -> None:
            self.weight = torch.nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
            self.device = "cpu"

        def predict(self, y: Any, sr: int, *, outputs: Sequence[str] | None = None, **kwargs: Any) -> dict[str, Any]:  # noqa: ARG002
            return {"audio": y * self.weight}

    nn_plugin = Plugin(_TorchNNResamplePlugin())
    y_np_22k = rng.standard_normal(1103).astype(np.float32)
    with config_context(strict_array_api=True):
        out_nn_np = nn_plugin.extract(y_np_22k, 22050)
    assert isinstance(out_nn_np, np.ndarray)
    assert out_nn_np.shape == (1103,)

    # Autograd still flows when a requires_grad=True torch.Tensor is passed at matching sr
    t_44k_grad = torch.tensor(rng.standard_normal(256).astype(np.float32), requires_grad=True)
    out_nn_grad = nn_plugin.extract(t_44k_grad, 44100)
    assert isinstance(out_nn_grad, torch.Tensor) and out_nn_grad.requires_grad
    out_nn_grad.sum().backward()
    assert t_44k_grad.grad is not None and torch.allclose(t_44k_grad.grad, torch.full_like(t_44k_grad, 2.0))

    # 6. Torch tensor into NumPy plugin or concrete non-core Array API rejects requires_grad=True
    with pytest.raises(ParameterTypeError, match="requires_grad=True"):
        plugin_grad.extract(t_grad, 22050, xp=_FAKE_XP)

    class _CrossGradNumpyPlugin(_StereoSeparatorPlugin):
        grad_capable: ClassVar[bool] = True

    with pytest.raises(ParameterTypeError, match="requires_grad=True"):
        Plugin(_CrossGradNumpyPlugin()).extract(t_grad, 44100)


# ---------------------------------------------------------------------------
# 8. JAX jit tracer rejection (synthetic + real JAX if installed)
# ---------------------------------------------------------------------------


@pytest.mark.array_api
def test_jax_tracer_rejection_synthetic(monkeypatch: pytest.MonkeyPatch):
    """Verify JAX tracer rejection in Plugin.run even in environments without JAX installed."""

    class _FakeJaxArray:
        pass

    class _FakeTracer:
        dtype = np.dtype("float32")
        shape = (256,)
        ndim = 1
        device = None

        def __array_namespace__(self, api_version: str | None = None) -> Any:
            return fake_jnp

    class _RaisingDeviceTracer(_FakeTracer):
        @property
        def device(self) -> Any:  # type: ignore[override]
            raise TypeError("tracer has no concrete device")

    fake_jnp = types.ModuleType("jax.numpy")
    fake_jnp.float32 = np.float32  # type: ignore[attr-defined]
    fake_jax = types.ModuleType("jax")
    fake_jax_core = types.ModuleType("jax.core")
    fake_jax_core.Tracer = _FakeTracer  # type: ignore[attr-defined]
    fake_jax.Array = _FakeJaxArray  # type: ignore[attr-defined]
    fake_jax.core = fake_jax_core  # type: ignore[attr-defined]
    fake_jax.numpy = fake_jnp  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    monkeypatch.setitem(sys.modules, "jax.core", fake_jax_core)
    monkeypatch.setitem(sys.modules, "jax.numpy", fake_jnp)

    tracer = _FakeTracer()
    raising_tracer = _RaisingDeviceTracer()

    # Use a mono NumPy plugin so channel adaptation is pass-through right into coerce_array
    class _MonoNumpyPlugin:
        name: ClassVar[str] = "mono-np"
        description: ClassVar[str] = "Mono numpy plugin."
        input_spec: ClassVar[PluginInputSpec] = PluginInputSpec(sr=None, channels=1)
        outputs: ClassVar[Mapping[str, BoppOutputSpec | ArrayOutputSpec]] = {
            "y": ArrayOutputSpec(description="Pass", axes=("time",), rate="input")
        }

        def predict(self, y: Any, sr: int, *, outputs: Sequence[str] | None = None, **kwargs: Any) -> dict[str, Any]:  # noqa: ARG002
            return {"y": y}

    # Verify device="cpu" string resolves cleanly through _resolve_device_for_xp for xp="array_api"
    # and JAX tracer device move is rejected consistently.
    class _JaxPassPlugin:
        name: ClassVar[str] = "jax-pass"
        description: ClassVar[str] = "Generic array_api passthrough."
        input_spec: ClassVar[PluginInputSpec] = PluginInputSpec(
            namespaces=frozenset({"array_api"}), dtypes=("float32",), sr=None, channels=1
        )
        outputs: ClassVar[Mapping[str, BoppOutputSpec | ArrayOutputSpec]] = {
            "y": ArrayOutputSpec(description="Pass", axes=("time",))
        }

        def predict(self, y: Any, sr: int, *, outputs: Sequence[str] | None = None, **kwargs: Any) -> dict[str, Any]:  # noqa: ARG002
            return {"y": y}

    with pytest.raises(LibrosaNotImplementedError, match="JAX tracer"):
        Plugin(_JaxPassPlugin()).extract(raising_tracer, 22050, xp="array_api", device="cpu")

    with pytest.raises(LibrosaNotImplementedError, match="JAX tracer"):
        Plugin(_MonoNumpyPlugin()).extract(tracer, 22050)
    with pytest.raises(LibrosaNotImplementedError, match="JAX tracer"):
        Plugin(_MonoNumpyPlugin()).extract(raising_tracer, 22050)


@pytest.mark.array_api
def test_jax_jit_tracer_guard_and_passthrough():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    class _NumpyMonoPlugin:
        name: ClassVar[str] = "np-mono"
        description: ClassVar[str] = "NumPy-only mono plugin."
        input_spec: ClassVar[PluginInputSpec] = PluginInputSpec(
            namespaces=frozenset({"numpy"}), dtypes=("float32",), sr=None, channels=1
        )
        outputs: ClassVar[Mapping[str, BoppOutputSpec | ArrayOutputSpec]] = {
            "out": ArrayOutputSpec(description="Audio", axes=("time",), rate="input")
        }

        def predict(self, y: Any, sr: int, *, outputs: Sequence[str] | None = None, **kwargs: Any) -> dict[str, Any]:  # noqa: ARG002
            return {"out": y * 2.0}

    class _JaxMonoPlugin:
        name: ClassVar[str] = "jax-mono"
        description: ClassVar[str] = "JAX-native mono plugin."
        input_spec: ClassVar[PluginInputSpec] = PluginInputSpec(
            namespaces=frozenset({"jax"}), dtypes=("float32",), sr=None, channels=1
        )
        outputs: ClassVar[Mapping[str, BoppOutputSpec | ArrayOutputSpec]] = {
            "out": ArrayOutputSpec(description="Audio", axes=("time",), rate="input")
        }

        def predict(self, y: Any, sr: int, *, outputs: Sequence[str] | None = None, **kwargs: Any) -> dict[str, Any]:  # noqa: ARG002
            return {"out": y * 2.0}

    np_plugin = Plugin(_NumpyMonoPlugin())
    jax_plugin = Plugin(_JaxMonoPlugin())
    x = jnp.ones((64,), dtype=jnp.float32)

    def _bad(arr: Any) -> Any:
        return np_plugin.extract(arr, 22050)

    with pytest.raises(LibrosaNotImplementedError, match="JAX tracer"):
        jax.jit(_bad)(x)

    # JAX plugin omitting `.device` defaults target_device=None and runs inside jax.jit!
    def _good(arr: Any) -> Any:
        return jax_plugin.extract(arr, 22050)

    res = jax.jit(_good)(x)
    assert np.allclose(np.asarray(res), 2.0)


# ---------------------------------------------------------------------------
# 9. Contract validation edge cases & optional bopp isolation
# ---------------------------------------------------------------------------


def test_bopp_output_validation_errors(rng: np.random.Generator):
    bopp = pytest.importorskip("bopp")

    def _make_single_bopp_plugin(spec: BoppOutputSpec, ret_val: Any) -> Plugin:
        class _P:
            name: ClassVar[str] = "validator"
            description: ClassVar[str] = "Validation probe."
            input_spec: ClassVar[PluginInputSpec] = PluginInputSpec(sr=None, channels=1)
            outputs: ClassVar[Mapping[str, BoppOutputSpec | ArrayOutputSpec]] = {"out": spec}

            def predict(
                self,
                y: Any,
                sr: int,
                *,
                outputs: Sequence[str] | None = None,
                **kwargs: Any,
            ) -> dict[str, Any]:
                del y, sr, outputs, kwargs
                return {"out": ret_val}

        return Plugin(_P())

    y = rng.standard_normal(512).astype(np.float32)
    valid_beat = bopp.create(
        media_id="audio:val",
        payload_type="beat",
        value=[1],
        extent_type="time",
        time=[0.1],
        disjoint=True,
        exhaustive=False,
    )
    no_extent_beat = bopp.create(media_id="audio:val", payload_type="beat", value=[1])

    # Non-annotation
    with pytest.raises(ParameterTypeError, match="expected a bopp Annotation"):
        _make_single_bopp_plugin(BoppOutputSpec(description="d", payload="beat"), {"not": "ann"}).annotate(y, 22050)
    # Wrong payload
    with pytest.raises(ParameterValueError, match="declared payload='chord'"):
        _make_single_bopp_plugin(BoppOutputSpec(description="d", payload="chord"), valid_beat).annotate(y, 22050)
    # Wrong extent
    with pytest.raises(ParameterValueError, match="declared extent='time_interval'"):
        _make_single_bopp_plugin(
            BoppOutputSpec(description="d", payload="beat", extent="time_interval"), valid_beat
        ).annotate(y, 22050)
    # Wrong confidence
    with pytest.raises(ParameterValueError, match="declared confidence='likelihood'"):
        _make_single_bopp_plugin(
            BoppOutputSpec(description="d", payload="beat", confidence="likelihood"), valid_beat
        ).annotate(y, 22050)
    # Wrong disjoint / exhaustive
    with pytest.raises(ParameterValueError, match="declared disjoint=False"):
        _make_single_bopp_plugin(BoppOutputSpec(description="d", payload="beat", disjoint=False), valid_beat).annotate(
            y, 22050
        )
    with pytest.raises(ParameterValueError, match="declared exhaustive=True"):
        _make_single_bopp_plugin(
            BoppOutputSpec(description="d", payload="beat", exhaustive=True), valid_beat
        ).annotate(y, 22050)
    # Unset extent when disjoint / exhaustive constrained
    with pytest.raises(ParameterValueError, match="has no extent"):
        _make_single_bopp_plugin(
            BoppOutputSpec(description="d", payload="beat", disjoint=True), no_extent_beat
        ).annotate(y, 22050)
    with pytest.raises(ParameterValueError, match="has no extent"):
        _make_single_bopp_plugin(
            BoppOutputSpec(description="d", payload="beat", exhaustive=False), no_extent_beat
        ).annotate(y, 22050)
    # Missing required grouping
    with pytest.raises(ParameterValueError, match="missing required grouping"):
        _make_single_bopp_plugin(
            BoppOutputSpec(description="d", payload="beat", groupings=frozenset({"meter"})), valid_beat
        ).annotate(y, 22050)

    # Bad get_params() return type and _json_sanitize edge cases (bytes PathLike, tuple, custom object)
    class _BytesPath:
        def __fspath__(self) -> bytes:
            return b"weights/model.bin"

    class _CustomObj:
        def __repr__(self) -> str:
            return "CustomObj(42)"

    class _BadParamsBopp(_ChordEstimatorPlugin):
        def get_params(self) -> Any:
            return "not-a-mapping"

    with pytest.raises(ParameterTypeError, match=r"get_params\(\) must return a Mapping"):
        Plugin(_BadParamsBopp()).annotate(np.zeros(44100, dtype=np.float32), 44100)

    class _RichParamsBopp(_ChordEstimatorPlugin):
        def get_params(self) -> dict[str, Any]:
            return {"bpath": _BytesPath(), "pair": (1, 2), "custom": _CustomObj()}

    ann_rich: Any = Plugin(_RichParamsBopp()).annotate(np.zeros(44100, dtype=np.float32), 44100)
    assert ann_rich.metadata.parameters == {"bpath": "weights/model.bin", "pair": [1, 2], "custom": "CustomObj(42)"}

    # Cyclic intra-dict parent references terminate cleanly within max_passes without infinite recursion
    class _CyclicBoppPlugin:
        name: ClassVar[str] = "cyclic"
        description: ClassVar[str] = "Returns two mutually referencing annotations."
        input_spec: ClassVar[PluginInputSpec] = PluginInputSpec(sr=None, channels=1)
        outputs: ClassVar[Mapping[str, BoppOutputSpec | ArrayOutputSpec]] = {
            "a": BoppOutputSpec(description="A", payload="beat", extent="time"),
            "b": BoppOutputSpec(description="B", payload="tempo", extent="time"),
        }

        def predict(self, y: Any, sr: int, *, outputs: Sequence[str] | None = None, **kwargs: Any) -> dict[str, Any]:  # noqa: ARG002
            a0 = bopp.create(
                media_id="audio:cyc",
                payload_type="beat",
                value=[1],
                extent_type="time",
                time=[0.0],
                disjoint=True,
                exhaustive=False,
            )
            b0 = bopp.create(
                media_id="audio:cyc",
                payload_type="tempo",
                value=[120.0],
                extent_type="time",
                time=[0.0],
                disjoint=True,
                exhaustive=False,
                parents=[str(a0.id)],
            )
            a0.parents = [str(b0.id)]
            return {"a": a0, "b": b0}

    cyc_res = Plugin(_CyclicBoppPlugin()).run(np.zeros(64, dtype=np.float32), 22050)
    assert set(cyc_res) == {"a", "b"}
    assert bopp.validate(cyc_res["a"]) and bopp.validate(cyc_res["b"])


def test_array_and_input_validation_errors(rng: np.random.Generator):
    y = rng.standard_normal(512).astype(np.float32)

    # Array output validation errors
    class _BadArrayPlugin:
        name: ClassVar[str] = "bad-arr"
        description: ClassVar[str] = "Bad array probe."
        input_spec: ClassVar[PluginInputSpec] = PluginInputSpec(sr=None, channels=1, batchable=True)
        outputs: ClassVar[Mapping[str, BoppOutputSpec | ArrayOutputSpec]] = {
            "feat": ArrayOutputSpec(description="2D features", axes=("freq", "time"))
        }

        def __init__(self, ret: Any) -> None:
            self._ret = ret

        def predict(self, y: Any, sr: int, *, outputs: Sequence[str] | None = None, **kwargs: Any) -> dict[str, Any]:  # noqa: ARG002
            return cast("dict[str, Any]", self._ret)

    with pytest.raises(ParameterTypeError, match="must return a Mapping"):
        Plugin(_BadArrayPlugin("oops")).run(y, 22050)
    with pytest.raises(ParameterKeyError, match="omitted requested output"):
        Plugin(_BadArrayPlugin({})).run(y, 22050)
    with pytest.raises(ParameterTypeError, match="expected an Array API array"):
        Plugin(_BadArrayPlugin({"feat": "not-an-array"})).extract(y, 22050)
    with pytest.raises(ParameterTypeError, match="must be an Array API array"):
        Plugin(_BadArrayPlugin({"feat": "not-an-array"})).extract(
            np.zeros((2, 64), dtype=np.float32), 22050, channel_mode="independent"
        )
    with pytest.raises(ParameterShapeError, match="expected at least 2 core"):
        Plugin(_BadArrayPlugin({"feat": np.zeros(10, dtype=np.float32)})).extract(y, 22050)

    class _ScalarRateInputPlugin:
        name: ClassVar[str] = "scalar-rate-input"
        description: ClassVar[str] = "Returns 0D array despite rate='input'."
        input_spec: ClassVar[PluginInputSpec] = PluginInputSpec(sr=None, channels=1)
        outputs: ClassVar[Mapping[str, BoppOutputSpec | ArrayOutputSpec]] = {
            "y": ArrayOutputSpec(description="Audio", axes=(), rate="input")
        }

        def predict(self, y: Any, sr: int, *, outputs: Sequence[str] | None = None, **kwargs: Any) -> dict[str, Any]:  # noqa: ARG002
            return {"y": np.array(1.0, dtype=np.float32)}

    with pytest.raises(ParameterShapeError, match="rate='input' expected at least 1 core"):
        Plugin(_ScalarRateInputPlugin()).extract(y, 22050)
    with pytest.raises(ParameterShapeError, match="expected leading batch size 2"):
        Plugin(_BadArrayPlugin({"feat": np.zeros((3, 4, 10), dtype=np.float32)})).extract(
            np.zeros((2, 64), dtype=np.float32), 22050, channel_mode="independent"
        )

    # Input & argument validation (including plain Python sequence input and output deduplication)
    p = Plugin(_FramedRatePlugin())
    assert p.run(y, 16000, outputs=[]) == {}
    dedup = p.run([0.0] * 320, 16000, outputs=["frames", "frames"])
    assert list(dedup.keys()) == ["frames"]
    assert dedup["frames"].shape == (3, 2)
    with pytest.raises(ParameterTypeError, match="outputs must be a sequence"):
        p.run(y, 16000, outputs="frames")
    with pytest.raises(ParameterTypeError, match="output must be a str"):
        p.run(y, 16000, outputs=[["frames"]])  # type: ignore[list-item]
    with pytest.raises(ParameterValueError, match="Invalid channel_mode"):
        p.run(y, 16000, channel_mode="bogus")  # type: ignore[arg-type]
    with pytest.raises(ParameterValueError, match="finite positive"):
        p.run(y, -1)
    with pytest.raises(ParameterTypeError, match="positive real"):
        p.run(y, True)
    with pytest.raises(ParameterShapeError, match="at least 1-dimensional"):
        p.run(np.array(1.0, dtype=np.float32), 16000)
    with pytest.raises(ParameterTypeError, match="Array API compatible"):
        p.run("not-audio", 16000)
    with pytest.raises(ParameterValueError, match="Invalid xp namespace"):
        p.extract(y, 16000, xp="unknown")
    with pytest.raises(ParameterTypeError, match="xp must be None"):
        p.extract(y, 16000, xp=123)
    with pytest.raises(ParameterTypeError, match="output must be a str"):
        p.resolve_output_spec(123)  # type: ignore[arg-type]

    # Multichannel plugin with channels=4
    class _QuadPlugin:
        name: ClassVar[str] = "quad"
        description: ClassVar[str] = "4-channel plugin."
        input_spec: ClassVar[PluginInputSpec] = PluginInputSpec(sr=None, channels=4)
        outputs: ClassVar[Mapping[str, BoppOutputSpec | ArrayOutputSpec]] = {
            "y": ArrayOutputSpec(description="Quad audio", axes=("channel", "time"), rate="input")
        }

        def predict(self, y: Any, sr: int, *, outputs: Sequence[str] | None = None, **kwargs: Any) -> dict[str, Any]:  # noqa: ARG002
            return {"y": y}

    quad = Plugin(_QuadPlugin())
    assert quad.extract(np.zeros((4, 32), dtype=np.float32), 22050).shape == (4, 32)
    with pytest.raises(ParameterShapeError, match="4-channel 2D audio"):
        quad.extract(np.zeros((2, 32), dtype=np.float32), 22050)

    # Non-batchable independent mode: inconsistent per-channel shapes and non-array slice
    class _InconsistentSlicePlugin:
        name: ClassVar[str] = "inconsistent"
        description: ClassVar[str] = "Returns mismatched shapes per channel."
        input_spec: ClassVar[PluginInputSpec] = PluginInputSpec(sr=None, channels=1, batchable=False)
        outputs: ClassVar[Mapping[str, BoppOutputSpec | ArrayOutputSpec]] = {
            "feat": ArrayOutputSpec(description="Features", axes=("time",))
        }

        def __init__(self, bad_type: bool = False) -> None:
            self._calls = 0
            self._bad_type = bad_type

        def predict(self, y: Any, sr: int, *, outputs: Sequence[str] | None = None, **kwargs: Any) -> dict[str, Any]:  # noqa: ARG002
            self._calls += 1
            if self._bad_type:
                return {"feat": "bad"}
            return {"feat": np.zeros(self._calls * 4, dtype=np.float32)}

    with pytest.raises(ParameterShapeError, match="inconsistent shapes"):
        Plugin(_InconsistentSlicePlugin()).extract(
            np.zeros((2, 16), dtype=np.float32), 22050, channel_mode="independent"
        )
    with pytest.raises(ParameterTypeError, match="must be an Array API array"):
        Plugin(_InconsistentSlicePlugin(bad_type=True)).extract(
            np.zeros((2, 16), dtype=np.float32), 22050, channel_mode="independent"
        )


def test_array_only_plugin_never_imports_bopp_and_missing_bopp_error(monkeypatch: pytest.MonkeyPatch):
    from librosa.plugins.runner import _collect_conditioning_parent_ids, _import_bopp, _is_power_of_two_ratio

    # In-process coverage for missing/unloaded bopp helpers and overflow ratio guard
    assert _is_power_of_two_ratio(1e308, 1e-308) is False
    monkeypatch.setitem(sys.modules, "bopp", None)
    assert _collect_conditioning_parent_ids({"x": 1}) == []
    with pytest.raises(ImportError, match=r"librosa\[plugins\]"):
        _import_bopp()
    monkeypatch.delitem(sys.modules, "bopp")
    assert _collect_conditioning_parent_ids({"x": 1}) == []

    code = """
import sys
import numpy as np
from librosa.plugins import ArrayOutputSpec, BoppOutputSpec, Plugin, PluginInputSpec

class ArrayOnly:
    name = "arr-only"
    description = "No bopp needed."
    input_spec = PluginInputSpec(sr=None, channels=1)
    outputs = {"y": ArrayOutputSpec(description="Audio", axes=("time",), rate="input")}
    def predict(self, y, sr, *, outputs=None, **kwargs):
        return {"y": y * 2.0}

out = Plugin(ArrayOnly()).extract(np.ones(16, dtype=np.float32), 22050)
assert out.shape == (16,)
assert "bopp" not in sys.modules, "bopp was eagerly imported by an array-only plugin!"

# Simulate missing bopp when a BOPP output is requested
sys.modules["bopp"] = None

class BoppOnly:
    name = "bopp-only"
    description = "Needs bopp."
    input_spec = PluginInputSpec(sr=None, channels=1)
    outputs = {"b": BoppOutputSpec(description="Beats", payload="beat")}
    def predict(self, y, sr, *, outputs=None, **kwargs):
        return {"b": None}

try:
    Plugin(BoppOnly()).annotate(np.ones(16, dtype=np.float32), 22050)
except ImportError as exc:
    assert "librosa[plugins]" in str(exc)
else:
    raise AssertionError("Expected ImportError when bopp is unavailable!")
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)  # noqa: S603
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
