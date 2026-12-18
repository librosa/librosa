#!/usr/bin/env python
"""Unit tests for librosa.plugins specs, protocol, and entry-point registry."""

from __future__ import annotations

import importlib.metadata
import subprocess
import sys
import types
from dataclasses import FrozenInstanceError
from typing import TYPE_CHECKING, Any, ClassVar

import pytest

import librosa
import librosa.plugins
from librosa.exceptions import LibrosaError, ParameterKeyError, ParameterTypeError, ParameterValueError
from librosa.plugins import (
    ENTRY_POINT_GROUP,
    ArrayOutputSpec,
    BoppOutputSpec,
    EntryPointInfo,
    Plugin,
    PluginInfo,
    PluginInputSpec,
    PluginProtocol,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

# ---------------------------------------------------------------------------
# Mock EntryPoint and Sample Plugin Classes
# ---------------------------------------------------------------------------


class _MockEntryPoint:
    """Lightweight stand-in for ``importlib.metadata.EntryPoint``."""

    def __init__(
        self,
        name: str,
        value: str,
        *,
        loader: Any,
        dist_name: str | None = "demo-plugins",
        dist_version: str | None = "0.1.0",
        group: str = ENTRY_POINT_GROUP,
    ) -> None:
        self.name = name
        self.value = value
        self.group = group
        self._loader = loader
        self.load_calls = 0
        self.dist = (
            types.SimpleNamespace(name=dist_name, version=dist_version)
            if (dist_name is not None or dist_version is not None)
            else None
        )

    def load(self) -> Any:
        self.load_calls += 1
        if callable(self._loader) and not isinstance(self._loader, type):
            return self._loader()
        return self._loader


def _patch_entry_points(monkeypatch: pytest.MonkeyPatch, eps: Sequence[_MockEntryPoint]) -> None:
    """Monkeypatch ``importlib.metadata.entry_points`` to return ``eps`` for ``librosa.plugins``."""

    def _fake_entry_points(*, group: str | None = None) -> list[_MockEntryPoint]:
        if group is None:
            return list(eps)
        return [ep for ep in eps if ep.group == group]

    monkeypatch.setattr(importlib.metadata, "entry_points", _fake_entry_points)


class _BeatTrackerPlugin:
    name: ClassVar[str] = "beat-tracker"
    description: ClassVar[str] = "Neural beat and downbeat tracker."
    input_spec: ClassVar[PluginInputSpec] = PluginInputSpec(
        namespaces=frozenset({"torch"}),
        dtypes=("float32",),
        sr=22050,
        channels=1,
    )
    outputs: ClassVar[Mapping[str, BoppOutputSpec | ArrayOutputSpec]] = {
        "beats": BoppOutputSpec(
            description="Beat timestamps",
            payload="beat",
            extent="time",
            confidence="likelihood",
            disjoint=True,
            exhaustive=False,
            groupings=frozenset({"meter"}),
        ),
        "activation": ArrayOutputSpec(
            description="Framewise beat activation curve",
            axes=("class", "time"),
            rate=100.0,
        ),
    }
    grad_capable: ClassVar[bool] = True

    def __init__(self, *, device: str = "cpu", threshold: float = 0.5) -> None:
        self.device = device
        self.threshold = threshold

    def predict(
        self,
        y: Any,
        sr: int,
        *,
        outputs: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return {"beats": [], "activation": y, "sr": sr, "outputs": outputs, "kwargs": kwargs}


class _ChordPlugin:
    name: ClassVar[str] = "chord-rec"
    description: ClassVar[str] = "Exhaustive disjoint chord recognizer."
    input_spec: ClassVar[PluginInputSpec] = PluginInputSpec(
        namespaces=frozenset({"numpy", "torch"}),
        dtypes=("float32", "float64"),
    )
    outputs: ClassVar[Mapping[str, BoppOutputSpec | ArrayOutputSpec]] = {
        "chords": BoppOutputSpec(
            description="Chord intervals",
            payload="chord",
            extent="time_interval",
            disjoint=True,
            exhaustive=True,
            groupings=frozenset({"harmony", "voice"}),
        ),
    }

    def __init__(self) -> None:
        raise AssertionError("info() and find() must never instantiate plugin classes!")

    def predict(self, y: Any, sr: int, *, outputs: Sequence[str] | None = None, **kwargs: Any) -> dict[str, Any]:
        return {"chords": [], "y": y, "sr": sr, "outputs": outputs, "kwargs": kwargs}


class _ArrayApiEmbeddingPlugin:
    name: ClassVar[str] = "universal-embed"
    description: ClassVar[str] = "Array API backend-agnostic embedding extractor."
    input_spec: ClassVar[PluginInputSpec] = PluginInputSpec(
        namespaces=frozenset({"array_api"}),
        dtypes=("float32",),
        channels=None,
        batchable=True,
        requires_contiguous=False,
    )
    outputs: ClassVar[Mapping[str, BoppOutputSpec | ArrayOutputSpec]] = {
        "embeddings": ArrayOutputSpec(description="Audio embeddings", axes=("dim", "time"), rate="input"),
    }

    def predict(self, y: Any, sr: int, *, outputs: Sequence[str] | None = None, **kwargs: Any) -> dict[str, Any]:
        return {"embeddings": y, "sr": sr, "outputs": outputs, "kwargs": kwargs}


class _CrossOutputMismatchPlugin:
    """Has chord+time on one output and beat+time_interval on another (should not match chord+time_interval)."""

    name: ClassVar[str] = "cross-output"
    description: ClassVar[str] = "Unconstrained and mixed outputs."
    input_spec: ClassVar[PluginInputSpec] = PluginInputSpec(namespaces=frozenset({"numpy"}))
    outputs: ClassVar[Mapping[str, BoppOutputSpec | ArrayOutputSpec]] = {
        "chords": BoppOutputSpec(
            description="Point chords with unconstrained disjoint/exhaustive",
            payload="chord",
            extent="time",
            disjoint=None,
            exhaustive=None,
        ),
        "beats": BoppOutputSpec(
            description="Beat intervals",
            payload="beat",
            extent="time_interval",
            disjoint=False,
            exhaustive=False,
        ),
    }

    def predict(self, y: Any, sr: int, *, outputs: Sequence[str] | None = None, **kwargs: Any) -> dict[str, Any]:
        return {"chords": [], "beats": [], "y": y, "sr": sr, "outputs": outputs, "kwargs": kwargs}


# ---------------------------------------------------------------------------
# 1. Exports, Namespace Isolation, and Optional bopp Dependency
# ---------------------------------------------------------------------------


def test_exports_namespace_isolation_and_no_eager_bopp():
    assert hasattr(librosa, "plugins")
    assert librosa.plugins.ENTRY_POINT_GROUP == "librosa.plugins"
    for forbidden in ("annotate", "extract", "Plugin", "PluginInfo", "PluginInputSpec"):
        assert not hasattr(librosa, forbidden)

    code = """
import sys
import librosa
import librosa.plugins as lp

spec = lp.PluginInputSpec()
assert spec.namespaces == frozenset({"numpy"})
assert isinstance(lp.list_plugins(), dict)
for mod in ("bopp", "torch", "jax", "cupy"):
    assert mod not in sys.modules, f"{mod} was eagerly imported!"
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)  # noqa: S603
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


# ---------------------------------------------------------------------------
# 2. Declarative Specifications & Structural Protocol
# ---------------------------------------------------------------------------


def test_specs_defaults_immutability_and_validation():
    default_in = PluginInputSpec()
    assert default_in.namespaces == frozenset({"numpy"})
    assert default_in.dtypes == ("float32",)
    assert default_in.sr is None
    assert default_in.channels == 1
    assert default_in.batchable is False
    assert default_in.requires_contiguous is True

    with pytest.raises(FrozenInstanceError):
        default_in.sr = 16000  # type: ignore[misc]

    for bad_in in [
        {"namespaces": {"numpy"}},  # not frozenset
        {"dtypes": ["float32"]},  # not tuple
        {"sr": True},
        {"channels": False},
        {"batchable": 1},
        {"requires_contiguous": "yes"},
    ]:
        with pytest.raises(ParameterTypeError):
            PluginInputSpec(**bad_in)  # type: ignore[arg-type]

    for bad_in_val in [
        {"namespaces": frozenset()},
        {"namespaces": frozenset({"tensorflow"})},
        {"dtypes": ()},
        {"dtypes": ("",)},
        {"sr": 0},
        {"sr": -22050},
        {"channels": 0},
    ]:
        with pytest.raises(ParameterValueError):
            PluginInputSpec(**bad_in_val)  # type: ignore[arg-type]

    bopp_spec = BoppOutputSpec(description="Chords", payload="chord")
    assert bopp_spec.extent is None
    assert bopp_spec.confidence is None
    assert bopp_spec.disjoint is None
    assert bopp_spec.exhaustive is None
    assert bopp_spec.groupings == frozenset()
    with pytest.raises(FrozenInstanceError):
        bopp_spec.payload = "beat"  # type: ignore[misc]

    for bad_bopp_type in [
        {"description": 123, "payload": "chord"},
        {"description": "ok", "payload": "chord", "disjoint": 1},
        {"description": "ok", "payload": "chord", "exhaustive": "no"},
        {"description": "ok", "payload": "chord", "groupings": {"voice"}},
    ]:
        with pytest.raises(ParameterTypeError):
            BoppOutputSpec(**bad_bopp_type)  # type: ignore[arg-type]

    for bad_bopp_val in [
        {"description": "  ", "payload": "chord"},
        {"description": "ok", "payload": ""},
        {"description": "ok", "payload": "chord", "extent": ""},
        {"description": "ok", "payload": "chord", "confidence": "  "},
        {"description": "ok", "payload": "chord", "groupings": frozenset({""})},
    ]:
        with pytest.raises(ParameterValueError):
            BoppOutputSpec(**bad_bopp_val)  # type: ignore[arg-type]

    arr_spec = ArrayOutputSpec(description="Spectrogram", axes=("freq", "time"), rate=50.0)
    assert arr_spec.axes == ("freq", "time") and arr_spec.rate == 50.0
    assert ArrayOutputSpec(description="Wave", axes=("channel", "time"), rate="input").rate == "input"
    assert ArrayOutputSpec(description="Global", axes=("dim",), rate=None).rate is None

    for bad_arr_type in [
        {"description": "ok", "axes": ["time"]},
        {"description": "ok", "rate": True},
        {"description": "ok", "rate": "fast"},
    ]:
        with pytest.raises(ParameterTypeError):
            ArrayOutputSpec(**bad_arr_type)  # type: ignore[arg-type]

    for bad_arr_val in [
        {"description": "ok", "axes": ("time", "freq")},  # time must be last
        {"description": "ok", "axes": ("time", "time")},  # duplicate time
        {"description": "ok", "axes": ("",)},
        {"description": "ok", "rate": 0.0},
        {"description": "ok", "rate": -10.0},
        {"description": "ok", "rate": float("nan")},
        {"description": "ok", "rate": float("inf")},
    ]:
        with pytest.raises(ParameterValueError):
            ArrayOutputSpec(**bad_arr_val)  # type: ignore[arg-type]

    # PluginInfo freezes outputs into a read-only MappingProxyType
    mutable_outputs: dict[str, BoppOutputSpec | ArrayOutputSpec] = {"chords": bopp_spec}
    pinfo = PluginInfo(
        name="demo",
        description="Demo plugin",
        input_spec=default_in,
        outputs=mutable_outputs,
        dist_name="demo-pkg",
        dist_version="1.0.0",
    )
    mutable_outputs["extra"] = arr_spec
    assert "extra" not in pinfo.outputs
    with pytest.raises(TypeError):
        pinfo.outputs["extra"] = arr_spec  # type: ignore[index]

    # EntryPointInfo and PluginInfo direct validation
    with pytest.raises(ParameterValueError):
        EntryPointInfo(name="", value="a:B", dist_name=None, dist_version=None)
    with pytest.raises(ParameterValueError):
        EntryPointInfo(name="ok", value="  ", dist_name=None, dist_version=None)
    with pytest.raises(ParameterTypeError):
        PluginInfo(
            name="demo",
            description="ok",
            input_spec="bad",  # type: ignore[arg-type]
            outputs={"a": bopp_spec},
            dist_name=None,
            dist_version=None,
        )
    with pytest.raises(ParameterValueError):
        PluginInfo(
            name="demo",
            description="ok",
            input_spec=default_in,
            outputs={},
            dist_name=None,
            dist_version=None,
        )

    # Structural typing sanity check (PluginProtocol is satisfied without inheritance)
    def _accepts_protocol(proto: PluginProtocol) -> str:
        return proto.name

    assert _accepts_protocol(_BeatTrackerPlugin()) == "beat-tracker"


# ---------------------------------------------------------------------------
# 3. Lazy Discovery via list_plugins()
# ---------------------------------------------------------------------------


def test_list_plugins_never_loads_entry_points_and_warns_on_duplicates(monkeypatch: pytest.MonkeyPatch):
    def _exploding_loader() -> Any:
        raise AssertionError("list_plugins() must never call ep.load() or import plugin modules!")

    ep_good = _MockEntryPoint(
        "beat-tracker", "pkg_a.beats:BeatTracker", loader=_exploding_loader, dist_name="pkg-a", dist_version="1.2.3"
    )
    ep_no_dist = _MockEntryPoint(
        "local-plugin", "local_mod:LocalPlugin", loader=_exploding_loader, dist_name=None, dist_version=None
    )
    ep_other_group = _MockEntryPoint("unrelated", "other:Obj", loader=_exploding_loader, group="some.other.group")

    # Empty registry
    _patch_entry_points(monkeypatch, [])
    assert librosa.plugins.list_plugins() == {}
    assert librosa.plugins.find() == []

    _patch_entry_points(monkeypatch, [ep_no_dist, ep_good, ep_other_group])
    discovered = librosa.plugins.list_plugins()

    assert list(discovered.keys()) == ["beat-tracker", "local-plugin"]  # deterministic sorted order
    assert discovered["beat-tracker"] == EntryPointInfo(
        name="beat-tracker", value="pkg_a.beats:BeatTracker", dist_name="pkg-a", dist_version="1.2.3"
    )
    assert discovered["local-plugin"] == EntryPointInfo(
        name="local-plugin", value="local_mod:LocalPlugin", dist_name=None, dist_version=None
    )
    assert ep_good.load_calls == 0 and ep_no_dist.load_calls == 0

    # Identical duplicate (e.g. duplicate sys.path entry) does not warn
    ep_same_copy = _MockEntryPoint(
        "beat-tracker", "pkg_a.beats:BeatTracker", loader=_exploding_loader, dist_name="pkg-a", dist_version="1.2.3"
    )
    _patch_entry_points(monkeypatch, [ep_good, ep_same_copy])
    assert len(librosa.plugins.list_plugins()) == 1

    # Conflicting duplicates (including 3-way and dist=None) warn during list_plugins() without raising or loading
    ep_conflict = _MockEntryPoint(
        "beat-tracker", "pkg_b.beats:OtherTracker", loader=_exploding_loader, dist_name="pkg-b", dist_version="2.0.0"
    )
    ep_conflict_nodist = _MockEntryPoint(
        "beat-tracker", "local_beats:LocalTracker", loader=_exploding_loader, dist_name=None, dist_version=None
    )
    _patch_entry_points(monkeypatch, [ep_good, ep_conflict, ep_conflict_nodist])
    with pytest.warns(UserWarning, match="Duplicate plugin registrations detected for 'beat-tracker'"):
        discovered_dup = librosa.plugins.list_plugins()
    assert "beat-tracker" in discovered_dup
    assert ep_good.load_calls == 0 and ep_conflict.load_calls == 0 and ep_conflict_nodist.load_calls == 0


def test_list_plugins_never_imports_sentinel_module(monkeypatch: pytest.MonkeyPatch):
    """Verify real importlib.metadata.EntryPoint pointing to an exploding module is not imported by list_plugins()."""
    sentinel_name = "_librosa_sentinel_exploding_plugin_mod"

    class _ExplodingFinder:
        def find_spec(self, fullname: str, *_args: Any, **_kwargs: Any) -> Any:
            if fullname == sentinel_name:
                raise AssertionError("Sentinel plugin module must not be imported during list_plugins()!")
            return None

    finder = _ExplodingFinder()
    monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])
    real_ep = importlib.metadata.EntryPoint(
        name="sentinel-plugin", value=f"{sentinel_name}:Sentinel", group=ENTRY_POINT_GROUP
    )
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda *, group=None: [real_ep] if group in (None, ENTRY_POINT_GROUP) else [],
    )

    discovered = librosa.plugins.list_plugins()
    assert "sentinel-plugin" in discovered
    assert discovered["sentinel-plugin"].value == f"{sentinel_name}:Sentinel"
    assert sentinel_name not in sys.modules


# ---------------------------------------------------------------------------
# 4. Static Inspection via info() & Malformed Plugin Validation
# ---------------------------------------------------------------------------


def test_info_loads_metadata_without_instantiating_and_handles_errors(monkeypatch: pytest.MonkeyPatch):
    ep_chord = _MockEntryPoint(
        "chord-rec", "pkg_chords:ChordPlugin", loader=_ChordPlugin, dist_name="pkg-chords", dist_version="0.4.0"
    )
    ep_dup_a = _MockEntryPoint(
        "dup-plugin", "pkg_a:PluginA", loader=_BeatTrackerPlugin, dist_name="pkg-a", dist_version="1.0.0"
    )
    ep_dup_b = _MockEntryPoint(
        "dup-plugin", "pkg_b:PluginB", loader=_ArrayApiEmbeddingPlugin, dist_name="pkg-b", dist_version="2.0.0"
    )
    _patch_entry_points(monkeypatch, [ep_chord, ep_dup_a, ep_dup_b])

    # _ChordPlugin.__init__ raises AssertionError; info() must succeed without instantiating it
    pinfo = librosa.plugins.info("chord-rec")
    assert pinfo.name == "chord-rec"
    assert pinfo.description == _ChordPlugin.description
    assert pinfo.input_spec == _ChordPlugin.input_spec
    assert set(pinfo.outputs.keys()) == {"chords"}
    assert pinfo.dist_name == "pkg-chords" and pinfo.dist_version == "0.4.0"

    # Missing plugin raises ParameterKeyError (also a KeyError and LibrosaError)
    with pytest.raises(ParameterKeyError, match="not found") as exc_missing:
        librosa.plugins.info("nonexistent-plugin")
    assert isinstance(exc_missing.value, (KeyError, LibrosaError))

    # Duplicate plugin raises lazy conflict ParameterValueError listing both distributions
    with pytest.raises(ParameterValueError, match="Conflicting plugin registrations") as exc_dup:
        librosa.plugins.info("dup-plugin")
    assert "pkg-a==1.0.0" in str(exc_dup.value) and "pkg-b==2.0.0" in str(exc_dup.value)

    # Invalid name arguments and cls.name != ep.name mismatch warning
    with pytest.raises(ParameterTypeError):
        librosa.plugins.info(123)  # type: ignore[arg-type]
    with pytest.raises(ParameterValueError):
        librosa.plugins.info("   ")

    ep_alias = _MockEntryPoint("beat-alias", "pkg_a:BeatTracker", loader=_BeatTrackerPlugin)
    _patch_entry_points(monkeypatch, [ep_alias])
    with pytest.warns(UserWarning, match="differs from entry-point name"):
        alias_info = librosa.plugins.info("beat-alias")
    assert alias_info.name == "beat-tracker"


def test_malformed_plugin_classes_rejected(monkeypatch: pytest.MonkeyPatch):
    class _MissingAttr:
        name: ClassVar[str] = "bad"
        description: ClassVar[str] = "missing input_spec and outputs"

        def predict(self, _y: Any, _sr: int, **_kw: Any) -> dict[str, Any]:
            return {}

    class _BadInputSpec:
        name: ClassVar[str] = "bad"
        description: ClassVar[str] = "wrong input_spec type"
        input_spec: ClassVar[Any] = "not-a-spec"
        outputs: ClassVar[dict[str, Any]] = {"a": ArrayOutputSpec(description="ok")}

        def predict(self, _y: Any, _sr: int, **_kw: Any) -> dict[str, Any]:
            return {}

    class _BadOutputsType:
        name: ClassVar[str] = "bad"
        description: ClassVar[str] = "outputs not a mapping"
        input_spec: ClassVar[PluginInputSpec] = PluginInputSpec()
        outputs: ClassVar[Any] = [ArrayOutputSpec(description="ok")]

        def predict(self, _y: Any, _sr: int, **_kw: Any) -> dict[str, Any]:
            return {}

    class _EmptyOutputs:
        name: ClassVar[str] = "bad"
        description: ClassVar[str] = "empty outputs"
        input_spec: ClassVar[PluginInputSpec] = PluginInputSpec()
        outputs: ClassVar[dict[str, Any]] = {}

        def predict(self, _y: Any, _sr: int, **_kw: Any) -> dict[str, Any]:
            return {}

    class _BadOutputValue:
        name: ClassVar[str] = "bad"
        description: ClassVar[str] = "invalid output spec entry"
        input_spec: ClassVar[PluginInputSpec] = PluginInputSpec()
        outputs: ClassVar[dict[str, Any]] = {"out": "not-an-output-spec"}

        def predict(self, _y: Any, _sr: int, **_kw: Any) -> dict[str, Any]:
            return {}

    class _NoPredict:
        name: ClassVar[str] = "bad"
        description: ClassVar[str] = "no predict method"
        input_spec: ClassVar[PluginInputSpec] = PluginInputSpec()
        outputs: ClassVar[dict[str, Any]] = {"out": ArrayOutputSpec(description="ok")}

    class _BadGradCapable:
        name: ClassVar[str] = "bad"
        description: ClassVar[str] = "non-bool grad_capable"
        input_spec: ClassVar[PluginInputSpec] = PluginInputSpec()
        outputs: ClassVar[dict[str, Any]] = {"out": ArrayOutputSpec(description="ok")}
        grad_capable: ClassVar[Any] = "yes"

        def predict(self, _y: Any, _sr: int, **_kw: Any) -> dict[str, Any]:
            return {}

    cases: list[tuple[Any, type[Exception]]] = [
        (lambda: 42, ParameterTypeError),  # non-class target (function returning non-class)
        (_MissingAttr, ParameterTypeError),
        (_BadInputSpec, ParameterTypeError),
        (_BadOutputsType, ParameterTypeError),
        (_EmptyOutputs, ParameterValueError),
        (_BadOutputValue, ParameterTypeError),
        (_NoPredict, ParameterTypeError),
        (_BadGradCapable, ParameterTypeError),
    ]
    for idx, (target, expected_exc) in enumerate(cases):
        ep_name = f"malformed-{idx}"
        ep = _MockEntryPoint(ep_name, f"bad:{ep_name}", loader=target)
        _patch_entry_points(monkeypatch, [ep])
        with pytest.raises(expected_exc):
            librosa.plugins.info(ep_name)
        with pytest.raises(expected_exc):
            librosa.plugins.load(ep_name)


# ---------------------------------------------------------------------------
# 5. Filtering via find()
# ---------------------------------------------------------------------------


def test_find_filters_and_skips_broken_or_conflicting(monkeypatch: pytest.MonkeyPatch):
    def _broken_import() -> Any:
        raise ImportError("optional dependency missing")

    class _MalformedInFind:
        name: ClassVar[str] = "malformed-in-find"
        description: ClassVar[str] = "empty outputs"
        input_spec: ClassVar[PluginInputSpec] = PluginInputSpec()
        outputs: ClassVar[dict[str, Any]] = {}

        def predict(self, _y: Any, _sr: int, **_kw: Any) -> dict[str, Any]:
            return {}

    eps = [
        _MockEntryPoint("beat-tracker", "p:Beat", loader=_BeatTrackerPlugin),
        _MockEntryPoint("chord-rec", "p:Chord", loader=_ChordPlugin),
        _MockEntryPoint("universal-embed", "p:Embed", loader=_ArrayApiEmbeddingPlugin),
        _MockEntryPoint("cross-output", "p:Cross", loader=_CrossOutputMismatchPlugin),
        _MockEntryPoint("broken-plugin", "p:Broken", loader=_broken_import),
        _MockEntryPoint("malformed-plugin", "p:Malformed", loader=_MalformedInFind),
        _MockEntryPoint("conflict-plugin", "p1:Conf", loader=_BeatTrackerPlugin, dist_name="p1"),
        _MockEntryPoint("conflict-plugin", "p2:Conf", loader=_ChordPlugin, dist_name="p2"),
    ]
    _patch_entry_points(monkeypatch, eps)

    # All valid plugins returned sorted, while broken, malformed, and conflicting plugins warn and are skipped
    with pytest.warns(UserWarning) as caught:
        all_found = librosa.plugins.find()
    assert all_found == ["beat-tracker", "chord-rec", "cross-output", "universal-embed"]
    warn_msgs = [str(w.message) for w in caught]
    assert any("broken-plugin" in m for m in warn_msgs)
    assert any("malformed-plugin" in m for m in warn_msgs)
    assert any("conflict-plugin" in m for m in warn_msgs)

    # Switch to clean registry (no broken/conflicting) for crisp filter matrix checks
    clean_eps = eps[:4]
    _patch_entry_points(monkeypatch, clean_eps)

    assert librosa.plugins.find(output_type="bopp") == ["beat-tracker", "chord-rec", "cross-output"]
    assert librosa.plugins.find(output_type="array") == ["beat-tracker", "universal-embed"]
    assert librosa.plugins.find(payload="beat") == ["beat-tracker", "cross-output"]
    assert librosa.plugins.find(payload="chord") == ["chord-rec", "cross-output"]
    assert librosa.plugins.find(extent="time") == ["beat-tracker", "cross-output"]
    assert librosa.plugins.find(extent="time_interval") == ["chord-rec", "cross-output"]

    # Joint filters must be satisfied by the SAME output (cross-output has chord+time and beat+time_interval)
    assert librosa.plugins.find(payload="chord", extent="time_interval") == ["chord-rec"]
    assert librosa.plugins.find(payload="beat", extent="time") == ["beat-tracker"]
    assert librosa.plugins.find(output_type="array", payload="beat") == []

    # disjoint / exhaustive: None (unconstrained) does NOT match True or False
    assert librosa.plugins.find(disjoint=True) == ["beat-tracker", "chord-rec"]
    assert librosa.plugins.find(disjoint=False) == ["cross-output"]
    assert librosa.plugins.find(exhaustive=True) == ["chord-rec"]
    assert librosa.plugins.find(exhaustive=False) == ["beat-tracker", "cross-output"]
    assert librosa.plugins.find(disjoint=True, exhaustive=True) == ["chord-rec"]

    # grouping subset matching
    assert librosa.plugins.find(grouping="meter") == ["beat-tracker"]
    assert librosa.plugins.find(grouping="harmony") == ["chord-rec"]
    assert librosa.plugins.find(grouping="voice") == ["chord-rec"]
    assert librosa.plugins.find(grouping="nonexistent") == []

    # namespace filter respects "array_api" wildcard
    assert librosa.plugins.find(namespace="numpy") == ["chord-rec", "cross-output", "universal-embed"]
    assert librosa.plugins.find(namespace="torch") == ["beat-tracker", "chord-rec", "universal-embed"]
    assert librosa.plugins.find(namespace="jax") == ["universal-embed"]
    assert librosa.plugins.find(namespace="array_api") == ["universal-embed"]

    # Combined namespace + output filters
    assert librosa.plugins.find(payload="beat", namespace="torch") == ["beat-tracker"]
    assert librosa.plugins.find(output_type="array", namespace="jax") == ["universal-embed"]

    # Filter argument validation
    with pytest.raises(ParameterValueError):
        librosa.plugins.find(output_type="invalid")  # type: ignore[arg-type]
    with pytest.raises(ParameterValueError):
        librosa.plugins.find(namespace="tensorflow")  # type: ignore[arg-type]
    with pytest.raises(ParameterValueError):
        librosa.plugins.find(payload="")
    with pytest.raises(ParameterTypeError):
        librosa.plugins.find(disjoint="yes")  # type: ignore[arg-type]
    with pytest.raises(ParameterTypeError):
        librosa.plugins.find(exhaustive=1)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 6. Instantiation & Loading via load()
# ---------------------------------------------------------------------------


def test_load_instantiates_fresh_plugin_and_handles_conflicts(monkeypatch: pytest.MonkeyPatch):
    ep_beat = _MockEntryPoint(
        "beat-tracker", "pkg_a.beats:BeatTracker", loader=_BeatTrackerPlugin, dist_name="pkg-a", dist_version="1.2.3"
    )
    ep_dup_a = _MockEntryPoint("dup", "a:A", loader=_BeatTrackerPlugin, dist_name="a", dist_version="1.0")
    ep_dup_b = _MockEntryPoint("dup", "b:B", loader=_ArrayApiEmbeddingPlugin, dist_name="b", dist_version="2.0")
    _patch_entry_points(monkeypatch, [ep_beat, ep_dup_a, ep_dup_b])

    p1 = librosa.plugins.load("beat-tracker", device="cpu", threshold=0.7)
    p2 = librosa.plugins.load("beat-tracker", device="cpu", threshold=0.7)

    assert isinstance(p1, Plugin)
    assert p1 is not p2 and p1.backend is not p2.backend  # no global LRU instance cache
    assert isinstance(p1.backend, _BeatTrackerPlugin)
    assert p1.backend.device == "cpu" and p1.backend.threshold == 0.7
    assert p1.init_kwargs == {"device": "cpu", "threshold": 0.7}
    assert p1.ep_info == EntryPointInfo(
        name="beat-tracker", value="pkg_a.beats:BeatTracker", dist_name="pkg-a", dist_version="1.2.3"
    )
    assert p1.name == "beat-tracker"
    assert p1.description == _BeatTrackerPlugin.description
    assert p1.input_spec == _BeatTrackerPlugin.input_spec
    assert set(p1.outputs.keys()) == {"beats", "activation"}
    assert p1.info.dist_name == "pkg-a" and p1.info.dist_version == "1.2.3"
    assert "beat-tracker" in repr(p1)

    with pytest.raises(TypeError):
        p1.init_kwargs["threshold"] = 0.1  # type: ignore[index]

    with pytest.raises(ParameterKeyError):
        librosa.plugins.load("missing-plugin")
    with pytest.raises(ParameterValueError, match="Conflicting plugin registrations"):
        librosa.plugins.load("dup")

    # Direct Plugin(...) construction validates backend instance & ep_info
    direct = Plugin(_BeatTrackerPlugin())
    assert direct.ep_info is None and direct.info.dist_name is None
    with pytest.raises(ParameterTypeError, match="instantiated backend"):
        Plugin(_BeatTrackerPlugin)  # type: ignore[arg-type]
    with pytest.raises(ParameterTypeError, match="ep_info"):
        Plugin(_BeatTrackerPlugin(), ep_info="not-ep-info")  # type: ignore[arg-type]
    with pytest.raises(ParameterTypeError):
        Plugin(object())  # type: ignore[arg-type]
