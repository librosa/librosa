import weakref
from collections.abc import Sequence
from typing import Any, Literal, NamedTuple

import matplotlib.axes as mplaxes
import matplotlib.collections as mcollections
import matplotlib.lines as mlines
import matplotlib.transforms as mtransforms
import numpy as np
from matplotlib.artist import Artist
from matplotlib.collections import PolyCollection
from matplotlib.legend import Legend
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.path import Path as MplPath
from numpy.typing import ArrayLike

type _EnvelopeKind = Literal["minmax", "max", "min", "max_abs", "median", "percentile"]

class _EnvelopeSlice(NamedTuple):
    f_start: int
    f_end: int
    times: np.ndarray
    y_bottom: np.ndarray
    y_top: np.ndarray
    mask: np.ndarray | None

class AdaptiveWaveplot:
    _steps_ref: weakref.ref[mlines.Line2D]
    _envelope_ref: weakref.ref[PolyCollection]
    _times: np.ndarray | None
    samples: np.ndarray
    sr: float
    max_samples: int
    transpose: bool
    cid: int | None
    label_proxy_: _WaveplotDecoy
    pre_transform: mtransforms.Transform
    use_view_limits: bool
    offset: float
    def __init__(
        self,
        times: np.ndarray | None,
        y: np.ndarray,
        steps: Line2D,
        envelope: PolyCollection,
        sr: float = 22050,
        max_samples: int = 11025,
        transpose: bool = False,
        label: str | None = None,
        pre_transform: mtransforms.Transform | None = None,
        use_view_limits: bool = True,
        *,
        offset: float = 0.0,
        envelope_mode: _EnvelopeKind | tuple[float, float] | None = None,
        envelope_kw: dict[str, Any] | None = None,
        mask: np.ndarray | None = None,
        initial_hop: int | None = None,
        coarsest_envelope: _EnvelopeSlice | None = None,
    ) -> None: ...
    @property
    def times(self) -> np.ndarray: ...
    @property
    def current_hop(self) -> int | None: ...
    @property
    def steps(self) -> Line2D | None: ...
    @property
    def envelope(self) -> PolyCollection | None: ...
    @property
    def ax(self) -> mplaxes.Axes | None: ...
    def __del__(self) -> None: ...
    def connect(self, ax: mplaxes.Axes, *, signal: str = "xlim_changed") -> None: ...
    def disconnect(self, *, strict: bool = False) -> None: ...
    def update(self, ax: mplaxes.Axes) -> None: ...

class _WaveplotDecoy(mlines.Line2D):
    def __init__(self, parent_waveplot: AdaptiveWaveplot, *args: Any, **kwargs: Any) -> None: ...
    @property
    def waveplot(self) -> AdaptiveWaveplot | None: ...

class _AdaptiveWaveplotHandler(HandlerBase):
    def create_artists(
        self,
        legend: Legend,
        orig_handle: Artist,
        xdescent: float,
        ydescent: float,
        width: float,
        height: float,
        fontsize: float,
        trans: mtransforms.Transform,
    ) -> list[Artist]: ...

def waveshow(
    y: np.ndarray,
    *,
    sr: float = 22050,
    max_points: int = 11025,
    envelope: _EnvelopeKind | tuple[float, float] = "minmax",
    envelope_kw: dict[str, Any] | None = None,
    axis: str | None = "time",
    offset: float = 0.0,
    marker: str | MplPath | MarkerStyle = "",
    where: Literal["pre", "post", "mid"] = "post",
    label: str | None = None,
    transpose: bool = False,
    mask: ArrayLike | None = None,
    ax: mplaxes.Axes | None = None,
    invert: bool = False,
    invert_color: str | tuple | None = None,
    **kwargs: Any,
) -> AdaptiveWaveplot: ...
def wavebars(
    y: np.ndarray,
    *,
    sr: float = 22050,
    n_bars: int = 100,
    envelope: _EnvelopeKind | tuple[float, float] = "minmax",
    envelope_kw: dict[str, Any] | None = None,
    gap_ratio: float = 0.4,
    rounding_ratio: float = 0.5,
    axis: str | None = "time",
    offset: float = 0.0,
    invert: bool = False,
    invert_color: str | tuple | None = None,
    transpose: bool = False,
    label: str | None = None,
    ax: mplaxes.Axes | None = None,
    **patch_kwargs: Any,
) -> mcollections.PatchCollection: ...
def wavef0(
    y: np.ndarray,
    *,
    f0: np.ndarray,
    sr: float = 22050,
    hop_length: int = 512,
    bins_per_octave: int = 12,
    time_axis: str = "time",
    freq_axis: str = "cqt_note",
    offset: float = 0.0,
    key: str = "C:maj",
    Sa: float | None = None,
    mela: str | int | None = None,
    thaat: str | None = None,
    unicode: bool = True,
    ax: mplaxes.Axes | None = None,
    method: str = "waveshow",
    transpose: bool = False,
    **kwargs: Any,
) -> AdaptiveWaveplot | mcollections.PatchCollection: ...
def waveloop(
    y: np.ndarray,
    *,
    sr: float = 22050,
    duration: float | None = None,
    r_range: tuple[float, float] = (0.5, 1.0),
    method: Literal["waveshow", "wavebars"] = "waveshow",
    offset: float = 0.0,
    peak_norm: bool = True,
    time_axis: str | int | Sequence[float] | np.ndarray | None = "time",
    theta_offset: float = ...,
    direction: Literal["clockwise", "counterclockwise", -1, 1] = "clockwise",
    decorate: bool = True,
    ax: mplaxes.Axes | None = None,
    **kwargs: Any,
) -> AdaptiveWaveplot | mcollections.PatchCollection: ...

_WAVESHOW_ADAPTORS: weakref.WeakKeyDictionary[mplaxes.Axes, set[AdaptiveWaveplot]]

def _extract_pre_transform(
    transform: mtransforms.Transform | None, axes: mplaxes.Axes
) -> tuple[mtransforms.Transform | None, mtransforms.Transform | None]: ...
