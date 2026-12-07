from collections.abc import Callable, Collection, Sequence
from typing import Any

import matplotlib
import matplotlib.axes
import matplotlib.axes as mplaxes
import matplotlib.colors as colors
import matplotlib.figure
import matplotlib.ticker as mplticker
import matplotlib.transforms as mtransforms
import numpy as np
from matplotlib.colors import Colormap
from numpy.typing import ArrayLike

from .._typing import _Array1D

class TimeFormatter(mplticker.Formatter):
    unit: str | None
    lag: bool
    def __init__(self, lag: bool = False, unit: str | None = None) -> None: ...
    def __call__(self, x: float, pos: int | None = None) -> str: ...

class _AxisTransformProxy:
    def __init__(self, axis: matplotlib.axis.Axis, transform: mtransforms.Transform) -> None: ...
    def get_view_interval(self) -> tuple[float, float]: ...
    def get_data_interval(self) -> tuple[float, float]: ...
    def __getattr__(self, name: str) -> Any: ...

class _TransformedTickMixin:
    transform: mtransforms.Transform
    axis: Any

class _TransformedLocator(_TransformedTickMixin, mplticker.Locator):
    base_locator: mplticker.Locator
    def __init__(self, base_locator: mplticker.Locator, transform: mtransforms.Transform) -> None: ...
    def set_axis(self, axis: Any) -> None: ...
    def tick_values(self, vmin: float, vmax: float) -> np.ndarray: ...  # type: ignore[override]
    def __call__(self) -> np.ndarray: ...  # type: ignore[override]

class _TransformedFormatter(_TransformedTickMixin, mplticker.Formatter):
    base_formatter: mplticker.Formatter
    def __init__(self, base_formatter: mplticker.Formatter, transform: mtransforms.Transform) -> None: ...
    def set_axis(self, axis: Any) -> None: ...
    def __call__(self, x: float, pos: int | None = None) -> str: ...
    def format_ticks(self, values: Sequence[float]) -> list[str]: ...
    def format_data_short(self, value: float) -> str: ...

class _PeriodicFormatter(mplticker.Formatter):
    base_formatter: mplticker.Formatter
    period: float
    def __init__(self, base_formatter: mplticker.Formatter, period: float) -> None: ...
    def set_axis(self, axis: Any) -> None: ...
    def __call__(self, x: float, pos: int | None = None) -> str: ...
    def format_ticks(self, values: Sequence[float]) -> list[str]: ...
    def format_data_short(self, value: float) -> str: ...

class _LoopLocator(mplticker.Locator):
    PREF_DIVISIONS: tuple[int, ...]
    divisions: int | np.ndarray | None
    period: float
    nbins: int
    def __init__(self, period: float, *, divisions: int | Sequence[float] | None = None, nbins: int = 8) -> None: ...
    def tick_values(self, vmin: float, vmax: float) -> np.ndarray: ...  # type: ignore[override]
    def __call__(self) -> np.ndarray: ...  # type: ignore[override]

class AdaptiveFormatterBase(mplticker.Formatter):
    def _format_tick(self, x: float, pos: int | None = None) -> str: ...
    major: bool
    vmin: float | None
    vmax: float | None
    def __init__(self, major: bool = True) -> None: ...
    def __call__(self, x: float, pos: int | None = None) -> str: ...

class NoteFormatter(AdaptiveFormatterBase):
    octave: bool
    major: bool
    key: str
    unicode: bool
    def __init__(self, octave: bool = True, major: bool = True, key: str = "C:maj", unicode: bool = True) -> None: ...

class SvaraFormatter(AdaptiveFormatterBase):
    Sa: float
    octave: bool
    abbr: bool
    mela: str | int | None
    unicode: bool
    def __init__(
        self,
        Sa: float,
        octave: bool = True,
        major: bool = True,
        abbr: bool = False,
        mela: str | int | None = None,
        unicode: bool = True,
    ) -> None: ...

class FJSFormatter(AdaptiveFormatterBase):
    fmin: float
    unison: str | None
    unicode: bool
    intervals: str | Collection[float]
    n_bins: int
    bins_per_octave: int
    frequencies_: np.ndarray[tuple[int], np.dtype[np.float64]]
    def __init__(
        self,
        *,
        fmin: float,
        n_bins: int,
        bins_per_octave: int,
        intervals: str | Collection[float],
        major: bool = True,
        unison: str | None = None,
        unicode: bool = True,
    ) -> None: ...

class LogHzFormatter(AdaptiveFormatterBase):
    def __init__(self, major: bool = True) -> None: ...

class AdaptiveEngFormatter(AdaptiveFormatterBase):
    def __init__(self, major: bool = True, **kwargs) -> None: ...

class ChromaFormatter(mplticker.Formatter):
    key: str
    unicode: bool
    def __init__(self, key: str = "C:maj", unicode: bool = True) -> None: ...
    def __call__(self, x: float, pos: int | None = None) -> str: ...

class ChromaFifthsFormatter(ChromaFormatter):
    fifths_base: int
    order_: _Array1D[np.int_]
    def __init__(
        self, key: str = "C:maj", unicode: bool = True, fifths_base: int | np.integer | str = "C"
    ) -> None: ...
    def __call__(self, x: float, pos: int | None = None) -> str: ...

class ChromaSvaraFormatter(mplticker.Formatter):
    Sa: float
    mela: int | str | None
    abbr: bool
    unicode: bool
    def __init__(
        self, Sa: float | None = None, mela: int | str | None = None, abbr: bool = True, unicode: bool = True
    ) -> None: ...
    def __call__(self, x: float, pos: int | None = None) -> str: ...

class ChromaFJSFormatter(mplticker.Formatter):
    unison: str
    unicode: bool
    intervals: str | Collection[float]
    bins_per_octave: int
    intervals_: np.ndarray[tuple[int], np.dtype[np.float64]]
    def __init__(
        self,
        *,
        intervals: str | Collection[float],
        unison: str = "C",
        unicode: bool = True,
        bins_per_octave: int | None = None,
    ) -> None: ...
    def __call__(self, x: float, pos: int | None = None) -> str: ...

class TonnetzFormatter(mplticker.Formatter):
    def __call__(self, x: float, pos: int | None = None) -> str: ...

class Transformf0(mtransforms.Transform):
    f0_interp: Callable[[ArrayLike], np.ndarray]
    norm: float
    bins_per_octave: int
    f0: np.ndarray
    sr: float
    hop_length: int
    offset: float
    transpose: bool
    input_dims: int | None
    output_dims: int | None
    is_separable: bool
    is_inverted: bool
    def __init__(
        self,
        f0: np.ndarray,
        *,
        sr: float = 22050,
        hop_length: int = 512,
        bins_per_octave: int = 12,
        norm: float = 1,
        offset: float = 0,
        transpose: bool = False,
        is_inverted: bool = False,
    ) -> None: ...
    def transform_non_affine(self, values: ArrayLike) -> np.ndarray: ...
    def inverted(self) -> Transformf0: ...

def infer_cmap(
    data: np.ndarray,
    *,
    robust: bool = True,
    cmap_seq: str | colors.Colormap = "magma",
    cmap_bool: str | colors.Colormap = "gray_r",
    cmap_div: str | colors.Colormap = "coolwarm",
    div_thresh: float = 0.0,
) -> Colormap: ...
def colorbar_phase(
    im: matplotlib.cm.ScalarMappable,
    *,
    numticks: int = 9,
    ax: matplotlib.axes.Axes | None = None,
    fig: matplotlib.figure.FigureBase | None = None,
    **kwargs: Any,
) -> matplotlib.colorbar.Colorbar: ...
def colorbar_db(
    im: matplotlib.cm.ScalarMappable,
    *,
    ax: matplotlib.axes.Axes | None = None,
    fig: matplotlib.figure.FigureBase | None = None,
    format: str | mplticker.Formatter = "% -3.f",
    **kwargs: Any,
) -> matplotlib.colorbar.Colorbar: ...
def _check_axes(axes: mplaxes.Axes | None) -> mplaxes.Axes: ...
def _decorate_axis(
    axis,
    ax_type,
    key: str = "C:maj",
    Sa=None,
    mela=None,
    thaat=None,
    unicode: bool = True,
    fmin=None,
    unison=None,
    intervals=None,
    bins_per_octave=None,
    n_bins=None,
    fifths_base: str = "C",
) -> None: ...
def _decorate_loop_time_axis(
    axis: matplotlib.axis.Axis,
    time_axis: str | int | Sequence[float] | np.ndarray | None,
    *,
    period: float,
    transform: mtransforms.Transform | None = None,
) -> None: ...
def _same_axes(x_axis, y_axis, xlim, ylim): ...
