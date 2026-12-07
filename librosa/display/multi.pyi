from collections.abc import Callable, Sequence
from typing import Any, Literal

import cycler
import matplotlib
import matplotlib.axes as mplaxes
import matplotlib.figure
import matplotlib.patheffects as mpe
import numpy as np
import numpy.typing as npt
from matplotlib.artist import Artist
from matplotlib.typing import ColorType
from numpy.typing import ArrayLike

def multiplot(
    func: Literal["waveshow", "wavebars", "specshow", "waveloop"],
    *data: np.ndarray,
    axes: matplotlib.axes.Axes | np.ndarray | None = None,
    fig: matplotlib.figure.FigureBase | None = None,
    orient: Literal["v", "h"] = "v",
    share_properties: bool | Literal["row", "col"] | np.ndarray | None = None,
    fig_kw: dict | None = None,
    sharex: bool | None = None,
    sharey: bool | None = None,
    label_outer: bool | None = None,
    labels: Sequence[str | None] | None = None,
    titles: Sequence[str | None] | None = None,
    prop_cycle: cycler.Cycler | None = None,
    **kwargs: Any,
) -> npt.NDArray[np.object_]: ...
def legend_for_axes(
    axes: matplotlib.axes.Axes | np.ndarray | list[matplotlib.axes.Axes] | None = None,
    *,
    fig: matplotlib.figure.Figure | None = None,
    **kwargs: Any,
) -> matplotlib.legend.Legend: ...
def highlight(
    *,
    artist: Artist | None = None,
    ax: mplaxes.Axes | None = None,
    color: ColorType | None = None,
    bright_color: ColorType = "white",
    dark_color: ColorType = "black",
    luminance_threshold: float = 0.5,
    **kwargs: Any,
) -> list[mpe.AbstractPathEffect]: ...
def _mp_get_layout(
    data: tuple[np.ndarray, ...], dims: int, orient: Literal["h", "v"]
) -> tuple[tuple[int, ...], int, int, bool]: ...
def _mp_setup_axes(
    *,
    axes: matplotlib.axes.Axes | np.ndarray | None,
    fig: matplotlib.figure.FigureBase | None = None,
    fig_kw: dict | None = None,
    nrows: int,
    ncols: int,
    axshape: tuple[int, ...],
    orient: Literal["h", "v"],
    sharex: bool,
    sharey: bool,
    func: str | None = None,
) -> tuple[matplotlib.figure.FigureBase, npt.NDArray[np.object_], tuple[int, ...]]: ...
def _mp_setup_labels(labels: Sequence[str | None] | None, shape: tuple[int, ...]) -> npt.NDArray[np.object_]: ...
def _mp_setup_prop_group(
    share_properties: bool | Literal["row", "col"] | ArrayLike | None, shape: tuple[int, ...]
) -> np.ndarray: ...
def _mp_setup_properties(
    prop_group: np.ndarray, badprops: list[str], prop_cycle: cycler.Cycler | None
) -> npt.NDArray[np.object_]: ...
def _resolve_multiplot(
    func: Literal["waveshow", "wavebars", "specshow", "waveloop"],
) -> tuple[Callable[..., Any], int, list[str]]: ...
def _squeeze_shape(shape: tuple[int, ...]) -> tuple[int, ...]: ...
