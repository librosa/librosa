import re
from typing import Any

import matplotlib.axes as mplaxes
import matplotlib.colors as colors
import numpy as np
from matplotlib.collections import QuadMesh

from .._typing import _FloatLike_co

def specshow(
    data: np.ndarray,
    *,
    x_coords: np.ndarray | None = None,
    y_coords: np.ndarray | None = None,
    x_axis: str | None = None,
    y_axis: str | None = None,
    vscale: str | None = None,
    sr: float = 22050,
    hop_length: int = 512,
    n_fft: int | None = None,
    win_length: int | None = None,
    fmin: _FloatLike_co | str | None = None,
    fmax: _FloatLike_co | str | None = None,
    tempo_min: float | None = 16,
    tempo_max: float | None = 480,
    tuning: float = 0.0,
    bins_per_octave: int = 12,
    key: str = "C:maj",
    fifths_base: int | np.integer | str = "C",
    Sa: float | None = None,
    mela: str | int | None = None,
    thaat: str | None = None,
    auto_aspect: bool = True,
    htk: bool = False,
    unicode: bool = True,
    intervals: str | np.ndarray | None = None,
    unison: str | None = None,
    top_db: float | None = 80.0,
    lin_threshold: float | None = None,
    cmap_seq: str | colors.Colormap = "magma",
    cmap_bool: str | colors.Colormap = "gray_r",
    cmap_div: str | colors.Colormap = "coolwarm",
    cmap_cyclic: str | colors.Colormap = "twilight_shifted",
    div_thresh: float = 0.0,
    ax: mplaxes.Axes | None = None,
    **kwargs: Any,
) -> QuadMesh: ...

VSCALE_PATTERN: re.Pattern[str]

def _parse_vscale(vscale: str) -> tuple[str, str, float | str | None]: ...
