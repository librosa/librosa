#!/usr/bin/env python
"""
Time-domain signal visualization
================================

This module contains tools for visualizing time-domain audio signals,
waveforms, and their overlays. It includes functions like `waveshow`,
`wavebars`, `wavef0`, and `waveloop` which handle adaptive plotting based on
zoom levels, frequency displacement, and polar loop coordinates.
"""
# mypy: disable-error-code="attr-defined"

# Standard library imports for type checking and future compatibility
from __future__ import annotations

import functools
import operator
import weakref
from collections import OrderedDict
from typing import TYPE_CHECKING, NamedTuple, cast

# Third-party imports for plotting and numerical operations
import matplotlib.axes as mplaxes
import matplotlib.collections as mcollections
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
from matplotlib.legend import Legend
from matplotlib.legend_handler import HandlerBase, HandlerLine2D, HandlerPatch
from matplotlib.projections.polar import PolarAxes

# Core and utility imports for audio processing
from .. import core, util
from ..exceptions import (
    ParameterShapeError,
    ParameterTypeError,
    ParameterValueError,
)

# Signal visualization utilities for time-domain waveforms
if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any, Literal

    import matplotlib
    from matplotlib.artist import Artist
    from matplotlib.collections import PolyCollection
    from matplotlib.lines import Line2D
    from matplotlib.markers import MarkerStyle
    from matplotlib.path import Path as MplPath

    from .._typing import ArrayLike

    type _EnvelopeKind = Literal["minmax", "max", "min", "max_abs", "median", "percentile"]

# Module imports for waveform formatting and adaptive plotting
from .formatting import (
    Transformf0,
    _check_axes,
    _decorate_axis,
    _decorate_loop_time_axis,
    _is_finite_real,
)


class _EnvelopeSlice(NamedTuple):
    """Cached envelope slice for a specific hop level and frame range."""

    f_start: int
    f_end: int
    times: np.ndarray
    y_bottom: np.ndarray
    y_top: np.ndarray
    mask: np.ndarray | None


_MAX_ENVELOPE_CACHE_LEVELS = 8


def _build_hop_levels(n_samples: int, max_points: int) -> tuple[int, ...]:
    """Construct an ascending power-of-2 hop ladder capped at ``ceil(n_samples / max_points)``."""
    h_max = max(1, (n_samples + max_points - 1) // max_points)
    if h_max == 1:
        return (1,)
    levels: list[int] = []
    h = 2
    while h < h_max:
        levels.append(h)
        h *= 2
    levels.append(h_max)
    return tuple(levels)


def _select_hop_level(dim: float, max_samples: int, hop_levels: tuple[int, ...]) -> int:
    """Select the smallest hop in ``hop_levels`` keeping the viewport within ``max_samples`` frames."""
    # Tiny relative tolerance prevents floating-point rounding from flapping levels while panning
    for h in hop_levels:
        if dim <= max_samples * h * (1.0 + 1e-9):
            return h
    return hop_levels[-1]


class AdaptiveWaveplot:
    """A helper class for managing adaptive wave visualizations.

    This object is used to dynamically switch between sample-based and multi-resolution
    envelope-based visualizations of waveforms.
    When the display is zoomed in such that no more than `max_samples` would be
    visible, the sample-based display is used.
    When displaying the raw samples would require more than `max_samples`, an
    envelope-based plot is used instead, dynamically adapting its temporal resolution
    across a power-of-two hierarchy of hop lengths so the visible viewport remains
    within a factor of two of `max_samples` frames.

    You should never need to instantiate this object directly, as it is constructed
    automatically by `waveshow`.

    Parameters
    ----------
    times : np.ndarray or None
        An array containing the time index (in seconds) for each sample, or ``None``
        to derive uniform sample timestamps lazily from ``offset`` and ``sr``.

    y : np.ndarray
        An array containing the (monophonic) wave samples.

    steps : matplotlib.lines.Line2D
        The matplotlib artist used for the sample-based visualization.
        This is constructed by `matplotlib.pyplot.step`.

    envelope : matplotlib.collections.PolyCollection
        The matplotlib artist used for the envelope-based visualization.
        This is constructed by `matplotlib.pyplot.fill_between`.

    sr : number > 0
        The sampling rate of the audio

    max_samples : int > 0
        The maximum number of samples to use for sample-based display and the
        per-viewport frame budget for multi-resolution envelope display.

    transpose : bool
        If `True`, display the wave vertically instead of horizontally.

    label : str or None
        An optional label for the waveplot, used in legend entries.

    pre_transform : matplotlib.transforms.Transform or None
        An optional pre-transform mapping data coordinates to intermediate
        display coordinates (e.g. for polar waveplots).

    use_view_limits : bool
        If ``True`` (default), map the axes viewport limits back into signal
        coordinates through ``pre_transform.inverted()`` when updating the adaptive
        display. Set to ``False`` when the artist transform does not compose with
        ``axes.transData``.

    offset : float
        Start time offset (in seconds) used when ``times`` is ``None``.

    envelope_mode : str or tuple of (float, float) or None
        Envelope specification forwarded to `_compute_envelope` when dynamically
        refining envelope resolution. If ``None``, multi-resolution envelope
        refinement is disabled.

    envelope_kw : dict or None
        Optional keyword arguments forwarded to `librosa.envelope`.

    mask : np.ndarray or None
        Optional full-rate 1D boolean mask matching ``y`` used to mask envelope regions.

    initial_hop : int or None
        Hop length (in samples) of the initial envelope artist.

    coarsest_envelope : _EnvelopeSlice or None
        Precomputed coarsest-level envelope covering the full signal.

    See Also
    --------
    waveshow
    """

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
    ):
        self._times: np.ndarray | None = times
        self._uniform_times = times is None
        self.samples = y
        self._steps_ref = weakref.ref(steps)
        self._envelope_ref = weakref.ref(envelope)
        self.sr = sr
        self.max_samples = max_samples
        self.transpose = transpose
        self.cid = None
        self._ax_ref: weakref.ref[mplaxes.Axes] | None = None
        self.pre_transform = mtransforms.IdentityTransform() if pre_transform is None else pre_transform
        self.use_view_limits = use_view_limits
        self.offset = float(offset)

        # Track currently rendered sample window for O(1) bounds checks when times is lazy
        self._steps_start = 0
        self._steps_end = min(len(y), max_samples)

        # Multi-resolution envelope state
        self._envelope_mode = envelope_mode
        self._envelope_kw = None if envelope_kw is None else dict(envelope_kw)
        self._mask: np.ndarray | None = None if mask is None else np.asarray(mask, dtype=bool)
        self._hop_levels = _build_hop_levels(len(y), max_samples)
        self._coarsest_hop = self._hop_levels[-1]
        self._coarsest_envelope = coarsest_envelope
        self._current_env_hop: int | None = initial_hop
        self._active_hop: int | None = initial_hop
        self._env_frame_start = 0 if coarsest_envelope is None else coarsest_envelope.f_start
        self._env_frame_end = 0 if coarsest_envelope is None else coarsest_envelope.f_end
        self._envelope_cache: OrderedDict[int, _EnvelopeSlice] = OrderedDict()

        # This creates an invisible proxy artist to contain the label
        self.label_proxy_ = _WaveplotDecoy(self)
        self.label_proxy_.set_in_layout(False)

        if label is not None:
            self.label_proxy_.set_label(label)

    @property
    def times(self) -> np.ndarray:
        """An array containing the time index (in seconds) for each sample.

        Materialized lazily when constructed via `waveshow` to avoid allocating
        an ``O(N)`` timestamp array for long signals.

        Returns
        -------
        np.ndarray
            Sample timestamps in seconds.
        """
        if self._times is None:
            self._times = self.offset + np.arange(len(self.samples), dtype=np.float64) / float(self.sr)
        return self._times

    @property
    def current_hop(self) -> int | None:
        """The active temporal resolution in samples per frame, or ``None`` if untracked.

        Returns ``1`` when displaying raw samples (step plot) and the active envelope
        hop length when displaying an amplitude envelope.

        Returns
        -------
        int or None
            Active hop length in samples, or ``None`` for legacy construction without
            hop tracking.
        """
        return self._active_hop

    # Preserve the old attribute API by exposing properties with same names
    @property
    def steps(self) -> Line2D | None:
        """The step plot artist (Line2D), or None if garbage collected.

        Returns
        -------
        Line2D or None
            The step plot artist, or ``None`` if it has been garbage collected.
        """
        return self._steps_ref()

    @property
    def envelope(self) -> PolyCollection | None:
        """The envelope artist (PolyCollection), or None if garbage collected.

        Returns
        -------
        PolyCollection or None
            The envelope artist, or ``None`` if it has been garbage collected.
        """
        return self._envelope_ref()

    @property
    def ax(self) -> mplaxes.Axes | None:
        """The connected Axes, or None if not connected or garbage collected.

        Returns
        -------
        matplotlib.axes.Axes or None
            The connected axes, or ``None`` if not connected or garbage collected.
        """
        return None if self._ax_ref is None else self._ax_ref()

    def __del__(self) -> None:
        """Disconnect callback methods on delete"""
        self.disconnect(strict=True)

    def connect(
        self,
        ax: mplaxes.Axes,
        *,
        signal: str = "xlim_changed",
    ) -> None:
        """Connect the adaptor to a signal on an axes object.

        Note that if the adaptor has already been connected to an axes object,
        that connect is first broken and then replaced by a new callback.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The axes to connect with this adaptor's `update`
        signal : string, {"xlim_changed", "ylim_changed"}
            The signal to connect

        See Also
        --------
        disconnect
        """
        # Disconnect any existing callback first
        self.disconnect()

        # Attach to axes and store the connection id
        self._ax_ref = weakref.ref(ax)
        ax.add_artist(self.label_proxy_)
        self.cid = ax.callbacks.connect(signal, self.update)

    def disconnect(self, *, strict: bool = False) -> None:
        """Disconnect the adaptor's update callback.

        Parameters
        ----------
        strict : bool
            If `True`, remove references to the connected axes.
            If `False` (default), only disconnect the callback.

            This functionality is intended primarily for internal use,
            and should have no observable effects for users.

        See Also
        --------
        connect
        """
        ax = self.ax
        if ax is not None and self.cid is not None:
            ax.callbacks.disconnect(self.cid)
            self.cid = None
        if strict:
            if self.label_proxy_.axes is not None:
                self.label_proxy_.remove()
            self._ax_ref = None
            self._envelope_cache.clear()

    def _update_envelope(
        self,
        envelope: mcollections.FillBetweenPolyCollection,
        envelope_mode: _EnvelopeKind | tuple[float, float],
        t_start: float,
        t_end: float,
        dim: float,
    ) -> None:
        """Update the envelope artist to match the target hop level and visible viewport."""
        n_samples = len(self.samples)
        hop = _select_hop_level(dim, self.max_samples, self._hop_levels)
        n_frames = (n_samples + hop - 1) // hop

        vis_start = max(0, min(n_frames - 1, int(np.floor((t_start - self.offset) * self.sr / hop))))
        vis_end = max(vis_start + 1, min(n_frames, int(np.ceil((t_end - self.offset) * self.sr / hop)) + 1))

        self._active_hop = hop

        # Fast no-op when the active artist already covers the visible frames at this hop
        if self._current_env_hop == hop and self._env_frame_start <= vis_start and vis_end <= self._env_frame_end:
            return

        slc: _EnvelopeSlice | None = None
        if hop == self._coarsest_hop and self._coarsest_envelope is not None:
            slc = self._coarsest_envelope
        elif hop in self._envelope_cache:
            cached = self._envelope_cache[hop]
            if cached.f_start <= vis_start and vis_end <= cached.f_end:
                self._envelope_cache.move_to_end(hop)
                slc = cached

        if slc is None:
            # Buffer ~1.5x max_samples frames centered on the viewport for smooth panning
            buf_frames = min(n_frames, max(vis_end - vis_start, self.max_samples + self.max_samples // 2))
            mid_frame = (vis_start + vis_end) // 2
            f_start = max(0, min(mid_frame - buf_frames // 2, n_frames - buf_frames))
            f_end = f_start + buf_frames

            y_bottom, y_top = _compute_envelope_window(
                self.samples,
                f_start,
                f_end,
                hop,
                envelope=envelope_mode,
                envelope_kw=self._envelope_kw,
            )
            env_times = self.offset + (np.arange(f_start, f_end, dtype=np.int64) * hop) / float(self.sr)
            mask_slice = None if self._mask is None else self._mask[f_start * hop : min(n_samples, f_end * hop) : hop]
            slc = _EnvelopeSlice(f_start, f_end, env_times, y_bottom, y_top, mask_slice)

            if hop == self._coarsest_hop:
                self._coarsest_envelope = slc
            else:
                self._envelope_cache[hop] = slc
                self._envelope_cache.move_to_end(hop)
                while len(self._envelope_cache) > _MAX_ENVELOPE_CACHE_LEVELS:
                    self._envelope_cache.popitem(last=False)

        envelope.set_data(slc.times, slc.y_bottom, slc.y_top, where=cast("Sequence[bool] | None", slc.mask))
        self._current_env_hop = hop
        self._env_frame_start = slc.f_start
        self._env_frame_end = slc.f_end

    def update(self, ax: mplaxes.Axes) -> None:
        """Update the matplotlib display according to the current viewport limits.

        This is a callback function, and should not be used directly.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The axes object to update
        """
        # Deref artists and bail if they've been garbage collected
        steps = self.steps
        envelope = self.envelope
        n_samples = len(self.samples)
        if steps is None or envelope is None or n_samples == 0:
            return
        explicit_times = None if self._uniform_times else self._times
        if explicit_times is not None:
            if len(explicit_times) == 0:
                return
            t_first = float(explicit_times[0])
            t_last = float(explicit_times[-1])
        else:
            t_first = self.offset
            t_last = self.offset + (n_samples - 1) / float(self.sr)

        inv: mtransforms.Transform | None = None
        if self.use_view_limits and self.pre_transform.has_inverse:
            try:
                inv = self.pre_transform.inverted()
            except (NotImplementedError, np.linalg.LinAlgError):
                inv = None

        if inv is None:
            t_start, t_end = t_first, t_last
        else:
            xlim = ax.get_xlim()
            ylim = ax.get_ylim()
            pts = np.array(
                [
                    [xlim[0], ylim[0]],
                    [xlim[0], ylim[1]],
                    [xlim[1], ylim[0]],
                    [xlim[1], ylim[1]],
                ],
                dtype=float,
            )
            # Probing viewport corners through domain-restricted inverses (e.g. Transformf0 log2)
            # may transiently hit non-positive bounds; non-finite results fall back below.
            with np.errstate(divide="ignore", invalid="ignore"):
                t_vals = inv.transform(pts)[:, 1 if self.transpose else 0]
            t_start, t_end = float(np.min(t_vals)), float(np.max(t_vals))
            if (
                not np.isfinite(t_start)
                or not np.isfinite(t_end)
                or t_start >= t_end
                or t_end < t_first
                or t_start > t_last
            ):
                t_start, t_end = t_first, t_last

        dim = (t_end - t_start) * self.sr

        # Does our width cover fewer than max_samples?
        # If so, then use the sample-based plot
        if dim <= self.max_samples:
            envelope.set_visible(False)
            steps.set_visible(True)
            self._active_hop = 1

            if explicit_times is None:
                vis_s0 = max(0, min(n_samples - 1, int(np.floor((t_start - self.offset) * self.sr))))
                vis_s1 = max(vis_s0 + 1, min(n_samples, int(np.ceil((t_end - self.offset) * self.sr)) + 1))
                if not (self._steps_start <= vis_s0 and vis_s1 <= self._steps_end):
                    midpoint_time = (t_start + t_end) / 2
                    idx_start = int(np.ceil((midpoint_time - self.offset) * self.sr - 0.5 * self.max_samples))
                    idx_start = max(0, min(idx_start, max(0, n_samples - self.max_samples)))
                    idx_end = min(n_samples, idx_start + self.max_samples)
                    t_slice = self.offset + np.arange(idx_start, idx_end, dtype=np.float64) / float(self.sr)
                    y_slice = self.samples[idx_start:idx_end]
                    if self.transpose:
                        steps.set_data(y_slice, t_slice)
                    else:
                        steps.set_data(t_slice, y_slice)
                    self._steps_start = idx_start
                    self._steps_end = idx_end
            else:
                if self.transpose:
                    xdata, ydata = self.samples, explicit_times
                    data = np.asarray(steps.get_ydata())
                else:
                    xdata, ydata = explicit_times, self.samples
                    data = np.asarray(steps.get_xdata())

                # Check if viewport expands beyond currently rendered steps
                if len(data) == 0 or t_start <= data[0] or t_end >= data[-1]:
                    # Viewport expands beyond current data in steps; update
                    # we want to cover a window of self.max_samples centered on the current viewport
                    midpoint_time = (t_start + t_end) / 2
                    idx_start = int(np.searchsorted(explicit_times, midpoint_time - 0.5 * self.max_samples / self.sr))
                    idx_start = max(0, min(idx_start, max(0, len(explicit_times) - self.max_samples)))
                    steps.set_data(
                        xdata[idx_start : idx_start + self.max_samples],
                        ydata[idx_start : idx_start + self.max_samples],
                    )
        else:
            # Otherwise, use the envelope plot
            envelope.set_visible(True)
            steps.set_visible(False)
            if self._envelope_mode is not None and isinstance(envelope, mcollections.FillBetweenPolyCollection):
                self._update_envelope(envelope, self._envelope_mode, t_start, t_end, dim)
            else:
                self._active_hop = self._current_env_hop

        ax.figure.canvas.draw_idle()


# Keeps adaptors alive as long as their Axes exists, preventing GC
_WAVESHOW_ADAPTORS: weakref.WeakKeyDictionary[mplaxes.Axes, set[AdaptiveWaveplot]] = weakref.WeakKeyDictionary()


class _WaveplotDecoy(mlines.Line2D):
    def __init__(self, parent_waveplot: AdaptiveWaveplot, *args: Any, **kwargs: Any):
        # We'll never actually set the color on this decoy at construction time
        kwargs["color"] = "none"
        super().__init__([], [], *args, **kwargs)
        self._waveplot_ref = weakref.ref(parent_waveplot)  # Store weak reference to the parent wrapper

    @property
    def waveplot(self) -> AdaptiveWaveplot | None:
        return self._waveplot_ref()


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
    ) -> list[Artist]:
        """
        Matplotlib automatically passes the exact dimensions and coordinate
        transform (`trans`) needed to paint safely inside the legend key box.
        """
        orig_handle = cast("_WaveplotDecoy", orig_handle)
        waveplot = orig_handle.waveplot
        if waveplot is None:
            return []

        ax = waveplot.ax
        if ax is not None:
            bgcolor = ax.get_facecolor()
        else:
            bgcolor = "none"
        bg_rect = mpatches.Rectangle((0, 0), 1, 1, facecolor=bgcolor, edgecolor="none")
        bg_artists = HandlerPatch().create_artists(legend, bg_rect, xdescent, ydescent, width, height, fontsize, trans)

        proxy_line = mlines.Line2D([], [])
        if waveplot.steps is not None:
            proxy_line.update_from(waveplot.steps)
        proxy_line.set_data([], [])
        proxy_line.set(visible=True)
        line_artists = HandlerLine2D().create_artists(
            legend, proxy_line, xdescent, ydescent, width, height, fontsize, trans
        )

        return [*bg_artists, *line_artists]


# Add our custom handler to the default legend handler map
if _WaveplotDecoy not in Legend.get_default_handler_map():
    Legend.update_default_handler_map({_WaveplotDecoy: _AdaptiveWaveplotHandler()})


_SINGLE_ENVELOPE_KINDS: frozenset[str] = frozenset({"max", "min", "max_abs", "median", "percentile"})
_RESERVED_ENVELOPE_KW: frozenset[str] = frozenset({"hop_length", "axis", "kind"})


def _compute_envelope(
    y: np.ndarray,
    hop_length: int,
    *,
    envelope: _EnvelopeKind | tuple[float, float] = "minmax",
    envelope_kw: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute lower and upper amplitude envelopes using `librosa.core.envelope`.

    Parameters
    ----------
    y : np.ndarray [shape=(n,)]
        Monophonic audio time series.
    hop_length : int > 0
        Hop length (in samples) between consecutive envelope frames.
    envelope : str or tuple of (float, float)
        Envelope mode specification.
    envelope_kw : dict or None
        Additional keyword arguments forwarded to `librosa.core.envelope`.

    Returns
    -------
    y_bottom : np.ndarray
        Lower amplitude envelope.
    y_top : np.ndarray
        Upper amplitude envelope.
    """
    if envelope_kw is None:
        kw: dict[str, Any] = {}
    elif isinstance(envelope_kw, dict):
        kw = dict(envelope_kw)
    else:
        raise ParameterTypeError(f"envelope_kw must be a dict or None, got {type(envelope_kw)}")

    bad_keys = _RESERVED_ENVELOPE_KW.intersection(kw)
    if bad_keys:
        raise ParameterValueError(f"envelope_kw cannot override {sorted(bad_keys)}; these are managed internally.")

    kw.setdefault("frame_length", hop_length)
    kw.setdefault("center", False)

    if "percentile" in kw and envelope != "percentile":
        raise ParameterValueError("envelope_kw['percentile'] is only supported when envelope='percentile'.")

    if envelope == "minmax":
        y_bottom = core.envelope(y, hop_length=hop_length, kind="min", **kw)
        y_top = core.envelope(y, hop_length=hop_length, kind="max", **kw)
        return y_bottom, y_top

    if isinstance(envelope, tuple):
        if len(envelope) != 2:
            raise ParameterValueError(
                f"Tuple envelope specification must have length 2 (p_low, p_high), got {envelope!r}"
            )
        p_low, p_high = envelope
        if not (_is_finite_real(p_low) and _is_finite_real(p_high)):
            raise ParameterValueError(f"Envelope percentiles must be finite real numbers, got {envelope!r}")
        p_low_f, p_high_f = float(p_low), float(p_high)
        if not (0.0 <= p_low_f <= p_high_f <= 100.0):
            raise ParameterValueError(
                f"Envelope percentiles must satisfy 0 <= p_low <= p_high <= 100, got {envelope!r}"
            )
        y_bottom = core.envelope(y, hop_length=hop_length, kind="percentile", percentile=p_low_f, **kw)
        y_top = core.envelope(y, hop_length=hop_length, kind="percentile", percentile=p_high_f, **kw)
        return y_bottom, y_top

    if isinstance(envelope, str) and envelope in _SINGLE_ENVELOPE_KINDS:
        y_env = core.envelope(y, hop_length=hop_length, kind=envelope, **kw)
        y_abs = np.abs(y_env)
        return -y_abs, y_abs

    raise ParameterValueError(
        f"Unsupported envelope={envelope!r}. Expected 'minmax', one of {sorted(_SINGLE_ENVELOPE_KINDS)}, "
        "or a (p_low, p_high) percentile tuple."
    )


def _compute_envelope_window(
    y: np.ndarray,
    f_start: int,
    f_end: int,
    hop_length: int,
    *,
    envelope: _EnvelopeKind | tuple[float, float] = "minmax",
    envelope_kw: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute envelope frames ``[f_start, f_end)`` at ``hop_length`` with exact boundary matching."""
    n = len(y)
    kw = {} if envelope_kw is None else envelope_kw
    frame_length = int(kw.get("frame_length", hop_length))
    center = bool(kw.get("center", False))
    mode = kw.get("mode", "reflect")

    if center:
        left_reach = frame_length // 2
        right_reach = (frame_length - 1) // 2
    else:
        left_reach = 0
        right_reach = frame_length - 1

    s_first = f_start * hop_length
    s_last = (f_end - 1) * hop_length
    halo_left_frames = (left_reach + hop_length - 1) // hop_length
    f_pad_start = max(0, f_start - halo_left_frames)
    slice_end = min(n, s_last + right_reach + 1)

    if slice_end == n and mode in ("reflect", "mirror") and right_reach > 0:
        min_start_for_reflect = max(0, n - right_reach - 1)
        f_pad_start = min(f_pad_start, min_start_for_reflect // hop_length)

    slice_start = f_pad_start * hop_length

    if slice_start == 0 and mode in ("reflect", "mirror") and left_reach > 0:
        slice_end = max(slice_end, min(n, left_reach + 1))

    touches_wrap = mode == "wrap" and ((s_first - left_reach < 0) or (s_last + right_reach >= n))
    if touches_wrap and (slice_start > 0 or slice_end < n):
        y_bottom, y_top = _compute_envelope(
            y,
            hop_length,
            envelope=envelope,
            envelope_kw=envelope_kw,
        )
        return y_bottom[f_start:f_end], y_top[f_start:f_end]

    y_bottom, y_top = _compute_envelope(
        y[slice_start:slice_end],
        hop_length,
        envelope=envelope,
        envelope_kw=envelope_kw,
    )
    offset_f = f_start - f_pad_start
    count = f_end - f_start
    return y_bottom[offset_f : offset_f + count], y_top[offset_f : offset_f + count]


def _extract_pre_transform(
    transform: mtransforms.Transform | None,
    axes: mplaxes.Axes,
) -> tuple[mtransforms.Transform | None, mtransforms.Transform | None]:
    """Resolve data-to-axes pre-transform and artist transform.

    Parameters
    ----------
    transform : matplotlib.transforms.Transform or None
        The transform supplied by the caller, if any.
    axes : matplotlib.axes.Axes
        The axes to which the plot will be added.

    Returns
    -------
    pre_transform : matplotlib.transforms.Transform or None
        The pre-transform separating internal coordinates from axes data
        coordinates, or ``None`` if ``transform`` does not compose with
        ``axes.transData``.
    artist_transform : matplotlib.transforms.Transform or None
        The transform to be passed to Matplotlib artists.
    """
    if transform is None:
        return mtransforms.IdentityTransform(), None

    # Flatten composite chains (a + b) into left-to-right factors, stopping at
    # axes.transData by identity (it is itself composite, and `==` falsely
    # matches transAxes on [0, 1] x [0, 1] axes).
    factors: list[mtransforms.Transform] = []
    stack: list[mtransforms.Transform] = [transform]
    while stack:
        node = stack.pop()
        if node is not axes.transData and isinstance(
            node, (mtransforms.CompositeGenericTransform, mtransforms.CompositeAffine2D)
        ):
            comp = cast("Any", node)
            stack.extend((comp._b, comp._a))
        else:
            factors.append(node)

    # Everything before axes.transData is the data-space pre-transform;
    # anything after it is a display-space post-transform (e.g. ScaledTranslation).
    pos = next((i for i, f in enumerate(factors) if f is axes.transData), None)
    if pos is None:
        return None, transform

    pre: mtransforms.Transform = functools.reduce(operator.add, factors[:pos], mtransforms.IdentityTransform())
    return pre, transform


def _update_transformed_datalim(
    axes: mplaxes.Axes,
    pre_transform: mtransforms.Transform,
    pts: np.ndarray,
) -> None:
    """Transform data-space points through ``pre_transform`` and update axes data limits."""
    transformed_pts = pre_transform.transform(pts)
    finite_mask = np.all(np.isfinite(transformed_pts), axis=-1)
    if np.any(finite_mask):
        axes.update_datalim(transformed_pts[finite_mask])
        axes.autoscale_view()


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
) -> AdaptiveWaveplot:
    """Visualize a waveform in the time domain.

    This function constructs a plot which adaptively switches between a raw
    samples-based view of the signal (`matplotlib.pyplot.step`) and an
    amplitude-envelope view of the signal (`matplotlib.pyplot.fill_between`)
    depending on the time extent of the plot's viewport.

    More specifically, when the plot spans a time interval of less than ``max_points /
    sr`` (by default, 1/2 second), the samples-based view is used.  Otherwise, a
    downsampled amplitude envelope is used whose hop length adapts dynamically across
    a power-of-two resolution hierarchy so that zoomed viewports retain high temporal
    detail (between ``max_points / 2`` and ``max_points`` visible frames) even for very
    long signals.
    This is done to limit the complexity of the visual elements to guarantee an
    efficient, visually interpretable plot.

    When using interactive rendering (e.g., in a Jupyter notebook or IPython
    console), the plot will automatically update as the view-port is changed, either
    through widget controls or programmatic updates.

    .. note:: To visualize stereo or multi-channel waveforms as separate signal displays,
        see `multiplot`.

    Parameters
    ----------
    y : np.ndarray [shape=(n,)]
        monophonic audio time series.

    sr : number > 0 [scalar]
        sampling rate of ``y`` (samples per second)

    max_points : int > 0
        Maximum number of samples to draw.  When the plot covers a time extent
        smaller than ``max_points / sr`` (default: 1/2 second), samples are drawn.

        If drawing raw samples would exceed `max_points`, then a downsampled
        amplitude envelope computed via `librosa.envelope` is visualized instead.
        At the full-signal scale, the hop length is chosen so that the envelope
        produces at most `max_points` frames; zooming in dynamically refines the
        envelope through finer power-of-two hop lengths to keep the visible
        viewport near `max_points` frames.

    envelope : {'minmax', 'max_abs', 'max', 'min', 'median', 'percentile'} or tuple of (float, float)
        Envelope calculation mode passed to `librosa.envelope`:

        - ``'minmax'`` : compute separate lower (``kind='min'``) and upper (``kind='max'``)
          envelopes.
        - ``(p_low, p_high)`` : 2-tuple of percentiles in ``[0, 100]`` with ``p_low <= p_high``
          used to compute separate lower and upper envelopes via ``kind='percentile'``.
        - ``'max_abs'``, ``'max'``, ``'min'``, ``'median'``, ``'percentile'`` : compute a
          single envelope via `librosa.envelope` and reflect its magnitude symmetrically
          across zero.  Note that ``'median'`` and ``'percentile'`` operate on the signed
          signal ``y`` (with ``percentile=100.0`` by default unless set in ``envelope_kw``).

        Default: ``'minmax'``.

    envelope_kw : dict or None
        Additional keyword arguments forwarded to `librosa.envelope` (for example,
        ``percentile``, ``mode``, ``center``, or ``frame_length``).
        By default, ``frame_length`` is set to the computed hop length and ``center=False``.
        ``hop_length``, ``axis``, and ``kind`` cannot be overridden here.

    axis : str or None
        Display style of the axis ticks and tick markers. Accepted values are:

        - 'time' : markers are shown as milliseconds, seconds, minutes, or hours.
                    Values are plotted in units of seconds.

        - 'h' : markers are shown as hours, minutes, and seconds.

        - 'm' : markers are shown as minutes and seconds.

        - 's' : markers are shown as seconds.

        - 'ms' : markers are shown as milliseconds.

        - 'lag' : like time, but past the halfway point counts as negative values.

        - 'lag_h' : same as lag, but in hours.

        - 'lag_m' : same as lag, but in minutes.

        - 'lag_s' : same as lag, but in seconds.

        - 'lag_ms' : same as lag, but in milliseconds.

        - `None`, 'none', or 'off': ticks and tick markers are hidden.

    offset : float
        Offset (in seconds) to start the waveform plot

    marker : str
        Marker symbol to use for sample values. (default: no markers)

        See Also: `matplotlib.markers`.

    where : {'pre', 'mid', 'post'}
        This setting determines how both waveform and envelope plots interpolate
        between observations.

        See `matplotlib.pyplot.step` for details.

        Default: 'post'

    label : str or None
        The label string applied to this plot, used in legend entries.
        If `None`, no label is applied.

    transpose : bool
        If `True`, display the wave vertically instead of horizontally.

    mask : np.ndarray [shape=(n,)] or None
        If provided, this mask will be used to determine which samples to display.
        The mask should be a 1D boolean array of the same length as `y` (`y.shape[-1]`),
        where `True` indicates that the sample should be displayed, and `False` indicates
        that it should be ignored.

        .. note:: This mask is only used directly by the envelope display, and a raw sample
            display will not be masked.  The `mask` parameter is intended to be used by the
            `wavef0` function, and it is not recommended to be used directly by the user.

    ax : matplotlib.axes.Axes or None
        Axes to plot on instead of the default `plt.gca()`.

    invert : bool
        If `True`, invert the foreground and background of the display, so that the axes background
        is colored.
        If `False` (default), the waveform display is colored and the background is unchanged.

        .. note:: This option should only be used if the wave display is the only element in the axes.

    invert_color : str, tuple, None
        If `invert` is `True`, this parameter specifies the color to use for the inverted
        waveform display.
        If `None` (default), the color is set to the current axes background color.

    **kwargs
        Additional keyword arguments to `matplotlib.pyplot.fill_between` and
        `matplotlib.pyplot.step`.

        Note that only those arguments which are common to both functions will be
        supported. When a custom data ``transform`` is supplied (for example,
        ``pre + ax.transData``), data limits are updated through the pre-transform
        and default Cartesian axis decoration is skipped.

    Returns
    -------
    librosa.display.AdaptiveWaveplot
        An object of type `librosa.display.AdaptiveWaveplot`

    Raises
    ------
    ParameterShapeError
        If ``y`` is not a 1D monophonic audio array or is empty.
    ParameterTypeError
        If ``envelope_kw`` is not a dict or ``None``.
    ParameterValueError
        If ``max_points <= 0``, or if ``envelope`` or ``envelope_kw`` is invalid.

    See Also
    --------
    librosa.envelope
    wavebars
    AdaptiveWaveplot
    multiplot
    matplotlib.pyplot.step
    matplotlib.pyplot.fill_between
    matplotlib.pyplot.fill_betweenx
    matplotlib.markers

    Examples
    --------
    Plot a monophonic waveform with an envelope view

    >>> import matplotlib.pyplot as plt
    >>> y, sr = librosa.loadx("choice", duration=10)
    >>> fig, ax = plt.subplots(nrows=2, sharex=True)
    >>> librosa.display.waveshow(y, sr=sr, ax=ax[0])
    >>> ax[0].set(title="Envelope view, mono")
    >>> ax[0].label_outer()

    Or harmonic and percussive components with transparency

    >>> y_harm, y_perc = librosa.effects.hpss(y)
    >>> librosa.display.waveshow(
    ...     y_harm, sr=sr, color="C1", alpha=0.75, ax=ax[1], label="Harmonic"
    ... )
    >>> librosa.display.waveshow(
    ...     y_perc, sr=sr, color="C2", alpha=0.75, ax=ax[1], label="Percussive"
    ... )
    >>> ax[1].set(title="Multiple waveforms")
    >>> ax[1].legend()
    >>> plt.show()

    Zooming in on a plot to show raw sample values

    >>> fig, (ax, ax2) = plt.subplots(nrows=2, sharex=True)
    >>> ax.set(xlim=[6.1, 6.25], title="Sample view")
    >>> librosa.display.waveshow(y, sr=sr, ax=ax, label="Full signal")
    >>> librosa.display.waveshow(
    ...     y_harm, sr=sr, color="C1", alpha=0.75, ax=ax2, label="Harmonic"
    ... )
    >>> librosa.display.waveshow(
    ...     y_perc, sr=sr, color="C2", alpha=0.75, ax=ax2, label="Percussive"
    ... )
    >>> ax.label_outer()
    >>> ax.legend()
    >>> ax2.legend(ncols=2)
    >>> plt.show()

    Plotting a transposed wave along with a self-similarity matrix

    >>> fig, ax = plt.subplot_mosaic("hSSS;hSSS;hSSS;.vvv", layout="compressed")
    >>> y, sr = librosa.loadx("trumpet")
    >>> chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    >>> sim = librosa.segment.recurrence_matrix(chroma, mode="affinity")
    >>> librosa.display.specshow(
    ...     sim, ax=ax["S"], sr=sr, x_axis="time", y_axis="time", auto_aspect=False
    ... )
    >>> ax["S"].label_outer()
    >>> ax["S"].sharex(ax["v"])
    >>> ax["S"].sharey(ax["h"])
    >>> ax["S"].set(title="Self-similarity")
    >>> librosa.display.waveshow(y, ax=ax["v"])
    >>> ax["v"].label_outer()
    >>> ax["v"].set(title="transpose=False")
    >>> librosa.display.waveshow(y, ax=ax["h"], transpose=True)
    >>> ax["h"].label_outer()
    >>> ax["h"].set(title="transpose=True")
    >>> plt.show()

    Comparing different envelope modes on an asymmetric signal

    >>> fig, ax = plt.subplots(nrows=4, sharex=True, sharey=True)
    >>> librosa.display.waveshow(y, sr=sr, envelope="minmax", ax=ax[0], label="minmax")
    >>> librosa.display.waveshow(
    ...     y, sr=sr, envelope="max_abs", color="C1", ax=ax[1], label="max_abs"
    ... )
    >>> librosa.display.waveshow(
    ...     y, sr=sr, envelope=(10, 90), color="C2", ax=ax[2], label="(10, 90)"
    ... )
    >>> librosa.display.waveshow(
    ...     y,
    ...     sr=sr,
    ...     envelope="percentile",
    ...     envelope_kw={"percentile": 90},
    ...     color="C3",
    ...     ax=ax[3],
    ...     label="percentile (90)",
    ... )
    >>> for axi in ax:
    ...     axi.legend(loc="upper right")
    ...     axi.label_outer()
    >>> plt.show()
    """
    util.valid_audio(y)

    if y.ndim != 1:
        raise ParameterShapeError(
            f"waveshow() only supports 1D monophonic audio, got y.ndim={y.ndim}. "
            "Use librosa.display.multiplot() or pass a 1D mono array instead."
        )

    if y.size == 0:
        raise ParameterShapeError("Cannot plot an empty audio array in waveshow.")

    if isinstance(max_points, (bool, np.bool_)) or not util.is_positive_int(max_points):
        raise ParameterValueError(f"max_points={max_points} must be a positive integer")
    max_points = int(max_points)

    # Reduce by envelope calculation before touching pyplot axes state;
    # this choice of hop ensures that the envelope has at most max_points values
    hop_length = max(1, (y.shape[-1] + max_points - 1) // max_points)
    y_bottom, y_top = _compute_envelope(
        y,
        hop_length,
        envelope=envelope,
        envelope_kw=envelope_kw,
    )

    # Create the adaptive drawing object
    axes = _check_axes(ax)

    # Resolve pre_transform and artist transform
    pre_transform, artist_transform = _extract_pre_transform(kwargs.pop("transform", None), axes)
    if artist_transform is not None:
        kwargs["transform"] = artist_transform

    has_custom_artist_transform = artist_transform is not None and artist_transform is not axes.transData
    has_custom_data_transform = pre_transform is None or not isinstance(pre_transform, mtransforms.IdentityTransform)

    n_init_steps = min(len(y), max_points)
    step_times = offset + np.arange(n_init_steps, dtype=np.float64) / float(sr)
    env_times = offset + (np.arange(len(y_top), dtype=np.int64) * hop_length) / float(sr)

    # Only plot up to max_points worth of data here
    xdata, ydata = step_times, y[:n_init_steps]
    dec_axis: matplotlib.axis.Axis
    if transpose:
        ydata, xdata = xdata, ydata
        filler = axes.fill_betweenx
        signal = "ylim_changed"
        dec_axis = axes.yaxis
    else:
        filler = axes.fill_between
        signal = "xlim_changed"
        dec_axis = axes.xaxis

    full_mask: np.ndarray | None = None
    env_mask: np.ndarray | None = None
    if mask is not None:
        full_mask = np.asarray(mask, dtype=bool)
        env_mask = full_mask[: len(y) : hop_length]

    (steps,) = axes.step(xdata, ydata, marker=marker, where=where, **kwargs)

    # Pull color property from the steps object, if we don't already have it
    if "color" not in kwargs:
        kwargs.setdefault("color", steps.get_color())

    env_poly = filler(
        env_times,
        y_bottom,
        y_top,
        step=where,
        where=cast("Sequence[bool] | None", env_mask),
        **kwargs,
    )
    coarsest = _EnvelopeSlice(0, len(y_top), env_times, y_bottom, y_top, env_mask)
    adaptor = AdaptiveWaveplot(
        None,
        y,
        steps,
        env_poly,
        sr=sr,
        max_samples=max_points,
        transpose=transpose,
        label=label,
        pre_transform=pre_transform,
        use_view_limits=pre_transform is not None,
        offset=offset,
        envelope_mode=envelope,
        envelope_kw=envelope_kw,
        mask=full_mask,
        initial_hop=hop_length,
        coarsest_envelope=coarsest,
    )

    if has_custom_artist_transform and pre_transform is not None:
        env_pts_top = np.column_stack([env_times, y_top])
        env_pts_bottom = np.column_stack([env_times, y_bottom])
        if transpose:
            env_pts_top = env_pts_top[:, ::-1]
            env_pts_bottom = env_pts_bottom[:, ::-1]

        all_pts = np.vstack([env_pts_top, env_pts_bottom])
        if env_mask is not None:
            mask_both = np.concatenate([env_mask, env_mask])
            if np.any(mask_both):
                all_pts = all_pts[mask_both]

        _update_transformed_datalim(axes, pre_transform, all_pts)

    # Register adaptor to keep it alive as long as Axes exists
    bucket = _WAVESHOW_ADAPTORS.get(axes)
    if bucket is None:
        bucket = set()
        _WAVESHOW_ADAPTORS[axes] = bucket
    bucket.add(adaptor)

    adaptor.connect(axes, signal=signal)

    # Force an initial update to ensure the state is consistent
    adaptor.update(axes)

    # Handle color inversion if needed
    if invert:
        # If no inverted color is given, just swap it from the axes face
        if invert_color is None:
            invert_color = axes.patch.get_facecolor()

        # Get the fg color from the steps plot
        color = steps.get_color()

        # Set the axes facecolor to our wave color
        axes.patch.set_facecolor(color)
        steps.set_color(invert_color)
        env_poly.set_color(invert_color)

    # Construct tickers and locators unless polar or custom data transform
    if not isinstance(axes, PolarAxes) and not has_custom_data_transform:
        _decorate_axis(dec_axis, axis)

    return adaptor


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
) -> mcollections.PatchCollection:
    """Visualize a waveform as a series of bars representing the amplitude envelope.

    This visualization is appropriate for displaying a simplified view of the
    signal, and is best suited for small figures where simplicity is desired.

    Parameters
    ----------
    y : np.ndarray [shape=(n,)]
        monophonic audio time series.
    sr : number > 0 [scalar]
        sampling rate of ``y`` (samples per second)
    n_bars : int > 0
        Maximum number of bars to display in the waveform plot.
        The total time extent of the plot will be divided into at most `n_bars` segments,
        and the amplitude envelope of each segment will be represented as a bar.
    envelope : {'minmax', 'max_abs', 'max', 'min', 'median', 'percentile'} or tuple of (float, float)
        Envelope calculation mode passed to `librosa.envelope`:

        - ``'minmax'`` : compute separate lower (``kind='min'``) and upper (``kind='max'``)
          envelopes.
        - ``(p_low, p_high)`` : 2-tuple of percentiles in ``[0, 100]`` with ``p_low <= p_high``
          used to compute separate lower and upper envelopes via ``kind='percentile'``.
        - ``'max_abs'``, ``'max'``, ``'min'``, ``'median'``, ``'percentile'`` : compute a
          single envelope via `librosa.envelope` and reflect its magnitude symmetrically
          across zero.  Note that ``'median'`` and ``'percentile'`` operate on the signed
          signal ``y`` (with ``percentile=100.0`` by default unless set in ``envelope_kw``).

        Default: ``'minmax'``.
    envelope_kw : dict or None
        Additional keyword arguments forwarded to `librosa.envelope` (for example,
        ``percentile``, ``mode``, ``center``, or ``frame_length``).
        By default, ``frame_length`` is set to the computed hop length and ``center=False``.
        ``hop_length``, ``axis``, and ``kind`` cannot be overridden here.
    gap_ratio : float in [0, 1]
        The fraction of the bar width that will be left as a gap between adjacent bars.
    rounding_ratio : float in [0, 1]
        The fraction of the bar width that will be used for rounding the corners of the bars.
        A value of 0.5 will produce bars with rounded corners, while a value of 0 will produce
        rectangular bars.
    axis : str or None
        Display style of the axis ticks and tick markers. Accepted values are:
            - 'time' : markers are shown as milliseconds, seconds, minutes, or hours.
            - 'h' : markers are shown as hours, minutes, and seconds.
            - 'm' : markers are shown as minutes and seconds.
            - 's' : markers are shown as seconds.
            - 'ms' : markers are shown as milliseconds.
            - 'lag' : like time, but past the halfway point counts as negative values.
            - 'lag_h' : same as lag, but in hours.
            - 'lag_m' : same as lag, but in minutes.
            - 'lag_s' : same as lag, but in seconds.
            - 'lag_ms' : same as lag, but in milliseconds.
            - `None`, 'none', or 'off': ticks and tick markers are hidden.
    offset : float
        Offset (in seconds) to start the waveform plot.
    invert : bool
        If `True`, invert the foreground and background of the display, so that the axes background
        is colored.
        If `False` (default), the envelope display is colored and the background is unchanged.
    invert_color : str, tuple, None
        If `invert` is `True`, this parameter specifies the color to use for the inverted
        waveform display.
        If `None` (default), the color is set to the current axes background color.
    transpose : bool
        If `True`, display the wave vertically instead of horizontally.
    label : str or None
        The label string applied to this plot.
        If `None`, no label is applied.
    ax : matplotlib.axes.Axes or None
        Axes to plot on instead of the default `plt.gca()`.
    **patch_kwargs : dict
        Additional keyword arguments to pass to `matplotlib.patches.FancyBboxPatch`.

        When a custom data ``transform`` is supplied (for example,
        ``pre + ax.transData``), data limits are updated through the pre-transform
        and default Cartesian axis decoration is skipped.

    Returns
    -------
    matplotlib.collections.PatchCollection
        A collection of patches representing the amplitude envelope of the waveform.

    Raises
    ------
    ParameterShapeError
        If ``y`` is not a 1D monophonic audio array or is empty.
    ParameterTypeError
        If ``envelope_kw`` is not a dict or ``None``.
    ParameterValueError
        If ``n_bars <= 0``, or if ``envelope`` or ``envelope_kw`` is invalid.

    See Also
    --------
    librosa.envelope
    waveshow
    multiplot

    Examples
    --------
    Plot a waveform as bars, compared to the `waveshow` version of the plot

    >>> import matplotlib.pyplot as plt
    >>> y, sr = librosa.loadx("libri1", duration=10)
    >>> fig, ax = plt.subplots(nrows=2, sharex=True)
    >>> librosa.display.waveshow(y=y, sr=sr, ax=ax[0], label="waveshow()")
    >>> ax[0].legend()
    >>> ax[0].label_outer()
    >>> librosa.display.wavebars(y=y, sr=sr, ax=ax[1], label="wavebars()")
    >>> ax[1].legend()
    >>> plt.show()

    Make plots with varying amounts of detail, squared corners, and inverted colors.

    >>> fig, ax = plt.subplots(nrows=3, sharex=True, sharey=True)
    >>> librosa.display.wavebars(
    ...     y=y,
    ...     sr=sr,
    ...     n_bars=100,
    ...     rounding_ratio=0,
    ...     invert=True,
    ...     ax=ax[0],
    ...     label="100 bars",
    ... )
    >>> librosa.display.wavebars(
    ...     y=y,
    ...     sr=sr,
    ...     n_bars=200,
    ...     rounding_ratio=0,
    ...     color="C1",
    ...     invert=True,
    ...     ax=ax[1],
    ...     label="200 bars",
    ... )
    >>> librosa.display.wavebars(
    ...     y=y,
    ...     sr=sr,
    ...     n_bars=50,
    ...     rounding_ratio=0,
    ...     color="C2",
    ...     invert=True,
    ...     ax=ax[2],
    ...     label="50 bars",
    ... )
    >>> ax[0].legend()
    >>> ax[1].legend()
    >>> ax[2].legend()
    >>> ax[0].label_outer()
    >>> ax[1].label_outer()
    >>> plt.show()

    Compare envelope modes in `wavebars`

    >>> fig, ax = plt.subplots(nrows=3, sharex=True, sharey=True)
    >>> librosa.display.wavebars(
    ...     y=y, sr=sr, envelope="minmax", ax=ax[0], label="minmax"
    ... )
    >>> librosa.display.wavebars(
    ...     y=y, sr=sr, envelope="max_abs", color="C1", ax=ax[1], label="max_abs"
    ... )
    >>> librosa.display.wavebars(
    ...     y=y, sr=sr, envelope=(10, 90), color="C2", ax=ax[2], label="(10, 90)"
    ... )
    >>> for axi in ax:
    ...     axi.legend(loc="upper right")
    ...     axi.label_outer()
    >>> plt.show()
    """
    util.valid_audio(y)

    if y.ndim != 1:
        raise ParameterShapeError(
            f"wavebars() only supports 1D monophonic audio, got y.ndim={y.ndim}. "
            "Use librosa.display.multiplot() or pass a 1D mono array instead."
        )

    if y.size == 0:
        raise ParameterShapeError("Cannot plot an empty audio array in wavebars.")

    if isinstance(n_bars, (bool, np.bool_)) or not util.is_positive_int(n_bars):
        raise ParameterValueError(f"n_bars={n_bars} must be a positive integer")
    n_bars = int(n_bars)

    hop = max(1, (y.shape[-1] + n_bars - 1) // n_bars)
    y_bottom, y_top = _compute_envelope(
        y,
        hop,
        envelope=envelope,
        envelope_kw=envelope_kw,
    )

    patch_kwargs.setdefault("linewidth", 0)

    axes = _check_axes(ax)

    # Resolve pre_transform and artist transform
    pre_transform, artist_transform = _extract_pre_transform(patch_kwargs.pop("transform", None), axes)
    if artist_transform is not None:
        patch_kwargs["transform"] = artist_transform
    else:
        patch_kwargs.setdefault("transform", axes.transData)

    has_custom_artist_transform = artist_transform is not None and artist_transform is not axes.transData
    has_custom_data_transform = pre_transform is None or not isinstance(pre_transform, mtransforms.IdentityTransform)

    bar_width = (hop / sr) * (1 - gap_ratio)
    rounding_size = bar_width * rounding_ratio

    times = offset + core.times_like(y_top, sr=sr, hop_length=hop)

    mid = 0.5 * (y_bottom + y_top)
    half_height = np.maximum(rounding_size, 0.5 * (y_top - y_bottom))
    bases = mid - half_height
    tops = mid + half_height

    patches = []
    boxstyle = f"round,pad=0,rounding_size={rounding_size}"
    for t, base, top in zip(times, bases, tops, strict=True):
        if transpose:
            xy, width, height = (base, t), top - base, bar_width
        else:
            xy, width, height = (t, base), bar_width, top - base

        p = mpatches.FancyBboxPatch(
            xy,
            width,
            height,
            boxstyle=boxstyle,
        )
        patches.append(p)

    coll = mcollections.PatchCollection(patches, **patch_kwargs)
    axes.add_collection(coll, autolim=not has_custom_artist_transform)

    # Create a proxy artist if we have a label to set
    # Even if we don't have a label, we'll still need it for handling inversion later on
    proxy_kwargs = dict(patch_kwargs)
    proxy_kwargs.pop("transform", None)
    proxy = mpatches.FancyBboxPatch((np.nan, np.nan), 1, 1, boxstyle=boxstyle, label=label, **proxy_kwargs)
    proxy.set_in_layout(False)
    if label is not None:
        axes.add_artist(proxy)

    if has_custom_artist_transform:
        if pre_transform is not None:
            t0 = times
            t1 = times + bar_width
            if transpose:
                xs = np.concatenate([bases, tops, bases, tops])
                ys = np.concatenate([t0, t0, t1, t1])
            else:
                xs = np.concatenate([t0, t0, t1, t1])
                ys = np.concatenate([bases, tops, bases, tops])

            _update_transformed_datalim(axes, pre_transform, np.column_stack([xs, ys]))
    else:
        axes.autoscale_view()

    if invert:
        # If no inverted color is given, just swap it from the axes face
        if invert_color is None:
            invert_color = axes.patch.get_facecolor()

        # Get the fg color from the steps plot
        color = coll.get_facecolor()[0]
        # PatchCollection.get_facecolor() returns a 2D array of shape (1, 4).
        # Unpack the first row [0] to supply a 1D (4,) RGBA sequence expected
        # by single Patch artists (axes.patch and proxy) without relying on
        # implicit downstream array flattening.

        # Set the axes facecolor to our wave color
        axes.patch.set_facecolor(color)  # type: ignore[arg-type]
        proxy.set_facecolor(color)  # type: ignore[arg-type]
        coll.set_facecolor(invert_color)

    if not isinstance(axes, PolarAxes) and not has_custom_data_transform:
        if transpose:
            _decorate_axis(axes.yaxis, axis)
        else:
            _decorate_axis(axes.xaxis, axis)

    return coll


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
) -> AdaptiveWaveplot | mcollections.PatchCollection:
    """Visualize a waveform with an f0-displacement.

    This can be used to simultaneously visualize the fundamental frequency (f0)
    estimates and the waveform or amplitude envelope of an audio signal in one
    compact display.

    Parameters
    ----------
    y : np.ndarray [shape=(n,)]
        monophonic audio time series.

    f0 : np.ndarray [shape=(m,)]
        Fundamental frequency (f0) estimates in Hz.
        This should be computed using a pitch estimation algorithm such as
        `librosa.pyin` or `librosa.yin`.

    sr : number > 0 [scalar]
        sampling rate of ``y`` (samples per second)

    hop_length : int > 0
        Hop length (in samples) between successive f0 estimates.
        This should match the hop length used to compute `f0`.

    bins_per_octave : int > 0
        Number of frequency bins per octave used to scale the waveform's
        amplitude displacement around f0.  Combined with the waveform's peak
        amplitude (used as the displacement norm), this controls how many bins
        of vertical displacement correspond to one octave above or below f0.

    time_axis : str
        Display style of the time axis ticks and tick markers.
        Accepted values are:

          - 'time' : markers are shown as milliseconds, seconds, minutes, or hours.
          - 'h' : markers are shown as hours, minutes, and seconds.
          - 'm' : markers are shown as minutes and seconds.
          - 's' : markers are shown as seconds.
          - 'ms' : markers are shown as milliseconds.
          - 'lag' : like time, but past the halfway point counts as negative values.
          - 'lag_h' : same as lag, but in hours.
          - 'lag_m' : same as lag, but in minutes.
          - 'lag_s' : same as lag, but in seconds.
          - 'lag_ms' : same as lag, but in milliseconds.
          - `None`, 'none', or 'off': ticks and tick markers are hidden.

    freq_axis : str
        Display style of the frequency axis ticks and tick markers.
        Accepted values are:

          - 'cqt_note' : markers are shown as note names.
          - 'cqt_hz' : markers are shown as frequencies in Hz.
          - 'cqt_oct3' : markers are shown in Hz using 1/3-octave intervals.
          - 'cqt_svara' : markers are shown as Indian classical music svara names.

    offset : float
        Offset (in seconds) to start the waveform plot.

    key : str
        Key signature for the frequency axis.
        This is used to determine the note names for the frequency axis when using
        `cqt_note` mode.

    Sa : float or None
        Sa (tonic) frequency in Hz for the frequency axis.
        Required for `cqt_svara` mode.

        Note that note name strings (e.g., 'C4') are not supported for ``Sa``.

    mela : str or int or None
        Mela (scale) name or index for the frequency axis.
        This is used to determine the svara names for the frequency axis when using
        `cqt_svara` mode.

    thaat : str or None
        Thaat (scale) name for the frequency axis.
        This is used to determine the svara names for the frequency axis when using
        `cqt_svara` mode.

    unicode : bool
        If `True`, use Unicode characters for frequency axis labels.

    ax : matplotlib.axes.Axes or None
        Axes to plot on instead of the default `plt.gca()`.

    method : str
        Method to use for visualizing the waveform with f0 displacement.
        Accepted values are:

          - 'waveshow' : Use `librosa.display.waveshow` to visualize the waveform with an f0 displacement.
          - 'wavebars' : Use `librosa.display.wavebars` to visualize the waveform as bars with an f0 displacement.

    transpose : bool
        If `True`, display the wave vertically instead of horizontally.

    **kwargs : dict
        Additional keyword arguments forwarded to the plotting function selected
        by `method`.

        If `method='waveshow'`, these must be keyword arguments supported by
        `librosa.display.waveshow` (for example, `max_points`, `envelope`,
        and `envelope_kw`).

        If `method='wavebars'`, these must be keyword arguments supported by
        `librosa.display.wavebars` (for example, `n_bars`, `envelope`,
        `envelope_kw`, `gap_ratio`, `rounding_ratio`, `invert`, and `invert_color`).

        Keyword arguments for one method are not valid when using the other.

    Returns
    -------
    AdaptiveWaveplot or PatchCollection
        An object of type `librosa.display.AdaptiveWaveplot` if `method='waveshow'`,
        or a `matplotlib.collections.PatchCollection` if `method='wavebars'`.

    Raises
    ------
    ParameterShapeError
        If ``y`` is not a 1D monophonic audio array.
    ParameterValueError
        If ``method`` is not ``'waveshow'`` or ``'wavebars'``.

    See Also
    --------
    waveshow
    wavebars

    Examples
    --------
    Visualize a waveform with an f0 displacement using `waveshow`

    >>> import matplotlib.pyplot as plt
    >>> y, sr = librosa.loadx("trumpet")
    >>> f0, _, _ = librosa.pyin(y, fmin="C2", fmax="C7", sr=sr, hop_length=512)
    >>> fig, ax = plt.subplots()
    >>> librosa.display.wavef0(y=y, f0=f0, sr=sr, ax=ax, method="waveshow")
    >>> ax.set(title="Waveform with f0 displacement (waveshow)")
    >>> plt.show()

    Visualize a waveform with an f0 displacement using `wavebars`, and Hz
    labels instead of note names.
    Using a larger number of bars shows more detail here.

    >>> fig, ax = plt.subplots()
    >>> librosa.display.wavef0(
    ...     y=y, f0=f0, sr=sr, ax=ax, n_bars=256, method="wavebars", freq_axis="cqt_hz"
    ... )
    >>> ax.set(title="Waveform with f0 displacement (wavebars, cqt_hz)")
    >>> plt.show()

    Overlay a displaced waveform on a CQT plot via `specshow`.

    >>> fig, ax = plt.subplots()
    >>> C = librosa.cqt(y, sr=sr)
    >>> librosa.display.specshow(
    ...     C,
    ...     ax=ax,
    ...     sr=sr,
    ...     x_axis="time",
    ...     y_axis="cqt_note",
    ...     vscale="dBFS",
    ...     cmap="gray_r",
    ... )
    >>> hl = librosa.display.highlight(ax=ax)
    >>> librosa.display.wavef0(y=y, f0=f0, sr=sr, ax=ax, path_effects=hl)
    """
    util.valid_audio(y)
    if y.ndim != 1:
        raise ParameterShapeError(
            f"wavef0() only supports 1D monophonic audio, got y.ndim={y.ndim}. "
            "Use librosa.display.multiplot() or pass a 1D mono array instead."
        )

    # Create the adaptive drawing object
    axes = _check_axes(ax)

    if method not in ("waveshow", "wavebars"):
        raise ParameterValueError(f"Invalid display method={method}.")

    # Force norm to be strictly positive and handle empty arrays
    norm = float(util.tiny(y))
    if y.size > 0:
        norm += max(y.max(), -y.min())

    trans = Transformf0(
        f0,
        sr=sr,
        hop_length=hop_length,
        bins_per_octave=bins_per_octave,
        norm=norm,
        offset=offset,
        transpose=transpose,
    )

    # and transposed mode here
    if transpose:
        _decorate_axis(
            axes.xaxis,
            freq_axis,
            key=key,
            Sa=Sa,
            mela=mela,
            thaat=thaat,
            unicode=unicode,
        )
        _decorate_axis(axes.yaxis, time_axis)
    else:
        _decorate_axis(
            axes.yaxis,
            freq_axis,
            key=key,
            Sa=Sa,
            mela=mela,
            thaat=thaat,
            unicode=unicode,
        )
        _decorate_axis(axes.xaxis, time_axis)

    if method == "waveshow":
        times = offset + np.arange(y.shape[-1]) / sr
        mask = np.isfinite(trans.f0_interp(times))

        return waveshow(
            y=y,
            sr=sr,
            offset=offset,
            mask=mask,
            ax=axes,
            transform=trans + axes.transData,
            transpose=transpose,
            **kwargs,
        )

    else:
        return wavebars(
            y=y,
            sr=sr,
            offset=offset,
            ax=axes,
            transform=trans + axes.transData,
            transpose=transpose,
            **kwargs,
        )


def _axes_has_artists(ax: mplaxes.Axes) -> bool:
    """Return True if the axes contains any user-added artists, inset axes, or legend."""
    return ax.has_data() or bool(ax.texts or ax.tables or ax.artists or ax.child_axes) or ax.get_legend() is not None


def _ensure_polar_axes(ax: mplaxes.Axes) -> PolarAxes:
    """Ensure that the given axes has a polar projection, converting in-place if empty.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The target axes.

    Returns
    -------
    ax : matplotlib.projections.polar.PolarAxes
        The axes with polar projection.

    Raises
    ------
    ParameterTypeError
        If ``ax`` is not a `matplotlib.axes.Axes` instance.
    ParameterValueError
        If `ax` is not a PolarAxes and already contains artists.
    """
    if not isinstance(ax, mplaxes.Axes):
        raise ParameterTypeError(f"`ax` must be an instance of matplotlib.axes.Axes. Found type(ax)={type(ax)}")

    if isinstance(ax, PolarAxes):
        return ax

    if getattr(ax, "name", None) != "rectilinear":
        raise ParameterValueError(
            f"Cannot convert axes with projection '{getattr(ax, 'name', None)}' to polar projection. "
            "Expected a polar or empty rectilinear axes."
        )

    # Check for existing artists
    if _axes_has_artists(ax):
        raise ParameterValueError(
            f"Target axes has projection '{getattr(ax, 'name', None)}' and already contains artists. "
            "Cannot convert a non-empty axes to polar projection."
        )

    fig = ax.figure if ax.figure is not None else plt.gcf()
    ss = ax.get_subplotspec()
    rect = ax.get_position()
    label = ax.get_label()
    loc_names: tuple[Literal["left", "center", "right"], ...] = ("left", "center", "right")
    titles = {loc: ax.get_title(loc=loc) for loc in loc_names if ax.get_title(loc=loc)}

    # Uncouple from shared Cartesian axes if any
    if hasattr(ax, "_shared_axes"):
        for k in ("x", "y"):
            if k in ax._shared_axes:
                ax._shared_axes[k].remove(ax)

    ax.__class__ = PolarAxes
    PolarAxes.__init__(cast("PolarAxes", ax), fig, ss if ss is not None else rect, label=label)
    for loc, title in titles.items():
        ax.set_title(title, loc=loc)

    return cast("PolarAxes", ax)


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
    theta_offset: float = np.pi / 2,
    direction: Literal["clockwise", "counterclockwise", -1, 1] = "clockwise",
    decorate: bool = True,
    ax: mplaxes.Axes | None = None,
    **kwargs: Any,
) -> AdaptiveWaveplot | mcollections.PatchCollection:
    """Visualize a waveform as a circular loop in polar coordinates.

    This function maps a time-domain signal onto a polar projection, wrapping
    time from ``0`` to ``duration`` continuously around the circle from
    ``0`` to ``2π``.

    Parameters
    ----------
    y : np.ndarray [shape=(n,)]
        monophonic audio time series.
    sr : number > 0 [scalar]
        sampling rate of ``y`` (samples per second).
    duration : float > 0 or None
        The finite, strictly positive time extent in seconds mapped to one full
        revolution (``[0, 2π)``).
        If ``None``, defaults to the signal duration ``librosa.get_duration(y=y, sr=sr)``.
        The signal duration cannot exceed ``duration``; multiple cycles are not supported.
    r_range : tuple of (float, float)
        The radial bounds ``(r_min, r_max)`` for the waveform display, where
        ``0 <= r_min < r_max``. Amplitudes in ``[-1, 1]`` are mapped linearly into
        this interval.
    method : {'waveshow', 'wavebars'}
        Visualization method:

        - 'waveshow' : Continuous adaptive waveform using `waveshow`.
        - 'wavebars' : Discrete radial barcode using `wavebars`.
    offset : float
        Start time (in seconds) of ``y`` within the ``[0, duration)`` loop
        (matching `waveshow` and `wavebars`). Loop ticks always start at ``0``
        (positioned at ``theta_offset``); setting ``offset`` shifts the waveform
        around the circle in seconds (wrapping smoothly across ``0`` when
        ``offset + sig_dur > duration``), which is useful for placing a shorter
        clip partway through a loop or time-aligning concentric tracks with
        ``decorate=False``.
    peak_norm : bool
        If ``True`` (default), normalizes ``y`` by its peak amplitude
        (``y / max(|y|)``) before mapping into ``r_range``, preventing
        clipping or negative-radius origin crossings.
    time_axis : str, int, Sequence[float], np.ndarray, or None
        Display style of the time axis around the circle. Accepted values are:

        - 'time' (default) : Formatted timestamps (adaptive unit via `TimeFormatter`).
        - 's', 'ms', 'm', 'h' : Formatted timestamps using the specified unit.
        - int : Number of equal subdivisions (e.g. 4, 8, 12, 16, 24, 32).
        - Sequence[float] or np.ndarray : Explicit timestamp locations in seconds.
        - `None`, 'none', or 'off' : Ticks and labels are hidden.
    theta_offset : float
        Visual orientation (in radians) of ``t = 0`` on the polar axes when
        ``decorate=True``. Default is ``π / 2`` (12 o'clock / top); use
        ``0.0`` for 3 o'clock.
    direction : {'clockwise', 'counterclockwise', -1, 1}
        Direction of time rotation around the circle. Default is 'clockwise'.
    decorate : bool
        Whether to style the polar axes (setting theta direction, theta offset,
        angular time ticks via ``time_axis``, clearing radial ticks, and setting
        ``ymargin(0)``). Default is ``True``.
        Set to ``False`` to preserve custom axes settings and ticks when using a
        pre-configured polar projection.
    ax : matplotlib.axes.Axes or None
        Target axes to plot on. If a rectilinear axes is provided, it will be
        converted in-place to polar projection if it does not already contain artists.
        In-place conversion preserves subplot geometry, position, ``label``, and
        titles (``left``, ``center``, ``right``), uncouples any shared Cartesian
        axes, and resets other rectilinear axes styling (such as facecolor, grid,
        or axis labels).
        If ``None``, a new polar axes or the current axes will be used.
    **kwargs
        Additional keyword arguments forwarded to the plotting function selected
        by `method`.

        If `method='waveshow'`, these must be keyword arguments supported by
        `librosa.display.waveshow` (for example, `max_points`, `envelope`,
        and `envelope_kw`).

        If `method='wavebars'`, these must be keyword arguments supported by
        `librosa.display.wavebars` (for example, `n_bars`, `envelope`,
        `envelope_kw`, `gap_ratio`, `rounding_ratio`, `invert`, and `invert_color`).

        Keyword arguments for one method are not valid when using the other.

    Returns
    -------
    librosa.display.AdaptiveWaveplot or matplotlib.collections.PatchCollection
        The underlying artist constructed by `waveshow` or `wavebars`.

    Raises
    ------
    ParameterShapeError
        If ``y`` is not a 1D monophonic audio array.
    ParameterTypeError
        If ``ax`` is not ``None`` and not a `matplotlib.axes.Axes` instance.
    ParameterValueError
        If ``y`` is empty.
        If ``ax`` has a non-rectilinear projection (such as ``'3d'``), or is
        rectilinear and already contains artists.
        If ``duration`` is non-finite, boolean, ``<= 0``, or less than the signal
        duration.
        If ``offset`` or ``theta_offset`` is non-finite or boolean.
        If ``r_range`` is invalid or does not satisfy ``0 <= r_min < r_max``.
        If ``method``, ``direction``, or ``time_axis`` is not recognized.
        If ``transpose=True``, ``transform``, or ``axis`` is passed in ``kwargs``.

    See Also
    --------
    waveshow
    wavebars
    multiplot
    TimeFormatter
    matplotlib.projections.polar.PolarAxes

    Examples
    --------
    Plot a synthesized audio loop in polar coordinates:

    >>> import matplotlib.pyplot as plt
    >>> y, sr = librosa.loadx("choice")
    >>> fig, ax = plt.subplots()
    >>> librosa.display.waveloop(y, sr=sr, ax=ax)
    >>> plt.show()

    Place a shorter clip starting 1 second into a 6-second loop and align a
    second concentric track in seconds:

    >>> fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
    >>> librosa.display.waveloop(
    ...     y[: 2 * sr], sr=sr, duration=6.0, offset=1.0, r_range=(0.6, 1.0), ax=ax
    ... )
    >>> librosa.display.waveloop(
    ...     y[: 2 * sr],
    ...     sr=sr,
    ...     duration=6.0,
    ...     offset=3.0,
    ...     r_range=(0.2, 0.5),
    ...     method="wavebars",
    ...     decorate=False,
    ...     ax=ax,
    ... )
    >>> plt.show()
    """
    if kwargs.get("transpose", False):
        raise ParameterValueError("transpose=True is not supported in waveloop.")
    if "transform" in kwargs:
        raise ParameterValueError("transform is managed internally by waveloop and cannot be overridden.")
    if "axis" in kwargs:
        raise ParameterValueError("Use 'time_axis' instead of 'axis' in waveloop.")

    util.valid_audio(y)
    if y.ndim != 1:
        raise ParameterShapeError(
            f"waveloop() only supports 1D monophonic audio, got y.ndim={y.ndim}. "
            "Use librosa.display.multiplot() or pass a 1D mono array instead."
        )
    if y.size == 0:
        raise ParameterValueError("Cannot plot an empty audio array in waveloop.")

    sig_dur = float(core.get_duration(y=y, sr=sr))
    if duration is None:
        duration = sig_dur
    elif not _is_finite_real(duration) or duration <= 0:
        raise ParameterValueError(f"duration must be finite and strictly positive, got {duration}")
    elif sig_dur > duration and not np.isclose(sig_dur, duration, atol=1e-6):
        raise ParameterValueError(
            f"Signal duration ({sig_dur:.3f}s) exceeds duration ({duration:.3f}s). Multiple cycles are not supported."
        )

    for name, val in (("offset", offset), ("theta_offset", theta_offset)):
        if not _is_finite_real(val):
            raise ParameterValueError(f"{name} must be finite, got {val}")

    try:
        r_min, r_max = r_range
        if isinstance(r_min, bool) or isinstance(r_max, bool):
            raise TypeError("r_range elements cannot be booleans")
        r_min = float(r_min)
        r_max = float(r_max)
    except (TypeError, ValueError) as exc:
        raise ParameterValueError(f"r_range must be a tuple of two floats, got {r_range}") from exc

    if not (np.isfinite(r_min) and np.isfinite(r_max) and 0.0 <= r_min < r_max):
        raise ParameterValueError(f"Invalid r_range: {r_range}. Must satisfy 0 <= r_min < r_max.")

    if method not in ("waveshow", "wavebars"):
        raise ParameterValueError(f"Invalid method='{method}'. Must be 'waveshow' or 'wavebars'.")

    if isinstance(direction, bool) or direction not in ("clockwise", "counterclockwise", -1, 1):
        raise ParameterValueError(
            f"Invalid direction='{direction}'. Must be 'clockwise', 'counterclockwise', -1, or 1."
        )

    if peak_norm:
        max_val = float(np.max(np.abs(y)))
        if max_val > 0:
            y = y / max_val

    if ax is None:
        fig = plt.gcf()
        if not fig.axes:
            ax = fig.add_subplot(projection="polar")
        else:
            ax = _ensure_polar_axes(plt.gca())
    else:
        ax = _ensure_polar_axes(ax)

    r0 = (r_min + r_max) / 2
    k = (r_max - r_min) / 2

    # Linear Affine pre-transform: (t, a) -> (theta, r)
    pre = mtransforms.Affine2D().scale(2 * np.pi / duration, k).translate(0.0, r0)

    if decorate:
        theta_dir = -1 if direction in ("clockwise", -1) else 1
        ax.set_theta_direction(theta_dir)
        ax.set_theta_offset(theta_offset)
        ax.set_rticks([])
        ax.set_ymargin(0)
        _decorate_loop_time_axis(
            ax.xaxis,
            time_axis,
            period=duration,
            transform=pre,
        )

    if method == "waveshow":
        artist: AdaptiveWaveplot | mcollections.PatchCollection = waveshow(
            y,
            sr=sr,
            offset=offset,
            transform=pre + ax.transData,
            ax=ax,
            **kwargs,
        )
    else:
        artist = wavebars(
            y,
            sr=sr,
            offset=offset,
            transform=pre + ax.transData,
            ax=ax,
            **kwargs,
        )

    # Reserve full r_range even for silent tracks and accumulate radial bounds across concentric tracks
    # while respecting explicit ylim.
    ax.update_datalim([(0.0, r_min), (0.0, r_max)], updatex=False, updatey=True)
    ax.autoscale_view(scalex=False, scaley=True)

    return artist
