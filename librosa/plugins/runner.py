#!/usr/bin/env python
"""Minimal execution wrapper shell for loaded librosa plugins.

The full execution runner (coercion, resampling, output validation, and
``annotate``/``extract`` methods) is implemented in the next phase; this module
provides the structural :class:`Plugin` container returned by
:func:`librosa.plugins.load`.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from ..exceptions import ParameterTypeError
from .specs import (
    ArrayOutputSpec,
    BoppOutputSpec,
    EntryPointInfo,
    PluginInfo,
    PluginInputSpec,
    PluginProtocol,
    _validate_plugin_class,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    import bopp  # noqa: F401

__all__ = ["Plugin"]


class Plugin:
    """Wrapper around an instantiated plugin backend.

    Parameters
    ----------
    backend : PluginProtocol
        Instantiated backend object implementing :class:`PluginProtocol`.
    ep_info : EntryPointInfo, optional
        Entry-point discovery metadata for the plugin, if loaded via
        :func:`librosa.plugins.load`.
    init_kwargs : Mapping of str to Any, optional
        Keyword arguments forwarded to the backend constructor at load time.
    """

    def __init__(
        self,
        backend: PluginProtocol,
        *,
        ep_info: EntryPointInfo | None = None,
        init_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        if isinstance(backend, type):
            raise ParameterTypeError(f"Plugin expects an instantiated backend object, got class {backend.__name__!r}.")
        if ep_info is not None and not isinstance(ep_info, EntryPointInfo):
            raise ParameterTypeError(f"ep_info must be an EntryPointInfo or None, got {type(ep_info).__name__}.")
        backend_cls = type(backend)
        label = ep_info.name if ep_info is not None else backend_cls.__name__
        _validate_plugin_class(backend_cls, ep_name=label)

        self.backend = backend
        self.ep_info = ep_info
        self.init_kwargs: Mapping[str, Any] = MappingProxyType(dict(init_kwargs or {}))
        self._outputs: Mapping[str, BoppOutputSpec | ArrayOutputSpec] = MappingProxyType(dict(backend.outputs))

    @property
    def name(self) -> str:
        """Canonical plugin name declared by the backend.

        Returns
        -------
        name : str
            Canonical plugin identifier.
        """
        return self.backend.name

    @property
    def description(self) -> str:
        """Human-readable description declared by the backend.

        Returns
        -------
        description : str
            Plugin description text.
        """
        return self.backend.description

    @property
    def input_spec(self) -> PluginInputSpec:
        """Input specification declared by the backend.

        Returns
        -------
        input_spec : PluginInputSpec
            Declarative audio input constraints.
        """
        return self.backend.input_spec

    @property
    def outputs(self) -> Mapping[str, BoppOutputSpec | ArrayOutputSpec]:
        """Read-only mapping of output specifications declared by the backend.

        Returns
        -------
        outputs : Mapping[str, BoppOutputSpec | ArrayOutputSpec]
            Read-only mapping from output names to specifications.
        """
        return self._outputs

    @property
    def info(self) -> PluginInfo:
        """Static :class:`PluginInfo` snapshot for this plugin.

        Returns
        -------
        info : PluginInfo
            Frozen plugin metadata snapshot.
        """
        return PluginInfo(
            name=self.backend.name,
            description=self.backend.description,
            input_spec=self.backend.input_spec,
            outputs=self.backend.outputs,
            dist_name=self.ep_info.dist_name if self.ep_info is not None else None,
            dist_version=self.ep_info.dist_version if self.ep_info is not None else None,
        )

    def __repr__(self) -> str:
        """Return a concise developer representation of the plugin."""
        return f"Plugin(name={self.name!r}, backend={type(self.backend).__name__})"
