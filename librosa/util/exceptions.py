#!/usr/bin/env python
"""Exception classes for librosa (backward-compatibility alias for librosa.exceptions)"""

from ..exceptions import (
    ArrayAPIFallbackWarning,
    LibrosaError,
    LibrosaNotImplementedError,
    ParameterError,
    ParameterKeyError,
    ParameterShapeError,
    ParameterTypeError,
    ParameterValueError,
    StreamBufferError,
    StreamClosedError,
    StreamError,
    StreamTimeoutError,
)

__all__ = [
    "LibrosaError",
    "ParameterError",
    "ParameterValueError",
    "ParameterTypeError",
    "ParameterShapeError",
    "ParameterKeyError",
    "StreamError",
    "StreamClosedError",
    "StreamBufferError",
    "StreamTimeoutError",
    "LibrosaNotImplementedError",
    "ArrayAPIFallbackWarning",
]
