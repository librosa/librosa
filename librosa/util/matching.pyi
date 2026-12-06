import numpy as np

from .._typing import _Array1D, _SequenceLike

__all__ = ["match_intervals", "match_events"]

def match_intervals(
    intervals_from: np.ndarray, intervals_to: np.ndarray, strict: bool = True
) -> _Array1D[np.int32]: ...
def match_events(
    events_from: _SequenceLike, events_to: _SequenceLike, left: bool = True, right: bool = True
) -> _Array1D[np.int32]: ...
