from collections.abc import Collection
from typing import Final, Literal, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._typing import _Array1D, _FloatLike_co

INTERVALS: Final[dict[float, dict[int, int]]]

def interval_frequencies(
    n_bins: int,
    *,
    fmin: _FloatLike_co | str,
    intervals: str | Collection[float],
    bins_per_octave: int = 12,
    tuning: float = 0.0,
    sort: bool = True,
) -> _Array1D[np.float64]: ...
@overload
def pythagorean_intervals(
    *, bins_per_octave: int = ..., sort: bool = ..., return_factors: Literal[False] = ...
) -> _Array1D[np.float64]: ...
@overload
def pythagorean_intervals(
    *, bins_per_octave: int = ..., sort: bool = ..., return_factors: Literal[True]
) -> list[dict[int, int]]: ...
@overload
def plimit_intervals(
    *,
    primes: ArrayLike,
    bins_per_octave: int = ...,
    sort: bool = ...,
    return_factors: Literal[False] = ...,
) -> NDArray[np.float64]: ...
@overload
def plimit_intervals(
    *,
    primes: ArrayLike,
    bins_per_octave: int = ...,
    sort: bool = ...,
    return_factors: Literal[True],
) -> list[dict[int, int]]: ...
