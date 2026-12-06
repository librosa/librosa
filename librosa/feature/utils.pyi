from typing import Any, Literal, overload

import numpy as np
import numpy.typing as npt

__all__ = ["delta", "stack_memory"]

@overload
def delta[FloatT: np.floating](
    data: npt.NDArray[FloatT],
    *,
    width: int = 9,
    order: int = 1,
    axis: int = -1,
    mode: Literal["interp", "nearest", "mirror", "constant", "wrap"] = "interp",
    **kwargs: Any,
) -> npt.NDArray[FloatT]: ...
@overload
def delta(
    data: npt.NDArray[np.integer],
    *,
    width: int = 9,
    order: int = 1,
    axis: int = -1,
    mode: Literal["interp", "nearest", "mirror", "constant", "wrap"] = "interp",
    **kwargs: Any,
) -> npt.NDArray[np.float64]: ...
@overload
def delta(
    data: np.ndarray,
    *,
    width: int = 9,
    order: int = 1,
    axis: int = -1,
    mode: Literal["interp", "nearest", "mirror", "constant", "wrap"] = "interp",
    **kwargs: Any,
) -> np.ndarray: ...
def stack_memory[ScalarT: np.generic](
    data: npt.NDArray[ScalarT], *, n_steps: int = 2, delay: int = 1, **kwargs: Any
) -> npt.NDArray[ScalarT]: ...
