from typing import Literal

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "resample_2x",
]

def resample_2x[FloatT: np.floating](
    y: NDArray[FloatT],
    *,
    orig_sr: float,
    target_sr: float,
    fix: bool = True,
    scale: bool = False,
    axis: int = -1,
    pad_mode: Literal["reflect", "constant"] = "reflect",
) -> NDArray[FloatT]: ...
