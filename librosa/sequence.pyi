from collections.abc import Iterable
from typing import Literal, overload

import numpy as np
import numpy.typing as npt

from ._typing import _Array2D, _WindowSpec

__all__ = [
    "dtw",
    "dtw_backtracking",
    "path_to_steps",
    "rqa",
    "viterbi",
    "viterbi_discriminative",
    "viterbi_binary",
    "transition_uniform",
    "transition_loop",
    "transition_cycle",
    "transition_local",
]

@overload
def dtw(
    X: np.ndarray | None = ...,
    Y: np.ndarray | None = ...,
    *,
    C: np.ndarray | None = ...,
    metric: str = ...,
    step_sizes_sigma: np.ndarray | None = ...,
    weights_add: np.ndarray | None = ...,
    weights_mul: np.ndarray | None = ...,
    subseq: bool = ...,
    backtrack: Literal[False],
    global_constraints: bool = ...,
    band_rad: float = ...,
    return_steps: Literal[False] = ...,
) -> _Array2D[np.float64]: ...
@overload
def dtw(
    X: np.ndarray | None = ...,
    Y: np.ndarray | None = ...,
    *,
    C: np.ndarray | None = ...,
    metric: str = ...,
    step_sizes_sigma: np.ndarray | None = ...,
    weights_add: np.ndarray | None = ...,
    weights_mul: np.ndarray | None = ...,
    subseq: bool = ...,
    backtrack: Literal[False],
    global_constraints: bool = ...,
    band_rad: float = ...,
    return_steps: Literal[True],
) -> tuple[_Array2D[np.float64], _Array2D[np.int32]]: ...
@overload
def dtw(
    X: np.ndarray | None = ...,
    Y: np.ndarray | None = ...,
    *,
    C: np.ndarray | None = ...,
    metric: str = ...,
    step_sizes_sigma: np.ndarray | None = ...,
    weights_add: np.ndarray | None = ...,
    weights_mul: np.ndarray | None = ...,
    subseq: bool = ...,
    backtrack: Literal[True] = ...,
    global_constraints: bool = ...,
    band_rad: float = ...,
    return_steps: Literal[False] = ...,
) -> tuple[_Array2D[np.float64], _Array2D[np.int_]]: ...
@overload
def dtw(
    X: np.ndarray | None = ...,
    Y: np.ndarray | None = ...,
    *,
    C: np.ndarray | None = ...,
    metric: str = ...,
    step_sizes_sigma: np.ndarray | None = ...,
    weights_add: np.ndarray | None = ...,
    weights_mul: np.ndarray | None = ...,
    subseq: bool = ...,
    backtrack: Literal[True] = ...,
    global_constraints: bool = ...,
    band_rad: float = ...,
    return_steps: Literal[True],
) -> tuple[_Array2D[np.float64], _Array2D[np.int_], _Array2D[np.int32]]: ...
@overload
def dtw(
    X: np.ndarray | None = ...,
    Y: np.ndarray | None = ...,
    *,
    C: np.ndarray | None = ...,
    metric: str = ...,
    step_sizes_sigma: np.ndarray | None = ...,
    weights_add: np.ndarray | None = ...,
    weights_mul: np.ndarray | None = ...,
    subseq: bool = ...,
    backtrack: bool = ...,
    global_constraints: bool = ...,
    band_rad: float = ...,
    return_steps: bool = ...,
) -> (
    _Array2D[np.float64]
    | tuple[_Array2D[np.float64], _Array2D[np.int_] | _Array2D[np.int32]]
    | tuple[_Array2D[np.float64], _Array2D[np.int_], _Array2D[np.int32]]
): ...
def dtw_backtracking(
    steps: np.ndarray,
    *,
    step_sizes_sigma: np.ndarray | None = None,
    subseq: bool = False,
    start: int | np.integer | None = None,
) -> _Array2D[np.int_]: ...
@overload
def rqa[ScalarT: np.generic](
    sim: npt.NDArray[ScalarT],
    *,
    gap_onset: float = ...,
    gap_extend: float = ...,
    knight_moves: bool = ...,
    backtrack: Literal[False],
) -> _Array2D[ScalarT]: ...
@overload
def rqa[ScalarT: np.generic](
    sim: npt.NDArray[ScalarT],
    *,
    gap_onset: float = ...,
    gap_extend: float = ...,
    knight_moves: bool = ...,
    backtrack: Literal[True] = ...,
) -> tuple[_Array2D[ScalarT], _Array2D[np.uint]]: ...
@overload
def rqa[ScalarT: np.generic](
    sim: npt.NDArray[ScalarT],
    *,
    gap_onset: float = ...,
    gap_extend: float = ...,
    knight_moves: bool = ...,
    backtrack: bool = ...,
) -> _Array2D[ScalarT] | tuple[_Array2D[ScalarT], _Array2D[np.uint]]: ...
def path_to_steps(path: np.ndarray, *, inverse: bool = False) -> npt.NDArray[np.float64]: ...
@overload
def viterbi(
    prob: np.ndarray,
    transition: np.ndarray,
    *,
    p_init: np.ndarray | None = ...,
    return_logp: Literal[True],
    transition_min_prob: float | None = ...,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float64]]: ...
@overload
def viterbi(
    prob: np.ndarray,
    transition: np.ndarray,
    *,
    p_init: np.ndarray | None = ...,
    return_logp: Literal[False] = ...,
    transition_min_prob: float | None = ...,
) -> npt.NDArray[np.int32]: ...
@overload
def viterbi_discriminative(
    prob: np.ndarray,
    transition: np.ndarray,
    *,
    p_state: np.ndarray | None = ...,
    p_init: np.ndarray | None = ...,
    return_logp: Literal[False] = ...,
    transition_min_prob: float | None = ...,
) -> npt.NDArray[np.int32]: ...
@overload
def viterbi_discriminative(
    prob: np.ndarray,
    transition: np.ndarray,
    *,
    p_state: np.ndarray | None = ...,
    p_init: np.ndarray | None = ...,
    return_logp: Literal[True],
    transition_min_prob: float | None = ...,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float64]]: ...
@overload
def viterbi_binary(
    prob: np.ndarray,
    transition: np.ndarray,
    *,
    p_state: np.ndarray | None = ...,
    p_init: np.ndarray | None = ...,
    return_logp: Literal[False] = ...,
    transition_min_prob: float | None = ...,
) -> npt.NDArray[np.int32]: ...
@overload
def viterbi_binary(
    prob: np.ndarray,
    transition: np.ndarray,
    *,
    p_state: np.ndarray | None = ...,
    p_init: np.ndarray | None = ...,
    return_logp: Literal[True],
    transition_min_prob: float | None = ...,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float64]]: ...
def transition_uniform(n_states: int) -> _Array2D[np.float64]: ...
def transition_loop(n_states: int, prob: float | Iterable[float]) -> _Array2D[np.float64]: ...
def transition_cycle(n_states: int, prob: float | Iterable[float]) -> _Array2D[np.float64]: ...
def transition_local(
    n_states: int, width: int | Iterable[int], *, window: _WindowSpec = "triangle", wrap: bool = False
) -> _Array2D[np.float64]: ...
def __dtw_backtracking(
    steps: np.ndarray, step_sizes_sigma: np.ndarray, subseq: bool, start: int | np.integer | None = None
) -> list[tuple[int, int]]: ...
