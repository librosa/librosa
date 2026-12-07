import os
from collections.abc import Generator, Iterable
from typing import Any, BinaryIO, Self, overload

import numpy as np
import soundfile as sf
from numpy.typing import DTypeLike, NDArray

from .._typing import _DType

__all__ = ["StreamBridge", "stream"]

class _StreamBuffer:
    block_length: int
    frame_length: int
    hop_length: int
    orig_sr: float
    sr: float
    channels: int
    mono: bool
    offset: float
    duration: float | None
    fill_value: float | None
    res_type: str
    dtype: np.dtype
    target_yield_size: int
    block_hop_length: int
    process_channels: int
    orig_read_size: int
    needs_resampling: bool
    resampler: Any
    capacity: int
    buffer: np.ndarray
    warm_up: bool
    prefill: int
    write_idx: int
    read_idx: int
    samples_to_skip: int
    samples_remaining: int | None
    has_input: bool
    def __init__(
        self,
        *,
        frame_length: int,
        hop_length: int,
        block_length: int = 1,
        orig_sr: float,
        sr: float | None = 22050,
        channels: int = 1,
        mono: bool = True,
        offset: float = 0.0,
        duration: float | None = None,
        warm_up: bool = False,
        fill_value: float | None = None,
        res_type: str = "soxr_hq",
        dtype: DTypeLike = ...,
    ) -> None: ...
    def push(self, chunk: np.ndarray) -> list[np.ndarray]: ...
    def flush(self) -> list[np.ndarray]: ...
    def is_complete(self) -> bool: ...
    def process_stream(self, chunks: Iterable[np.ndarray]) -> Generator[np.ndarray]: ...

class StreamBridge:
    def _enqueue(self, data: np.ndarray | bytes | memoryview, *, raise_on_closed: bool) -> bool: ...
    orig_sr: float
    channels: int
    channels_first: bool
    dtype: np.dtype
    maxsize: int
    overflow_policy: str
    timeout: float | None
    def __init__(
        self,
        *,
        orig_sr: float,
        channels: int | np.integer = 1,
        channels_first: bool = False,
        dtype: DTypeLike = ...,
        maxsize: int | np.integer = 0,
        overflow_policy: str = "warn",
        timeout: float | None = None,
    ) -> None: ...
    @property
    def sr(self) -> float: ...
    def __call__(self, data: np.ndarray | bytes, *_args: Any, **_kwargs: Any) -> tuple[None, int]: ...
    def push(self, data: np.ndarray | bytes | memoryview) -> None: ...
    def __iter__(self) -> Self: ...
    def __next__(self) -> np.ndarray: ...
    @overload
    def stream(
        self,
        *,
        block_length: int,
        frame_length: int,
        hop_length: int,
        sr: float | None = ...,
        mono: bool = ...,
        offset: float = ...,
        duration: float | None = ...,
        warm_up: bool = ...,
        fill_value: float | None = ...,
        res_type: str = ...,
        dtype: _DType[np.float32] = ...,
    ) -> Generator[NDArray[np.float32]]: ...
    @overload
    def stream[FloatT: np.floating](
        self,
        *,
        block_length: int,
        frame_length: int,
        hop_length: int,
        sr: float | None = ...,
        mono: bool = ...,
        offset: float = ...,
        duration: float | None = ...,
        warm_up: bool = ...,
        fill_value: float | None = ...,
        res_type: str = ...,
        dtype: _DType[FloatT],
    ) -> Generator[NDArray[FloatT]]: ...
    @overload
    def stream(
        self,
        *,
        block_length: int,
        frame_length: int,
        hop_length: int,
        sr: float | None = ...,
        mono: bool = ...,
        offset: float = ...,
        duration: float | None = ...,
        warm_up: bool = ...,
        fill_value: float | None = ...,
        res_type: str = ...,
        dtype: DTypeLike,
    ) -> Generator[np.ndarray]: ...
    def close(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: object
    ) -> None: ...

@overload
def stream(
    path: str | int | os.PathLike[Any] | sf.SoundFile | BinaryIO | StreamBridge,
    *,
    block_length: int,
    frame_length: int,
    hop_length: int,
    sr: float | None = ...,
    mono: bool = ...,
    offset: float = ...,
    duration: float | None = ...,
    warm_up: bool = ...,
    fill_value: float | None = ...,
    res_type: str = ...,
    dtype: _DType[np.float32] = ...,
) -> Generator[NDArray[np.float32]]: ...
@overload
def stream[FloatT: np.floating](
    path: str | int | os.PathLike[Any] | sf.SoundFile | BinaryIO | StreamBridge,
    *,
    block_length: int,
    frame_length: int,
    hop_length: int,
    sr: float | None = ...,
    mono: bool = ...,
    offset: float = ...,
    duration: float | None = ...,
    warm_up: bool = ...,
    fill_value: float | None = ...,
    res_type: str = ...,
    dtype: _DType[FloatT],
) -> Generator[NDArray[FloatT]]: ...
@overload
def stream(
    path: str | int | os.PathLike[Any] | sf.SoundFile | BinaryIO | StreamBridge,
    *,
    block_length: int,
    frame_length: int,
    hop_length: int,
    sr: float | None = ...,
    mono: bool = ...,
    offset: float = ...,
    duration: float | None = ...,
    warm_up: bool = ...,
    fill_value: float | None = ...,
    res_type: str = ...,
    dtype: DTypeLike,
) -> Generator[np.ndarray]: ...
