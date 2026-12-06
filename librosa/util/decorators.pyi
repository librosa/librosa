from collections.abc import Callable, Iterable
from typing import Any, Protocol

from numpy.typing import DTypeLike

__all__ = ["moved", "deprecated", "vectorize"]

class _Decorator(Protocol):
    def __call__[**P, R](self, fn: Callable[P, R], /) -> Callable[P, R]: ...

def moved(*, moved_from: str, version: str, version_removed: str) -> _Decorator: ...
def deprecated(*, version: str, version_removed: str) -> _Decorator: ...
def vectorize(
    *,
    otypes: str | Iterable[DTypeLike] | None = None,
    doc: str | None = None,
    excluded: Iterable[int | str] | None = None,
    cache: bool = False,
    signature: str | None = None,
) -> _Decorator: ...
def future_default(*, param_name: str, old_default: Any, new_default: Any, version: str) -> _Decorator: ...
