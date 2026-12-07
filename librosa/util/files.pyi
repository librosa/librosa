import os
from typing import Any

__all__ = ["find_files", "example", "ex", "list_examples", "example_info"]

def example(key: str, *, hq: bool = False, url: bool = False) -> str: ...

ex = example

def list_examples() -> None: ...
def example_info(key: str, *, html: bool = False) -> str | None: ...
def find_files(
    directory: str | os.PathLike[Any],
    *,
    ext: str | list[str] | None = None,
    recurse: bool = True,
    case_sensitive: bool = False,
    limit: int | None = None,
    offset: int = 0,
) -> list[str]: ...
def cite(version: str | None = None, *, bib: bool = False) -> str: ...
