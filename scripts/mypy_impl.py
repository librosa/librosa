#!/usr/bin/env python
"""Type-check librosa's implementation bodies, ignoring per-module ``.pyi`` stubs.

When a ``foo.pyi`` stub sits next to ``foo.py``, mypy only reads the stub, so the
implementation in ``foo.py`` is never checked. This script copies the package to a
temporary directory, removes every per-module stub (keeping the ``__init__.pyi``
files that ``lazy_loader`` relies on), and runs mypy on the copy with the
repository's configuration.

Usage::

    python scripts/mypy_impl.py [extra mypy args...]
"""

import pathlib
import shutil
import subprocess
import sys
import tempfile

REPO = pathlib.Path(__file__).resolve().parent.parent
PKG = REPO / "librosa"


def main() -> int:
    """Run mypy on a stub-free copy of the package and return its exit code."""
    with tempfile.TemporaryDirectory(prefix="librosa-mypy-impl-") as tmp:
        dest = pathlib.Path(tmp) / "librosa"
        shutil.copytree(PKG, dest, ignore=shutil.ignore_patterns("__pycache__", "example_data"))
        for stub in dest.rglob("*.pyi"):
            if stub.name != "__init__.pyi":
                stub.unlink()

        cmd = [
            sys.executable,
            "-m",
            "mypy",
            "--config-file",
            str(REPO / "pyproject.toml"),
            "--cache-dir",
            str(REPO / ".mypy_cache" / "impl"),
            *sys.argv[1:],
            "librosa",
        ]
        proc = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, check=False)  # noqa: S603
        # Paths are already relative ("librosa/..."), so they map 1:1 onto the repository.
        sys.stdout.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
