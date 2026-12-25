"""Assets API.

The matrix lists live in the ``ionblank`` package (installed by the ``matrix`` extra) and follow
its schema: the m/z column is named ``mz``, not ``mzs``.
"""

from __future__ import annotations

from pathlib import Path


def get_matrix_tables() -> list[Path]:
    """Return the paths of the matrix lists packaged with ionblank (m/z column ``mz``)."""
    from ionblank.library import available_lists, list_path

    return [list_path(matrix, polarity) for matrix, polarity in available_lists()]


def find_matrix(matrix: str, polarity: str) -> Path | None:
    """Return the path of an ionblank matrix list (m/z column ``mz``), or None when there is no such list."""
    from ionblank.library import available_lists, list_path

    matrix = matrix.lower()
    polarity = polarity.lower()
    if (matrix, polarity) in available_lists():
        return list_path(matrix, polarity)
    return None
