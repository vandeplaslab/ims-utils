from importlib.metadata import version

import pytest

import ims_utils
from ims_utils.assets import find_matrix, get_matrix_tables


def test_version_uses_distribution_name() -> None:
    assert ims_utils.__version__ == version("ims-utils")


def test_matrix_assets_are_discoverable() -> None:
    ionblank = pytest.importorskip("ionblank")
    tables = get_matrix_tables()
    assert len(tables) == len(ionblank.available_lists())
    assert all(path.is_file() for path in tables)
    path = find_matrix("MAPCA", "POSITIVE")
    assert path in tables
    assert path.read_text(encoding="utf-8").startswith("mz,")
    assert find_matrix("missing", "positive") is None
