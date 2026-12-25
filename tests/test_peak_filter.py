import numpy as np
import pytest

from ims_utils.peak_filter import (
    PeakFilter,
    filter_groups,
    filter_groups_first,
    get_info,
    get_weights_for_indices,
    get_weights_for_indicies,
)


def test_reset_clears_matrix_and_other_selections() -> None:
    peaks = PeakFilter(np.array([100.1, 200.2, 300.3]), np.array([2.0, 4.0, 6.0]))
    peaks._indices_by_matrix = np.array([0, 2])
    peaks.filter_by_mass_defect(0.15, 0.25)
    np.testing.assert_array_equal(peaks.indices, [0, 2])
    np.testing.assert_allclose(peaks.removed_mzs, [200.2])
    peaks.reset_filters()
    assert peaks._indices_by_matrix is None
    assert peaks._groups is None
    with pytest.raises(ValueError, match="No indices"):
        _ = peaks.indices
    peaks.filter_by_mass_defect(0.25, 0.35)
    np.testing.assert_array_equal(peaks.indices, [0, 1])


def test_merge_respects_maximum_group_size() -> None:
    peaks = PeakFilter(np.array([100.0, 100.001, 100.002, 100.003]), np.array([1.0, 2.0, 3.0, 4.0]))
    np.testing.assert_array_equal(peaks.filter_by_mz_merge(max_in_group=2), [1, 3])
    np.testing.assert_array_equal(peaks.remaining_mzs, [100.001, 100.003])
    assert peaks.is_removed(100.0)


def _legacy_mz(matrix: str, polarity: str) -> float:
    """Return a listed m/z of the measured (legacy) entries that has no neighbour within 50 mDa."""
    ionblank = pytest.importorskip("ionblank")
    mzs = np.sort(ionblank.load_list(matrix, polarity, min_evidence="legacy").mzs)
    gaps = np.diff(mzs, prepend=-np.inf, append=np.inf)
    return float(mzs[(gaps[:-1] > 0.05) & (gaps[1:] > 0.05)][0])


def test_matrix_filter_uses_packaged_masses() -> None:
    mz = _legacy_mz("mapca", "positive")
    peaks = PeakFilter(np.array([mz, mz + 0.02]), np.array([1.0, 2.0]), polarity="positive")
    np.testing.assert_array_equal(peaks.filter_by_matrix("mapca"), [1])
    np.testing.assert_array_equal(peaks.indices, [1])
    with pytest.raises(FileNotFoundError):
        peaks.filter_by_matrix("missing")


def test_matrix_filter_leaves_out_every_peak_within_tolerance() -> None:
    mz = _legacy_mz("mapca", "positive")
    peaks = PeakFilter(np.array([mz - 0.002, mz + 0.001, mz + 0.02]), np.ones(3), polarity="positive")
    np.testing.assert_array_equal(peaks.filter_by_matrix("mapca"), [2])


def test_matrix_filter_ppm_replaces_absolute_tolerance() -> None:
    mz = _legacy_mz("mapca", "positive")
    peaks = PeakFilter(np.array([mz, mz * (1 + 5e-6)]), np.ones(2), polarity="positive")
    np.testing.assert_array_equal(peaks.filter_by_matrix("mapca", mz_ppm=2), [1])


@pytest.mark.parametrize(("matrix", "polarity"), [("mapca;positive", "auto"), ("MAPCA;Positive", "negative")])
def test_matrix_filter_reads_polarity_from_selection(matrix: str, polarity: str) -> None:
    mz = _legacy_mz("mapca", "positive")
    peaks = PeakFilter(np.array([mz, mz + 0.02]), np.ones(2))
    np.testing.assert_array_equal(peaks.filter_by_matrix(matrix, polarity), [1])


def test_matrix_filter_auto_polarity_uses_own_polarity() -> None:
    mz = _legacy_mz("mapca", "negative")
    peaks = PeakFilter(np.array([mz, mz + 0.02]), np.ones(2), polarity="negative")
    np.testing.assert_array_equal(peaks.filter_by_matrix("mapca", "auto"), peaks.filter_by_matrix("mapca", "negative"))
    np.testing.assert_array_equal(peaks.indices, [1])


def test_flag_by_matrix_is_aligned_and_does_not_filter() -> None:
    mz = _legacy_mz("mapca", "positive")
    peaks = PeakFilter(np.array([mz + 0.02, mz, mz - 0.02]), np.ones(3), polarity="positive")
    flags = peaks.flag_by_matrix("mapca")
    np.testing.assert_array_equal(flags.is_background, [False, True, False])
    np.testing.assert_array_equal(flags.mzs, peaks.mzs)
    assert flags.mz_tol == 5e-3
    assert peaks._indices_by_matrix is None


def test_matrix_filter_needs_lower_evidence_for_theoretical_entries() -> None:
    ionblank = pytest.importorskip("ionblank")
    mz = ionblank.load_list("dhb", "positive").mzs[0]
    peaks = PeakFilter(np.array([mz]), np.ones(1))
    np.testing.assert_array_equal(peaks.filter_by_matrix("dhb;positive"), [0])
    assert peaks.filter_by_matrix("dhb;positive", min_evidence="theoretical").size == 0


def test_mass_filter_empty_rules_and_intersection() -> None:
    pytest.importorskip("pandas")
    peaks = PeakFilter(np.array([100.1, 200.2, 300.3]), np.array([1.0, 5.0, 3.0]))
    np.testing.assert_array_equal(peaks.filter_by_kendrick_mass("CH2", []), [0, 1, 2])
    np.testing.assert_array_equal(peaks.filter_by_mass_defect(0.15, 0.25), [0, 2])
    x, y = peaks.get_mzs_and_intensities_for(peaks.indices)
    np.testing.assert_allclose(x, [100.1, 300.3])
    np.testing.assert_array_equal(y, [1.0, 3.0])


def test_group_helpers_choose_highest_and_preserve_legacy_spelling() -> None:
    groups = [([0, 1], [100.0, 101.0]), ([2], [200.0])]
    intensity = np.array([1.0, 5.0, 3.0])
    np.testing.assert_array_equal(filter_groups(groups, intensity), [1, 2])
    np.testing.assert_array_equal(filter_groups_first(groups), [0, 2])
    assert get_info([0, 1], intensity) == (1, ["removed", "selected"])
    weights = np.array([[1.0, 0.8, 0.3], [0.8, 1.0, 0.7], [0.3, 0.7, 1.0]])
    for function in (get_weights_for_indices, get_weights_for_indicies):
        np.testing.assert_allclose(function(weights, [0, 1, 2]), [1.0, 0.8, 0.7])
        assert function(weights, []).size == 0


def test_isotope_groups_map_back_to_original_indices() -> None:
    peaks = PeakFilter(np.array([100.0, 100.5, 101.00235, 102.0047]), np.array([1.0, 9.0, 2.0, 3.0]))
    peaks.filter_by_mass_defect(0.4, 0.6)
    assert peaks.group_into_isotope_groups()[0][0] == [0, 2, 3]
    assert peaks.get_groups(sort_by="count")[0][0] == [0, 2, 3]
