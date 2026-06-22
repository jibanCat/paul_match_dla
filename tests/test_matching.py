"""Unit tests for the redshift-tolerance + best-match logic (combined_dla.matching).

These pin the science of `find_best_matches`: same-sightline, redshift-window
match, NHI tie-break, greedy one-to-one selection.
"""
import numpy as np

from combined_dla.matching import calc_redshift_tolerance, find_best_matches
from conftest import prepared

C_KMS = 2.99792458e5


def test_calc_redshift_tolerance_matches_formula():
    z = np.array([2.0, 3.0, 4.0])
    out = calc_redshift_tolerance(z, vtol=3000.0)
    assert np.allclose(out, 3000.0 * (1.0 + z) / C_KMS)


def test_calc_redshift_tolerance_scales_with_vtol():
    assert np.isclose(
        calc_redshift_tolerance(2.0, vtol=800.0),
        calc_redshift_tolerance(2.0, vtol=3000.0) * 800.0 / 3000.0,
    )


def test_match_same_sightline_within_tolerance():
    cnn = prepared("CNN", [100, 100], [2.0, 2.5], [20.5, 21.0])
    gp = prepared("GP", [100], [2.001], [20.6])
    m = find_best_matches(cnn, gp, "CNN", "GP", vtol=3000.0)
    assert len(m) == 1
    assert int(m["dla_id_cnn"][0]) == 0  # the z=2.0 CNN DLA, not z=2.5
    assert int(m["dla_id_gp"][0]) == 0
    assert "Z_DLA_GP" in m.colnames and "NHI_GP" in m.colnames


def test_match_rejected_outside_tolerance():
    cnn = prepared("CNN", [100], [2.0], [20.5])
    gp = prepared("GP", [100], [2.9], [20.6])  # Δz=0.9 ≫ tol
    assert len(find_best_matches(cnn, gp, "CNN", "GP", vtol=3000.0)) == 0


def test_no_match_across_different_sightlines():
    cnn = prepared("CNN", [100], [2.0], [20.5])
    gp = prepared("GP", [200], [2.0], [20.6])  # identical z, different TARGETID
    assert len(find_best_matches(cnn, gp, "CNN", "GP", vtol=3000.0)) == 0


def test_nhi_breaks_ties_at_equal_delta_z():
    cnn = prepared("CNN", [100], [2.0], [20.5])
    # two GP candidates, equal |Δz|=0.01, but id 1 is closer in NHI
    gp = prepared("GP", [100, 100], [1.99, 2.01], [21.5, 20.55])
    m = find_best_matches(cnn, gp, "CNN", "GP", vtol=3000.0)
    assert len(m) == 1
    assert int(m["dla_id_gp"][0]) == 1


def test_greedy_one_to_one_secondary_used_once():
    # two CNN DLAs in one sightline both within tol of a single GP DLA
    cnn = prepared("CNN", [100, 100], [2.00, 2.02], [20.5, 20.5])
    gp = prepared("GP", [100], [2.005], [20.5])
    m = find_best_matches(cnn, gp, "CNN", "GP", vtol=3000.0)
    assert len(m) == 1  # GP DLA claimed by the closest CNN only
    assert int(m["dla_id_cnn"][0]) == 0  # z=2.00 is closer to 2.005 than z=2.02


def test_empty_inputs_return_empty():
    cnn = prepared("CNN", [], [], [])
    gp = prepared("GP", [100], [2.0], [20.6])
    assert len(find_best_matches(cnn, gp, "CNN", "GP", 3000.0)) == 0
    assert len(find_best_matches(gp, cnn, "GP", "CNN", 3000.0)) == 0


def test_tolerance_boundary_is_exclusive():
    # the match condition is strict |Δz| < dz: a pair just inside matches,
    # just outside does not.
    dz = float(calc_redshift_tolerance(2.0, vtol=3000.0))
    cnn = prepared("CNN", [100], [2.0], [20.5])
    inside = prepared("GP", [100], [2.0 + 0.99 * dz], [20.5])
    outside = prepared("GP", [100], [2.0 + 1.01 * dz], [20.5])
    assert len(find_best_matches(cnn, inside, "CNN", "GP", 3000.0)) == 1
    assert len(find_best_matches(cnn, outside, "CNN", "GP", 3000.0)) == 0


def test_nonpositive_nhi_deprioritised_in_tiebreak():
    # equal |Δz|; the candidate with invalid (<=0) NHI -> inf -> loses the tie
    cnn = prepared("CNN", [100], [2.0], [20.5])
    gp = prepared("GP", [100, 100], [1.99, 2.01], [-1.0, 20.6])
    m = find_best_matches(cnn, gp, "CNN", "GP", 3000.0)
    assert len(m) == 1
    assert int(m["dla_id_gp"][0]) == 1
