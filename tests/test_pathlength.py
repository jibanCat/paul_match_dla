"""Unit tests for the self-contained absorption-path-length math
(combined_dla.analysis.pathlength).

Two kinds of check, as requested:
  (1) the math matches the *literature definition* (Bahcall-Peebles dX/dz),
      independently via scipy.integrate.quad;
  (2) the port matches the *reference library* (vendored CDDF_analysis.cddf_mock
      in data/cddf_dndx_analysis/cddf_lib) bit-for-bit on real-shaped inputs.
"""
import os

import numpy as np
import pytest
from scipy import integrate

from combined_dla.analysis.pathlength import (
    AbsorptionDistance,
    HubbleByH0,
    path_length_int,
    total_DeltaX_in_zbins,
)

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENDORED = os.path.join(_REPO, "data", "cddf_dndx_analysis", "cddf_lib")


def test_integrand_is_bahcall_peebles():
    z, Om = 2.5, 0.279
    assert np.isclose(HubbleByH0(z, Om), np.sqrt(Om * (1 + z) ** 3 + (1 - Om)))
    assert np.isclose(path_length_int(z, Om), (1 + z) ** 2 / HubbleByH0(z, Om))


def test_X_of_z_matches_scipy_quad():
    Xc = AbsorptionDistance(zmax=5.0, Omega_m=0.279)
    for z in (2.0, 3.0, 4.4):
        quad, _ = integrate.quad(lambda zz: path_length_int(zz, 0.279), 0.0, z)
        assert np.isclose(float(Xc.X(z)), quad, rtol=2e-4)


def test_deltaX_is_additive():
    Xc = AbsorptionDistance(zmax=5.0)
    assert np.isclose(Xc.deltaX(2.0, 3.0) + Xc.deltaX(3.0, 4.0),
                      Xc.deltaX(2.0, 4.0), rtol=1e-6)


def test_total_deltaX_partitions_a_single_sightline():
    Xc = AbsorptionDistance(zmax=5.0)
    zbins = np.array([2.0, 2.2, 2.4])
    Xz = total_DeltaX_in_zbins(zbins, np.array([2.0]), np.array([2.4]), Xc)
    assert np.isclose(Xz[0], Xc.deltaX(2.0, 2.2))
    assert np.isclose(Xz[1], Xc.deltaX(2.2, 2.4))


def test_total_deltaX_clips_partial_overlaps_and_ignores_non_overlap():
    Xc = AbsorptionDistance(zmax=5.0)
    zbins = np.array([2.0, 2.5, 3.0])
    # sightline A spans [2.3,2.7] (straddles the bin edge); B spans [3.2,3.4] (outside)
    zlo = np.array([2.3, 3.2])
    zhi = np.array([2.7, 3.4])
    Xz = total_DeltaX_in_zbins(zbins, zlo, zhi, Xc)
    assert np.isclose(Xz[0], Xc.deltaX(2.3, 2.5))   # A's lower part
    assert np.isclose(Xz[1], Xc.deltaX(2.5, 2.7))   # A's upper part (B contributes 0)


@pytest.mark.skipif(not os.path.isdir(VENDORED), reason="vendored cddf_lib not present")
def test_matches_vendored_reference_library():
    import sys
    sys.path.insert(0, VENDORED)
    from CDDF_analysis.cddf_mock import (
        AbsorptionDistance as VAbs,
        total_DeltaX_in_zbins as v_total,
    )

    mine = AbsorptionDistance(zmax=4.5, Omega_m=0.279)
    theirs = VAbs(zmax=4.5, Omega_m=0.279)
    z = np.linspace(2.0, 4.4, 50)
    assert np.allclose(np.asarray(mine.X(z)), np.asarray(theirs.X(z)), rtol=1e-10, atol=0)

    rng = np.random.RandomState(0)
    zlo = 2.0 + rng.rand(2000)
    zhi = zlo + 0.2 + rng.rand(2000)
    zbins = np.round(np.arange(2.0, 4.4 + 1e-9, 0.2), 3)
    assert np.allclose(total_DeltaX_in_zbins(zbins, zlo, zhi, mine),
                       v_total(zbins, zlo, zhi, theirs), rtol=1e-10, atol=0)
