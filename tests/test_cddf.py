"""Unit tests for the CDDF / dN/dX estimators (combined_dla.analysis.cddf).

Pin the exact normalization + Poisson errors used by the reference
cddf_method_compare.py:  dN/dX = N/ΔX ,  f(N,X) = count/(ΔX·ΔN) , err = sqrt(N)/...
"""
import numpy as np

from combined_dla.analysis.cddf import cddf, dndx, lya_blue_edge


def test_dndx_is_counts_over_pathlength():
    zbins = np.array([2.0, 2.2, 2.4])
    z = np.array([2.1, 2.1, 2.3])
    nhi = np.array([20.5, 20.5, 20.5])
    Xz = np.array([5.0e5, 4.0e5])
    zmid, dx, err = dndx(z, nhi, Xz, zbins, nhi_min=20.3)
    assert np.allclose(zmid, [2.1, 2.3])
    assert np.isclose(dx[0], 2 / 5.0e5)
    assert np.isclose(dx[1], 1 / 4.0e5)
    assert np.isclose(err[0], np.sqrt(2) / 5.0e5)


def test_dndx_applies_nhi_floor():
    zbins = np.array([2.0, 2.2])
    z = np.array([2.1, 2.1])
    nhi = np.array([20.5, 20.0])  # second is below the DLA floor
    _, dx, _ = dndx(z, nhi, np.array([1.0e6]), zbins, nhi_min=20.3)
    assert np.isclose(dx[0], 1 / 1.0e6)


def test_dndx_empty_or_zero_path_is_nan():
    zbins = np.array([2.0, 2.2, 2.4])
    z = np.array([2.1]); nhi = np.array([20.5])
    _, dx, err = dndx(z, nhi, np.array([1.0e6, 0.0]), zbins, nhi_min=20.3)
    assert np.isclose(dx[0], 1 / 1.0e6)
    assert np.isnan(dx[1]) and np.isnan(err[1])   # zero path -> nan


def test_cddf_normalization_and_poisson_error():
    logN_bins = np.array([20.0, 20.2, 20.4])  # two N_HI bins
    z = np.full(10, 2.5)
    nhi = np.full(10, 20.1)  # all in the first bin
    Xfull = 1.0e6
    Nmid, fN, err = cddf(z, nhi, Xfull, logN_bins)
    dN0 = 10 ** 20.2 - 10 ** 20.0
    assert np.isclose(Nmid[0], np.sqrt(10 ** 20.0 * 10 ** 20.2))
    assert np.isclose(fN[0], 10 / (Xfull * dN0))
    assert np.isclose(err[0], np.sqrt(10) / (Xfull * dN0))
    assert np.isnan(fN[1])  # empty bin -> nan


def test_cddf_respects_z_window():
    logN_bins = np.array([20.0, 20.2])
    z = np.array([2.5, 4.5])  # second is outside [2.0, 4.4)
    nhi = np.array([20.1, 20.1])
    _, fN, _ = cddf(z, nhi, 1.0e6, logN_bins, z_range=(2.0, 4.4))
    dN0 = 10 ** 20.2 - 10 ** 20.0
    assert np.isclose(fN[0], 1 / (1.0e6 * dN0))  # only the in-window one counts


def test_lya_blue_edge_raises_to_qso_lyb():
    R = 1025.7223 / 1215.6701
    mn = np.array([2.0, 2.9])
    zq = np.array([3.0, 3.0])
    out = lya_blue_edge(mn, zq)
    assert np.isclose(out[0], R * (1 + 3.0) - 1)   # Lyβ edge above mn
    assert np.isclose(out[1], 2.9)                  # mn already above Lyβ edge
