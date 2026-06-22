"""CDDF f(N,X) and line density dN/dX estimators (raw, no completeness corr).

These reproduce the exact normalization + Poisson errors of the reference
``cddf_method_compare.py``:

    dN/dX(z) = N(z) / ΔX(z)                      err = sqrt(N) / ΔX
    f(N,X)   = count(N_HI) / (ΔX_full · ΔN_HI)   err = sqrt(count) / (ΔX·ΔN)

where ΔN_HI is the *linear* N_HI bin width and the bin centre is the geometric
mean of the linear edges (to match the literature overlays).
"""
import numpy as np

#: rest wavelengths (Å) used for the Lyα-only window blue edge
LYA_REST = 1215.6701
LYB_REST = 1025.7223


def lya_blue_edge(min_z_dla, z_qso, lya=LYA_REST, lyb=LYB_REST):
    """Raise each sightline's blue search edge to the QSO's Lyβ emission line:
    ``max(min_z_dla, (λ_Lyβ/λ_Lyα)·(1+z_qso) - 1)`` (Lyα-only forest window)."""
    R = lyb / lya
    return np.maximum(np.asarray(min_z_dla, float), R * (1.0 + np.asarray(z_qso, float)) - 1.0)


def dndx(z_dla, nhi, Xz, zbins, nhi_min=20.3, nhi_max=None):
    """Line density per redshift bin.

    Parameters
    ----------
    z_dla : array
        Absorber redshifts.
    nhi : array
        Absorber column densities as **log10(N_HI / cm^-2)** (not linear).
    Xz : array
        Comoving absorption path ΔX per ``zbins`` interval (same shape as the
        bins minus one), shared by every method.
    zbins : array
        Redshift bin edges.
    nhi_min, nhi_max : float, optional
        Count window in log10 N_HI. ``nhi_min`` defaults to ``20.3``, the
        canonical DLA definition (``log10 N_HI >= 20.3``; arXiv:2503.14740).

    Returns
    -------
    (z_mid, dNdX, err)
        ``dNdX = N/ΔX`` with Poisson error ``sqrt(N)/ΔX``; bins with ``ΔX <= 0``
        yield NaN.
    """
    z_dla = np.asarray(z_dla, float)
    nhi = np.asarray(nhi, float)
    Xz = np.asarray(Xz, float)
    zbins = np.asarray(zbins, float)

    sel = nhi >= nhi_min
    if nhi_max is not None:
        sel &= nhi < nhi_max
    N, _ = np.histogram(z_dla[sel], bins=zbins)

    z_mid = 0.5 * (zbins[:-1] + zbins[1:])
    good = Xz > 0
    dNdX = np.where(good, N / np.where(good, Xz, 1.0), np.nan)
    err = np.where(good, np.sqrt(N) / np.where(good, Xz, 1.0), np.nan)
    return z_mid, dNdX, err


def cddf(z_dla, nhi, X_full, logN_bins, z_range=(2.0, 4.4)):
    """Column-density distribution function ``f(N,X)`` over a single z window.

    Parameters
    ----------
    z_dla : array
        Absorber redshifts.
    nhi : array
        Column densities as **log10(N_HI / cm^-2)**.
    X_full : float
        Total comoving absorption path ΔX over ``z_range`` (one number).
    logN_bins : array
        Bin edges in log10 N_HI (e.g. ``arange(20.0, 22.6, 0.2)``).
    z_range : tuple, optional
        Half-open redshift window ``[lo, hi)`` for the count (default 2.0-4.4).

    Returns
    -------
    (N_mid, fN, err)
        ``f(N,X) = count / (ΔX · ΔN)`` with ``ΔN`` the **linear** N_HI bin width
        and ``N_mid`` the **geometric mean** of the linear bin edges (to match
        literature CDDF overlays); Poisson error ``sqrt(count)/(ΔX·ΔN)``. Empty
        bins yield NaN.
    """
    z_dla = np.asarray(z_dla, float)
    nhi = np.asarray(nhi, float)
    logN_bins = np.asarray(logN_bins, float)

    N_edges = 10.0 ** logN_bins
    dN = np.diff(N_edges)
    N_mid = np.sqrt(N_edges[:-1] * N_edges[1:])

    m = (z_dla >= z_range[0]) & (z_dla < z_range[1]) & (nhi >= logN_bins[0])
    count, _ = np.histogram(nhi[m], bins=logN_bins)

    nz = count > 0
    fN = np.where(nz, count / (X_full * dN), np.nan)
    err = np.where(nz, np.sqrt(count) / (X_full * dN), np.nan)
    return N_mid, fN, err
