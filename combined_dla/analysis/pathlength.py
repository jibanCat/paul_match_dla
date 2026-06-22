"""Comoving absorption path length ΔX (Bahcall-Peebles).

Faithful, self-contained port of ``CDDF_analysis.cddf_mock`` (commit 056aa0e):

    dX/dz = (1+z)^2 / E(z),   E(z) = sqrt(Ω_m (1+z)^3 + (1-Ω_m))

with Ω_m = 0.279 (the analysis default). Validated bit-equal to the vendored
library in ``tests/test_pathlength.py``.
"""
import numpy as np

#: default matter density (flat ΛCDM, Ω_Λ = 1 - Ω_m), matching the reference
OMEGA_M = 0.279


def HubbleByH0(z, Omega_m=OMEGA_M):
    """Dimensionless Hubble rate ``E(z) = H(z)/H0`` for flat ΛCDM.

    ``E(z) = sqrt(Ω_m (1+z)^3 + (1 - Ω_m))``. ``z`` may be scalar or array.
    """
    z = np.asarray(z, dtype=float)
    return np.sqrt(Omega_m * (1.0 + z) ** 3 + (1.0 - Omega_m))


def path_length_int(z, Omega_m=OMEGA_M):
    """Absorption-distance integrand ``dX/dz = (1+z)^2 / E(z)`` (dimensionless).

    ``z`` may be scalar or array. H0 cancels in the ratio, so the absorption
    distance ``X`` — and hence every ΔX used here — is independent of H0.
    """
    z = np.asarray(z, dtype=float)
    return (1.0 + z) ** 2 / HubbleByH0(z, Omega_m)


class AbsorptionDistance:
    """Cumulative comoving absorption distance ``X(z) = ∫_0^z (dX/dz') dz'``.

    Built once on a fixed grid by trapezoid integration, then evaluated by
    linear interpolation — the exact scheme of the vendored
    ``CDDF_analysis.cddf_mock`` (so the result is bit-equal, validated in
    ``tests/test_pathlength.py``).
    """

    def __init__(self, zmax, Omega_m=OMEGA_M, ngrid=40001):
        """Precompute ``X`` on ``[0, zmax]``.

        Parameters
        ----------
        zmax : float
            Upper redshift of the grid (use the maximum sightline redshift).
        Omega_m : float, optional
            Matter density (default :data:`OMEGA_M` = 0.279).
        ngrid : int, optional
            Number of grid points. ``40001`` matches the reference and makes the
            trapezoid step fine enough that the cumulative integral agrees with
            ``scipy.integrate.quad`` and the vendored library to ``rtol=1e-10``.
        """
        self.Omega_m = float(Omega_m)
        self.zgrid = np.linspace(0.0, float(zmax), int(ngrid))
        integrand = path_length_int(self.zgrid, Omega_m=self.Omega_m)
        dz = np.diff(self.zgrid)
        X = np.empty_like(self.zgrid)
        X[0] = 0.0
        X[1:] = np.cumsum(0.5 * (integrand[:-1] + integrand[1:]) * dz)
        self.Xgrid = X

    def X(self, z):
        """Absorption distance ``X(z)`` (dimensionless) by interpolation; ``z``
        scalar or array, clipped to the precomputed ``[0, zmax]`` grid."""
        return np.interp(np.asarray(z, dtype=float), self.zgrid, self.Xgrid)

    def deltaX(self, z1, z2):
        """Path length ``ΔX = X(z2) - X(z1)`` over the interval ``[z1, z2]``
        (element-wise for array inputs)."""
        return self.X(z2) - self.X(z1)


def total_DeltaX_in_zbins(zbins, qso_zlo, qso_zhi, Xcalc):
    """Total ΔX per z-bin, summed over sightlines.

    For bin ``[z_k, z_{k+1}]`` and sightline window ``[zlo_i, zhi_i]``:
    ``ΔX_k = Σ_i X(min(zhi_i, z_{k+1})) - X(max(zlo_i, z_k))`` over overlapping
    sightlines (0 where there is no coverage)."""
    zbins = np.asarray(zbins, dtype=float)
    qso_zlo = np.asarray(qso_zlo, dtype=float)
    qso_zhi = np.asarray(qso_zhi, dtype=float)
    X_tot = np.zeros(len(zbins) - 1, dtype=float)
    for k in range(len(zbins) - 1):
        lo, hi = zbins[k], zbins[k + 1]
        o_lo = np.maximum(qso_zlo, lo)
        o_hi = np.minimum(qso_zhi, hi)
        m = o_hi > o_lo
        if np.any(m):
            X_tot[k] = np.sum(Xcalc.deltaX(o_lo[m], o_hi[m]))
    return X_tot
